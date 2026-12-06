#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "flashnext.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <mach/mach.h>
#include <map>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace mi {

namespace {
constexpr int DF2_RING   = 2064;
constexpr int DF2_ROWS   = 8;
constexpr int DF2_DRAFTS = 7;
constexpr int DF2_CTX_MAX = 2048;
constexpr int DF2_TOPB   = 64;
constexpr int DF2_MAXCH  = 33;

struct Df2Tensor {
    std::string name;
    uint32_t ggml_type = 0;
    uint64_t cols = 0; // K (in)
    uint64_t rows = 0; // out
    uint64_t offset = 0;
    uint64_t sc_offset = 0;
    uint64_t bytes = 0;
};

struct Df2RmsArgs  { uint32_t n; float eps; };
struct Df2ConvArgs { uint32_t rows, H, group, dyn_stride, has_resid; };
struct Df2NrArgs   { uint32_t in_stride, slot_mod, heads; float eps; uint32_t has_rope; };
struct Df2CopyArgs { uint32_t slot_mod, rows, cols; };
struct Df2SwArgs   { uint32_t n; };
struct Df2AttnArgs { uint32_t ring, window; };
struct Df2TkArgs   { int32_t n; };
struct Df2TkMArgs  { int32_t use_map; };
struct Df2SelArgs  { uint32_t rank, rows; };
struct Df2MmArgs   { uint32_t K, rows, y_stride, x_stride; };
} // namespace

struct FlashNextModel::DFlash2State {
    std::string path;
    int L = 5, NH = 32, NKV = 8, I = 7680, window = 2048, group = 16, rank = 256, mask_token = 0;
    float theta = 10000.0f, eps = 1e-6f;
    std::vector<int> taps;
    int64_t floor = 0;
    int ndraft = 6;
    bool cb_q4 = false;

    std::map<std::string, Df2Tensor> ten;
    id wq = nil;      // shared repacked Q4_0 / Q8_0 matrices + scales
    id pack = nil;    // shared F32 / BF16 / Q4_0-codebook tensors
    uint64_t wq_bytes = 0, pack_bytes = 0;

    // Draft LM head (repacked Q8_0 fragment order over draft_vocab or full vocab)
    int64_t nd = 0;
    bool use_map = false;
    id vmap = nil;    // shared int32[nd]
    id hq = nil;      // shared fragment-order int8 uint2
    id hsc = nil;     // shared half scales

    // Context K/V ring + working buffers
    id kring[8] = {};
    id vring[8] = {};
    id ctxpos = nil, rtctx = nil, dpos = nil, rtd = nil, bpos = nil, rtb = nil, anchor = nil;
    id fcy = nil, hctx = nil, kc = nil, vc = nil;
    id h = nil, xn = nil, xc = nil, dyn = nil, q = nil, qn = nil, k = nil, v = nil, kblk = nil;
    id ao = nil, o = nil, gate = nil, up = nil, sw = nil, mlp = nil, fn = nil, hsel = nil;
    id xh = nil, logits = nil, topval = nil, toptok = nil, tkv = nil, tki = nil, part = nil, outbuf = nil;
    std::vector<float> mask_emb;
    uint64_t total_bytes = 0;
};

struct FlashNextModel::MtpState {
    std::string source_path;
    bool from_sidecar = false;
    int sidecar_fd = -1;
    void* sidecar_mmap = nullptr;
    size_t sidecar_mmap_len = 0;
    std::vector<MmapChunk> sidecar_chunks;

    LayerWeights layer; // single QSA + MoE + mHC block (resident zero-copy mmap)
    TensorRef eh_proj;
    bool split_fc = false;
    TensorRef fc_embedding;
    TensorRef fc_hidden;
    TensorRef enorm;
    TensorRef hnorm;
    TensorRef hc_head_norm;
    TensorRef hc_head_down;
    TensorRef hc_head_up;
    TensorRef lm_head_override; // optional; empty => use target lm_head_

    // Single-layer QSA KV cache & indexer state (~18 MB @ 16K seq)
    id qsa_kq = nil;
    id qsa_vq = nil;
    id qsa_ksc = nil;
    id qsa_vsc = nil;
    id qsa_tail = nil;   // shared float[4 * 128]
    id qsa_dead = nil;   // shared half[128]
    id qsa_pooled = nil; // private half[max_blocks * 128]

    // Scratch & hidden-state handoff buffers
    id buf_tok_emb = nil;    // shared float[(MAX_WIN + 1) * n_embd]
    id buf_h_seq = nil;      // shared float[MAX_WIN * hc * n_embd]
    id buf_eh_in = nil;      // private float[MAX_WIN * hc * 2 * n_embd]
    id buf_pending_h = nil;  // shared float[hc * n_embd]
    id buf_tgt_h_save = nil; // shared float[MAX_WIN * hc * n_embd]
    id buf_prob_part = nil;  // private float[128]
    id buf_prob_out = nil;   // shared float[16]
    id qsa_tail_snap = nil;  // shared float[4 * 128] (GPU blit snapshot for zero-sync fused catchup+draft0!)
    id buf_q4_head = nil;    // optional GPU-repacked Q4_0 shadow lm_head for fast MTP drafting (target stays exact Q6_K!)

    int kv_pos = 0;
    int pend_n = 0;
    int pend_pos0 = 0;
    int pend_toks[MAX_WIN] = {};
    int depth = 5;
    float conf = 0.0f;
    bool conf_override = false;
    double step_ema_ms = 2.2;
    uint64_t total_bytes = 0;

    ~MtpState() {
        sidecar_chunks.clear();
        if (sidecar_mmap && sidecar_mmap != MAP_FAILED) {
            ::munmap(sidecar_mmap, sidecar_mmap_len);
            sidecar_mmap = nullptr;
        }
        if (sidecar_fd >= 0) {
            ::close(sidecar_fd);
            sidecar_fd = -1;
        }
    }
};

namespace {

constexpr uint64_t kPage16K = 16384ull;

struct FnxGemvArgs {
    uint32_t n_in, n_out, row_bytes, x_stride, y_stride, n_tok, hc;
    float eps;
};

struct FnxGrArgs {
    uint32_t n_embd, hc, hc_lr, n_tok, apply;
    float eps;
    uint32_t has_inj, pad;
};

struct FnxGdnArgs {
    uint32_t h_k, h_v, channels, commit;
    float eps;
    uint32_t n_tok;
};

struct FnxQsaArgs {
    uint32_t pos0, max_cells, n_tok;
    float eps;
    uint32_t n_head;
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

struct FnxShexpGuArgs {
    uint32_t n_embd, n_ff, gu_row, sg_type;
};

static bool shexp_gu1_supported(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::Q8_0: case GgmlType::BF16: case GgmlType::F16: case GgmlType::F32:
        case GgmlType::Q4_0: case GgmlType::Q4_1: case GgmlType::Q2_K: case GgmlType::Q3_K:
        case GgmlType::Q4_K: case GgmlType::Q5_K:
        case GgmlType::Q6_K: case GgmlType::IQ4_NL: case GgmlType::IQ4_XS: case GgmlType::IQ3_S:
            return true;
        default:
            return false;
    }
}

static int shexp_sg_type_code(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32:  return 0;
        case GgmlType::BF16: return 1;
        case GgmlType::Q8_0: return 2;
        default: return -1;
    }
}

struct FnxTapArgs {
    uint32_t n_embd, hc, n_taps, tap_slot;
};

struct FnxMtpEhArgs {
    uint32_t n_embd, hc, n_tok;
    float    eps;
    uint32_t enorm_bf16, hnorm_bf16;
};

struct FnxAnePackArgs {
    uint32_t n_embd, n_tok, tok_off, block_rows, row_stride, has_inv1;
};

struct FnxTreeArgs {
    uint32_t n_nodes = 0;
    uint32_t n_base_blks = 0;
    uint32_t gather_map = 0x76543210u;
    uint32_t n_keep = 0;
    int32_t  parent[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
    uint32_t depth[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint32_t anc_mask[8] = {};
    int32_t  fork_save[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t  fork_load[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t  ple_tap[32] = {};
    uint32_t anc_at_d[64] = {};
};

static void fnx_build_tree_args(int n_nodes, const int* parent, int pos0, FnxTreeArgs& tr) {
    tr = FnxTreeArgs{};
    tr.n_nodes = static_cast<uint32_t>(n_nodes);
    tr.n_base_blks = static_cast<uint32_t>(pos0 >> 2);
    for (int i = 0; i < 8; ++i) {
        tr.parent[i] = (i < n_nodes) ? parent[i] : -1;
        tr.fork_save[i] = -1;
        tr.fork_load[i] = -1;
    }
    tr.depth[0] = 0;
    tr.anc_mask[0] = 1u;
    tr.anc_at_d[0] = 0u;
    for (int i = 1; i < n_nodes; ++i) {
        const int p = tr.parent[i];
        tr.depth[i] = tr.depth[p] + 1u;
        tr.anc_mask[i] = tr.anc_mask[p] | (1u << i);
        for (uint32_t d = 0; d < tr.depth[i]; ++d) tr.anc_at_d[i * 8 + d] = tr.anc_at_d[p * 8 + d];
        tr.anc_at_d[i * 8 + tr.depth[i]] = static_cast<uint32_t>(i);
    }
    // Precompute dilated PLE conv1d taps (-9, -6, -3, 0 steps back along tree ancestors)
    for (int t = 0; t < n_nodes; ++t) {
        for (int k = 0; k < 4; ++k) {
            const int back = (3 - k) * 3;
            int cur = t;
            int rem = back;
            while (rem > 0 && cur >= 0) {
                cur = tr.parent[cur];
                --rem;
            }
            // If we stepped past root (cur < 0), remaining steps index into hist[9 - (rem + 1)] -> negative tap -(rem + 1)
            tr.ple_tap[t * 4 + k] = (cur >= 0) ? cur : -(rem + 1);
        }
    }
    // Assign GDN fork slots (DFS pre-order guarantees <= 3 branching nodes for any M <= 8 tree!)
    int next_slot = 0;
    for (int u = 0; u < n_nodes; ++u) {
        bool need_fork = false;
        for (int v = u + 1; v < n_nodes; ++v) {
            if (tr.parent[v] == u && v != u + 1) { need_fork = true; break; }
        }
        if (need_fork) {
            const int slot = next_slot++;
            tr.fork_save[u] = slot;
            for (int v = u + 1; v < n_nodes; ++v) {
                if (tr.parent[v] == u && v != u + 1) tr.fork_load[v] = slot;
            }
        }
    }
}

constexpr int P_NG     = 0;
constexpr int P_IGU    = 4;
constexpr int P_IDN    = 8;
constexpr int P_GEXP   = 16;

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return ((v + a - 1ull) / a) * a;
}

const char* gemv_kernel_suffix(uint32_t t) {
    if (const char* s = linear_ggml_suffix(t)) return s;
    throw std::runtime_error("FlashNext: unsupported Metal GEMV GGML type " + std::to_string(t));
}

const char* fnx_mlx_suffix(uint32_t bits) {
    const char* s = linear_mlx_suffix(linear_mlx_type_from_bits(bits));
    if (!s) throw std::runtime_error("FlashNext: unsupported MLX bits " + std::to_string(bits));
    return s;
}

inline uint32_t fnx_mlx_group_shift(uint32_t g) {
    return (g == 32u) ? 5u : ((g == 128u) ? 7u : 6u);
}

struct FnxG4MlxArgs {
    uint32_t n_in, n_out, w_row_u32, sb_row_u16, n_tok, group_shift, sb_is_f16, flags;
};

struct FnxG4MlxMoeArgs {
    uint64_t w_gu_stride_u32, sb_gu_stride_u16, w_dn_stride_u32, sb_dn_stride_u16;
    uint32_t w_gu_row_u32, sb_gu_row_u16, w_dn_row_u32, sb_dn_row_u16;
    uint32_t n_embd, n_ff_exp, n_tok, topk, n_expert, group_shift, sb_is_f16, tile_m;
};

struct FnxG4MoeArgs {
    uint64_t gate_off, up_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_embd, n_ff_exp, n_tok, topk, n_expert;
    uint32_t gx_gu, gx_dn, has_down_scale, separate_up, tile_m;
};

constexpr uint32_t FNX_G4_PLAN_UINTS = 90120u; // up to 8192 tile-split work items (<=512 experts) + 32768 pairs
constexpr uint32_t FNX_G4_P_IGU = 1u;
constexpr uint32_t FNX_G4_P_IDN = 4u;
constexpr uint32_t FNX_PF_PLAN_CNT_OFF = 99348u; // PF_INTS = 16 + 512 + 516 + 3 * 32768
constexpr uint32_t FNX_PF_PLAN_INTS    = 101376u; // PF_INTS + 512 cnt + 512 cur + padding

inline float fnx_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fnx_f16_to_f32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
}

static void fnx_dequant_mlx_bits_row(const uint32_t* wr, const uint16_t* sr, const uint16_t* br,
                                     uint32_t bits, uint32_t group_size, uint32_t sb_is_f16,
                                     float* dst, size_t cols) {
    const uint32_t gsh = fnx_mlx_group_shift(group_size);
    const uint32_t mask = (1u << bits) - 1u;
    const size_t nc32 = cols >> 5;
    for (size_t c32 = 0; c32 < nc32; ++c32) {
        const uint32_t g = static_cast<uint32_t>((c32 << 5) >> gsh);
        const float sc = sb_is_f16 ? fnx_f16_to_f32(sr[g]) : fnx_bf16_to_f32(sr[g]);
        const float bi = sb_is_f16 ? fnx_f16_to_f32(br[g]) : fnx_bf16_to_f32(br[g]);
        const uint32_t* p = wr + c32 * bits;
        float* out = dst + (c32 << 5);
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint32_t bit = k * bits;
            const uint32_t wi  = bit >> 5;
            const uint32_t sh  = bit & 31u;
            uint32_t v = (p[wi] >> sh) & mask;
            if (sh + bits > 32u) v |= (p[wi + 1u] << (32u - sh)) & mask;
            out[k] = std::fma(sc, static_cast<float>(v), bi);
        }
    }
}

static bool fnx_is_safetensors_dir(const std::string& spec) {
    namespace fs = std::filesystem;
    std::error_code ec;
    return !is_gguf_model_spec(spec) && fs::is_directory(spec, ec) &&
           fs::is_regular_file(fs::path(spec) / "config.json", ec);
}

uint32_t moe_down_rows_per_tg(uint32_t t) {
    // Matches FNX_DN_INST in shaders/flashnext.metal:
    //   IQ* / Q2_K / Q3_K / Q4_K / Q5_K / Q6_K -> LPR=8, NR=1 = 32 rows/TG
    //   Q2_0 / Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / BF16 / F16 / F32 -> LPR=8, NR=2 = 64 rows/TG
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ4_NL:
        case GgmlType::IQ4_XS:
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
            return 32u;
        default:
            return 64u;
    }
}

bool pread_all(int fd, void* dst, size_t len, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        ssize_t r = ::pread(fd, p, std::min<size_t>(len, 64ull << 20), static_cast<off_t>(off));
        if (r <= 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        len -= static_cast<size_t>(r);
    }
    return true;
}

void quantize_bf16_row_to_q8_0(const uint16_t* bf16_src, uint8_t* q8_dst, uint32_t n_cols) {
    const uint32_t nb = n_cols / 32u;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int32x4_t vmin = vdupq_n_s32(-127);
    const int32x4_t vmax = vdupq_n_s32(127);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint16_t* sp = bf16_src + b * 32u;
        const uint16x8_t u0 = vld1q_u16(sp + 0);
        const uint16x8_t u1 = vld1q_u16(sp + 8);
        const uint16x8_t u2 = vld1q_u16(sp + 16);
        const uint16x8_t u3 = vld1q_u16(sp + 24);
        const float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16));
        const float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u0), 16));
        const float32x4_t f2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16));
        const float32x4_t f3 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u1), 16));
        const float32x4_t f4 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2), 16));
        const float32x4_t f5 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u2), 16));
        const float32x4_t f6 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3), 16));
        const float32x4_t f7 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u3), 16));

        const float32x4_t m0 = vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1));
        const float32x4_t m1 = vmaxq_f32(vabsq_f32(f2), vabsq_f32(f3));
        const float32x4_t m2 = vmaxq_f32(vabsq_f32(f4), vabsq_f32(f5));
        const float32x4_t m3 = vmaxq_f32(vabsq_f32(f6), vabsq_f32(f7));
        const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));

        const __fp16 dh = static_cast<__fp16>(amax / 127.0f);
        const float df = static_cast<float>(dh);
        const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
        uint8_t* out = q8_dst + b * 34u;
        uint16_t dbits = 0;
        std::memcpy(&dbits, &dh, 2);
        std::memcpy(out, &dbits, 2);

        const float32x4_t vinv = vdupq_n_f32(inv);
        auto q4 = [&](float32x4_t f) -> int16x4_t {
            const int32x4_t q = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(f, vinv)), vmin), vmax);
            return vmovn_s32(q);
        };
        const int8x16_t lo16 = vcombine_s8(vqmovn_s16(vcombine_s16(q4(f0), q4(f1))),
                                           vqmovn_s16(vcombine_s16(q4(f2), q4(f3))));
        const int8x16_t hi16 = vcombine_s8(vqmovn_s16(vcombine_s16(q4(f4), q4(f5))),
                                           vqmovn_s16(vcombine_s16(q4(f6), q4(f7))));
        vst1q_s8(reinterpret_cast<int8_t*>(out + 2), lo16);
        vst1q_s8(reinterpret_cast<int8_t*>(out + 18), hi16);
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float vals[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            uint32_t u = static_cast<uint32_t>(bf16_src[b * 32u + j]) << 16;
            float v = 0.0f;
            std::memcpy(&v, &u, 4);
            vals[j] = v;
            amax = std::max(amax, std::fabs(v));
        }
        const float d = amax / 127.0f;
        const __fp16 dh = static_cast<__fp16>(d);
        const float df = static_cast<float>(dh);
        const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
        uint8_t* out = q8_dst + b * 34u;
        uint16_t dbits = 0;
        std::memcpy(&dbits, &dh, 2);
        std::memcpy(out, &dbits, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::lrintf(vals[j] * inv));
            qs[j] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }
#endif
}

uint64_t query_phys_mem_bytes() {
    uint64_t phys = 0;
    size_t sz = sizeof(phys);
    sysctlbyname("hw.memsize", &phys, &sz, nullptr, 0);
    return phys;
}

uint64_t query_available_ram_bytes() {
    const uint64_t phys = query_phys_mem_bytes();
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &cnt) != KERN_SUCCESS) {
        return phys / 2ull;
    }
    vm_size_t pg = 16384;
    host_page_size(mach_host_self(), &pg);
    // Compute truly reclaimable RAM = phys - wired - non-purgeable anonymous app memory - compressor.
    // Unlike min(inactive, external), this stays accurate immediately after another large mmap'd model exits
    // while still respecting real active anonymous memory (Chrome/IDEs/Docker) to prevent OOM.
    const uint64_t wired_b = static_cast<uint64_t>(vm.wire_count) * pg;
    const uint64_t anon_pg = (vm.internal_page_count > vm.purgeable_count)
                           ? (vm.internal_page_count - vm.purgeable_count) : 0ull;
    const uint64_t used_b  = wired_b + anon_pg * pg + static_cast<uint64_t>(vm.compressor_page_count) * pg;
    return (phys > used_b) ? (phys - used_b) : 0ull;
}

} // namespace

// =================================================================================================
// Exact Qwen4Exp PLE n-gram row hashing (bit-identical to Strata's ngram_rows)
// =================================================================================================
void FlashNextModel::compute_ngram_rows(const int32_t* tokens, const int32_t* prev2, int n_tokens,
                                        const uint64_t mult[3], const uint64_t vocab[16],
                                        const uint64_t offset[16], int32_t eos_id, uint32_t* out_rows16) {
    int32_t p0 = prev2[0]; // oldest
    int32_t p1 = prev2[1]; // newest
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[3];
        ctx[0] = tokens[i];
        bool cut = false;
        const int32_t preds[2] = {p1, p0}; // s=1 reads newest (p1), s=2 reads oldest (p0)
        for (int s = 1; s < 3; ++s) {
            const int32_t t = cut ? -1 : preds[s - 1];
            cut = cut || (t < 0) || (t == eos_id);
            ctx[s] = cut ? eos_id : t;
        }
        // n = 2 (bigrams -> heads 0..7), n = 3 (trigrams -> heads 8..15)
        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * mult[0];
            for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * mult[j];
            const int base = (n - 2) * 8;
            for (int g = 0; g < 8; ++g) {
                const int h = base + g;
                out_rows16[i * 16 + h] = static_cast<uint32_t>(mixed % vocab[h] + offset[h]);
            }
        }
        p0 = p1;
        p1 = tokens[i];
    }
}

// =================================================================================================
// Constructor / Destructor
// =================================================================================================
FlashNextModel::FlashNextModel(MetalContext& ctx,
                               const std::string& model_spec,
                               int max_seq_len,
                               const std::string& dflash_path,
                               double expert_cache_gb,
                               bool enable_pld,
                               const std::string& mtp_path,
                               int mtp_depth,
                               const std::string& ane_models_dir)
    : ctx_(ctx), max_seq_len_(std::max(1024, max_seq_len)), enable_pld_(enable_pld) {
    const double t0 = now_ms();
    (void)dflash_path;

    is_mlx_safetensors_ = fnx_is_safetensors_dir(model_spec);
    if (is_mlx_safetensors_) {
        if (const char* g32 = std::getenv("RAWMETAL_FNX_GDN_FP32"); g32 && std::atoi(g32) != 0) {
            gdn_bf16_ = false;
        }
        // Load Metal shader libraries (flashnext + gemma4 MLX kernels + optional Metal 4 MPP/NAX)
        ctx_.load_shader_file("flashnext", std::string(RAWMETAL_SHADER_DIR) + "/flashnext.metal");
        ctx_.load_shader_file("gemma4",    std::string(RAWMETAL_SHADER_DIR) + "/gemma4.metal");
        const char* no_m4 = std::getenv("RAWMETAL_FNX_NO_M4");
        if (!no_m4 || std::atoi(no_m4) == 0) {
            m4_loaded_ = ctx_.load_library_metal4("fnx_m4", std::string(RAWMETAL_SHADER_DIR) + "/flashnext_m4.metal",
                                                  /*allow_all_apple_gpus=*/true);
        }
        int io_threads = 24;
        if (const char* e = std::getenv("RAWMETAL_FNX_IO_THREADS"); e && *e) {
            io_threads = std::clamp(std::atoi(e), 1, 64);
        }
        init_io_pool(io_threads);

        std::string disp;
        std::vector<int> eos_ids;
        uint64_t mapped_bytes = 0;
        load_mlx_safetensors(model_spec, disp, eos_ids, mapped_bytes, expert_cache_gb, mtp_path, mtp_depth);

        if (n_layers_ <= 40 && n_embd_ <= 2048) {
            if (ctx_.is_apple10_m5()) {
                const double q4_35b_m5[9] = {0.0, 9.5, 13.3, 15.4, 19.2, 24.0, 29.0, 34.0, 39.0};
                for (int i = 0; i < 9; ++i) verify_ema_ms_[i] = q4_35b_m5[i];
            } else {
                const double q4_35b_ms[9] = {0.0, 15.2, 21.2, 27.4, 36.2, 42.5, 49.0, 55.5, 62.0};
                for (int i = 0; i < 9; ++i) verify_ema_ms_[i] = q4_35b_ms[i];
            }
        }

        alloc_runtime_buffers();
        build_rope_table();
        reset();

        info_.arch = "qwen4exp";
        info_.model_dir = model_spec;
        info_.vocab_size = vocab_size_;
        info_.hidden_size = n_embd_;
        info_.num_layers = n_layers_;
        info_.num_visits = n_layers_;
        info_.max_seq_len = max_seq_len_;
        info_.eos_token_ids = eos_ids.empty() ? std::vector<int>{248046, 248044} : eos_ids;
        info_.mapped_weight_bytes = mapped_bytes;
        const size_t qsa_kv = static_cast<size_t>(n_qsa_) * static_cast<size_t>(max_seq_len_) *
                              static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_) * 2u;
        const size_t gdn_st = static_cast<size_t>(n_gdn_) * 128u * static_cast<size_t>(ssm_v_heads_) * 128u * (gdn_bf16_ ? 2u : 4u);
        info_.kv_cache_bytes = qsa_kv + gdn_st;
        info_.load_time_ms = now_ms() - t0;

        std::string qdesc = layers_[0].exp_gate_ref.is_mlx()
            ? ("MLX-Q" + std::to_string(layers_[0].exp_gate_ref.mlx_bits) + "/Q" +
               std::to_string(layers_[0].exp_down_ref.mlx_bits) + "_G" +
               std::to_string(layers_[0].exp_gate_ref.mlx_group))
            : std::string(ggml_type_name(layers_[0].exp_gate_ref.ggml_type));
        if (layers_[0].attn_qkv.is_mlx()) {
            qdesc += "+Q" + std::to_string(layers_[0].attn_qkv.mlx_bits);
        }
        std::string mode_desc = mlx_ssd_moe_
            ? ("SSD-Stream (" + qdesc + ", " + std::to_string(mlx_ssd_arena_->cache_bytes() / (1ull << 20)) + " MiB arena)")
            : ("ZeroCopy-mmap (" + qdesc + ")");
        if (ple_on_) mode_desc += " + PLE(SSD+LRU)";
        if (m4_loaded_) mode_desc += " + MPP-PF";
        if (mtp_loaded_) mode_desc += " + MTP";
        if (enable_pld_) mode_desc += " + PLD";
        info_.quant_desc = "FlashNext-MLX (" + mode_desc + ")";
        std::fprintf(stderr,
                     "[flashnext] Loaded %s (%dL: %d GDN + %d QSA, %d exp top-%d, H=%d) | %s | mapped=%.2f GiB | load=%.1f ms\n",
                     disp.c_str(), n_layers_, n_gdn_, n_qsa_, n_expert_, topk_, n_embd_,
                     mode_desc.c_str(),
                     static_cast<double>(mapped_bytes) / double(1ull << 30),
                     info_.load_time_ms);
        return;
    }

    // 1. Parse GGUF metadata (shard 0 + auto-discovered shard 1 PLE table)
    const GgufModelMeta meta = parse_gguf_model(model_spec);
    if (meta.arch != "qwen4exp") {
        throw std::runtime_error("FlashNextModel expects GGUF arch 'qwen4exp', got '" + meta.arch + "'");
    }

    n_embd_        = meta.hidden_size > 0 ? meta.hidden_size : 2560;
    n_layers_      = meta.num_layers > 0 ? meta.num_layers : 48;
    qsa_interval_  = meta.full_attn_interval > 0 ? meta.full_attn_interval : 4;
    n_qsa_         = n_layers_ / qsa_interval_;
    n_gdn_         = n_layers_ - n_qsa_;
    vocab_size_    = meta.vocab_size > 0 ? meta.vocab_size : 248320;
    hc_            = meta.hc_count > 0 ? meta.hc_count : 4;
    hc_lr_         = meta.hc_low_rank > 0 ? meta.hc_low_rank : 320;
    n_ff_          = meta.moe_intermediate_size > 0 ? meta.moe_intermediate_size : 640;
    n_expert_      = meta.num_experts > 0 ? meta.num_experts : 512;
    topk_          = meta.num_experts_per_tok > 0 ? meta.num_experts_per_tok : 10;
    n_head_        = meta.num_attn_heads > 0 ? meta.num_attn_heads : 24;
    n_head_kv_     = meta.num_kv_heads > 0 ? meta.num_kv_heads : 2;
    head_dim_      = meta.head_dim > 0 ? meta.head_dim : 256;
    rope_dim_      = meta.rope_dim > 0 ? meta.rope_dim : 64;
    rope_freq_base_= meta.rope_freq_base > 0.0 ? meta.rope_freq_base : 10000000.0;
    rms_eps_       = static_cast<float>(meta.rms_eps > 0.0 ? meta.rms_eps : 1e-6);
    ssm_state_size_= meta.lin_head_k_dim > 0 ? meta.lin_head_k_dim : 128;
    ssm_k_heads_   = meta.lin_num_k_heads > 0 ? meta.lin_num_k_heads : 16;
    ssm_v_heads_   = meta.lin_num_v_heads > 0 ? meta.lin_num_v_heads : 48;
    ple_head_dim_  = meta.ple_head_dim > 0 ? meta.ple_head_dim : (n_embd_ / 16);
    if (n_head_ != 16 && n_head_ != 24) {
        throw std::runtime_error("FlashNextModel supports n_head=16 or 24, got " + std::to_string(n_head_));
    }
    if (n_layers_ <= 40 && n_embd_ <= 2048) {
        if (ctx_.is_apple10_m5()) {
            // Calibrated verify curve for Qwen4-35B-A3B (40L, H=2048, top-8) on Apple10 (M5 Max)
            const double q4_35b_m5[9] = {0.0, 8.8, 11.4, 13.8, 16.0, 21.0, 25.5, 30.0, 34.5};
            for (int i = 0; i < 9; ++i) verify_ema_ms_[i] = q4_35b_m5[i];
        } else {
            // Calibrated verify curve for Qwen4-35B-A3B (40L, H=2048, top-8) on Apple7
            const double q4_35b_ms[9] = {0.0, 14.8, 19.3, 24.4, 28.0, 36.5, 42.5, 48.5, 54.5};
            for (int i = 0; i < 9; ++i) verify_ema_ms_[i] = q4_35b_ms[i];
        }
    }

    // Default-ON NEON BF16 -> Q8_0 mHC compression (~600 MB/token saved, -596 MB physical RSS; opt-out RAWMETAL_FNX_HC_Q8=0)
    hc_q8_ = true;
    if (const char* e = std::getenv("RAWMETAL_FNX_HC_Q8"); e && std::atoi(e) == 0) {
        hc_q8_ = false;
    }

    // 2. Load Metal shader library (cached in persistent MTLBinaryArchive) + optional Metal 4 MPP matmul2d
    const std::string shader_path = std::string(RAWMETAL_SHADER_DIR) + "/flashnext.metal";
    ctx_.load_shader_file("flashnext", shader_path);
    const char* no_m4 = std::getenv("RAWMETAL_FNX_NO_M4");
    if (!no_m4 || std::atoi(no_m4) == 0) {
        m4_loaded_ = ctx_.load_library_metal4("fnx_m4", std::string(RAWMETAL_SHADER_DIR) + "/flashnext_m4.metal",
                                              /*allow_all_apple_gpus=*/true);
    }

    // 3. Open shard 0 & decide Resident Zero-Copy mmap vs Wired Streaming Arena
    shard0_fd_ = ::open(meta.shard_paths[0].c_str(), O_RDONLY);
    if (shard0_fd_ < 0) {
        throw std::runtime_error("FlashNext: cannot open shard 0: " + meta.shard_paths[0]);
    }
    struct stat st0{};
    if (fstat(shard0_fd_, &st0) != 0) {
        ::close(shard0_fd_);
        shard0_fd_ = -1;
        throw std::runtime_error("FlashNext: fstat failed on shard 0");
    }
    const uint64_t shard0_bytes = static_cast<uint64_t>(st0.st_size);

    // Resolve --expert-cache-gb (auto | 0 | N)
    double req_cache_gb = expert_cache_gb;
    if (req_cache_gb < 0.0) {
        if (const char* ec = std::getenv("RAWMETAL_EXPERT_CACHE_GB"); ec && ec[0] != '\0') {
            std::string s(ec);
            if (s != "auto") req_cache_gb = std::atof(s.c_str());
        }
    }

    const uint64_t ws_bytes = ctx_.recommended_max_working_set_size();
    const uint64_t phys_bytes = query_phys_mem_bytes();
    // Estimate compact anonymous runtime overhead: ~1.5 GiB (KV8@16K ~200MB, GDN ~108MB, Q8 HC ~740MB, scratch ~150MB)
    const uint64_t est_overhead = 2ull << 30;
    const bool fits_resident = (shard0_bytes + est_overhead <= ws_bytes) &&
                               (shard0_bytes + est_overhead <= static_cast<uint64_t>(0.80 * static_cast<double>(phys_bytes)));

    if (req_cache_gb == 0.0) {
        streaming_ = false;
    } else if (req_cache_gb > 0.0) {
        streaming_ = true;
    } else {
        streaming_ = !fits_resident;
    }

    if (const char* g32 = std::getenv("RAWMETAL_FNX_GDN_FP32"); g32 && std::atoi(g32) != 0) {
        gdn_bf16_ = false;
    }

    // Start 24-thread parallel NVMe I/O pool (saturates Apple Silicon NVMe random-read QD for PLE & expert streaming)
    int io_threads = 24;
    if (const char* e = std::getenv("RAWMETAL_FNX_IO_THREADS"); e && *e) {
        io_threads = std::clamp(std::atoi(e), 1, 64);
    }
    init_io_pool(io_threads);

    layers_.resize(static_cast<size_t>(n_layers_));
    if (!streaming_) {
        load_weights_resident(meta);
    } else {
        load_weights_streaming(meta, req_cache_gb, model_spec);
    }

    build_q8_hc_and_routers(meta);
    init_ple_reader(meta);
    alloc_runtime_buffers();
    build_rope_table();
    init_dflash2(dflash_path, model_spec);
    init_mtp(meta, mtp_path, model_spec, mtp_depth);
    init_ane(ane_models_dir, model_spec);
    reset();

    // Populate ModelInfo
    info_.arch = "qwen4exp";
    info_.model_dir = model_spec;
    info_.vocab_size = vocab_size_;
    info_.hidden_size = n_embd_;
    info_.num_layers = n_layers_;
    info_.num_visits = n_layers_;
    info_.max_seq_len = max_seq_len_;
    info_.eos_token_ids = meta.eos_token_ids.empty() ? std::vector<int>{248046, 248044} : meta.eos_token_ids;
    info_.mapped_weight_bytes = shard0_bytes;
    // KV + GDN + PLE state bytes
    const size_t qsa_kv = static_cast<size_t>(n_qsa_) * static_cast<size_t>(max_seq_len_) *
                          static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_) * 2u;
    const size_t gdn_st = static_cast<size_t>(n_gdn_) * 128u * static_cast<size_t>(ssm_v_heads_) * 128u * (gdn_bf16_ ? 2u : 4u);
    info_.kv_cache_bytes = qsa_kv + gdn_st;
    info_.load_time_ms = now_ms() - t0;

    std::string mode_desc = streaming_ ? "SSD-Stream(12T-NVMe)" : "ZeroCopy-mmap";
    if (hc_q8_) mode_desc += " + HC-Q8";
    if (ple_on_) mode_desc += " + PLE(SSD+LRU)";
    if (df2_loaded_) mode_desc += " + DFlash2(DF2P, spec=" + std::to_string(df2_spec_len_) + ")";
    if (mtp_loaded_) mode_desc += " + MTP(GGUF, depth=" + std::to_string(mtp_depth_) + ")";
    if (ane_ && ane_->ready()) {
        mode_desc += " + ANE-shexp(" + ane_->ane_arch() + ", r" + std::to_string(ane_->block_rows()) +
                     (ane_->is_conv4d() ? "-c4d" : "") + ")";
    }
    info_.quant_desc = "FlashNext-GGUF (" + mode_desc + ")";

    const std::string disp = !meta.display_name.empty() ? meta.display_name : "Qwen4Exp";
    std::fprintf(stderr,
                 "[flashnext] Loaded %s (%dL: %d GDN + %d QSA, %d exp top-%d, H=%d) | %s | shard0=%.2f GiB | load=%.1f ms\n",
                 disp.c_str(), n_layers_, n_gdn_, n_qsa_, n_expert_, topk_, n_embd_,
                 mode_desc.c_str(),
                 static_cast<double>(shard0_bytes) / double(1ull << 30),
                 info_.load_time_ms);
}

FlashNextModel::~FlashNextModel() {
    clear_ram_snapshots();
    if (ane_) {
        ane_->cancel_and_drain_slots();
        ane_.reset();
    }
    mtp_.reset();
    if (streaming_ && (stream_hits_ + stream_misses_ > 0)) {
        const uint64_t tot = stream_hits_ + stream_misses_;
        std::fprintf(stderr, "[flashnext] Streaming arena stats: hits=%llu misses=%llu (hit_rate=%.1f%%)\n",
                     static_cast<unsigned long long>(stream_hits_),
                     static_cast<unsigned long long>(stream_misses_),
                     100.0 * static_cast<double>(stream_hits_) / static_cast<double>(tot));
    }
    stop_io_pool();
    for (auto& pm : ple_mmaps_) {
        if (pm.first && pm.first != MAP_FAILED && pm.second > 0) {
            ::munmap(pm.first, pm.second);
        }
    }
    ple_mmaps_.clear();
    if (ple_mmap_base_ && ple_mmap_base_ != MAP_FAILED && ple_mmap_size_ > 0) {
        ::munmap(const_cast<uint8_t*>(ple_mmap_base_), ple_mmap_size_);
        ple_mmap_base_ = nullptr;
        ple_mmap_size_ = 0;
    }
    for (int fd : ple_shard_fds_) {
        if (fd >= 0) ::close(fd);
    }
    ple_shard_fds_.clear();
    if (ple_fd_ >= 0) {
        ::close(ple_fd_);
        ple_fd_ = -1;
    }
    for (size_t i = 0; i < arena_ptrs_.size(); ++i) {
        if (arena_ptrs_[i]) {
            ::munlock(arena_ptrs_[i], arena_sizes_[i]);
            ::free(arena_ptrs_[i]);
        }
    }
    if (residency_set_) {
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> rs = (id<MTLResidencySet>)residency_set_;
            [(id<MTLCommandQueue>)ctx_.queue() removeResidencySet:rs];
            [rs endResidency];
        }
        residency_set_ = nil;
    }
    arena_chunks_.clear();
    mmap_chunks_.clear();
    if (shard0_mmap_ && shard0_mmap_ != MAP_FAILED) {
        ::munmap(shard0_mmap_, shard0_mmap_len_);
        shard0_mmap_ = nullptr;
    }
    if (shard0_fd_ >= 0) {
        ::close(shard0_fd_);
        shard0_fd_ = -1;
    }
}

// =================================================================================================
// Parallel NVMe I/O Worker Pool
// =================================================================================================
void FlashNextModel::init_io_pool(int n_threads) {
    io_stop_ = false;
    io_workers_.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        io_workers_.emplace_back([this] {
            uint64_t my_gen = 0;
            for (;;) {
                const std::function<void(int)>* fn = nullptr;
                int total = 0;
                {
                    std::unique_lock<std::mutex> lk(io_mtx_);
                    io_cv_.wait(lk, [&] { return io_stop_ || io_gen_ != my_gen; });
                    if (io_stop_) return;
                    my_gen = io_gen_;
                    fn = io_fn_;
                    total = io_total_;
                }
                for (;;) {
                    const int idx = io_next_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total) break;
                    (*fn)(idx);
                }
                {
                    std::lock_guard<std::mutex> lk(io_mtx_);
                    ++io_finished_;
                    if (io_finished_ == static_cast<int>(io_workers_.size())) {
                        io_done_cv_.notify_one();
                    }
                }
            }
        });
    }
}

void FlashNextModel::stop_io_pool() {
    if (io_workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(io_mtx_);
        io_stop_ = true;
    }
    io_cv_.notify_all();
    for (auto& th : io_workers_) {
        if (th.joinable()) th.join();
    }
    io_workers_.clear();
}

void FlashNextModel::parallel_for_io(int count, const std::function<void(int)>& fn) {
    if (count <= 0) return;
    if (count == 1 || io_workers_.empty()) {
        for (int i = 0; i < count; ++i) fn(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(io_mtx_);
        io_fn_ = &fn;
        io_total_ = count;
        io_next_.store(0, std::memory_order_relaxed);
        io_finished_ = 0;
        ++io_gen_;
    }
    io_cv_.notify_all();
    std::unique_lock<std::mutex> lk(io_mtx_);
    io_done_cv_.wait(lk, [&] { return io_finished_ == static_cast<int>(io_workers_.size()); });
}

// =================================================================================================
// Weight Loading: Resident Zero-Copy Overlapping mmap Mode
// =================================================================================================
std::pair<id, uint64_t> FlashNextModel::bind_mmap_range(uint64_t file_off, uint64_t span) const {
    for (const auto& c : mmap_chunks_) {
        if (file_off >= c.base && file_off + span <= c.base + c.len) {
            return {c.buf, file_off - c.base};
        }
    }
    throw std::runtime_error("FlashNext: tensor range [" + std::to_string(file_off) + ", +" +
                             std::to_string(span) + ") does not fit any overlapping mmap chunk");
}

FlashNextModel::TensorRef FlashNextModel::make_tensor_ref(const GgufTensorEntry& e, bool from_dense_buf) const {
    TensorRef tr;
    tr.ggml_type = e.ggml_type;
    tr.bytes = e.nbytes;
    tr.file_offset = e.file_offset;
    if (e.dims.size() >= 2) {
        tr.cols = static_cast<uint32_t>(e.dims.back());
        uint64_t outer = 1;
        for (size_t d = 0; d + 1 < e.dims.size(); ++d) outer *= e.dims[d];
        tr.rows = static_cast<uint32_t>(outer);
        tr.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, tr.cols));
    } else if (e.dims.size() == 1) {
        tr.rows = 1;
        tr.cols = static_cast<uint32_t>(e.dims[0]);
        tr.row_bytes = static_cast<uint32_t>(e.nbytes);
    }
    if (from_dense_buf) {
        auto it = dense_offs_.find(e.gguf_name);
        if (it == dense_offs_.end()) {
            throw std::runtime_error("FlashNext: missing dense buffer offset for " + e.gguf_name);
        }
        tr.buf = dense_buf_;
        tr.offset = it->second;
    } else {
        auto [b, off] = bind_mmap_range(e.file_offset, e.nbytes);
        tr.buf = b;
        tr.offset = off;
    }
    return tr;
}

void FlashNextModel::load_weights_resident(const GgufModelMeta& meta) {
    struct stat st{};
    if (fstat(shard0_fd_, &st) != 0) throw std::runtime_error("FlashNext: fstat failed");
    const uint64_t fsize = static_cast<uint64_t>(st.st_size);
    shard0_mmap_len_ = static_cast<size_t>(align_up(fsize, kPage16K));
    shard0_mmap_ = ::mmap(nullptr, shard0_mmap_len_, PROT_READ, MAP_SHARED, shard0_fd_, 0);
    if (shard0_mmap_ == MAP_FAILED) {
        shard0_mmap_ = nullptr;
        throw std::runtime_error("FlashNext: mmap shard 0 failed");
    }

    auto find_t = [&](const std::string& name) -> const GgufTensorEntry& {
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) throw std::runtime_error("FlashNext: missing tensor " + name);
        return meta.tensors[it->second];
    };
    auto find_opt = [&](const std::string& name) -> const GgufTensorEntry* {
        auto it = meta.by_canonical.find(name);
        return (it == meta.by_canonical.end()) ? nullptr : &meta.tensors[it->second];
    };
    auto slice_rows = [](const TensorRef& base, uint32_t row0, uint32_t nrows) -> TensorRef {
        TensorRef r = base;
        const uint64_t byte_off = static_cast<uint64_t>(row0) * static_cast<uint64_t>(base.row_bytes);
        r.offset      = base.offset + byte_off;
        r.file_offset = base.file_offset + byte_off;
        r.rows        = nrows;
        r.bytes       = static_cast<uint64_t>(nrows) * static_cast<uint64_t>(base.row_bytes);
        return r;
    };

    // Determine max span of any single layer's (gate_exps, up_exps, down_exps) triple for chunk overlap
    uint64_t max_span = 2ull << 30;
    for (int l = 0; l < n_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto& g = find_t(p + "ffn_gate_exps.weight");
        const auto& u = find_t(p + "ffn_up_exps.weight");
        const auto& d = find_t(p + "ffn_down_exps.weight");
        const uint64_t lo = std::min({g.file_offset, u.file_offset, d.file_offset});
        const uint64_t hi = std::max({g.file_offset + g.nbytes, u.file_offset + u.nbytes, d.file_offset + d.nbytes});
        max_span = std::max(max_span, align_up(hi - lo + (64ull << 20), kPage16K));
    }

    id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
    const uint64_t max_buf = ([dev maxBufferLength] / kPage16K) * kPage16K;
    if (shard0_mmap_len_ <= max_buf) {
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:shard0_mmap_
                                                 length:shard0_mmap_len_
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (!b) throw std::runtime_error("FlashNext: newBufferWithBytesNoCopy failed");
        mmap_chunks_.push_back({0ull, shard0_mmap_len_, b});
    } else {
        if (max_span >= max_buf) {
            throw std::runtime_error("FlashNext: single layer expert span exceeds maxBufferLength");
        }
        const uint64_t stride = ((max_buf - max_span) / kPage16K) * kPage16K;
        for (uint64_t base = 0; base < shard0_mmap_len_; ) {
            const uint64_t len = std::min<uint64_t>(max_buf, shard0_mmap_len_ - base);
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(static_cast<uint8_t*>(shard0_mmap_) + base)
                                                     length:static_cast<NSUInteger>(len)
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
            if (!b) throw std::runtime_error("FlashNext: overlapping chunk newBufferWithBytesNoCopy failed");
            mmap_chunks_.push_back({base, len, b});
            if (base + len >= shard0_mmap_len_) break;
            base += stride;
        }
        std::fprintf(stderr, "[flashnext] Wrapped %.2f GiB shard 0 as %zu overlapping zero-copy Metal chunks (maxBuf=%.2f GiB)\n",
                     double(shard0_mmap_len_) / double(1ull << 30), mmap_chunks_.size(),
                     double(max_buf) / double(1ull << 30));
    }

    // Advise OS to page in dense non-expert weights (~4 GB) while keeping experts demand-paged cleanly
    for (const auto& t : meta.tensors) {
        if (t.shard_idx != 0) continue;
        if (t.gguf_name.find("_exps.weight") != std::string::npos) continue;
        if (t.gguf_name == "per_layer_token_embd.weight") continue;
        const uint64_t p0 = (t.file_offset / kPage16K) * kPage16K;
        const uint64_t p1 = align_up(t.file_offset + t.nbytes, kPage16K);
        if (p1 <= shard0_mmap_len_) {
            ::madvise(static_cast<uint8_t*>(shard0_mmap_) + p0, static_cast<size_t>(p1 - p0), MADV_WILLNEED);
        }
    }

    // Zero-copy mmap chunks stay clean and demand-paged by default so cold startup takes <1s
    // without forcing macOS to synchronously wire all 44 GiB on load (opt-in: RAWMETAL_FNX_WIRE_ALL=1).
    const bool wire_all = [] {
        const char* e = std::getenv("RAWMETAL_FNX_WIRE_ALL");
        return e && std::atoi(e) != 0;
    }();
    if (wire_all) {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.label = @"rawmetal.flashnext";
            rdesc.initialCapacity = static_cast<NSUInteger>(mmap_chunks_.size() + 8);
            NSError* rerr = nil;
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rs) {
                for (const auto& ch : mmap_chunks_) {
                    [rs addAllocation:(id<MTLBuffer>)ch.buf];
                }
                [rs commit];
                [rs requestResidency];
                [(id<MTLCommandQueue>)ctx_.queue() addResidencySet:rs];
                residency_set_ = rs;
            }
        }
    }

    // Bind global & layer tensors
    tok_embd_    = make_tensor_ref(find_t("token_embd.weight"), false);
    out_hc_norm_ = make_tensor_ref(find_t("output_hc_norm.weight"), false);
    out_hc_down_ = make_tensor_ref(find_t("output_hc_down.weight"), false);
    out_hc_up_   = make_tensor_ref(find_t("output_hc_up.weight"), false);
    lm_head_     = make_tensor_ref(find_t("output.weight"), false);

    int gdn_i = 0, qsa_i = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        lw.is_qsa = ((l % qsa_interval_) == (qsa_interval_ - 1));
        lw.sub_idx = lw.is_qsa ? (qsa_i++) : (gdn_i++);

        lw.hc_attn_norm   = make_tensor_ref(find_t(p + "hc_attn_norm.weight"), false);
        lw.hc_attn_up     = make_tensor_ref(find_t(p + "hc_attn_up.weight"), false);
        if (const auto* di = find_opt(p + "hc_attn_down_inject.weight")) {
            const TensorRef merged = make_tensor_ref(*di, false);
            lw.hc_attn_down   = slice_rows(merged, 0u, static_cast<uint32_t>(hc_lr_));
            lw.hc_attn_inject = slice_rows(merged, static_cast<uint32_t>(hc_lr_), static_cast<uint32_t>(hc_));
        } else {
            lw.hc_attn_down   = make_tensor_ref(find_t(p + "hc_attn_down.weight"), false);
            lw.hc_attn_inject = make_tensor_ref(find_t(p + "hc_attn_inject.weight"), false);
        }

        if (!lw.is_qsa) {
            if (const auto* qg = find_opt(p + "attn_qkv_gate.weight")) {
                const TensorRef merged = make_tensor_ref(*qg, false);
                const uint32_t conv_ch = static_cast<uint32_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_);
                const uint32_t gate_ch = static_cast<uint32_t>(ssm_v_heads_ * ssm_state_size_);
                lw.attn_qkv  = slice_rows(merged, 0u, conv_ch);
                lw.attn_gate = slice_rows(merged, conv_ch, gate_ch);
            } else {
                lw.attn_qkv  = make_tensor_ref(find_t(p + "attn_qkv.weight"), false);
                lw.attn_gate = make_tensor_ref(find_t(p + "attn_gate.weight"), false);
            }
            if (const auto* ba = find_opt(p + "ssm_beta_alpha.weight")) {
                // Row order in llama.cpp/Unsloth GGUF: [0..Hv) = beta, [Hv..2*Hv) = alpha
                const TensorRef merged = make_tensor_ref(*ba, false);
                const uint32_t hv = static_cast<uint32_t>(ssm_v_heads_);
                lw.ssm_beta  = slice_rows(merged, 0u, hv);
                lw.ssm_alpha = slice_rows(merged, hv, hv);
            } else {
                lw.ssm_alpha = make_tensor_ref(find_t(p + "ssm_alpha.weight"), false);
                lw.ssm_beta  = make_tensor_ref(find_t(p + "ssm_beta.weight"), false);
            }
            lw.ssm_conv1d  = make_tensor_ref(find_t(p + "ssm_conv1d.weight"), false);
            lw.ssm_dt_bias = make_tensor_ref(find_t(p + "ssm_dt.bias"), false);
            lw.ssm_a       = make_tensor_ref(find_t(p + "ssm_a"), false);
            lw.ssm_norm    = make_tensor_ref(find_t(p + "ssm_norm.weight"), false);
            lw.ssm_out     = make_tensor_ref(find_t(p + "ssm_out.weight"), false);
        } else {
            lw.attn_q      = make_tensor_ref(find_t(p + "attn_q.weight"), false);
            lw.attn_k      = make_tensor_ref(find_t(p + "attn_k.weight"), false);
            lw.attn_v      = make_tensor_ref(find_t(p + "attn_v.weight"), false);
            lw.idx_q_proj  = make_tensor_ref(find_t(p + "indexer.q_proj.weight"), false);
            lw.idx_k_proj  = make_tensor_ref(find_t(p + "indexer.k_proj.weight"), false);
            lw.attn_q_norm = make_tensor_ref(find_t(p + "attn_q_norm.weight"), false);
            lw.attn_k_norm = make_tensor_ref(find_t(p + "attn_k_norm.weight"), false);
            lw.idx_q_norm  = make_tensor_ref(find_t(p + "indexer.q_norm.weight"), false);
            lw.idx_k_norm  = make_tensor_ref(find_t(p + "indexer.k_norm.weight"), false);
            lw.attn_output = make_tensor_ref(find_t(p + "attn_output.weight"), false);
        }

        lw.hc_ffn_norm    = make_tensor_ref(find_t(p + "hc_ffn_norm.weight"), false);
        lw.hc_ffn_up      = make_tensor_ref(find_t(p + "hc_ffn_up.weight"), false);
        if (const auto* di = find_opt(p + "hc_ffn_down_inject.weight")) {
            const TensorRef merged = make_tensor_ref(*di, false);
            lw.hc_ffn_down   = slice_rows(merged, 0u, static_cast<uint32_t>(hc_lr_));
            lw.hc_ffn_inject = slice_rows(merged, static_cast<uint32_t>(hc_lr_), static_cast<uint32_t>(hc_));
        } else {
            lw.hc_ffn_down   = make_tensor_ref(find_t(p + "hc_ffn_down.weight"), false);
            lw.hc_ffn_inject = make_tensor_ref(find_t(p + "hc_ffn_inject.weight"), false);
        }

        lw.router_w       = make_tensor_ref(find_t(p + "ffn_gate_inp.weight"), false);
        lw.shexp_gate_inp = make_tensor_ref(find_t(p + "ffn_gate_inp_shexp.weight"), false);
        lw.shexp_gate     = make_tensor_ref(find_t(p + "ffn_gate_shexp.weight"), false);
        lw.shexp_up       = make_tensor_ref(find_t(p + "ffn_up_shexp.weight"), false);
        lw.shexp_down     = make_tensor_ref(find_t(p + "ffn_down_shexp.weight"), false);

        const auto& eg = find_t(p + "ffn_gate_exps.weight");
        const auto& eu = find_t(p + "ffn_up_exps.weight");
        const auto& ed = find_t(p + "ffn_down_exps.weight");
        lw.exp_gu_type      = eg.ggml_type;
        lw.exp_dn_type      = ed.ggml_type;
        lw.exp_gu_row_bytes = static_cast<uint32_t>(ggml_row_bytes(eg.ggml_type, static_cast<size_t>(n_embd_)));
        lw.exp_dn_row_bytes = static_cast<uint32_t>(ggml_row_bytes(ed.ggml_type, static_cast<size_t>(n_ff_)));
        lw.exp_gu_stride    = static_cast<uint64_t>(lw.exp_gu_row_bytes) * static_cast<uint64_t>(n_ff_);
        lw.exp_dn_stride    = static_cast<uint64_t>(lw.exp_dn_row_bytes) * static_cast<uint64_t>(n_embd_);
        lw.exp_gate_file_off = eg.file_offset;
        lw.exp_up_file_off   = eu.file_offset;
        lw.exp_down_file_off = ed.file_offset;

        const uint64_t lo = std::min({eg.file_offset, eu.file_offset, ed.file_offset});
        const uint64_t hi = std::max({eg.file_offset + eg.nbytes, eu.file_offset + eu.nbytes, ed.file_offset + ed.nbytes});
        auto [cbuf, coff] = bind_mmap_range(lo, hi - lo);
        lw.exp_chunk_buf      = cbuf;
        lw.exp_chunk_base_off = coff;
        lw.exp_gate_rel       = eg.file_offset - lo;
        lw.exp_up_rel         = eu.file_offset - lo;
        lw.exp_down_rel       = ed.file_offset - lo;
    }
}

// =================================================================================================
// Weight Loading: Wired Clock-LFU Streaming Arena + 12-Thread Concurrent NVMe pread Mode
// =================================================================================================
void FlashNextModel::load_weights_streaming(const GgufModelMeta& meta, double cache_gb,
                                            const std::string& model_spec) {
    // Enable F_NOCACHE so expert streaming never pollutes macOS file cache
    fcntl(shard0_fd_, F_NOCACHE, 1);
    fcntl(shard0_fd_, F_RDAHEAD, 0);

    // 1. Load ALL dense (non-expert) shard-0 tensors into one compact shared MTLBuffer in parallel
    std::vector<const GgufTensorEntry*> dense_ts;
    uint64_t dense_tot = 0;
    for (const auto& t : meta.tensors) {
        if (t.shard_idx != 0) continue;
        if (t.gguf_name.find("_exps.weight") != std::string::npos) continue;
        if (t.gguf_name == "per_layer_token_embd.weight") continue;
        dense_offs_[t.gguf_name] = dense_tot;
        dense_ts.push_back(&t);
        dense_tot = align_up(dense_tot + t.nbytes, 256ull);
    }
    dense_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(align_up(dense_tot, kPage16K)));
    uint8_t* dp = static_cast<uint8_t*>([(id<MTLBuffer>)dense_buf_ contents]);
    std::atomic<bool> read_ok{true};
    parallel_for_io(static_cast<int>(dense_ts.size()), [&](int i) {
        const GgufTensorEntry* t = dense_ts[static_cast<size_t>(i)];
        if (!pread_all(shard0_fd_, dp + dense_offs_[t->gguf_name], static_cast<size_t>(t->nbytes), t->file_offset)) {
            read_ok.store(false, std::memory_order_relaxed);
        }
    });
    if (!read_ok.load()) throw std::runtime_error("FlashNext: failed reading dense tensors from shard 0");

    auto find_t = [&](const std::string& name) -> const GgufTensorEntry& {
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) throw std::runtime_error("FlashNext: missing tensor " + name);
        return meta.tensors[it->second];
    };
    auto find_opt = [&](const std::string& name) -> const GgufTensorEntry* {
        auto it = meta.by_canonical.find(name);
        return (it == meta.by_canonical.end()) ? nullptr : &meta.tensors[it->second];
    };
    auto slice_rows = [](const TensorRef& base, uint32_t row0, uint32_t nrows) -> TensorRef {
        TensorRef r = base;
        const uint64_t byte_off = static_cast<uint64_t>(row0) * static_cast<uint64_t>(base.row_bytes);
        r.offset      = base.offset + byte_off;
        r.file_offset = base.file_offset + byte_off;
        r.rows        = nrows;
        r.bytes       = static_cast<uint64_t>(nrows) * static_cast<uint64_t>(base.row_bytes);
        return r;
    };

    tok_embd_    = make_tensor_ref(find_t("token_embd.weight"), true);
    out_hc_norm_ = make_tensor_ref(find_t("output_hc_norm.weight"), true);
    out_hc_down_ = make_tensor_ref(find_t("output_hc_down.weight"), true);
    out_hc_up_   = make_tensor_ref(find_t("output_hc_up.weight"), true);
    lm_head_     = make_tensor_ref(find_t("output.weight"), true);

    int gdn_i = 0, qsa_i = 0;
    std::vector<uint64_t> layer_slot_pages(static_cast<size_t>(n_layers_));
    for (int l = 0; l < n_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        lw.is_qsa = ((l % qsa_interval_) == (qsa_interval_ - 1));
        lw.sub_idx = lw.is_qsa ? (qsa_i++) : (gdn_i++);

        lw.hc_attn_norm   = make_tensor_ref(find_t(p + "hc_attn_norm.weight"), true);
        lw.hc_attn_up     = make_tensor_ref(find_t(p + "hc_attn_up.weight"), true);
        if (const auto* di = find_opt(p + "hc_attn_down_inject.weight")) {
            const TensorRef merged = make_tensor_ref(*di, true);
            lw.hc_attn_down   = slice_rows(merged, 0u, static_cast<uint32_t>(hc_lr_));
            lw.hc_attn_inject = slice_rows(merged, static_cast<uint32_t>(hc_lr_), static_cast<uint32_t>(hc_));
        } else {
            lw.hc_attn_down   = make_tensor_ref(find_t(p + "hc_attn_down.weight"), true);
            lw.hc_attn_inject = make_tensor_ref(find_t(p + "hc_attn_inject.weight"), true);
        }

        if (!lw.is_qsa) {
            if (const auto* qg = find_opt(p + "attn_qkv_gate.weight")) {
                const TensorRef merged = make_tensor_ref(*qg, true);
                const uint32_t conv_ch = static_cast<uint32_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_);
                const uint32_t gate_ch = static_cast<uint32_t>(ssm_v_heads_ * ssm_state_size_);
                lw.attn_qkv  = slice_rows(merged, 0u, conv_ch);
                lw.attn_gate = slice_rows(merged, conv_ch, gate_ch);
            } else {
                lw.attn_qkv  = make_tensor_ref(find_t(p + "attn_qkv.weight"), true);
                lw.attn_gate = make_tensor_ref(find_t(p + "attn_gate.weight"), true);
            }
            if (const auto* ba = find_opt(p + "ssm_beta_alpha.weight")) {
                const TensorRef merged = make_tensor_ref(*ba, true);
                const uint32_t hv = static_cast<uint32_t>(ssm_v_heads_);
                lw.ssm_beta  = slice_rows(merged, 0u, hv);
                lw.ssm_alpha = slice_rows(merged, hv, hv);
            } else {
                lw.ssm_alpha = make_tensor_ref(find_t(p + "ssm_alpha.weight"), true);
                lw.ssm_beta  = make_tensor_ref(find_t(p + "ssm_beta.weight"), true);
            }
            lw.ssm_conv1d  = make_tensor_ref(find_t(p + "ssm_conv1d.weight"), true);
            lw.ssm_dt_bias = make_tensor_ref(find_t(p + "ssm_dt.bias"), true);
            lw.ssm_a       = make_tensor_ref(find_t(p + "ssm_a"), true);
            lw.ssm_norm    = make_tensor_ref(find_t(p + "ssm_norm.weight"), true);
            lw.ssm_out     = make_tensor_ref(find_t(p + "ssm_out.weight"), true);
        } else {
            lw.attn_q      = make_tensor_ref(find_t(p + "attn_q.weight"), true);
            lw.attn_k      = make_tensor_ref(find_t(p + "attn_k.weight"), true);
            lw.attn_v      = make_tensor_ref(find_t(p + "attn_v.weight"), true);
            lw.idx_q_proj  = make_tensor_ref(find_t(p + "indexer.q_proj.weight"), true);
            lw.idx_k_proj  = make_tensor_ref(find_t(p + "indexer.k_proj.weight"), true);
            lw.attn_q_norm = make_tensor_ref(find_t(p + "attn_q_norm.weight"), true);
            lw.attn_k_norm = make_tensor_ref(find_t(p + "attn_k_norm.weight"), true);
            lw.idx_q_norm  = make_tensor_ref(find_t(p + "indexer.q_norm.weight"), true);
            lw.idx_k_norm  = make_tensor_ref(find_t(p + "indexer.k_norm.weight"), true);
            lw.attn_output = make_tensor_ref(find_t(p + "attn_output.weight"), true);
        }

        lw.hc_ffn_norm    = make_tensor_ref(find_t(p + "hc_ffn_norm.weight"), true);
        lw.hc_ffn_up      = make_tensor_ref(find_t(p + "hc_ffn_up.weight"), true);
        if (const auto* di = find_opt(p + "hc_ffn_down_inject.weight")) {
            const TensorRef merged = make_tensor_ref(*di, true);
            lw.hc_ffn_down   = slice_rows(merged, 0u, static_cast<uint32_t>(hc_lr_));
            lw.hc_ffn_inject = slice_rows(merged, static_cast<uint32_t>(hc_lr_), static_cast<uint32_t>(hc_));
        } else {
            lw.hc_ffn_down   = make_tensor_ref(find_t(p + "hc_ffn_down.weight"), true);
            lw.hc_ffn_inject = make_tensor_ref(find_t(p + "hc_ffn_inject.weight"), true);
        }

        lw.router_w       = make_tensor_ref(find_t(p + "ffn_gate_inp.weight"), true);
        lw.shexp_gate_inp = make_tensor_ref(find_t(p + "ffn_gate_inp_shexp.weight"), true);
        lw.shexp_gate     = make_tensor_ref(find_t(p + "ffn_gate_shexp.weight"), true);
        lw.shexp_up       = make_tensor_ref(find_t(p + "ffn_up_shexp.weight"), true);
        lw.shexp_down     = make_tensor_ref(find_t(p + "ffn_down_shexp.weight"), true);

        const auto& eg = find_t(p + "ffn_gate_exps.weight");
        const auto& eu = find_t(p + "ffn_up_exps.weight");
        const auto& ed = find_t(p + "ffn_down_exps.weight");
        lw.exp_gu_type       = eg.ggml_type;
        lw.exp_dn_type       = ed.ggml_type;
        lw.exp_gu_row_bytes  = static_cast<uint32_t>(ggml_row_bytes(eg.ggml_type, static_cast<size_t>(n_embd_)));
        lw.exp_dn_row_bytes  = static_cast<uint32_t>(ggml_row_bytes(ed.ggml_type, static_cast<size_t>(n_ff_)));
        lw.exp_gu_stride     = static_cast<uint64_t>(lw.exp_gu_row_bytes) * static_cast<uint64_t>(n_ff_);
        lw.exp_dn_stride     = static_cast<uint64_t>(lw.exp_dn_row_bytes) * static_cast<uint64_t>(n_embd_);
        lw.exp_gate_file_off = eg.file_offset;
        lw.exp_up_file_off   = eu.file_offset;
        lw.exp_down_file_off = ed.file_offset;
        lw.exp_gate_rel      = 0;
        lw.exp_up_rel        = lw.exp_gu_stride;
        lw.exp_down_rel      = 2ull * lw.exp_gu_stride;
        layer_slot_pages[static_cast<size_t>(l)] = align_up(2ull * lw.exp_gu_stride + lw.exp_dn_stride, kPage16K) / kPage16K;
    }

    // 2. Partition layers into size classes (<=15% waste per class)
    std::vector<uint64_t> uniq = layer_slot_pages;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::vector<uint64_t> tops;
    for (auto it = uniq.rbegin(); it != uniq.rend(); ++it) {
        if (tops.empty() || static_cast<double>(*it) < 0.85 * static_cast<double>(tops.back())) {
            tops.push_back(*it);
        }
    }
    arena_classes_.resize(tops.size());
    std::vector<uint64_t> cls_layer_cnt(tops.size(), 0);
    for (size_t c = 0; c < tops.size(); ++c) arena_classes_[c].slot_bytes = tops[c] * kPage16K;
    for (int l = 0; l < n_layers_; ++l) {
        int best = 0;
        for (size_t c = 0; c < tops.size(); ++c) {
            if (tops[c] >= layer_slot_pages[static_cast<size_t>(l)]) best = static_cast<int>(c);
        }
        layers_[static_cast<size_t>(l)].arena_cls = best;
        cls_layer_cnt[static_cast<size_t>(best)]++;
    }

    // 3. Budget the wired expert arena safely
    const uint64_t phys = query_phys_mem_bytes();
    const uint64_t avail = query_available_ram_bytes();
    const uint64_t ws = ctx_.recommended_max_working_set_size();
    uint64_t budget_bytes = 0;
    if (cache_gb > 0.0) {
        budget_bytes = static_cast<uint64_t>(cache_gb * double(1ull << 30));
        budget_bytes = std::max<uint64_t>(budget_bytes, 64ull << 20);
    } else {
        // Keep wired arena <= 54% of physical RAM (e.g. ~26 GiB on 48 GB Macs) so macOS compressor never
        // thrashes when desktop apps + dense weights + DFlash2 share RAM; power users can override via --expert-cache-gb.
        const uint64_t cap_phys = static_cast<uint64_t>(0.54 * static_cast<double>(phys));
        const uint64_t cap_ws = (ws > dense_tot + (4ull << 30)) ? (ws - dense_tot - (4ull << 30)) : (2ull << 30);
        const uint64_t cap_avail = (avail > (7ull << 30)) ? (avail - (7ull << 30)) : (2ull << 30);
        budget_bytes = std::min({cap_phys, cap_ws, cap_avail});
        budget_bytes = std::max<uint64_t>(budget_bytes, 2ull << 30);
    }

    // Allocate up to 4 page-aligned wired chunks (each <= 16 GiB & <= maxBufferLength)
    id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
    const uint64_t max_chunk = std::min<uint64_t>(16ull << 30, ([dev maxBufferLength] / kPage16K) * kPage16K);
    uint64_t rem = align_up(budget_bytes, kPage16K);
    uint64_t total_alloc = 0;
    while (rem > 0 && arena_chunks_.size() < 4) {
        const uint64_t csz = std::min(rem, max_chunk);
        void* raw = nullptr;
        if (::posix_memalign(&raw, kPage16K, static_cast<size_t>(csz)) != 0 || !raw) break;
        ::mlock(raw, static_cast<size_t>(csz)); // wire to prevent macOS compression
        id<MTLBuffer> mb = [dev newBufferWithBytesNoCopy:raw
                                                  length:static_cast<NSUInteger>(csz)
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (!mb) {
            ::munlock(raw, static_cast<size_t>(csz));
            ::free(raw);
            break;
        }
        arena_chunks_.push_back(mb);
        arena_ptrs_.push_back(raw);
        arena_sizes_.push_back(static_cast<size_t>(csz));
        total_alloc += csz;
        rem -= csz;
    }
    if (arena_chunks_.empty()) throw std::runtime_error("FlashNext: failed to allocate streaming expert arena");

    // Carve arena chunks proportionally across size classes
    uint64_t total_weight = 0;
    for (size_t c = 0; c < arena_classes_.size(); ++c) total_weight += cls_layer_cnt[c] * arena_classes_[c].slot_bytes;
    size_t cur_chunk = 0;
    uint64_t cur_off = 0;
    for (size_t c = 0; c < arena_classes_.size(); ++c) {
        const uint64_t sb = arena_classes_[c].slot_bytes;
        const uint64_t target = (total_alloc * (cls_layer_cnt[c] * sb)) / std::max<uint64_t>(1ull, total_weight);
        const uint64_t n_slots = std::max<uint64_t>(static_cast<uint64_t>(topk_ * MAX_WIN), target / sb);
        for (uint64_t s = 0; s < n_slots; ++s) {
            if (cur_chunk >= arena_chunks_.size()) break;
            if (cur_off + sb > arena_sizes_[cur_chunk]) {
                ++cur_chunk;
                cur_off = 0;
                if (cur_chunk >= arena_chunks_.size()) break;
            }
            ArenaSlot slot;
            slot.smap_val = (static_cast<uint32_t>(cur_chunk) << 28) | static_cast<uint32_t>(cur_off / kPage16K);
            slot.ptr = static_cast<uint8_t*>(arena_ptrs_[cur_chunk]) + cur_off;
            arena_classes_[c].slots.push_back(slot);
            cur_off += sb;
        }
    }

    expert_slot_.assign(static_cast<size_t>(n_layers_ * n_expert_), -1);
    buf_smap_ = ctx_.alloc_shared(static_cast<size_t>(n_layers_ * n_expert_) * sizeof(uint32_t));
    std::memset([(id<MTLBuffer>)buf_smap_ contents], 0, static_cast<size_t>(n_layers_ * n_expert_) * sizeof(uint32_t));

    size_t tot_slots = 0;
    for (const auto& ac : arena_classes_) tot_slots += ac.slots.size();
    std::fprintf(stderr, "[flashnext] Wired streaming arena: %.2f GiB (%zu chunks, %zu slots across %zu size classes, %.1f%% of all %d experts)\n",
                 double(total_alloc) / double(1ull << 30), arena_chunks_.size(), tot_slots, arena_classes_.size(),
                 100.0 * double(tot_slots) / double(n_layers_ * n_expert_), n_layers_ * n_expert_);

    // 4. Pre-warm hottest (layer, expert) pairs from Strata expert-profile.bin (STRP v1) in sorted offset order!
    const char* no_prof = std::getenv("RAWMETAL_FNX_NO_PROFILE_WARM");
    if (!no_prof || std::atoi(no_prof) == 0) {
        (void)warm_profile_experts(model_spec);
    }
}

size_t FlashNextModel::warm_profile_experts(const std::string& model_spec) {
    namespace fs = std::filesystem;
    std::vector<std::string> cands;
    if (const char* envp = std::getenv("RAWMETAL_FNX_EXPERT_PROFILE"); envp && *envp) {
        cands.emplace_back(envp);
    }
    std::error_code ec;
    fs::path mp(model_spec);
    if (fs::is_regular_file(mp, ec)) mp = mp.parent_path();
    if (!mp.empty()) {
        cands.push_back((mp / "expert-profile.bin").string());
        cands.push_back((mp.parent_path() / "expert-profile.bin").string());
        cands.push_back((mp.parent_path().parent_path() / "expert-profile.bin").string());
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        cands.push_back((fs::path(home) / ".cache" / "rawmetal" / "expert-profile.bin").string());
    }

    std::string chosen;
    std::vector<uint16_t> raw;
    uint32_t n_ranked = 0;
    for (const std::string& p : cands) {
        std::FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) continue;
        char magic[4] = {};
        uint32_t hdr[5] = {};
        bool ok = (std::fread(magic, 1, 4, f) == 4 &&
                   std::fread(hdr, 4, 5, f) == 5 &&
                   std::memcmp(magic, "STRP", 4) == 0 &&
                   hdr[0] == 1u &&
                   static_cast<int>(hdr[1]) == n_layers_ &&
                   static_cast<int>(hdr[2]) == n_expert_ &&
                   hdr[4] <= hdr[3] && hdr[4] > 0u);
        if (ok) {
            n_ranked = hdr[4];
            raw.resize(static_cast<size_t>(n_ranked) * 2u);
            ok = (std::fread(raw.data(), 2, raw.size(), f) == raw.size());
        }
        std::fclose(f);
        if (ok) {
            chosen = p;
            break;
        }
    }
    if (chosen.empty()) return 0;

    const double t0 = now_ms();
    std::vector<size_t> next_free(arena_classes_.size(), 0);
    size_t tot_slots = 0;
    for (const auto& ac : arena_classes_) tot_slots += ac.slots.size();
    uint32_t* smap_base = static_cast<uint32_t*>([(id<MTLBuffer>)buf_smap_ contents]);

    std::vector<ReadTask> tasks;
    tasks.reserve(tot_slots * 3u);
    size_t warmed = 0;
    uint64_t total_bytes = 0;

    for (uint32_t i = 0; i < n_ranked && warmed < tot_slots; ++i) {
        const int l = static_cast<int>(raw[static_cast<size_t>(i) * 2u]);
        const int e = static_cast<int>(raw[static_cast<size_t>(i) * 2u + 1u]);
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) continue;
        const size_t key = static_cast<size_t>(l * n_expert_ + e);
        if (expert_slot_[key] >= 0) continue;

        const LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const size_t c = static_cast<size_t>(lw.arena_cls);
        if (next_free[c] >= arena_classes_[c].slots.size()) continue;

        const size_t si = next_free[c]++;
        ArenaSlot& slot = arena_classes_[c].slots[si];
        slot.layer = l;
        slot.expert = e;
        slot.last_use = 1;
        // Tiered LFU protection: hottest 25% start at freq=12, next 50% at freq=6, tail at freq=2
        if (warmed * 4u < tot_slots)           slot.freq = 12u;
        else if (warmed * 4u < tot_slots * 3u) slot.freq = 6u;
        else                                   slot.freq = 2u;

        expert_slot_[key] = static_cast<int32_t>(si);
        smap_base[key] = slot.smap_val;

        const uint64_t e64 = static_cast<uint64_t>(e);
        tasks.push_back({slot.ptr + lw.exp_gate_rel, lw.exp_gate_file_off + e64 * lw.exp_gu_stride, static_cast<size_t>(lw.exp_gu_stride)});
        tasks.push_back({slot.ptr + lw.exp_up_rel,   lw.exp_up_file_off   + e64 * lw.exp_gu_stride, static_cast<size_t>(lw.exp_gu_stride)});
        tasks.push_back({slot.ptr + lw.exp_down_rel, lw.exp_down_file_off + e64 * lw.exp_dn_stride, static_cast<size_t>(lw.exp_dn_stride)});
        total_bytes += 2ull * lw.exp_gu_stride + lw.exp_dn_stride;
        ++warmed;
    }

    // Sort by file offset so 12 NVMe worker threads stream sequentially at 5-6 GB/s!
    std::sort(tasks.begin(), tasks.end(), [](const ReadTask& a, const ReadTask& b) { return a.off < b.off; });
    fault_in_layer_experts(tasks);

    const double dt_ms = std::max(0.01, now_ms() - t0);
    std::fprintf(stderr,
                 "[flashnext] Profile-warmed %zu/%zu arena slots (%.1f%% of all %d experts, %.2f GiB) from %s in %.1f ms (%.2f GB/s)\n",
                 warmed, tot_slots, 100.0 * double(warmed) / double(n_layers_ * n_expert_),
                 n_layers_ * n_expert_, double(total_bytes) / double(1ull << 30),
                 chosen.c_str(), dt_ms, (double(total_bytes) / 1e9) / (dt_ms / 1000.0));
    return warmed;
}

// =================================================================================================
// Load-Time Q8_0 Compression of BF16 Hyper-Connections & Routers (~657 MB/token bandwidth saved!)
// =================================================================================================
void FlashNextModel::build_q8_hc_and_routers(const GgufModelMeta& /*meta*/) {
    if (!hc_q8_) return;
    struct Job { TensorRef* ref; uint64_t dst_off; uint64_t dst_bytes; bool f32_to_bf16; };
    std::vector<Job> jobs;
    uint64_t total_q8 = 0;

    auto add_if_bf16 = [&](TensorRef& tr) {
        if (tr.ggml_type != static_cast<uint32_t>(GgmlType::BF16)) return;
        if ((tr.cols % 32u) != 0u) return;
        const uint64_t qrb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q8_0), tr.cols);
        const uint64_t qbytes = static_cast<uint64_t>(tr.rows) * qrb;
        jobs.push_back({&tr, total_q8, qbytes, false});
        total_q8 = align_up(total_q8 + qbytes, 256ull);
    };
    auto add_if_f32_to_bf16 = [&](TensorRef& tr) {
        if (tr.ggml_type != static_cast<uint32_t>(GgmlType::F32)) return;
        if ((tr.cols % 16u) != 0u) return;
        const uint64_t brb = static_cast<uint64_t>(tr.cols) * 2ull;
        const uint64_t bbytes = static_cast<uint64_t>(tr.rows) * brb;
        jobs.push_back({&tr, total_q8, bbytes, true});
        total_q8 = align_up(total_q8 + bbytes, 256ull);
    };

    add_if_bf16(out_hc_down_);
    add_if_bf16(out_hc_up_);
    for (int l = 0; l < n_layers_; ++l) {
        auto& lw = layers_[static_cast<size_t>(l)];
        add_if_bf16(lw.hc_attn_down);
        add_if_bf16(lw.hc_attn_up);
        add_if_bf16(lw.hc_ffn_down);
        add_if_bf16(lw.hc_ffn_up);
        // Compress F32 MoE routers (Qwen4-35B-A3B: 84 MB -> 42 MB BF16, lossless vs BF16 training, 2x less BW/RSS!)
        // Native BF16 routers (Flash-Next) stay untouched for 100% bit-exact routing!
        add_if_f32_to_bf16(lw.router_w);
    }
    if (jobs.empty()) return;

    q8_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(align_up(total_q8, kPage16K)));
    uint8_t* qbase = static_cast<uint8_t*>([(id<MTLBuffer>)q8_buf_ contents]);

    parallel_for_io(static_cast<int>(jobs.size()), [&](int idx) {
        const Job& jb = jobs[static_cast<size_t>(idx)];
        TensorRef* tr = jb.ref;
        const uint8_t* src_base = static_cast<const uint8_t*>([(id<MTLBuffer>)tr->buf contents]) + tr->offset;
        uint8_t* dst_base = qbase + jb.dst_off;
        if (jb.f32_to_bf16) {
            const uint32_t brb = tr->cols * 2u;
            for (uint32_t r = 0; r < tr->rows; ++r) {
                const uint32_t* srow = reinterpret_cast<const uint32_t*>(src_base + static_cast<uint64_t>(r) * tr->row_bytes);
                uint16_t* drow = reinterpret_cast<uint16_t*>(dst_base + static_cast<uint64_t>(r) * brb);
                for (uint32_t c = 0; c < tr->cols; ++c) {
                    const uint32_t u = srow[c];
                    const uint32_t rnd = 0x7FFFu + ((u >> 16) & 1u);
                    drow[c] = static_cast<uint16_t>((u + rnd) >> 16);
                }
            }
            if (!streaming_) {
                const uintptr_t p0 = align_up(reinterpret_cast<uintptr_t>(src_base), kPage16K);
                const uintptr_t p1 = reinterpret_cast<uintptr_t>(src_base + tr->bytes) & ~(kPage16K - 1ull);
                if (p1 > p0) (void)::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_DONTNEED);
            }
            tr->buf       = q8_buf_;
            tr->offset    = jb.dst_off;
            tr->bytes     = jb.dst_bytes;
            tr->ggml_type = static_cast<uint32_t>(GgmlType::BF16);
            tr->row_bytes = brb;
            return;
        }
        const uint32_t qrb = static_cast<uint32_t>(ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q8_0), tr->cols));
        for (uint32_t r = 0; r < tr->rows; ++r) {
            const uint16_t* srow = reinterpret_cast<const uint16_t*>(src_base + static_cast<uint64_t>(r) * tr->row_bytes);
            quantize_bf16_row_to_q8_0(srow, dst_base + static_cast<uint64_t>(r) * qrb, tr->cols);
        }
        // Release source BF16 mmap pages immediately so physical RSS drops by ~596 MB!
        if (!streaming_) {
            const uintptr_t p0 = align_up(reinterpret_cast<uintptr_t>(src_base), kPage16K);
            const uintptr_t p1 = reinterpret_cast<uintptr_t>(src_base + tr->bytes) & ~(kPage16K - 1ull);
            if (p1 > p0) (void)::madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_DONTNEED);
        }
        tr->buf       = q8_buf_;
        tr->offset    = jb.dst_off;
        tr->bytes     = jb.dst_bytes;
        tr->ggml_type = static_cast<uint32_t>(GgmlType::Q8_0);
        tr->row_bytes = qrb;
    });
}

// =================================================================================================
// Native MLX / HF Safetensors Loader (qwen4_moe: mixed 2/3/4/5/6/8-bit MLX + BF16/F16/F32 + PLE)
// =================================================================================================
void FlashNextModel::load_mlx_safetensors(const std::string& dir, std::string& display_name,
                                          std::vector<int>& eos_ids, uint64_t& total_weight_bytes,
                                          double expert_cache_gb, const std::string& mtp_path, int req_mtp_depth) {
    namespace fs = std::filesystem;
    Json cfg = parse_json(read_file_to_string(dir + "/config.json"));
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;

    display_name = fs::path(dir).filename().string();
    n_embd_      = static_cast<int>(tc["hidden_size"].as_int(2048));
    n_layers_    = static_cast<int>(tc["num_hidden_layers"].as_int(40));
    qsa_interval_= static_cast<int>(tc["full_attention_interval"].as_int(4));
    hc_          = static_cast<int>(tc.contains("hc_count") ? tc["hc_count"].as_int(4) : 4);
    hc_lr_       = static_cast<int>(tc.contains("hc_lowrank") ? tc["hc_lowrank"].as_int(256) : 256);
    n_ff_        = static_cast<int>(tc.contains("moe_intermediate_size") ? tc["moe_intermediate_size"].as_int(512)
                                                                         : tc["intermediate_size"].as_int(512));
    n_expert_    = static_cast<int>(tc["num_experts"].as_int(256));
    topk_        = static_cast<int>(tc["num_experts_per_tok"].as_int(8));
    n_head_      = static_cast<int>(tc["num_attention_heads"].as_int(16));
    n_head_kv_   = static_cast<int>(tc["num_key_value_heads"].as_int(2));
    head_dim_    = static_cast<int>(tc["head_dim"].as_int(256));
    vocab_size_  = static_cast<int>(tc["vocab_size"].as_int(248320));
    rms_eps_     = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
    ssm_state_size_ = static_cast<int>(tc["linear_key_head_dim"].as_int(128));
    ssm_k_heads_    = static_cast<int>(tc["linear_num_key_heads"].as_int(16));
    ssm_v_heads_    = static_cast<int>(tc["linear_num_value_heads"].as_int(32));

    rope_freq_base_ = 10000000.0;
    double partial_rot = tc.contains("partial_rotary_factor") ? tc["partial_rotary_factor"].as_double(0.25) : 0.25;
    if (tc.contains("rope_theta")) rope_freq_base_ = tc["rope_theta"].as_double(10000000.0);
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        const Json& rp = tc["rope_parameters"];
        if (rp.contains("rope_theta")) rope_freq_base_ = rp["rope_theta"].as_double(rope_freq_base_);
        if (rp.contains("partial_rotary_factor")) partial_rot = rp["partial_rotary_factor"].as_double(partial_rot);
    }
    rope_dim_ = static_cast<int>(std::llround(static_cast<double>(head_dim_) * partial_rot));
    if (rope_dim_ <= 0 || rope_dim_ > head_dim_) rope_dim_ = 64;

    // EOS tokens & PLE EOS token
    eos_ids.clear();
    auto push_eos_json = [&](const Json& ej) {
        if (ej.is_int()) {
            const int id = static_cast<int>(ej.as_int());
            if (std::find(eos_ids.begin(), eos_ids.end(), id) == eos_ids.end()) eos_ids.push_back(id);
        } else if (ej.is_array()) {
            for (const auto& x : ej.as_array()) {
                const int id = static_cast<int>(x.as_int());
                if (std::find(eos_ids.begin(), eos_ids.end(), id) == eos_ids.end()) eos_ids.push_back(id);
            }
        }
    };
    if (cfg.contains("eos_token_id")) push_eos_json(cfg["eos_token_id"]);
    if (tc.contains("eos_token_id"))  push_eos_json(tc["eos_token_id"]);
    if (tc.contains("eos_token_id") && tc["eos_token_id"].is_int()) {
        ple_eos_id_ = static_cast<int32_t>(tc["eos_token_id"].as_int());
    } else if (!eos_ids.empty()) {
        ple_eos_id_ = static_cast<int32_t>(eos_ids.back());
    } else {
        ple_eos_id_ = 248044;
    }

    uint32_t default_group = 64u;
    const Json* qcfg = cfg.contains("quantization") ? &cfg["quantization"]
                     : (cfg.contains("quantization_config") ? &cfg["quantization_config"] : nullptr);
    if (qcfg && qcfg->is_object() && qcfg->contains("group_size")) {
        default_group = static_cast<uint32_t>((*qcfg)["group_size"].as_int(64));
    }

    // Header-only inspect (0 bytes mapped!) for MLX SSD MoE Streaming & bundled MTP detection
    const bool want_mtp = (mtp_path != "off" && mtp_path != "none") &&
                          !(std::getenv("RAWMETAL_FNX_MTP") &&
                            (std::string(std::getenv("RAWMETAL_FNX_MTP")) == "off" ||
                             std::string(std::getenv("RAWMETAL_FNX_MTP")) == "none"));
    std::unordered_map<std::string, SafetensorsLoc> st_locs = inspect_safetensors_dir(dir);
    uint64_t st_exp_bytes = 0, st_res_bytes = 0, ssd_budget = 0;
    bool has_bundled_mtp = false;
    for (const auto& kv : st_locs) {
        if (kv.first == "mtp.fc.weight" || kv.first == "mtp.eh_proj.weight" ||
            kv.first == "mtp.fc_embedding.weight") has_bundled_mtp = true;
        if (kv.first.rfind("mtp.", 0) != 0 &&
            kv.first.find(".layers.") != std::string::npos &&
            kv.first.find(".switch_mlp.") != std::string::npos) {
            st_exp_bytes += kv.second.nbytes;
        } else if (kv.first.find(".ple.ple_embedding.") == std::string::npos &&
                   kv.first.find(".ngram_embedding.") == std::string::npos &&
                   kv.first.rfind("vision_tower.", 0) != 0 && kv.first.rfind("visual.", 0) != 0 &&
                   kv.first.rfind("multi_modal_projector.", 0) != 0) {
            st_res_bytes += kv.second.nbytes;
        }
    }
    if (st_exp_bytes > 0) {
        if (expert_cache_gb > 0.0) {
            mlx_ssd_moe_ = true;
            ssd_budget = static_cast<uint64_t>(expert_cache_gb * static_cast<double>(1ull << 30));
        } else if (expert_cache_gb == 0.0) {
            mlx_ssd_moe_ = false;
        } else {
            mlx_ssd_moe_ = SsdMoeArena::should_enable_streaming(ctx_, st_exp_bytes, st_res_bytes, ssd_budget);
        }
    }

    // Zero-copy mmap all non-vision, non-PLE-table tensors (keeps ~11.5 GiB PLE tables & optional streamed MoE experts on NVMe!)
    std::vector<std::string> skip_pfx = {
        "vision_tower.", "visual.", "multi_modal_projector.",
        "model.layers.1.ple.ple_embedding.",
        "language_model.model.layers.1.ple.ple_embedding."
    };
    if (!(want_mtp && has_bundled_mtp)) skip_pfx.push_back("mtp.");
    if (mlx_ssd_moe_) skip_pfx.push_back("*switch_mlp.");
    st_store_.load_dir(ctx_.device(), dir, skip_pfx,
                       /*prefetch_now=*/false, /*allow_unaligned_q4=*/false, /*allow_unaligned_bf16=*/true);
    total_weight_bytes = st_store_.total_mapped_bytes();

    const std::string pfx = st_store_.has("language_model.model.embed_tokens.weight")
        ? "language_model.model." : "model.";
    const std::string head_base = st_store_.has("language_model.lm_head.weight")
        ? "language_model.lm_head" : "lm_head";

    // Two-pass 1D norm / bias / conv1d / A_log collector -> packs all into 1 contiguous F32 buffer
    struct PendingF32 {
        TensorRef* dst;
        TensorView tv;
        uint64_t f32_off;
        bool neg_exp;
        bool is_rms;
    };
    std::vector<PendingF32> pending_f32;
    uint64_t f32_total_bytes = 0;

    auto defer_f32 = [&](TensorRef& dst, const std::string& name, bool required,
                         bool neg_exp = false, bool is_rms = false) {
        TensorView tv = st_store_.get_optional(name);
        if (!tv.valid()) {
            if (required) throw std::runtime_error("FlashNext MLX: missing required tensor '" + name + "'");
            return;
        }
        const uint64_t n = static_cast<uint64_t>(std::max<int64_t>(1, tv.numel()));
        dst.rows      = static_cast<uint32_t>(n);
        dst.cols      = 1u;
        dst.ggml_type = static_cast<uint32_t>(GgmlType::F32);
        dst.row_bytes = static_cast<uint32_t>(n * 4ull);
        dst.bytes     = n * 4ull;
        dst.offset    = f32_total_bytes;
        pending_f32.push_back({&dst, tv, f32_total_bytes, neg_exp, is_rms});
        f32_total_bytes = align_up(f32_total_bytes + n * 4ull, 64ull);
    };

    auto bind_linear = [&](const std::string& base, bool required) -> TensorRef {
        LinearWeight lw = bind_safetensors_linear(st_store_, base, qcfg, default_group, required);
        TensorRef r{};
        if (!lw.valid()) return r;
        r.buf           = lw.buf;
        r.offset        = lw.offset;
        r.bytes         = lw.bytes;
        r.ggml_type     = lw.type;
        r.rows          = lw.rows;
        r.cols          = lw.cols;
        r.row_bytes     = lw.row_bytes;
        r.scales_buf    = lw.scales_buf;
        r.scales_off    = lw.scales_off;
        r.biases_buf    = lw.biases_buf;
        r.biases_off    = lw.biases_off;
        r.mlx_bits      = lw.mlx_bits;
        r.mlx_group     = lw.mlx_group;
        r.mlx_sb_f16    = lw.mlx_sb_f16;
        r.sb_row_bytes  = lw.sb_row_bytes;
        r.sb_exp_stride = lw.sb_exp_stride;
        return r;
    };

    auto slice_rows = [](const TensorRef& full, uint32_t row0, uint32_t count) -> TensorRef {
        if (row0 + count > full.rows) {
            throw std::runtime_error("FlashNext MLX: row slice [" + std::to_string(row0) + ".." +
                                     std::to_string(row0 + count) + ") exceeds tensor rows " + std::to_string(full.rows));
        }
        TensorRef s = full;
        s.rows   = count;
        s.offset = full.offset + static_cast<uint64_t>(row0) * static_cast<uint64_t>(full.row_bytes);
        s.bytes  = static_cast<uint64_t>(count) * static_cast<uint64_t>(full.row_bytes);
        if (full.is_mlx()) {
            s.scales_off = full.scales_off + static_cast<uint64_t>(row0) * static_cast<uint64_t>(full.sb_row_bytes);
            s.biases_off = full.biases_off + static_cast<uint64_t>(row0) * static_cast<uint64_t>(full.sb_row_bytes);
        }
        return s;
    };

    auto bind_hc_down_inject = [&](const std::string& hc_pfx, TensorRef& down, TensorRef& inj) {
        if (st_store_.has(hc_pfx + "block_inject_weight.weight")) {
            down = bind_linear(hc_pfx + "input_mix_weight_down", true);
            inj  = bind_linear(hc_pfx + "block_inject_weight", true);
        } else {
            TensorRef full = bind_linear(hc_pfx + "input_mix_weight_down", true);
            down = slice_rows(full, 0u, static_cast<uint32_t>(hc_lr_));
            inj  = slice_rows(full, static_cast<uint32_t>(hc_lr_), static_cast<uint32_t>(hc_));
        }
    };

    // Global weights
    tok_embd_ = bind_linear(pfx + "embed_tokens", true);
    if (tok_embd_.rows > 0u) vocab_size_ = static_cast<int>(tok_embd_.rows);
    lm_head_ = bind_linear(head_base, false);
    if (lm_head_.buf == nil) lm_head_ = tok_embd_;

    defer_f32(out_hc_norm_, pfx + "hyper_connection_mixer.hc_norm.weight", true, false, /*is_rms=*/true);
    out_hc_down_ = bind_linear(pfx + "hyper_connection_mixer.input_mix_weight_down", true);
    out_hc_up_   = bind_linear(pfx + "hyper_connection_mixer.input_mix_weight_up", true);
    if (out_hc_norm_.rows > 0u && n_embd_ > 0) hc_ = static_cast<int>(out_hc_norm_.rows) / n_embd_;
    if (out_hc_up_.cols > 0u) hc_lr_ = static_cast<int>(out_hc_up_.cols);

    // Per-layer weights
    layers_.assign(static_cast<size_t>(n_layers_), LayerWeights{});
    std::vector<SsdLayerSpec> ssd_specs;
    if (mlx_ssd_moe_) {
        mlx_ssd_arena_ = std::make_unique<SsdMoeArena>(ctx_);
    }
    auto build_st_ssd_slice = [&](const std::string& base) -> SsdTensorSlice {
        auto it_w = st_locs.find(base + ".weight");
        if (it_w == st_locs.end() || it_w->second.shape.size() != 3u) return SsdTensorSlice{};
        const auto& lw_loc = it_w->second;
        const uint32_t R = static_cast<uint32_t>(lw_loc.shape[1]);
        SsdTensorSlice sl{};
        sl.fd = mlx_ssd_arena_->open_shard(lw_loc.shard_path);
        sl.base_offset = lw_loc.file_offset;
        sl.rows = R;
        auto it_s = st_locs.find(base + ".scales");
        auto it_b = st_locs.find(base + ".biases");
        if (it_s != st_locs.end() && it_b != st_locs.end()) {
            const uint32_t w_u32 = static_cast<uint32_t>(lw_loc.shape[2]);
            const uint32_t ng    = static_cast<uint32_t>(it_s->second.shape[2]);
            uint32_t grp = default_group;
            uint32_t bits = (qcfg && qcfg->is_object() && qcfg->contains("bits"))
                                ? static_cast<uint32_t>((*qcfg)["bits"].as_int(4)) : 4u;
            if (const Json* sub = find_mlx_quant_override(qcfg, base)) {
                if (sub->contains("group_size")) grp  = static_cast<uint32_t>((*sub)["group_size"].as_int(grp));
                if (sub->contains("bits"))       bits = static_cast<uint32_t>((*sub)["bits"].as_int(bits));
            }
            const uint32_t cols = ng * grp;
            if (cols > 0 && ((w_u32 * 32u) % cols) == 0u) bits = (w_u32 * 32u) / cols;
            sl.cols = cols;
            sl.row_bytes = w_u32 * 4u;
            sl.exp_stride = static_cast<uint64_t>(R) * sl.row_bytes;
            sl.type = linear_mlx_type_from_bits(bits);
            sl.mlx_bits = bits;
            sl.mlx_group = grp;
            sl.mlx_sb_f16 = (it_s->second.dtype == DType::F16) ? 1u : 0u;
            sl.scales_fd = mlx_ssd_arena_->open_shard(it_s->second.shard_path);
            sl.scales_base = it_s->second.file_offset;
            sl.biases_fd = mlx_ssd_arena_->open_shard(it_b->second.shard_path);
            sl.biases_base = it_b->second.file_offset;
            sl.sb_row_bytes = ng * 2u;
            sl.sb_exp_stride = static_cast<uint64_t>(R) * sl.sb_row_bytes;
        } else {
            const uint32_t cols = static_cast<uint32_t>(lw_loc.shape[2]);
            sl.cols = cols;
            sl.type = (lw_loc.dtype == DType::F32) ? static_cast<uint32_t>(GgmlType::F32)
                    : (lw_loc.dtype == DType::F16) ? static_cast<uint32_t>(GgmlType::F16)
                                                   : static_cast<uint32_t>(GgmlType::BF16);
            sl.row_bytes = static_cast<uint32_t>(ggml_row_bytes(sl.type, cols));
            sl.exp_stride = static_cast<uint64_t>(R) * sl.row_bytes;
        }
        return sl;
    };
    gdn_grouped_v_ = true; // HF/MLX Qwen4 GDN orders V-heads grouped per K-head (hk = h / (Hv/Hk))
    int gdn_idx = 0, qsa_idx = 0;

    for (int l = 0; l < n_layers_; ++l) {
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const std::string lp = pfx + "layers." + std::to_string(l) + ".";
        bool is_qsa = false;
        if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
            static_cast<size_t>(l) < tc["layer_types"].as_array().size()) {
            is_qsa = (tc["layer_types"].as_array()[static_cast<size_t>(l)].as_string() == "full_attention");
        } else {
            is_qsa = st_store_.has(lp + "self_attn.q_proj.weight");
        }
        lw.is_qsa  = is_qsa;
        lw.sub_idx = is_qsa ? qsa_idx++ : gdn_idx++;

        // Attention mHC
        defer_f32(lw.hc_attn_norm, lp + "attn_hyper_connection.hc_norm.weight", true, false, /*is_rms=*/true);
        bind_hc_down_inject(lp + "attn_hyper_connection.", lw.hc_attn_down, lw.hc_attn_inject);
        lw.hc_attn_up     = bind_linear(lp + "attn_hyper_connection.input_mix_weight_up", true);

        if (!is_qsa) {
            lw.attn_qkv  = bind_linear(lp + "linear_attn.in_proj_qkv", true);
            lw.attn_gate = bind_linear(lp + "linear_attn.in_proj_z",   true);
            lw.ssm_alpha = bind_linear(lp + "linear_attn.in_proj_a",   true);
            lw.ssm_beta  = bind_linear(lp + "linear_attn.in_proj_b",   true);
            lw.ssm_out   = bind_linear(lp + "linear_attn.out_proj",    true);
            defer_f32(lw.ssm_conv1d,  lp + "linear_attn.conv1d.weight", true);
            defer_f32(lw.ssm_dt_bias, lp + "linear_attn.dt_bias",       true);
            defer_f32(lw.ssm_a,       lp + "linear_attn.A_log",         true, /*neg_exp=*/true);
            // Qwen4ExpRMSNormGated is ALWAYS ones-centered (never add +1!)
            defer_f32(lw.ssm_norm,    lp + "linear_attn.norm.weight",   true, false, /*is_rms=*/false);
        } else {
            lw.attn_q      = bind_linear(lp + "self_attn.q_proj", true);
            lw.attn_k      = bind_linear(lp + "self_attn.k_proj", true);
            lw.attn_v      = bind_linear(lp + "self_attn.v_proj", true);
            lw.attn_output = bind_linear(lp + "self_attn.o_proj", true);
            if (st_store_.has(lp + "self_attn.indexer.index_qk_proj.weight")) {
                TensorRef qk_idx = bind_linear(lp + "self_attn.indexer.index_qk_proj", true);
                lw.idx_q_proj = slice_rows(qk_idx, 0u, 512u);
                lw.idx_k_proj = slice_rows(qk_idx, 512u, 128u);
            } else {
                lw.idx_q_proj = bind_linear(lp + "self_attn.indexer.q_proj", true);
                lw.idx_k_proj = bind_linear(lp + "self_attn.indexer.k_proj", true);
            }
            defer_f32(lw.attn_q_norm, lp + "self_attn.q_norm.weight", true, false, /*is_rms=*/true);
            defer_f32(lw.attn_k_norm, lp + "self_attn.k_norm.weight", true, false, /*is_rms=*/true);
            defer_f32(lw.idx_q_norm,  lp + "self_attn.indexer.q_layernorm.weight", true, false, /*is_rms=*/true);
            defer_f32(lw.idx_k_norm,  lp + "self_attn.indexer.k_layernorm.weight", true, false, /*is_rms=*/true);
        }

        // FFN mHC
        defer_f32(lw.hc_ffn_norm, lp + "mlp_hyper_connection.hc_norm.weight", true, false, /*is_rms=*/true);
        bind_hc_down_inject(lp + "mlp_hyper_connection.", lw.hc_ffn_down, lw.hc_ffn_inject);
        lw.hc_ffn_up     = bind_linear(lp + "mlp_hyper_connection.input_mix_weight_up", true);

        // MoE router + shared expert + 3D switch_mlp experts (zero-copy mmap!)
        lw.router_w       = bind_linear(lp + "mlp.gate", true);
        lw.shexp_gate_inp = bind_linear(lp + "mlp.shared_expert_gate", true);
        lw.shexp_gate     = bind_linear(lp + "mlp.shared_expert.gate_proj", true);
        lw.shexp_up       = bind_linear(lp + "mlp.shared_expert.up_proj",   true);
        lw.shexp_down     = bind_linear(lp + "mlp.shared_expert.down_proj", true);

        lw.use_g4_moe   = true;
        if (mlx_ssd_moe_) {
            SsdLayerSpec sp{};
            sp.n_experts   = static_cast<uint32_t>(n_expert_);
            sp.separate_up = true;
            sp.gate        = build_st_ssd_slice(lp + "mlp.switch_mlp.gate_proj");
            sp.up          = build_st_ssd_slice(lp + "mlp.switch_mlp.up_proj");
            sp.down        = build_st_ssd_slice(lp + "mlp.switch_mlp.down_proj");
            lw.exp_gate_ref.ggml_type  = sp.gate.type;
            lw.exp_gate_ref.mlx_bits   = sp.gate.mlx_bits;
            lw.exp_gate_ref.mlx_group  = sp.gate.mlx_group;
            lw.exp_gate_ref.mlx_sb_f16 = sp.gate.mlx_sb_f16;
            lw.exp_gate_ref.row_bytes  = sp.gate.row_bytes;
            lw.exp_down_ref.ggml_type  = sp.down.type;
            lw.exp_down_ref.mlx_bits   = sp.down.mlx_bits;
            lw.exp_down_ref.mlx_group  = sp.down.mlx_group;
            lw.exp_down_ref.mlx_sb_f16 = sp.down.mlx_sb_f16;
            lw.exp_down_ref.row_bytes  = sp.down.row_bytes;
            lw.exp_gu_type             = sp.gate.type;
            lw.exp_dn_type             = sp.down.type;
            lw.exp_gu_row_bytes        = sp.gate.row_bytes;
            lw.exp_dn_row_bytes        = sp.down.row_bytes;
            lw.exp_gu_stride           = sp.gate.exp_stride;
            lw.exp_dn_stride           = sp.down.exp_stride;
            ssd_specs.push_back(sp);
        } else {
            lw.exp_gate_ref = bind_linear(lp + "mlp.switch_mlp.gate_proj", true);
            lw.exp_up_ref   = bind_linear(lp + "mlp.switch_mlp.up_proj",   true);
            lw.exp_down_ref = bind_linear(lp + "mlp.switch_mlp.down_proj", true);
            lw.exp_gu_type      = lw.exp_gate_ref.ggml_type;
            lw.exp_dn_type      = lw.exp_down_ref.ggml_type;
            lw.exp_gu_row_bytes = lw.exp_gate_ref.row_bytes;
            lw.exp_dn_row_bytes = lw.exp_down_ref.row_bytes;
            lw.exp_gu_stride    = static_cast<uint64_t>(lw.exp_gate_ref.rows) * static_cast<uint64_t>(lw.exp_gate_ref.row_bytes);
            lw.exp_dn_stride    = static_cast<uint64_t>(lw.exp_down_ref.rows) * static_cast<uint64_t>(lw.exp_down_ref.row_bytes);
        }
    }
    n_gdn_ = gdn_idx;
    n_qsa_ = qsa_idx;

    // Optional PLE block at layer 1 (projections in GPU VRAM, ngram tables read directly via F_NOCACHE pread!)
    ple_on_ = false;
    ple_is_mlx_ = false;
    ple_is_mlx_sharded_ = false;
    ple_mlx_shards_.clear();
    ple_weight_scale_ = 1.0f;
    const std::string ple_pfx = pfx + "layers.1.ple.";
    if (n_layers_ > 1 && st_store_.has(ple_pfx + "key_proj.weight")) {
        ple_key_   = bind_linear(ple_pfx + "key_proj",   true);
        ple_value_ = bind_linear(ple_pfx + "value_proj", true);
        defer_f32(ple_norm_key_,   ple_pfx + "norm_key.weight",   true, false, /*is_rms=*/true);
        defer_f32(ple_norm_query_, ple_pfx + "norm_query.weight", true, false, /*is_rms=*/true);
        defer_f32(ple_norm_conv_,  ple_pfx + "norm_conv.weight",  true, false, /*is_rms=*/true);

        // Convert ple.conv1d.weight -> F16 buffer for fnx_ple_conv_add
        TensorView cv = st_store_.get_optional(ple_pfx + "conv1d.weight");
        if (!cv.valid()) throw std::runtime_error("FlashNext MLX: missing " + ple_pfx + "conv1d.weight");
        const size_t ne = static_cast<size_t>(cv.numel());
        ple_conv1d_f16_buf_ = ctx_.alloc_shared_uninit(ne * 2u);
        __fp16* dst_c = static_cast<__fp16*>([(id<MTLBuffer>)ple_conv1d_f16_buf_ contents]);
        if (cv.dtype == DType::F32) {
            const float* src = reinterpret_cast<const float*>(cv.host_ptr);
            for (size_t i = 0; i < ne; ++i) dst_c[i] = static_cast<__fp16>(src[i]);
        } else if (cv.dtype == DType::BF16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(cv.host_ptr);
            for (size_t i = 0; i < ne; ++i) dst_c[i] = static_cast<__fp16>(fnx_bf16_to_f32(src[i]));
        } else if (cv.dtype == DType::F16) {
            std::memcpy(dst_c, cv.host_ptr, ne * 2u);
        } else {
            throw std::runtime_error("FlashNext MLX: unsupported ple.conv1d dtype");
        }
        ple_conv1d_.buf       = ple_conv1d_f16_buf_;
        ple_conv1d_.offset    = 0;
        ple_conv1d_.bytes     = ne * 2u;
        ple_conv1d_.ggml_type = static_cast<uint32_t>(GgmlType::F16);

        // Parse safetensors shard headers for ple_embedding.* (both 16-head & sharded 0..127!) without VRAM mmap!
        struct StMeta {
            int fd = -1;
            uint64_t off = 0;
            uint64_t nbytes = 0;
            std::string dtype;
            std::vector<int64_t> shape;
        };
        std::unordered_map<std::string, StMeta> ple_entries;
        std::unordered_map<int, int> ple_fd_to_sb;
        const std::string pe_pfx = ple_pfx + "ple_embedding.";
        const std::string ng_pfx = pe_pfx + "ngram_embedding.";

        std::vector<std::string> candidate_files;
        const fs::path idx_path = fs::path(dir) / "model.safetensors.index.json";
        std::error_code ec;
        if (fs::is_regular_file(idx_path, ec)) {
            Json idx = parse_json(read_file_to_string(idx_path.string()));
            if (idx.contains("weight_map") && idx["weight_map"].is_object()) {
                std::unordered_map<std::string, bool> seen;
                for (const auto& kv : idx["weight_map"].as_object()) {
                    if (kv.first.rfind(pe_pfx, 0) == 0) {
                        const std::string fname = kv.second.as_string();
                        if (!seen[fname]) {
                            seen[fname] = true;
                            candidate_files.push_back((fs::path(dir) / fname).string());
                        }
                    }
                }
            }
        } else {
            for (const auto& ent : fs::directory_iterator(dir, ec)) {
                if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") {
                    candidate_files.push_back(ent.path().string());
                }
            }
        }

        uint64_t total_ple_tensor_bytes = 0;
        std::vector<std::pair<int, std::string>> used_ple_fds;
        for (const std::string& spath : candidate_files) {
            int fd = ::open(spath.c_str(), O_RDONLY);
            if (fd < 0) continue;
            uint64_t hdr_len = 0;
            if (!pread_all(fd, &hdr_len, 8, 0) || hdr_len == 0 || hdr_len > (64ull << 20)) {
                ::close(fd);
                continue;
            }
            std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
            if (!pread_all(fd, hdr_str.data(), static_cast<size_t>(hdr_len), 8)) {
                ::close(fd);
                continue;
            }
            Json hdr = parse_json(hdr_str);
            bool used = false;
            const uint64_t data_base = 8ull + hdr_len;
            for (const auto& kv : hdr.as_object()) {
                if (kv.first.rfind(pe_pfx, 0) != 0) continue;
                const Json& ent = kv.second;
                if (!ent.is_object() || !ent.contains("data_offsets")) continue;
                const uint64_t d0 = static_cast<uint64_t>(ent["data_offsets"].as_array()[0].as_int());
                const uint64_t d1 = static_cast<uint64_t>(ent["data_offsets"].as_array()[1].as_int());
                StMeta sm;
                sm.fd = fd;
                sm.off = data_base + d0;
                sm.nbytes = (d1 > d0) ? (d1 - d0) : 0ull;
                sm.dtype = ent["dtype"].as_string();
                for (const auto& d : ent["shape"].as_array()) sm.shape.push_back(d.as_int());
                total_ple_tensor_bytes += sm.nbytes;
                ple_entries[kv.first] = std::move(sm);
                used = true;
            }
            if (used) {
                used_ple_fds.emplace_back(fd, spath);
            } else {
                ::close(fd);
            }
        }
        // Sum actual PLE tensor bytes (NOT whole shard file sizes, which include non-PLE weights in oQ4e-mtp!).
        // Keep F_NOCACHE=1 when model+PLE exceeds working set (zero weight eviction on 125B / <=32GB Macs),
        // while allowing clean OS page caching on >=48GB Macs where 35B+PLE fits cleanly with 0 process RSS!
        const char* nc_env = std::getenv("RAWMETAL_FNX_PLE_NOCACHE");
        const char* nm_env = std::getenv("RAWMETAL_FNX_PLE_NO_MMAP");
        const bool ple_fits_ws = !mlx_ssd_moe_ && !streaming_ &&
                                 (total_weight_bytes + total_ple_tensor_bytes <= ctx_.recommended_max_working_set_size());
        const bool use_ple_nocache = (nc_env && *nc_env) ? (std::atoi(nc_env) != 0) : !ple_fits_ws;
        const bool use_ple_mmap = !use_ple_nocache && !(nm_env && std::atoi(nm_env) != 0);
        std::unordered_map<int, const uint8_t*> ple_fd_to_mmap;
        for (const auto& fp : used_ple_fds) {
            const int fd = fp.first;
            if (use_ple_nocache) fcntl(fd, F_NOCACHE, 1);
            fcntl(fd, F_RDAHEAD, 0);
            ple_shard_fds_.push_back(fd);
            int fd_sb = fd;
            if (use_ple_nocache) {
                int sb = ::open(fp.second.c_str(), O_RDONLY);
                if (sb >= 0) {
                    fcntl(sb, F_RDAHEAD, 0);
                    ple_shard_fds_.push_back(sb);
                    fd_sb = sb;
                }
            } else if (use_ple_mmap) {
                struct stat st{};
                if (::fstat(fd, &st) == 0 && st.st_size > 0) {
                    void* mp = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
                    if (mp != MAP_FAILED) {
                        ::madvise(mp, static_cast<size_t>(st.st_size), MADV_RANDOM);
                        ple_mmaps_.emplace_back(mp, static_cast<size_t>(st.st_size));
                        ple_fd_to_mmap[fd] = static_cast<const uint8_t*>(mp);
                    }
                }
            }
            ple_fd_to_sb[fd] = fd_sb;
        }

        auto read_st_u64_vec = [&](const StMeta& m) -> std::vector<uint64_t> {
            std::vector<uint64_t> out;
            if (m.fd < 0 || m.nbytes == 0) return out;
            std::vector<uint8_t> raw(static_cast<size_t>(m.nbytes));
            if (!pread_all(m.fd, raw.data(), raw.size(), m.off)) return out;
            if (m.dtype == "I64" || m.dtype == "U64") {
                const size_t n = raw.size() / 8u;
                out.resize(n);
                std::memcpy(out.data(), raw.data(), n * 8u);
            } else if (m.dtype == "I32" || m.dtype == "U32") {
                const size_t n = raw.size() / 4u;
                out.resize(n);
                const uint32_t* p = reinterpret_cast<const uint32_t*>(raw.data());
                for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint64_t>(p[i]);
            }
            return out;
        };
        auto read_st_f32_scalar = [&](const StMeta& m, float fallback) -> float {
            if (m.fd < 0 || m.nbytes == 0) return fallback;
            uint8_t raw[8] = {};
            const size_t nb = std::min<size_t>(sizeof(raw), static_cast<size_t>(m.nbytes));
            if (!pread_all(m.fd, raw, nb, m.off)) return fallback;
            if (m.dtype == "F32" && nb >= 4u) { float v = fallback; std::memcpy(&v, raw, 4); return v; }
            if (m.dtype == "BF16" && nb >= 2u) { uint16_t u = 0; std::memcpy(&u, raw, 2); return fnx_bf16_to_f32(u); }
            if (m.dtype == "F16" && nb >= 2u) { uint16_t u = 0; std::memcpy(&u, raw, 2); return fnx_f16_to_f32(u); }
            return fallback;
        };
        auto fill_ple_hf = [&](const std::string& base, MlxPleHeadFile& hf, uint32_t& max_row_b) -> bool {
            auto it_w = ple_entries.find(base + ".weight");
            if (it_w == ple_entries.end() || it_w->second.shape.size() != 2) return false;
            const StMeta& mw = it_w->second;
            hf = MlxPleHeadFile{};
            auto it_s = ple_entries.find(base + ".scales");
            auto it_b = ple_entries.find(base + ".biases");
            if (it_s != ple_entries.end() && it_b != ple_entries.end()) {
                const StMeta& ms = it_s->second;
                const StMeta& mb = it_b->second;
                hf.is_mlx = true;
                hf.fd_w = mw.fd; hf.off_w = mw.off;
                hf.fd_s = ple_fd_to_sb.count(ms.fd) ? ple_fd_to_sb[ms.fd] : ms.fd; hf.off_s = ms.off;
                hf.fd_b = ple_fd_to_sb.count(mb.fd) ? ple_fd_to_sb[mb.fd] : mb.fd; hf.off_b = mb.off;
                if (auto itm = ple_fd_to_mmap.find(mw.fd); itm != ple_fd_to_mmap.end()) hf.ptr_w = itm->second;
                if (auto itm = ple_fd_to_mmap.find(ms.fd); itm != ple_fd_to_mmap.end()) hf.ptr_s = itm->second;
                if (auto itm = ple_fd_to_mmap.find(mb.fd); itm != ple_fd_to_mmap.end()) hf.ptr_b = itm->second;
                hf.w_row_bytes  = static_cast<uint32_t>(mw.shape[1]) * 4u;
                hf.sb_row_bytes = static_cast<uint32_t>(ms.shape[1]) * 2u;
                hf.sb_is_f16    = (ms.dtype == "F16") ? 1u : 0u;
                hf.group_size   = static_cast<uint32_t>(ple_head_dim_) / std::max<uint32_t>(1u, static_cast<uint32_t>(ms.shape[1]));
                hf.bits         = (static_cast<uint32_t>(mw.shape[1]) * 32u) / static_cast<uint32_t>(ple_head_dim_);
                max_row_b = std::max(max_row_b, hf.w_row_bytes + 2u * hf.sb_row_bytes);
            } else {
                hf.is_mlx = false;
                hf.fd_w = mw.fd; hf.off_w = mw.off;
                if (auto itm = ple_fd_to_mmap.find(mw.fd); itm != ple_fd_to_mmap.end()) hf.ptr_w = itm->second;
                if (mw.dtype == "BF16") {
                    hf.ggml_type = static_cast<uint32_t>(GgmlType::BF16);
                    hf.w_row_bytes = static_cast<uint32_t>(mw.shape[1]) * 2u;
                } else if (mw.dtype == "F16") {
                    hf.ggml_type = static_cast<uint32_t>(GgmlType::F16);
                    hf.w_row_bytes = static_cast<uint32_t>(mw.shape[1]) * 2u;
                } else if (mw.dtype == "F32") {
                    hf.ggml_type = static_cast<uint32_t>(GgmlType::F32);
                    hf.w_row_bytes = static_cast<uint32_t>(mw.shape[1]) * 4u;
                } else {
                    throw std::runtime_error("FlashNext MLX: unsupported PLE ngram dtype " + mw.dtype);
                }
                max_row_b = std::max(max_row_b, hf.w_row_bytes);
            }
            return true;
        };

        if (auto it_lm = ple_entries.find(pe_pfx + "layer_multipliers"); it_lm != ple_entries.end()) {
            auto mv = read_st_u64_vec(it_lm->second);
            for (size_t i = 0; i < std::min<size_t>(3u, mv.size()); ++i) ple_mult_[i] = mv[i];
        }
        if (auto it_ws = ple_entries.find(ng_pfx + "weight_scale"); it_ws != ple_entries.end()) {
            ple_weight_scale_ = read_st_f32_scalar(it_ws->second, 1.0f);
        }

        ple_head_dim_ = n_embd_ / 16;
        uint32_t max_row_b = 0;
        bool ple_ready = false;

        // Variant A: Sharded global table (mlx-community oQ4e-mtp: ngram_embedding.shards.0..N-1)
        const std::string sh_pfx = ng_pfx + "shards.";
        if (ple_entries.count(sh_pfx + "0.weight")) {
            std::vector<int> shard_ids;
            for (const auto& kv : ple_entries) {
                if (kv.first.rfind(sh_pfx, 0) == 0 && kv.first.size() > sh_pfx.size() + 7u &&
                    kv.first.compare(kv.first.size() - 7u, 7u, ".weight") == 0) {
                    const std::string num = kv.first.substr(sh_pfx.size(), kv.first.size() - sh_pfx.size() - 7u);
                    shard_ids.push_back(std::atoi(num.c_str()));
                }
            }
            std::sort(shard_ids.begin(), shard_ids.end());
            uint64_t row_cur = 0;
            bool shards_ok = !shard_ids.empty();
            for (int sid : shard_ids) {
                const std::string sb = sh_pfx + std::to_string(sid);
                MlxPleShard sh{};
                if (!fill_ple_hf(sb, sh.hf, max_row_b)) { shards_ok = false; break; }
                const uint64_t nrows = static_cast<uint64_t>(ple_entries.at(sb + ".weight").shape[0]);
                sh.row_start = row_cur;
                sh.row_end   = row_cur + nrows;
                row_cur     += nrows;
                ple_mlx_shards_.push_back(sh);
            }
            auto it_off = ple_entries.find(pe_pfx + "ngram_heads_offsets");
            auto it_voc = ple_entries.find(pe_pfx + "ngram_heads_vocab_sizes");
            if (shards_ok && it_off != ple_entries.end() && it_voc != ple_entries.end()) {
                auto ov = read_st_u64_vec(it_off->second);
                auto vv = read_st_u64_vec(it_voc->second);
                if (ov.size() >= 16u && vv.size() >= 16u) {
                    for (int h = 0; h < 16; ++h) {
                        ple_offset_[h] = ov[h];
                        ple_vocab_[h]  = vv[h];
                    }
                    ple_is_mlx_sharded_ = true;
                    ple_ready = true;
                }
            }
        } else {
            // Variant B: 16 per-head tables (unsloth: ngram_embedding.0..15)
            bool all_heads_ok = true;
            uint64_t running_off = 0;
            for (int h = 0; h < 16; ++h) {
                const std::string hb = ng_pfx + std::to_string(h);
                if (!fill_ple_hf(hb, ple_mlx_heads_[h], max_row_b)) {
                    all_heads_ok = false;
                    break;
                }
                ple_vocab_[h]  = static_cast<uint64_t>(ple_entries.at(hb + ".weight").shape[0]);
                ple_offset_[h] = running_off;
                running_off   += ple_vocab_[h];
            }
            ple_ready = all_heads_ok;
        }
        if (ple_ready) {
            ple_row_bytes_ = max_row_b;
            ple_is_mlx_ = true;
            ple_on_ = true;
            bool all_mm = true;
            if (ple_is_mlx_sharded_) {
                for (const auto& s : ple_mlx_shards_) {
                    if (!s.hf.ptr_w || (s.hf.is_mlx && (!s.hf.ptr_s || !s.hf.ptr_b))) { all_mm = false; break; }
                }
            } else {
                for (int h = 0; h < 16; ++h) {
                    const auto& hf = ple_mlx_heads_[h];
                    if (!hf.ptr_w || (hf.is_mlx && (!hf.ptr_s || !hf.ptr_b))) { all_mm = false; break; }
                }
            }
            ple_all_mmapped_ = all_mm;
            if (!ple_all_mmapped_) {
                size_t n_sets = (n_layers_ > 8) ? 262144u : 32768u;
                if (const char* mb_env = std::getenv("RAWMETAL_FNX_PLE_CACHE_MB"); mb_env && *mb_env) {
                    const size_t mb = static_cast<size_t>(std::max(1, std::atoi(mb_env)));
                    size_t want = (mb * 1024u * 1024u) / sizeof(PleCacheSet);
                    n_sets = 1024u;
                    while (n_sets * 2u <= want && n_sets < (1u << 21)) n_sets *= 2u;
                }
                ple_cache_.resize(n_sets);
            }
        }
    }

    if (mlx_ssd_moe_ && !ssd_specs.empty()) {
        const uint32_t max_act = static_cast<uint32_t>(std::min(n_expert_, std::max(64, MAX_PF * topk_)));
        mlx_ssd_arena_->init(std::move(ssd_specs), ssd_budget, total_weight_bytes,
                             std::min<uint32_t>(max_act, static_cast<uint32_t>(n_expert_)));
        mlx_ssd_arena_->prewarm(std::min<uint32_t>(8u, static_cast<uint32_t>(n_expert_)));
    } else {
        mlx_ssd_moe_ = false;
        mlx_ssd_arena_.reset();
    }

    // Optional bundled MLX MTP drafter (mtp.fc / mtp.eh_proj / split mtp.fc_embedding+fc_hidden + mtp.layers.0.*)
    if (want_mtp && has_bundled_mtp && st_store_.has("mtp.layers.0.self_attn.q_proj.weight")) {
        try {
            auto m = std::make_unique<MtpState>();
            m->source_path = dir + " (embedded mtp.*)";
            const std::string en_key = st_store_.has("mtp.enorm.weight") ? "mtp.enorm.weight" : "mtp.pre_fc_norm_embedding.weight";
            const std::string hn_key = st_store_.has("mtp.hnorm.weight") ? "mtp.hnorm.weight" : "mtp.pre_fc_norm_hidden.weight";
            if (st_store_.has("mtp.fc_embedding.weight") && st_store_.has("mtp.fc_hidden.weight")) {
                m->split_fc     = true;
                m->fc_embedding = bind_linear("mtp.fc_embedding", true);
                m->fc_hidden    = bind_linear("mtp.fc_hidden", true);
            } else {
                const std::string eh_key = st_store_.has("mtp.eh_proj.weight") ? "mtp.eh_proj" : "mtp.fc";
                m->eh_proj = bind_linear(eh_key, true);
            }
            defer_f32(m->enorm, en_key, true, false, /*is_rms=*/true);
            defer_f32(m->hnorm, hn_key, true, false, /*is_rms=*/true);
            const std::string hm_pfx = st_store_.has("mtp.hyper_connection_mixer.hc_norm.weight")
                                           ? "mtp.hyper_connection_mixer." : "mtp.";
            if (st_store_.has(hm_pfx + "hc_norm.weight")) {
                defer_f32(m->hc_head_norm, hm_pfx + "hc_norm.weight", true, false, /*is_rms=*/true);
                m->hc_head_down = bind_linear(hm_pfx + "input_mix_weight_down", true);
                m->hc_head_up   = bind_linear(hm_pfx + "input_mix_weight_up", true);
            } else {
                defer_f32(m->hc_head_norm, "mtp.hc_head_norm.weight", true, false, /*is_rms=*/true);
                m->hc_head_down = bind_linear("mtp.hc_head_down", true);
                m->hc_head_up   = bind_linear("mtp.hc_head_up", true);
            }
            if (st_store_.has("mtp.shared_head.head.weight")) {
                m->lm_head_override = bind_linear("mtp.shared_head.head", false);
            }
            LayerWeights& mlw = m->layer;
            const std::string mp = "mtp.layers.0.";
            mlw.is_qsa = true;
            mlw.sub_idx = 0;
            defer_f32(mlw.hc_attn_norm, mp + "attn_hyper_connection.hc_norm.weight", true, false, /*is_rms=*/true);
            bind_hc_down_inject(mp + "attn_hyper_connection.", mlw.hc_attn_down, mlw.hc_attn_inject);
            mlw.hc_attn_up     = bind_linear(mp + "attn_hyper_connection.input_mix_weight_up", true);

            mlw.attn_q      = bind_linear(mp + "self_attn.q_proj", true);
            mlw.attn_k      = bind_linear(mp + "self_attn.k_proj", true);
            mlw.attn_v      = bind_linear(mp + "self_attn.v_proj", true);
            mlw.attn_output = bind_linear(mp + "self_attn.o_proj", true);
            if (st_store_.has(mp + "self_attn.indexer.index_qk_proj.weight")) {
                TensorRef qki = bind_linear(mp + "self_attn.indexer.index_qk_proj", true);
                mlw.idx_q_proj = slice_rows(qki, 0u, 512u);
                mlw.idx_k_proj = slice_rows(qki, 512u, 128u);
            } else {
                mlw.idx_q_proj = bind_linear(mp + "self_attn.indexer.q_proj", true);
                mlw.idx_k_proj = bind_linear(mp + "self_attn.indexer.k_proj", true);
            }
            defer_f32(mlw.attn_q_norm, mp + "self_attn.q_norm.weight", true, false, /*is_rms=*/true);
            defer_f32(mlw.attn_k_norm, mp + "self_attn.k_norm.weight", true, false, /*is_rms=*/true);
            defer_f32(mlw.idx_q_norm,  mp + "self_attn.indexer.q_layernorm.weight", true, false, /*is_rms=*/true);
            defer_f32(mlw.idx_k_norm,  mp + "self_attn.indexer.k_layernorm.weight", true, false, /*is_rms=*/true);

            defer_f32(mlw.hc_ffn_norm, mp + "mlp_hyper_connection.hc_norm.weight", true, false, /*is_rms=*/true);
            bind_hc_down_inject(mp + "mlp_hyper_connection.", mlw.hc_ffn_down, mlw.hc_ffn_inject);
            mlw.hc_ffn_up     = bind_linear(mp + "mlp_hyper_connection.input_mix_weight_up", true);

            mlw.router_w       = bind_linear(mp + "mlp.gate", true);
            mlw.shexp_gate_inp = bind_linear(mp + "mlp.shared_expert_gate", true);
            mlw.shexp_gate     = bind_linear(mp + "mlp.shared_expert.gate_proj", true);
            mlw.shexp_up       = bind_linear(mp + "mlp.shared_expert.up_proj",   true);
            mlw.shexp_down     = bind_linear(mp + "mlp.shared_expert.down_proj", true);
            mlw.use_g4_moe     = true;
            mlw.exp_gate_ref   = bind_linear(mp + "mlp.switch_mlp.gate_proj", true);
            mlw.exp_up_ref     = bind_linear(mp + "mlp.switch_mlp.up_proj",   true);
            mlw.exp_down_ref   = bind_linear(mp + "mlp.switch_mlp.down_proj", true);
            mlw.exp_gu_type      = mlw.exp_gate_ref.ggml_type;
            mlw.exp_dn_type      = mlw.exp_down_ref.ggml_type;
            mlw.exp_gu_row_bytes = mlw.exp_gate_ref.row_bytes;
            mlw.exp_dn_row_bytes = mlw.exp_down_ref.row_bytes;
            mlw.exp_gu_stride    = static_cast<uint64_t>(mlw.exp_gate_ref.rows) * static_cast<uint64_t>(mlw.exp_gate_ref.row_bytes);
            mlw.exp_dn_stride    = static_cast<uint64_t>(mlw.exp_down_ref.rows) * static_cast<uint64_t>(mlw.exp_down_ref.row_bytes);

            const size_t max_blocks = static_cast<size_t>(max_seq_len_ / 4 + 2);
            const size_t HCD = static_cast<size_t>(hc_ * n_embd_);
            m->qsa_kq         = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_));
            m->qsa_vq         = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_));
            m->qsa_ksc        = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * 4u * 2u);
            m->qsa_vsc        = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * 4u * 2u);
            m->qsa_tail       = ctx_.alloc_shared(4u * 128u * 4u);
            m->qsa_dead       = ctx_.alloc_shared(128u * 2u);
            m->qsa_pooled     = ctx_.alloc_private(max_blocks * 128u * 2u);
            m->buf_tok_emb    = ctx_.alloc_shared(static_cast<size_t>(MAX_WIN + 1) * static_cast<size_t>(n_embd_) * 4u);
            m->buf_h_seq      = ctx_.alloc_shared(static_cast<size_t>(MAX_WIN) * HCD * 4u);
            m->buf_eh_in      = ctx_.alloc_private(static_cast<size_t>(MAX_WIN) * std::max<size_t>(HCD * 2u, 2u * static_cast<size_t>(n_embd_) + HCD) * 4u);
            m->buf_pending_h  = ctx_.alloc_shared(HCD * 4u);
            m->buf_tgt_h_save = ctx_.alloc_shared(static_cast<size_t>(MAX_WIN) * HCD * 4u);
            m->buf_prob_part  = ctx_.alloc_private(128u * 4u);
            m->buf_prob_out   = ctx_.alloc_shared(16u * 4u);
            m->qsa_tail_snap  = ctx_.alloc_shared(4u * 128u * 4u);

            m->depth = (req_mtp_depth > 0) ? std::clamp(req_mtp_depth, 1, MAX_WIN - 1) : ((n_embd_ <= 2048) ? 2 : 5);
            if (const char* e = std::getenv("RAWMETAL_FNX_MTP_DEPTH"); e && std::atoi(e) > 0) {
                m->depth = std::clamp(std::atoi(e), 1, MAX_WIN - 1);
            }
            m->conf = 0.0f;
            m->conf_override = false;
            if (const char* e = std::getenv("RAWMETAL_FNX_MTP_CONF"); e && *e) {
                m->conf = std::clamp(static_cast<float>(std::atof(e)), 0.0f, 0.99f);
                m->conf_override = true;
            }
            m->step_ema_ms = ctx_.is_apple10_m5() ? 1.0 : 1.8;
            mtp_depth_ = m->depth;
            mtp_ = std::move(m);
            mtp_loaded_ = true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[flashnext] Warning: MLX MTP init skipped (%s)\n", ex.what());
        }
    }

    // Materialize single contiguous F32 buffer for all 1D norms, biases, conv1d, and -exp(A_log)
    // Auto-detect zero-centered Qwen4ExpRMSNorm (mlx-vlm / oQ4e-mtp stores w around 0 and applies (1 + w);
    // mlx-lm / Unsloth pre-adds +1.0 so median ~ 1.0). Vote across ALL is_rms tensors so a single large-scale
    // output mixer norm (median ~ 2.4 even when zero-centered!) never misclassifies the model.
    bool zero_centered_rms = false;
    if (f32_total_bytes > 0) {
        mlx_f32_norms_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(f32_total_bytes));
        uint8_t* base = static_cast<uint8_t*>([(id<MTLBuffer>)mlx_f32_norms_buf_ contents]);
        size_t rms_total = 0, rms_below_half = 0;
        for (const auto& pn : pending_f32) {
            float* dst = reinterpret_cast<float*>(base + pn.f32_off);
            const size_t n = static_cast<size_t>(pn.tv.numel());
            if (pn.tv.dtype == DType::F32) {
                std::memcpy(dst, pn.tv.host_ptr, n * sizeof(float));
            } else if (pn.tv.dtype == DType::BF16) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(pn.tv.host_ptr);
                for (size_t i = 0; i < n; ++i) dst[i] = fnx_bf16_to_f32(src[i]);
            } else if (pn.tv.dtype == DType::F16) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(pn.tv.host_ptr);
                for (size_t i = 0; i < n; ++i) dst[i] = fnx_f16_to_f32(src[i]);
            } else {
                throw std::runtime_error("FlashNext MLX: unsupported 1D F32-converted tensor dtype");
            }
            if (pn.is_rms && n > 0) {
                std::vector<float> tmp(dst, dst + n);
                std::nth_element(tmp.begin(), tmp.begin() + tmp.size() / 2u, tmp.end());
                ++rms_total;
                if (tmp[tmp.size() / 2u] < 0.5f) ++rms_below_half;
            }
            if (pn.neg_exp) {
                for (size_t i = 0; i < n; ++i) dst[i] = -std::exp(dst[i]);
            }
            pn.dst->buf = mlx_f32_norms_buf_;
        }
        zero_centered_rms = (rms_total > 0 && rms_below_half * 2u > rms_total);
        if (zero_centered_rms) {
            for (const auto& pn : pending_f32) {
                if (!pn.is_rms) continue;
                float* dst = reinterpret_cast<float*>(base + pn.f32_off);
                const size_t n = static_cast<size_t>(pn.tv.numel());
                for (size_t i = 0; i < n; ++i) dst[i] += 1.0f;
            }
        }
        total_weight_bytes += f32_total_bytes;
    }

    auto fmt_lbl = [](const TensorRef& t) -> std::string {
        LinearWeight lw{};
        lw.type = t.ggml_type;
        lw.mlx_bits = t.mlx_bits;
        lw.mlx_group = t.mlx_group;
        lw.mlx_sb_f16 = t.mlx_sb_f16;
        return linear_format_label(lw);
    };
    const std::string gu_lbl = layers_.empty() ? "?" : fmt_lbl(layers_[0].exp_gate_ref);
    const std::string dn_lbl = layers_.empty() ? "?" : fmt_lbl(layers_[0].exp_down_ref);
    const std::string qkv_lbl = layers_.empty() ? "?" : fmt_lbl(layers_[0].attn_qkv);
    const std::string ple_lbl = !ple_on_ ? "off"
        : (ple_is_mlx_sharded_ ? ("direct-NVMe(" + std::to_string(ple_mlx_shards_.size()) + "-shards)") : "direct-NVMe");
    const std::string mtp_lbl = mtp_loaded_ ? (mtp_->split_fc ? ", MTP=split-fc" : ", MTP=eh-proj") : "";
    const std::string rms_lbl = zero_centered_rms ? ", norm=zero+1" : "";
    std::fprintf(stderr,
                 "[flashnext] Loaded MLX/HF safetensors %s (%dL=%d GDN+%d QSA, H=%d, hc=%d/%d, %dE top-%d, dense=%s, expGU=%s, expDN=%s, PLE=%s%s%s, %.2f GiB mmap)\n",
                 display_name.c_str(), n_layers_, n_gdn_, n_qsa_, n_embd_, hc_, hc_lr_, n_expert_, topk_,
                 qkv_lbl.c_str(), gu_lbl.c_str(), dn_lbl.c_str(), ple_lbl.c_str(), mtp_lbl.c_str(), rms_lbl.c_str(),
                 static_cast<double>(total_weight_bytes) / (1024.0 * 1024.0 * 1024.0));
}

// =================================================================================================
// PLE N-Gram Table (Shard 2) Initialization & Parallel Cached Gather
// =================================================================================================
void FlashNextModel::init_ple_reader(const GgufModelMeta& meta) {
    auto it_tbl = meta.by_canonical.find("per_layer_token_embd.weight");
    auto it_key = meta.by_canonical.find("blk.1.ple_key.weight");
    if (it_tbl == meta.by_canonical.end() || it_key == meta.by_canonical.end()) {
        ple_on_ = false;
        return;
    }
    const auto& te = meta.tensors[it_tbl->second];
    const std::string& ple_path = meta.shard_paths[te.shard_idx];
    ple_fd_ = ::open(ple_path.c_str(), O_RDONLY);
    if (ple_fd_ < 0) {
        std::fprintf(stderr, "[flashnext] Warning: cannot open PLE shard %s; PLE disabled\n", ple_path.c_str());
        ple_on_ = false;
        return;
    }
    // Keep F_NOCACHE=1 when model+PLE exceeds working set (zero weight eviction on 125B / <=32GB Macs),
    // while allowing clean OS page caching on >=48GB Macs where 35B+PLE fits cleanly with 0 process RSS!
    uint64_t model_non_ple_bytes = 0;
    for (size_t si = 0; si < meta.shard_paths.size(); ++si) {
        if (si == te.shard_idx) continue;
        std::error_code sz_ec;
        model_non_ple_bytes += static_cast<uint64_t>(std::filesystem::file_size(meta.shard_paths[si], sz_ec));
    }
    const bool ple_fits_ws = !streaming_ &&
                             (model_non_ple_bytes + te.nbytes <= ctx_.recommended_max_working_set_size());
    const char* nc_env = std::getenv("RAWMETAL_FNX_PLE_NOCACHE");
    const char* nm_env = std::getenv("RAWMETAL_FNX_PLE_NO_MMAP");
    const bool use_ple_nocache = (nc_env && *nc_env) ? (std::atoi(nc_env) != 0) : !ple_fits_ws;
    const bool use_ple_mmap = !use_ple_nocache && !(nm_env && std::atoi(nm_env) != 0);
    if (use_ple_nocache) fcntl(ple_fd_, F_NOCACHE, 1);
    fcntl(ple_fd_, F_RDAHEAD, 0);
    if (use_ple_mmap) {
        struct stat st{};
        if (::fstat(ple_fd_, &st) == 0 && st.st_size > 0) {
            void* mp = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, ple_fd_, 0);
            if (mp != MAP_FAILED) {
                ::madvise(mp, static_cast<size_t>(st.st_size), MADV_RANDOM);
                ple_mmap_base_ = static_cast<const uint8_t*>(mp);
                ple_mmap_size_ = static_cast<size_t>(st.st_size);
            }
        }
    }

    ple_data_off_  = te.file_offset;
    ple_type_      = te.ggml_type;
    ple_head_dim_  = (meta.ple_head_dim > 0) ? meta.ple_head_dim : (n_embd_ / 16);
    ple_row_bytes_ = static_cast<uint32_t>(ggml_row_bytes(te.ggml_type, static_cast<size_t>(ple_head_dim_)));
    ple_eos_id_    = meta.ple_eos_token_id;
    if (meta.ple_multipliers.size() == 3) {
        for (int i = 0; i < 3; ++i) ple_mult_[i] = meta.ple_multipliers[static_cast<size_t>(i)];
    }
    if (meta.ple_head_vocab_sizes.size() == 16 && meta.ple_head_offsets.size() == 16) {
        for (int h = 0; h < 16; ++h) {
            ple_vocab_[h]  = meta.ple_head_vocab_sizes[static_cast<size_t>(h)];
            ple_offset_[h] = meta.ple_head_offsets[static_cast<size_t>(h)];
        }
    } else {
        // Default Flash-Next artifact constants
        static constexpr uint64_t kDefVocab[16] = {
            20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
            20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171
        };
        uint64_t off = 0;
        for (int h = 0; h < 16; ++h) {
            ple_vocab_[h] = kDefVocab[h];
            ple_offset_[h] = off;
            off += kDefVocab[h];
        }
    }

    auto find_t = [&](const std::string& name) -> const GgufTensorEntry& {
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) throw std::runtime_error("FlashNext: missing PLE tensor " + name);
        return meta.tensors[it->second];
    };

    ple_key_        = make_tensor_ref(find_t("blk.1.ple_key.weight"), streaming_);
    ple_value_      = make_tensor_ref(find_t("blk.1.ple_value.weight"), streaming_);
    ple_norm_key_   = make_tensor_ref(find_t("blk.1.ple_norm_key.weight"), streaming_);
    ple_norm_query_ = make_tensor_ref(find_t("blk.1.ple_norm_query.weight"), streaming_);
    ple_norm_conv_  = make_tensor_ref(find_t("blk.1.ple_norm_conv.weight"), streaming_);
    ple_conv1d_     = make_tensor_ref(find_t("blk.1.ple_conv1d.weight"), streaming_);

    // Ensure ple_conv1d is F16 for fnx_ple_conv_add
    if (ple_conv1d_.ggml_type != static_cast<uint32_t>(GgmlType::F16)) {
        const size_t ne = static_cast<size_t>(hc_ * n_embd_ * 4);
        ple_conv1d_f16_buf_ = ctx_.alloc_shared_uninit(ne * 2u);
        std::vector<float> tmp(ne);
        const uint8_t* src = static_cast<const uint8_t*>([(id<MTLBuffer>)ple_conv1d_.buf contents]) + ple_conv1d_.offset;
        gguf_dequantize_row_to_f32(ple_conv1d_.ggml_type, src, tmp.data(), ne);
        __fp16* dst = static_cast<__fp16*>([(id<MTLBuffer>)ple_conv1d_f16_buf_ contents]);
        for (size_t i = 0; i < ne; ++i) dst[i] = static_cast<__fp16>(tmp[i]);
        ple_conv1d_.buf = ple_conv1d_f16_buf_;
        ple_conv1d_.offset = 0;
        ple_conv1d_.ggml_type = static_cast<uint32_t>(GgmlType::F16);
    }

    ple_all_mmapped_ = (ple_mmap_base_ != nullptr);
    if (!ple_all_mmapped_) {
        // 4-way set-associative raw row cache (default 1M entries / ~194 MB on full models; 131K / 24 MB on tiny synthetic tests)
        size_t n_sets = (n_layers_ > 8) ? 262144u : 32768u;
        if (const char* mb_env = std::getenv("RAWMETAL_FNX_PLE_CACHE_MB"); mb_env && *mb_env) {
            const size_t mb = static_cast<size_t>(std::max(1, std::atoi(mb_env)));
            size_t want = (mb * 1024u * 1024u) / sizeof(PleCacheSet);
            n_sets = 1024u;
            while (n_sets * 2u <= want && n_sets < (1u << 21)) n_sets *= 2u;
        }
        ple_cache_.resize(n_sets);
    }
    ple_on_ = true;
}

void FlashNextModel::gather_ple_rows(const int* tokens, int ntok, float* out_emb, int start_t, const int* tree_parent) {
    gather_ple_rows_with_prev(tokens, ntok, ple_prev_, out_emb, start_t, tree_parent);
}

void FlashNextModel::gather_ple_rows_with_prev(const int* tokens, int ntok, const int32_t prev2[2], float* out_emb,
                                               int start_t, const int* tree_parent) {
    if (!ple_on_ || start_t >= ntok) return;
    const int total = ntok * 16;
    std::vector<uint32_t> row_ids_vec;
    uint32_t row_ids_stk[MAX_WIN * 16];
    uint32_t* row_ids = row_ids_stk;
    if (ntok > MAX_WIN) {
        row_ids_vec.resize(static_cast<size_t>(total));
        row_ids = row_ids_vec.data();
    }
    if (!tree_parent) {
        compute_ngram_rows(tokens, prev2, ntok, ple_mult_, ple_vocab_, ple_offset_, ple_eos_id_, row_ids);
    } else {
        for (int i = 0; i < ntok; ++i) {
            const int p = tree_parent[i];
            int32_t loc_prev[2];
            if (p < 0) {
                loc_prev[0] = prev2[0];
                loc_prev[1] = prev2[1];
            } else {
                const int gp = tree_parent[p];
                loc_prev[1] = tokens[p];
                loc_prev[0] = (gp >= 0) ? tokens[gp] : prev2[1];
            }
            compute_ngram_rows(&tokens[i], loc_prev, 1, ple_mult_, ple_vocab_, ple_offset_, ple_eos_id_, row_ids + i * 16);
        }
    }

    const int i0 = start_t * 16;
    if (ple_all_mmapped_) {
        // Zero-overhead direct mmap -> dequant path: skips ple_cache_, raw_vec alloc, sort & dedup completely!
        const size_t hd = static_cast<size_t>(ple_head_dim_);
        const float wscale = ple_weight_scale_;
        auto deq_mm_tok = [&](int t) {
            uint32_t w_stk[128];
            uint16_t s_stk[32], b_stk[32];
            const int base_i = t * 16;
            for (int h = 0; h < 16; ++h) {
                const int i = base_i + h;
                const uint64_t r = static_cast<uint64_t>(row_ids[i]);
                float* dst = out_emb + static_cast<size_t>(i) * hd;
                if (ple_is_mlx_sharded_) {
                    auto it = std::upper_bound(ple_mlx_shards_.begin(), ple_mlx_shards_.end(), r,
                                               [](uint64_t rv, const MlxPleShard& s) { return rv < s.row_end; });
                    if (it == ple_mlx_shards_.end()) {
                        std::memset(dst, 0, hd * sizeof(float));
                    } else {
                        const MlxPleHeadFile& hf = it->hf;
                        const uint64_t lrow = r - it->row_start;
                        const uint8_t* pw = hf.ptr_w + hf.off_w + lrow * hf.w_row_bytes;
                        if (hf.is_mlx) {
                            const uint8_t* ps = hf.ptr_s + hf.off_s + lrow * hf.sb_row_bytes;
                            const uint8_t* pb = hf.ptr_b + hf.off_b + lrow * hf.sb_row_bytes;
                            const uint32_t* wr = reinterpret_cast<const uint32_t*>(pw);
                            const uint16_t* sr = reinterpret_cast<const uint16_t*>(ps);
                            const uint16_t* br = reinterpret_cast<const uint16_t*>(pb);
                            if ((reinterpret_cast<uintptr_t>(pw) & 3u) && hf.w_row_bytes <= sizeof(w_stk)) {
                                std::memcpy(w_stk, pw, hf.w_row_bytes); wr = w_stk;
                            }
                            if ((reinterpret_cast<uintptr_t>(ps) & 1u) && hf.sb_row_bytes <= sizeof(s_stk)) {
                                std::memcpy(s_stk, ps, hf.sb_row_bytes); sr = s_stk;
                            }
                            if ((reinterpret_cast<uintptr_t>(pb) & 1u) && hf.sb_row_bytes <= sizeof(b_stk)) {
                                std::memcpy(b_stk, pb, hf.sb_row_bytes); br = b_stk;
                            }
                            fnx_dequant_mlx_bits_row(wr, sr, br, hf.bits, hf.group_size, hf.sb_is_f16, dst, hd);
                        } else {
                            gguf_dequantize_row_to_f32(hf.ggml_type, pw, dst, hd);
                        }
                        if (wscale != 1.0f) {
                            for (size_t d = 0; d < hd; ++d) dst[d] *= wscale;
                        }
                    }
                } else if (ple_is_mlx_) {
                    const MlxPleHeadFile& hf = ple_mlx_heads_[h];
                    const uint64_t lrow = r - ple_offset_[h];
                    const uint8_t* pw = hf.ptr_w + hf.off_w + lrow * hf.w_row_bytes;
                    if (hf.is_mlx) {
                        const uint8_t* ps = hf.ptr_s + hf.off_s + lrow * hf.sb_row_bytes;
                        const uint8_t* pb = hf.ptr_b + hf.off_b + lrow * hf.sb_row_bytes;
                        const uint32_t* wr = reinterpret_cast<const uint32_t*>(pw);
                        const uint16_t* sr = reinterpret_cast<const uint16_t*>(ps);
                        const uint16_t* br = reinterpret_cast<const uint16_t*>(pb);
                        if ((reinterpret_cast<uintptr_t>(pw) & 3u) && hf.w_row_bytes <= sizeof(w_stk)) {
                            std::memcpy(w_stk, pw, hf.w_row_bytes); wr = w_stk;
                        }
                        if ((reinterpret_cast<uintptr_t>(ps) & 1u) && hf.sb_row_bytes <= sizeof(s_stk)) {
                            std::memcpy(s_stk, ps, hf.sb_row_bytes); sr = s_stk;
                        }
                        if ((reinterpret_cast<uintptr_t>(pb) & 1u) && hf.sb_row_bytes <= sizeof(b_stk)) {
                            std::memcpy(b_stk, pb, hf.sb_row_bytes); br = b_stk;
                        }
                        fnx_dequant_mlx_bits_row(wr, sr, br, hf.bits, hf.group_size, hf.sb_is_f16, dst, hd);
                    } else {
                        gguf_dequantize_row_to_f32(hf.ggml_type, pw, dst, hd);
                    }
                    if (wscale != 1.0f) {
                        for (size_t d = 0; d < hd; ++d) dst[d] *= wscale;
                    }
                } else {
                    const uint64_t off = ple_data_off_ + r * static_cast<uint64_t>(ple_row_bytes_);
                    gguf_dequantize_row_to_f32(ple_type_, ple_mmap_base_ + off, dst, hd);
                }
            }
        };
        const int n_t = ntok - start_t;
        if (n_t >= 8) {
            const int n_blk = (n_t + 3) / 4;
            parallel_for_io(n_blk, [&](int bi) {
                const int ta = start_t + bi * 4;
                const int tb = std::min(ntok, ta + 4);
                for (int t = ta; t < tb; ++t) deq_mm_tok(t);
            });
        } else {
            for (int t = start_t; t < ntok; ++t) deq_mm_tok(t);
        }
        return;
    }

    const uint32_t mask = static_cast<uint32_t>(ple_cache_.size() - 1u);
    struct Miss { int idx; uint32_t row; };
    std::vector<Miss> misses_vec;
    Miss misses_stk[MAX_WIN * 16];
    Miss* misses = misses_stk;
    const size_t raw_stride = std::max<size_t>(180u, static_cast<size_t>(ple_row_bytes_));
    std::vector<uint8_t> raw_vec;
    uint8_t raw_stk[MAX_WIN * 16 * 180];
    uint8_t* raw_bufs = raw_stk;
    if (ntok > MAX_WIN || raw_stride > 180u) {
        misses_vec.resize(static_cast<size_t>(total));
        misses = misses_vec.data();
        raw_vec.resize(static_cast<size_t>(total) * raw_stride);
        raw_bufs = raw_vec.data();
    }
    int n_miss = 0;

    // Fast path: check 4-way set-associative in-RAM cache
    for (int i = i0; i < total; ++i) {
        const uint32_t r = row_ids[i];
        const uint32_t sidx = ((r ^ (r >> 16)) * 2654435761u) & mask;
        PleCacheSet& set = ple_cache_[sidx];
        int hit_way = -1;
        if (ple_row_bytes_ <= sizeof(set.raw[0])) {
            for (int w = 0; w < 4; ++w) {
                if (set.key[w] == r) { hit_way = w; break; }
            }
        }
        if (hit_way >= 0) {
            std::memcpy(raw_bufs + static_cast<size_t>(i) * raw_stride, set.raw[hit_way], ple_row_bytes_);
            if (set.rr == static_cast<uint8_t>(hit_way)) set.rr = (set.rr + 1u) & 3u;
            ple_cache_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            misses[n_miss++] = {i, r};
            ple_cache_misses_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Offset-sorted & deduplicated parallel NVMe pread for all unique cache misses
    if (n_miss > 0) {
        if (n_miss > 1) {
            std::sort(misses, misses + n_miss, [](const Miss& a, const Miss& b) { return a.row < b.row; });
        }
        struct UniqMiss { uint32_t row; int start; int count; };
        std::vector<UniqMiss> uniq_vec;
        UniqMiss uniq_stk[MAX_WIN * 16];
        UniqMiss* uniq = uniq_stk;
        if (ntok > MAX_WIN) {
            uniq_vec.resize(static_cast<size_t>(n_miss));
            uniq = uniq_vec.data();
        }
        int n_uniq = 0;
        for (int mi = 0; mi < n_miss; ) {
            const uint32_t r = misses[mi].row;
            int end = mi + 1;
            while (end < n_miss && misses[end].row == r) ++end;
            uniq[n_uniq++] = {r, mi, end - mi};
            mi = end;
        }
        parallel_for_io(n_uniq, [&](int ui) {
            const UniqMiss u = uniq[ui];
            uint8_t* dst0 = raw_bufs + static_cast<size_t>(misses[u.start].idx) * raw_stride;
            if (ple_is_mlx_sharded_) {
                auto it = std::upper_bound(ple_mlx_shards_.begin(), ple_mlx_shards_.end(),
                                           static_cast<uint64_t>(u.row),
                                           [](uint64_t r, const MlxPleShard& s) { return r < s.row_end; });
                if (it == ple_mlx_shards_.end()) {
                    std::memset(dst0, 0, ple_row_bytes_);
                } else {
                    const MlxPleHeadFile& hf = it->hf;
                    const uint64_t lrow = static_cast<uint64_t>(u.row) - it->row_start;
                    if (hf.is_mlx) {
                        if (hf.ptr_w && hf.ptr_s && hf.ptr_b) {
                            std::memcpy(dst0, hf.ptr_w + hf.off_w + lrow * hf.w_row_bytes, hf.w_row_bytes);
                            std::memcpy(dst0 + hf.w_row_bytes, hf.ptr_s + hf.off_s + lrow * hf.sb_row_bytes, hf.sb_row_bytes);
                            std::memcpy(dst0 + hf.w_row_bytes + hf.sb_row_bytes, hf.ptr_b + hf.off_b + lrow * hf.sb_row_bytes, hf.sb_row_bytes);
                        } else {
                            const bool ok1 = pread_all(hf.fd_w, dst0, hf.w_row_bytes, hf.off_w + lrow * hf.w_row_bytes);
                            const bool ok2 = pread_all(hf.fd_s, dst0 + hf.w_row_bytes, hf.sb_row_bytes, hf.off_s + lrow * hf.sb_row_bytes);
                            const bool ok3 = pread_all(hf.fd_b, dst0 + hf.w_row_bytes + hf.sb_row_bytes, hf.sb_row_bytes, hf.off_b + lrow * hf.sb_row_bytes);
                            if (!ok1 || !ok2 || !ok3) std::memset(dst0, 0, ple_row_bytes_);
                        }
                    } else {
                        if (hf.ptr_w) {
                            std::memcpy(dst0, hf.ptr_w + hf.off_w + lrow * hf.w_row_bytes, hf.w_row_bytes);
                        } else if (!pread_all(hf.fd_w, dst0, hf.w_row_bytes, hf.off_w + lrow * hf.w_row_bytes)) {
                            std::memset(dst0, 0, ple_row_bytes_);
                        }
                    }
                }
            } else if (ple_is_mlx_) {
                int head = 15;
                for (int h = 0; h < 16; ++h) {
                    if (u.row >= ple_offset_[h] && u.row < ple_offset_[h] + ple_vocab_[h]) {
                        head = h;
                        break;
                    }
                }
                const MlxPleHeadFile& hf = ple_mlx_heads_[head];
                const uint64_t lrow = static_cast<uint64_t>(u.row) - ple_offset_[head];
                if (hf.is_mlx) {
                    if (hf.ptr_w && hf.ptr_s && hf.ptr_b) {
                        std::memcpy(dst0, hf.ptr_w + hf.off_w + lrow * hf.w_row_bytes, hf.w_row_bytes);
                        std::memcpy(dst0 + hf.w_row_bytes, hf.ptr_s + hf.off_s + lrow * hf.sb_row_bytes, hf.sb_row_bytes);
                        std::memcpy(dst0 + hf.w_row_bytes + hf.sb_row_bytes, hf.ptr_b + hf.off_b + lrow * hf.sb_row_bytes, hf.sb_row_bytes);
                    } else {
                        const bool ok1 = pread_all(hf.fd_w, dst0, hf.w_row_bytes, hf.off_w + lrow * hf.w_row_bytes);
                        const bool ok2 = pread_all(hf.fd_s, dst0 + hf.w_row_bytes, hf.sb_row_bytes, hf.off_s + lrow * hf.sb_row_bytes);
                        const bool ok3 = pread_all(hf.fd_b, dst0 + hf.w_row_bytes + hf.sb_row_bytes, hf.sb_row_bytes, hf.off_b + lrow * hf.sb_row_bytes);
                        if (!ok1 || !ok2 || !ok3) std::memset(dst0, 0, ple_row_bytes_);
                    }
                } else {
                    if (hf.ptr_w) {
                        std::memcpy(dst0, hf.ptr_w + hf.off_w + lrow * hf.w_row_bytes, hf.w_row_bytes);
                    } else if (!pread_all(hf.fd_w, dst0, hf.w_row_bytes, hf.off_w + lrow * hf.w_row_bytes)) {
                        std::memset(dst0, 0, ple_row_bytes_);
                    }
                }
            } else {
                const uint64_t off = ple_data_off_ + static_cast<uint64_t>(u.row) * static_cast<uint64_t>(ple_row_bytes_);
                if (ple_mmap_base_) {
                    std::memcpy(dst0, ple_mmap_base_ + off, ple_row_bytes_);
                } else if (!pread_all(ple_fd_, dst0, ple_row_bytes_, off)) {
                    std::memset(dst0, 0, ple_row_bytes_);
                }
            }
            for (int k = 1; k < u.count; ++k) {
                uint8_t* dstk = raw_bufs + static_cast<size_t>(misses[u.start + k].idx) * raw_stride;
                std::memcpy(dstk, dst0, ple_row_bytes_);
            }
        });
        if (ple_row_bytes_ <= sizeof(ple_cache_[0].raw[0])) {
            for (int ui = 0; ui < n_uniq; ++ui) {
                const UniqMiss u = uniq[ui];
                const uint32_t sidx = ((u.row ^ (u.row >> 16)) * 2654435761u) & mask;
                PleCacheSet& set = ple_cache_[sidx];
                int way = -1;
                for (int w = 0; w < 4; ++w) {
                    if (set.key[w] == u.row || set.key[w] == 0xFFFFFFFFu) { way = w; break; }
                }
                if (way < 0) {
                    way = static_cast<int>(set.rr);
                    set.rr = (set.rr + 1u) & 3u;
                }
                set.key[way] = u.row;
                std::memcpy(set.raw[way], raw_bufs + static_cast<size_t>(misses[u.start].idx) * raw_stride, ple_row_bytes_);
            }
        }
    }

    // Dequantize each ple_head_dim_-dim head into out_emb [ntok, n_embd_] (parallelized on large prefill batches)
    const size_t hd = static_cast<size_t>(ple_head_dim_);
    const float wscale = ple_weight_scale_;
    auto deq_one = [&](int i) {
        const uint8_t* src = raw_bufs + static_cast<size_t>(i) * raw_stride;
        float* dst = out_emb + static_cast<size_t>(i) * hd;
        if (ple_is_mlx_sharded_) {
            const uint64_t r = static_cast<uint64_t>(row_ids[i]);
            auto it = std::upper_bound(ple_mlx_shards_.begin(), ple_mlx_shards_.end(), r,
                                       [](uint64_t rv, const MlxPleShard& s) { return rv < s.row_end; });
            if (it == ple_mlx_shards_.end()) {
                std::memset(dst, 0, hd * sizeof(float));
            } else {
                const MlxPleHeadFile& hf = it->hf;
                if (hf.is_mlx) {
                    const uint32_t* wr = reinterpret_cast<const uint32_t*>(src);
                    const uint16_t* sr = reinterpret_cast<const uint16_t*>(src + hf.w_row_bytes);
                    const uint16_t* br = reinterpret_cast<const uint16_t*>(src + hf.w_row_bytes + hf.sb_row_bytes);
                    fnx_dequant_mlx_bits_row(wr, sr, br, hf.bits, hf.group_size, hf.sb_is_f16, dst, hd);
                } else {
                    gguf_dequantize_row_to_f32(hf.ggml_type, src, dst, hd);
                }
                if (wscale != 1.0f) {
                    for (size_t d = 0; d < hd; ++d) dst[d] *= wscale;
                }
            }
        } else if (ple_is_mlx_) {
            const MlxPleHeadFile& hf = ple_mlx_heads_[i & 15];
            if (hf.is_mlx) {
                const uint32_t* wr = reinterpret_cast<const uint32_t*>(src);
                const uint16_t* sr = reinterpret_cast<const uint16_t*>(src + hf.w_row_bytes);
                const uint16_t* br = reinterpret_cast<const uint16_t*>(src + hf.w_row_bytes + hf.sb_row_bytes);
                fnx_dequant_mlx_bits_row(wr, sr, br, hf.bits, hf.group_size, hf.sb_is_f16, dst, hd);
            } else {
                gguf_dequantize_row_to_f32(hf.ggml_type, src, dst, hd);
            }
            if (wscale != 1.0f) {
                for (size_t d = 0; d < hd; ++d) dst[d] *= wscale;
            }
        } else {
            gguf_dequantize_row_to_f32(ple_type_, src, dst, hd);
        }
    };
    const int n_deq = total - i0;
    if (n_deq >= 512) {
        const int n_blk = (n_deq + 63) / 64;
        parallel_for_io(n_blk, [&](int bi) {
            const int a = i0 + bi * 64;
            const int b = std::min(total, a + 64);
            for (int i = a; i < b; ++i) deq_one(i);
        });
    } else {
        for (int i = i0; i < total; ++i) deq_one(i);
    }
}

void FlashNextModel::commit_ple_history(int n_commit, const int* tokens, id normw_buf, const int* node_map) {
    if (!ple_on_ || n_commit <= 0) return;
    const int hcd = hc_ * n_embd_;
    float* hist = static_cast<float*>([(id<MTLBuffer>)buf_ple_hist_ contents]);
    id src_buf = (normw_buf != nil) ? normw_buf : buf_ple_normw_;
    const float* normw = static_cast<const float*>([(id<MTLBuffer>)src_buf contents]);
    if (n_commit >= 9 && !node_map) {
        const int t0 = n_commit - 9;
        for (int ch = 0; ch < hcd; ++ch) {
            float* col = hist + static_cast<size_t>(ch) * 9u;
            for (int k = 0; k < 9; ++k) {
                col[k] = normw[static_cast<size_t>(t0 + k) * static_cast<size_t>(hcd) + static_cast<size_t>(ch)];
            }
        }
        ple_prev_[0] = tokens[n_commit - 2];
        ple_prev_[1] = tokens[n_commit - 1];
        return;
    }
    for (int t = 0; t < n_commit; ++t) {
        const int src_t = node_map ? node_map[t] : t;
        const float* nr = normw + static_cast<size_t>(src_t) * static_cast<size_t>(hcd);
        for (int ch = 0; ch < hcd; ++ch) {
            float* col = hist + static_cast<size_t>(ch) * 9u;
            std::memmove(col, col + 1, 8u * sizeof(float));
            col[8] = nr[ch];
        }
        ple_prev_[0] = ple_prev_[1];
        ple_prev_[1] = tokens[t];
    }
}

// =================================================================================================
// Runtime Buffers & RoPE Table
// =================================================================================================
void FlashNextModel::alloc_runtime_buffers() {
    const size_t HCD = static_cast<size_t>(hc_ * n_embd_);
    const size_t CONV = static_cast<size_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_); // 10240
    const size_t ZV = static_cast<size_t>(ssm_v_heads_ * ssm_state_size_);                        // 6144
    const size_t QFULL = static_cast<size_t>(n_head_ * head_dim_ * 2);                            // 12288
    const size_t QOUT = static_cast<size_t>(n_head_ * head_dim_);                                 // 6144
    const size_t KV = static_cast<size_t>(n_head_kv_ * head_dim_);                                // 512

    // Persistent state
    buf_gdn_state_.resize(static_cast<size_t>(n_gdn_));
    buf_gdn_hist_[0].resize(static_cast<size_t>(n_gdn_));
    buf_gdn_hist_[1].resize(static_cast<size_t>(n_gdn_));
    const size_t gdn_elem_b = gdn_bf16_ ? 2u : 4u;
    for (int i = 0; i < n_gdn_; ++i) {
        buf_gdn_state_[i]   = ctx_.alloc_private(128u * static_cast<size_t>(ssm_v_heads_) * 128u * gdn_elem_b);
        buf_gdn_hist_[0][i] = ctx_.alloc_private(CONV * 3u * 4u);
        buf_gdn_hist_[1][i] = ctx_.alloc_private(CONV * 3u * 4u);
    }

    const size_t max_blocks = static_cast<size_t>(max_seq_len_ / 4 + 2);
    buf_qsa_kq_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_vq_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_ksc_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_vsc_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_tail_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_dead_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_pooled_.resize(static_cast<size_t>(n_qsa_));
    for (int i = 0; i < n_qsa_; ++i) {
        buf_qsa_kq_[i]     = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * KV);
        buf_qsa_vq_[i]     = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * KV);
        buf_qsa_ksc_[i]    = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * 4u * 2u);
        buf_qsa_vsc_[i]    = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * 4u * 2u);
        buf_qsa_tail_[i]   = ctx_.alloc_shared(4u * 128u * 4u);
        buf_qsa_dead_[i]   = ctx_.alloc_private(128u * 2u);
        buf_qsa_pooled_[i] = ctx_.alloc_private(max_blocks * 128u * 2u);
    }

    buf_ple_hist_ = ctx_.alloc_shared(9u * HCD * 4u);

    // Per-layer GDN verify fold buffers (~18.9 MB) + QSA tail rollback (~48 KB) + DFlash2 tap capture (400 KB)
    buf_gdn_qkvL_     = ctx_.alloc_private(static_cast<size_t>(n_gdn_) * MAX_WIN * CONV * 4u);
    buf_gdn_alL_      = ctx_.alloc_private(static_cast<size_t>(n_gdn_) * MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
    buf_gdn_beL_      = ctx_.alloc_private(static_cast<size_t>(n_gdn_) * MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
    buf_gdn_zL_       = ctx_.alloc_private(static_cast<size_t>(n_gdn_) * MAX_WIN * ZV * 4u);
    buf_qsa_ikr_save_ = ctx_.alloc_shared(static_cast<size_t>(n_qsa_) * MAX_WIN * 128u * 4u);
    qsa_tail_snap_.assign(static_cast<size_t>(n_qsa_) * 4u * 128u, 0.0f);
    buf_taps_         = ctx_.alloc_shared(MAX_WIN * 5u * static_cast<size_t>(n_embd_) * 4u);
    for (int i = 0; i < 64; ++i) tap_slot_[i] = -1;

    // Per-window scratch
    buf_R_          = ctx_.alloc_shared(MAX_WIN * HCD * 4u);
    buf_xn_         = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_xnh_        = ctx_.alloc_shared(MAX_WIN * HCD * 2u); // zero-init FP16 mirror of xn for zero-barrier MMA gr_down!
    buf_lo_         = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(hc_lr_) * 4u);
    buf_up_         = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_inj_[0]     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(hc_) * 4u);
    buf_inj_[1]     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(hc_) * 4u);
    buf_x_attn_     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_x_ffn_      = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_bo_         = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_qkv_        = ctx_.alloc_private(MAX_WIN * CONV * 4u);
    buf_z_          = ctx_.alloc_private(MAX_WIN * ZV * 4u);
    buf_alpha_      = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
    buf_beta_       = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
    buf_gdn_y_      = ctx_.alloc_private(MAX_WIN * ZV * 4u);
    buf_qfull_      = ctx_.alloc_private(MAX_WIN * QFULL * 4u);
    buf_kcur_       = ctx_.alloc_private(MAX_WIN * KV * 4u);
    buf_vcur_       = ctx_.alloc_private(MAX_WIN * KV * 4u);
    buf_iqr_        = ctx_.alloc_private(MAX_WIN * 512u * 4u);
    buf_ikr_        = ctx_.alloc_private(MAX_WIN * 128u * 4u);
    buf_qcur_       = ctx_.alloc_private(MAX_WIN * QOUT * 4u);
    buf_qidx_       = ctx_.alloc_private(MAX_WIN * 512u * 4u);
    buf_qsa_scores_ = ctx_.alloc_private(MAX_WIN * max_blocks * 4u);
    buf_qsa_ids_    = ctx_.alloc_private(MAX_WIN * 2051u * 4u);
    buf_qsa_part_   = ctx_.alloc_private(MAX_WIN * 33u * static_cast<size_t>(n_head_) * (static_cast<size_t>(head_dim_) + 2u) * 4u);
    buf_qsa_y_      = ctx_.alloc_private(MAX_WIN * QOUT * 4u);
    buf_rt_logits_  = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_expert_) * 4u);
    buf_rt_ids_     = ctx_.alloc_shared(MAX_WIN * static_cast<size_t>(topk_) * 4u);
    buf_rt_wts_     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * 4u);
    buf_moe_plan_   = ctx_.alloc_shared(768u * 4u);
    if (is_mlx_safetensors_) {
        buf_g4_moe_plan_ = ctx_.alloc_private(static_cast<size_t>(FNX_G4_PLAN_UINTS) * 4u);
        buf_dummy_f32_   = ctx_.alloc_shared(64u);
        if (mlx_ssd_moe_) {
            buf_mlx_rids_local_ = ctx_.alloc_shared(static_cast<size_t>(MAX_PF) * static_cast<size_t>(topk_) * 4u);
        }
    }
    buf_moe_h_      = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * static_cast<size_t>(n_ff_) * 4u);
    buf_moe_ye_     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * static_cast<size_t>(n_embd_) * 4u);
    buf_sh_gate_    = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_ff_) * 4u);
    buf_sh_up_      = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_ff_) * 4u);
    buf_sh_h_       = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_ff_) * 4u);
    buf_sh_y_       = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_sh_sg_      = ctx_.alloc_private(MAX_WIN * 4u);
    buf_ple_emb_    = ctx_.alloc_shared(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_ple_pkey_   = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_ple_pval_   = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_ple_kn_     = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_ple_qn_     = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_ple_gated_  = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_ple_normw_  = ctx_.alloc_shared(MAX_WIN * HCD * 4u);
    buf_logits_     = ctx_.alloc_shared(MAX_WIN * static_cast<size_t>(vocab_size_) * 4u);
    buf_argmax_v_   = ctx_.alloc_private(MAX_WIN * 128u * 4u);
    buf_argmax_i_   = ctx_.alloc_private(MAX_WIN * 128u * 4u);
    buf_argmax_out_ = ctx_.alloc_shared(MAX_WIN * 4u);
}

void FlashNextModel::build_rope_table() {
    const int half_rot = rope_dim_ / 2; // 32
    std::vector<float> cs(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(half_rot) * 2u);
    std::vector<double> inv_freq(static_cast<size_t>(half_rot));
    for (int p = 0; p < half_rot; ++p) {
        inv_freq[static_cast<size_t>(p)] = std::pow(rope_freq_base_, -2.0 * static_cast<double>(p) / static_cast<double>(rope_dim_));
    }
    for (int pos = 0; pos < max_seq_len_; ++pos) {
        for (int p = 0; p < half_rot; ++p) {
            const double ang = static_cast<double>(pos) * inv_freq[static_cast<size_t>(p)];
            const size_t idx = (static_cast<size_t>(pos) * static_cast<size_t>(half_rot) + static_cast<size_t>(p)) * 2u;
            cs[idx]     = static_cast<float>(std::cos(ang));
            cs[idx + 1] = static_cast<float>(std::sin(ang));
        }
    }
    buf_rope_cs_ = ctx_.alloc_shared_copy(cs.data(), cs.size() * sizeof(float));
}

void FlashNextModel::reset() {
    pos_ = 0;
    gdn_hp_ = 0;
    cur_inj_ = 0;
    pend_fold_n_ = 0;
    pend_fold_map_ = 0x76543210u;
    pend_qsa_n_ = 0;
    pend_qsa_old_pos_ = 0;
    pend_qsa_map_ = 0x76543210u;
    df2_cal_scale_ = 1.00;
    last_pred_eacc_ = 0.0;
    df2_pend_taps_ = 0;
    df2_pend_pos0_ = 0;
    token_history_.clear();
    pld_cursor_ = -1;
    suffix_cache_.begin_turn();
    if (df2_) df2_->floor = 0;
    if (mtp_loaded_ && mtp_) {
        mtp_->kv_pos = 0;
        mtp_->pend_n = 0;
        mtp_->pend_pos0 = 0;
        std::memset([(id<MTLBuffer>)mtp_->buf_pending_h contents], 0,
                    static_cast<size_t>(hc_ * n_embd_) * sizeof(float));
        std::memset([(id<MTLBuffer>)mtp_->qsa_tail contents], 0, 4u * 128u * sizeof(float));
        std::memset([(id<MTLBuffer>)mtp_->qsa_dead contents], 0, 128u * 2u);
    }
    ple_prev_[0] = -1;
    ple_prev_[1] = -1;
    std::memset([(id<MTLBuffer>)buf_ple_hist_ contents], 0, 9u * static_cast<size_t>(hc_ * n_embd_) * 4u);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int i = 0; i < n_gdn_; ++i) {
            [blit fillBuffer:(id<MTLBuffer>)buf_gdn_state_[i]   range:NSMakeRange(0, [(id<MTLBuffer>)buf_gdn_state_[i] length]) value:0];
            [blit fillBuffer:(id<MTLBuffer>)buf_gdn_hist_[0][i] range:NSMakeRange(0, [(id<MTLBuffer>)buf_gdn_hist_[0][i] length]) value:0];
            [blit fillBuffer:(id<MTLBuffer>)buf_gdn_hist_[1][i] range:NSMakeRange(0, [(id<MTLBuffer>)buf_gdn_hist_[1][i] length]) value:0];
        }
        for (int i = 0; i < n_qsa_; ++i) {
            [blit fillBuffer:(id<MTLBuffer>)buf_qsa_tail_[i] range:NSMakeRange(0, [(id<MTLBuffer>)buf_qsa_tail_[i] length]) value:0];
            [blit fillBuffer:(id<MTLBuffer>)buf_qsa_dead_[i] range:NSMakeRange(0, [(id<MTLBuffer>)buf_qsa_dead_[i] length]) value:0];
        }
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "fnx_reset");
    }
}

// =================================================================================================
// Streaming Arena Expert Fault-In (12-thread concurrent NVMe pread across gate, up, down)
// =================================================================================================
std::vector<FlashNextModel::ReadTask> FlashNextModel::plan_layer_experts_resident(int layer, const int* plan_host) {
    std::vector<ReadTask> tasks;
    const int ng = plan_host[P_NG];
    if (ng <= 0) return tasks;

    const LayerWeights& lw = layers_[static_cast<size_t>(layer)];
    ArenaClass& cls = arena_classes_[static_cast<size_t>(lw.arena_cls)];
    uint32_t* smap = static_cast<uint32_t*>([(id<MTLBuffer>)buf_smap_ contents]) + layer * n_expert_;
    ++arena_tick_;

    // Track active experts in this layer so we never evict one we need right now
    bool pinned[512] = {};
    std::vector<int> misses;
    misses.reserve(static_cast<size_t>(ng));
    for (int g = 0; g < ng; ++g) {
        const int ex = plan_host[P_GEXP + g];
        if (ex < 0 || ex >= n_expert_) continue;
        pinned[ex] = true;
        const int32_t si = expert_slot_[static_cast<size_t>(layer * n_expert_ + ex)];
        if (si >= 0) {
            cls.slots[static_cast<size_t>(si)].last_use = arena_tick_;
            cls.slots[static_cast<size_t>(si)].freq = std::min<uint32_t>(cls.slots[static_cast<size_t>(si)].freq + 1u, 15u);
            ++stream_hits_;
        } else {
            misses.push_back(ex);
            ++stream_misses_;
        }
    }
    if (misses.empty()) return tasks;

    // Assign Clock-LFU victim slots for all missed experts
    tasks.reserve(misses.size() * 3u);
    const size_t nslots = cls.slots.size();

    for (int ex : misses) {
        int victim = -1;
        for (size_t probe = 0; probe < nslots * 4u; ++probe) {
            const uint32_t idx = cls.clock_hand;
            cls.clock_hand = (idx + 1u) % static_cast<uint32_t>(nslots);
            ArenaSlot& s = cls.slots[idx];
            if (s.layer == layer && s.expert >= 0 && pinned[s.expert]) continue;
            if (s.layer < 0) { victim = static_cast<int>(idx); break; }
            if (s.freq == 0) { victim = static_cast<int>(idx); break; }
            --s.freq;
        }
        if (victim < 0) {
            for (size_t i = 0; i < nslots; ++i) {
                if (!(cls.slots[i].layer == layer && cls.slots[i].expert >= 0 && pinned[cls.slots[i].expert])) {
                    victim = static_cast<int>(i);
                    break;
                }
            }
        }
        ArenaSlot& vs = cls.slots[static_cast<size_t>(victim)];
        if (vs.layer >= 0 && vs.expert >= 0) {
            expert_slot_[static_cast<size_t>(vs.layer * n_expert_ + vs.expert)] = -1;
        }
        vs.layer = layer;
        vs.expert = ex;
        vs.last_use = arena_tick_;
        vs.freq = 1;
        expert_slot_[static_cast<size_t>(layer * n_expert_ + ex)] = victim;
        smap[ex] = vs.smap_val;

        const uint64_t e64 = static_cast<uint64_t>(ex);
        tasks.push_back({vs.ptr + lw.exp_gate_rel, lw.exp_gate_file_off + e64 * lw.exp_gu_stride, static_cast<size_t>(lw.exp_gu_stride)});
        tasks.push_back({vs.ptr + lw.exp_up_rel,   lw.exp_up_file_off   + e64 * lw.exp_gu_stride, static_cast<size_t>(lw.exp_gu_stride)});
        tasks.push_back({vs.ptr + lw.exp_down_rel, lw.exp_down_file_off + e64 * lw.exp_dn_stride, static_cast<size_t>(lw.exp_dn_stride)});
    }
    return tasks;
}

void FlashNextModel::fault_in_layer_experts(const std::vector<ReadTask>& tasks) {
    if (tasks.empty()) return;
    // Fire ALL gate/up/down reads concurrently across 12 NVMe threads (high queue depth -> 5-6 GB/s!)
    parallel_for_io(static_cast<int>(tasks.size()), [&](int ti) {
        const ReadTask& rt = tasks[static_cast<size_t>(ti)];
        (void)pread_all(shard0_fd_, rt.dst, rt.len, rt.off);
    });
}

void FlashNextModel::ensure_layer_experts_resident(int layer, const int* plan_host) {
    auto tasks = plan_layer_experts_resident(layer, plan_host);
    fault_in_layer_experts(tasks);
}

// =================================================================================================
// GPU Encoding Helpers
// =================================================================================================
static uint32_t gemv_batched_rows_per_tg(uint32_t ggml_type) {
    switch (static_cast<GgmlType>(ggml_type)) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::Q2_0:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
            return 16u; // UNIT=16 -> LPR=16, RG=2, SG=8 -> 16 rows/TG
        default:
            return 32u; // UNIT=32 -> LPR=8, RG=4, SG=8 -> 32 rows/TG
    }
}

void FlashNextModel::dequant_tensor_row(const TensorRef& t, uint32_t row, float* out_f32) const {
    const uint8_t* w_base = static_cast<const uint8_t*>([(id<MTLBuffer>)t.buf contents]) + t.offset;
    if (t.is_mlx()) {
        const uint8_t* s_base = static_cast<const uint8_t*>([(id<MTLBuffer>)t.scales_buf contents]) + t.scales_off;
        const uint8_t* b_base = static_cast<const uint8_t*>([(id<MTLBuffer>)t.biases_buf contents]) + t.biases_off;
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(w_base + static_cast<uint64_t>(row) * t.row_bytes);
        const uint16_t* sr = reinterpret_cast<const uint16_t*>(s_base + static_cast<uint64_t>(row) * t.sb_row_bytes);
        const uint16_t* br = reinterpret_cast<const uint16_t*>(b_base + static_cast<uint64_t>(row) * t.sb_row_bytes);
        fnx_dequant_mlx_bits_row(wr, sr, br, t.mlx_bits, t.mlx_group, t.mlx_sb_f16, out_f32, t.cols);
    } else {
        gguf_dequantize_row_to_f32(t.ggml_type, w_base + static_cast<uint64_t>(row) * t.row_bytes, out_f32, t.cols);
    }
}

void FlashNextModel::encode_gemv(id enc_id, const TensorRef& w, id x_buf, uint64_t x_off,
                                 id y_buf, uint64_t y_off, int ntok, bool use_nr1) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    if (w.is_mlx()) {
        const char* suf = fnx_mlx_suffix(w.mlx_bits);
        std::string fn;
        uint32_t rows_per_tg = 32u;
        NSUInteger tg_threads = 256;
        if (ntok == 1) {
            if (use_nr1 || w.rows <= 512u) {
                fn = std::string("g4_mlx_gemv1_nr1_") + suf;
                rows_per_tg = 4u;
                tg_threads  = 128;
            } else if (w.rows <= 8192u) {
                fn = std::string("g4_mlx_gemv1_s_") + suf;
                rows_per_tg = 8u;
                tg_threads  = 128;
            } else {
                fn = std::string("g4_mlx_gemv1_") + suf;
                rows_per_tg = 32u;
                tg_threads  = 256;
            }
        } else {
            const bool has_m_spec = (ntok >= 2 && ntok <= 4) &&
                                    (w.mlx_bits == 4u || w.mlx_bits == 6u || w.mlx_bits == 8u);
            if (has_m_spec && (use_nr1 || w.rows <= 512u)) {
                fn = "g4_mlx_gemv_s" + std::to_string(ntok) + "_" + suf;
                rows_per_tg = 4u;
                tg_threads  = 128;
            } else if (has_m_spec) {
                fn = "g4_mlx_gemv" + std::to_string(ntok) + "_" + suf;
                rows_per_tg = 16u;
                tg_threads  = 256;
            } else {
                fn = std::string("g4_mlx_gemv_") + suf;
                rows_per_tg = 16u;
                tg_threads  = 256;
            }
        }
        FnxG4MlxArgs ma{w.cols, w.rows, w.row_bytes / 4u, w.sb_row_bytes / 2u,
                        static_cast<uint32_t>(ntok), fnx_mlx_group_shift(w.mlx_group), w.mlx_sb_f16, 0u};
        [enc setComputePipelineState:ctx_.pipeline("gemma4", fn)];
        [enc setBuffer:(id<MTLBuffer>)w.buf        offset:static_cast<NSUInteger>(w.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:static_cast<NSUInteger>(w.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:static_cast<NSUInteger>(w.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf        offset:static_cast<NSUInteger>(x_off)        atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf        offset:static_cast<NSUInteger>(y_off)        atIndex:4];
        [enc setBytes:&ma length:sizeof(ma) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + rows_per_tg - 1u) / rows_per_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        return;
    }
    const char* suf = gemv_kernel_suffix(w.ggml_type);
    std::string fn;
    uint32_t rows_per_tg = 8u;
    NSUInteger tg_threads = 128;
    if (ntok == 1) {
        fn = std::string(use_nr1 ? "fnx_gemv1_" : "fnx_gemv_") + suf;
        rows_per_tg = use_nr1 ? 4u : gemv_batched_rows_per_tg(w.ggml_type);
        tg_threads = use_nr1 ? 128 : 256;
    } else {
        // Hardware simdgroup_half8x8 MMA for batched decode:
        // - Q8_0 / Q6_K dense projections (Qwen4-35B-A3B): coalesced fnx_gemv2..4 wins at M=2..4 (~300 GB/s!),
        //   coalesced BK=64 MMA8 wins at M=5..8 (rows>=512)!
        // - LUT/IQ dense projections (Flash-Next IQ3_S/IQ4_XS): MMA8 kicks in at M=6..8 (rows>=2048) to eliminate spill.
        const bool fast_mma_q = (w.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0) ||
                                 w.ggml_type == static_cast<uint32_t>(GgmlType::Q6_K));
        if (((fast_mma_q && ntok >= 5 && ntok <= 8 && w.rows >= 512u) ||
             (ntok >= 6 && ntok <= 8 && w.rows >= 2048u)) &&
            (w.cols & 31u) == 0u) {
            fn = std::string("fnx_gemv_mma8_") + suf;
            rows_per_tg = 32u;
            tg_threads = 128;
        } else {
            fn = "fnx_gemv" + std::to_string(ntok) + "_" + suf;
            rows_per_tg = gemv_batched_rows_per_tg(w.ggml_type);
            tg_threads = 256;
        }
    }
    id<MTLComputePipelineState> pso = ctx_.pipeline("flashnext", fn);

    FnxGemvArgs a{
        w.cols, w.rows, w.row_bytes,
        w.cols, w.rows, static_cast<uint32_t>(ntok),
        static_cast<uint32_t>(hc_), rms_eps_
    };
    [enc setComputePipelineState:pso];
    [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + rows_per_tg - 1u) / rows_per_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
}

static bool m4_dec16_supported(uint32_t ggml_type) {
    return linear_ggml_suffix(ggml_type) != nullptr;
}

void FlashNextModel::encode_gemm_pf(id enc_id, const TensorRef& w, id x_buf, uint64_t x_off,
                                    id y_buf, uint64_t y_off, int ntok, id xh_ready_buf, bool out_f16) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    auto pick_mpp = [&](const char*& mpp_fn, uint32_t& tm, uint32_t& tn) {
        if (out_f16) {
            if (ntok <= 64) { mpp_fn = "fnx_mpp_32_64_4_f16"; tm = 32u; tn = 64u; }
            else if (ctx_.is_apple10_m5() && ntok >= 128 && w.rows >= 256u) {
                mpp_fn = "fnx_mpp_128_64_4_f16"; tm = 128u; tn = 64u;
            } else { mpp_fn = "fnx_mpp_64_64_4_f16"; tm = 64u; tn = 64u; }
            return;
        }
        mpp_fn = "fnx_mpp_64_64_4"; tm = 64u; tn = 64u;
        if (ntok <= 64) {
            if (w.rows <= 1024u) { mpp_fn = "fnx_mpp_16_32_4"; tm = 16u; tn = 32u; }
            else { mpp_fn = "fnx_mpp_32_64_4"; tm = 32u; tn = 64u; }
        } else if (w.rows <= 64u) {
            mpp_fn = "fnx_mpp_16_32_4"; tm = 16u; tn = 32u;
        } else if (ctx_.is_apple10_m5() && ntok >= 256 && w.rows >= 256u) {
            // M5 Max 40-core NAX: 128x64 cuts activation & weight reads in half on gr_down/router/shexp/qkv/o!
            mpp_fn = "fnx_mpp_128_64_4"; tm = 128u; tn = 64u;
        } else if (ctx_.is_apple10_m5() && ntok >= 128 && w.rows >= 2048u) {
            mpp_fn = "fnx_mpp_128_64_4"; tm = 128u; tn = 64u;
        } else if (ntok <= 128 && w.rows <= 1024u) {
            mpp_fn = "fnx_mpp_32_32_4"; tm = 32u; tn = 32u;
        } else if (w.rows <= 512u) {
            mpp_fn = ctx_.is_apple10_m5() ? "fnx_mpp_64_64_4" : "fnx_mpp_64_32_4";
            tm = 64u; tn = ctx_.is_apple10_m5() ? 64u : 32u;
        }
    };
    if (w.is_mlx()) {
        if (!m4_loaded_ || ntok < 16 || (w.rows <= 8u && (w.cols & 15u) != 0u)) {
            for (int off = 0; off < ntok; off += MAX_WIN) {
                const int take = std::min(MAX_WIN, ntok - off);
                encode_gemv(enc_id, w, x_buf, x_off + static_cast<uint64_t>(off) * w.cols * 4ull,
                            y_buf, y_off + static_cast<uint64_t>(off) * w.rows * 4ull, take);
            }
            return;
        }
        id xh_use = xh_ready_buf;
        if (xh_use == nil) {
            const uint32_t n_elems = static_cast<uint32_t>(ntok) * w.cols;
            [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_act_f16")];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.xh offset:0 atIndex:1];
            [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
            const uint32_t n4 = (n_elems + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            xh_use = pf_.xh;
        }
        // Single-dispatch skinny-N MLX GEMM (e.g. shexp_gate_inp [1, H]): 256 TGs in 1 launch vs 128 serial 1-TG GEMVs!
        if (w.rows <= 8u) {
            FnxG4MlxArgs ma_sk{w.cols, w.rows, w.row_bytes / 4u, w.sb_row_bytes / 2u,
                               static_cast<uint32_t>(ntok), fnx_mlx_group_shift(w.mlx_group), w.mlx_sb_f16, 0u};
            const std::string sk_fn = std::string("g4_mlx_gemm_skinny4_f16_") + fnx_mlx_suffix(w.mlx_bits);
            [enc setComputePipelineState:ctx_.pipeline("gemma4", sk_fn)];
            [enc setBuffer:(id<MTLBuffer>)w.buf        offset:static_cast<NSUInteger>(w.offset)     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:static_cast<NSUInteger>(w.scales_off) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:static_cast<NSUInteger>(w.biases_off) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)xh_use       offset:0                                     atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)y_buf        offset:static_cast<NSUInteger>(y_off)        atIndex:4];
            [enc setBytes:&ma_sk length:sizeof(ma_sk) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((ntok + 3) / 4),
                                                  static_cast<NSUInteger>(w.rows), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const std::string dq_fn = std::string("g4_mlx_dq_f16_") + fnx_mlx_suffix(w.mlx_bits);
        FnxG4MlxArgs ma_dq{w.cols, w.rows, w.row_bytes / 4u, w.sb_row_bytes / 2u,
                           static_cast<uint32_t>(ntok), fnx_mlx_group_shift(w.mlx_group), w.mlx_sb_f16, 0u};
        const uint32_t tot_u16 = (w.rows * w.cols) >> 4;
        [enc setComputePipelineState:ctx_.pipeline("gemma4", dq_fn)];
        [enc setBuffer:(id<MTLBuffer>)w.buf        offset:static_cast<NSUInteger>(w.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:static_cast<NSUInteger>(w.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:static_cast<NSUInteger>(w.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)pf_.wh       offset:0                                     atIndex:3];
        [enc setBytes:&ma_dq length:sizeof(ma_dq) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((tot_u16 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const char* mpp_fn = "fnx_mpp_64_64_4";
        uint32_t tm = 64u, tn = 64u, sg = 4u;
        pick_mpp(mpp_fn, tm, tn);
        const uint32_t gx = (w.rows + tn - 1u) / tn;
        const uint32_t gy = (static_cast<uint32_t>(ntok) + tm - 1u) / tm;
        const uint32_t m_pad = gy * tm;
        const uint64_t out_eb = out_f16 ? 2ull : 4ull;
        const bool can_pad_m = (m_pad > static_cast<uint32_t>(ntok)) && (y_off == 0ull) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.cols) * 2ull <=
                                static_cast<uint64_t>([(id<MTLBuffer>)xh_use length])) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.rows) * out_eb <=
                                static_cast<uint64_t>([(id<MTLBuffer>)y_buf length]));
        const int32_t eff_m = can_pad_m ? static_cast<int32_t>(m_pad) : ntok;
        const uint64_t wh_bytes = static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols) * 2ull;
        const int32_t swap_xy = ctx_.is_apple10_m5()
            ? ((wh_bytes >= (32ull << 20) && gx >= 8u && gy >= 8u) ? 2 : 0)
            : ((gy >= 2u && gx >= 4u) ? 1 : 0);
        struct { int32_t M, N, K, pad; } ma{eff_m, static_cast<int32_t>(w.rows), static_cast<int32_t>(w.cols), swap_xy};
        [enc setComputePipelineState:ctx_.pipeline("fnx_m4", mpp_fn)];
        [enc setBuffer:(id<MTLBuffer>)xh_use offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf  offset:static_cast<NSUInteger>(y_off) atIndex:2];
        [enc setBytes:&ma length:sizeof(ma) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(swap_xy == 1 ? gy : gx, swap_xy == 1 ? gx : gy, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(sg * 32u), 1, 1)];
        return;
    }
    FnxGemvArgs a{
        w.cols, w.rows, w.row_bytes,
        w.cols, w.rows, static_cast<uint32_t>(ntok),
        static_cast<uint32_t>(hc_), rms_eps_
    };
    // Direct skinny-N BF16 path (hc_inject [4], shexp_gate_inp [1], ssm_alpha/beta [48], idx_k_proj [128] @ M<=64):
    // avoids 1-TG GPU starvation and eliminates act_f16 + dq_f16 + MPP launch overhead!
    if (w.ggml_type == static_cast<uint32_t>(GgmlType::BF16) &&
        (w.rows <= 64u || (w.rows <= 128u && ntok <= 64)) &&
        w.row_bytes == w.cols * 2u && (w.cols & 7u) == 0u &&
        (w.offset & 1ull) == 0ull && (x_off & 15ull) == 0ull) {
        const uint32_t t4 = (static_cast<uint32_t>(ntok) + 3u) / 4u;
        const bool use_mt1 = (w.rows * t4 < 32u);
        id<MTLComputePipelineState> p_sk = ctx_.pipeline("flashnext", use_mt1 ? "fnx_gemm_skinny1_bf16" : "fnx_gemm_skinny4_bf16");
        [enc setComputePipelineState:p_sk];
        [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(w.rows),
                                              static_cast<NSUInteger>(use_mt1 ? static_cast<uint32_t>(ntok) : t4), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    if (m4_loaded_ && ntok >= 16) {
        id xh_use = xh_ready_buf;
        if (xh_use == nil) {
            const uint32_t n_elems = static_cast<uint32_t>(ntok) * w.cols;
            id<MTLComputePipelineState> p_act = ctx_.pipeline("flashnext", "fnx_act_f16");
            [enc setComputePipelineState:p_act];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.xh offset:0 atIndex:1];
            [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
            const uint32_t n4 = (n_elems + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            xh_use = pf_.xh;
        }
        // Dequantize W -> pf_.wh (FP16) at 300+ GB/s, then run Apple Metal 4 MPP matmul2d!
        if (w.ggml_type == static_cast<uint32_t>(GgmlType::BF16) &&
            w.row_bytes == w.cols * 2u && ((w.rows * w.cols) & 7u) == 0u && (w.offset & 1ull) == 0ull) {
            const uint32_t n8 = (w.rows * w.cols) / 8u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_bf16_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n8 length:sizeof(n8) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n8 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (w.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0) &&
                   (w.cols & 31u) == 0u && w.row_bytes == (w.cols / 32u) * 34u && (w.offset & 1ull) == 0ull) {
            const uint32_t n4 = (w.rows * w.cols) / 4u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_q8_0_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (w.ggml_type == static_cast<uint32_t>(GgmlType::Q4_K) &&
                   (w.cols & 255u) == 0u && w.row_bytes == (w.cols / 256u) * 144u && (w.offset & 3ull) == 0ull) {
            const uint32_t n_th = ((w.rows * w.cols) / 256u) * 8u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_q4_k_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n_th length:sizeof(n_th) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_th + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (w.ggml_type == static_cast<uint32_t>(GgmlType::Q5_K) &&
                   (w.cols & 255u) == 0u && w.row_bytes == (w.cols / 256u) * 176u && (w.offset & 3ull) == 0ull) {
            const uint32_t n_th = ((w.rows * w.cols) / 256u) * 8u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_q5_k_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n_th length:sizeof(n_th) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_th + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (w.ggml_type == static_cast<uint32_t>(GgmlType::Q6_K) &&
                   (w.cols & 255u) == 0u && w.row_bytes == (w.cols / 256u) * 210u && (w.offset & 1ull) == 0ull) {
            const uint32_t n_th = ((w.rows * w.cols) / 256u) * 16u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_q6_k_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n_th length:sizeof(n_th) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_th + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const std::string dq_fn = std::string("fnx_dq_f16_") + gemv_kernel_suffix(w.ggml_type);
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", dq_fn);
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((w.rows + 7u) / 8u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        const char* mpp_fn = "fnx_mpp_64_64_4";
        uint32_t tm = 64u, tn = 64u, sg = 4u;
        pick_mpp(mpp_fn, tm, tn);
        // Swap tg.x/tg.y on Apple7-9; use 4-N-tile SLC swizzle (pad=2) on Apple10 for large Wh!
        const uint32_t gx = (w.rows + tn - 1u) / tn;
        const uint32_t gy = (static_cast<uint32_t>(ntok) + tm - 1u) / tm;
        const uint32_t m_pad = gy * tm;
        const uint64_t out_eb = out_f16 ? 2ull : 4ull;
        const bool can_pad_m = (m_pad > static_cast<uint32_t>(ntok)) && (y_off == 0ull) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.cols) * 2ull <=
                                static_cast<uint64_t>([(id<MTLBuffer>)xh_use length])) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.rows) * out_eb <=
                                static_cast<uint64_t>([(id<MTLBuffer>)y_buf length]));
        const int32_t eff_m = can_pad_m ? static_cast<int32_t>(m_pad) : ntok;
        const uint64_t wh_bytes = static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols) * 2ull;
        const int32_t swap_xy = ctx_.is_apple10_m5()
            ? ((wh_bytes >= (32ull << 20) && gx >= 8u && gy >= 8u) ? 2 : 0)
            : ((gy >= 2u && gx >= 4u) ? 1 : 0);
        struct { int32_t M, N, K, pad; } ma{eff_m, static_cast<int32_t>(w.rows), static_cast<int32_t>(w.cols), swap_xy};
        id<MTLComputePipelineState> p_mm = ctx_.pipeline("fnx_m4", mpp_fn);
        [enc setComputePipelineState:p_mm];
        [enc setBuffer:(id<MTLBuffer>)xh_use offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
        [enc setBytes:&ma length:sizeof(ma) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(swap_xy == 1 ? gy : gx, swap_xy == 1 ? gx : gy, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(sg * 32u), 1, 1)];
        return;
    }

    const std::string fn = std::string("fnx_gemm_pf_") + gemv_kernel_suffix(w.ggml_type);
    id<MTLComputePipelineState> pso = ctx_.pipeline("flashnext", fn);
    [enc setComputePipelineState:pso];
    [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 31u) / 32u, (static_cast<uint32_t>(ntok) + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

bool FlashNextModel::encode_gr_read_pf(id enc_id, const TensorRef& norm, const TensorRef& down,
                                       const TensorRef& up, const TensorRef* inj_w,
                                       bool apply_prev, id out_buf, int ntok, bool has_inj,
                                       id out_f16_buf, bool skip_f32_out) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const bool fast_inj4_bf16 = has_inj && inj_w != nullptr && (hc_ == 4) &&
        (inj_w->ggml_type == static_cast<uint32_t>(GgmlType::BF16)) &&
        (inj_w->rows == 4u) && (inj_w->row_bytes == inj_w->cols * 2u) &&
        ((inj_w->cols & 7u) == 0u) && ((inj_w->offset & 15ull) == 0ull);
    const bool fast_inj4_q8 = has_inj && inj_w != nullptr && (hc_ == 4) &&
        (inj_w->ggml_type == static_cast<uint32_t>(GgmlType::Q8_0)) &&
        (inj_w->rows == 4u) && ((inj_w->cols & 31u) == 0u) &&
        (inj_w->row_bytes == (inj_w->cols / 32u) * 34u) && ((inj_w->offset & 1ull) == 0ull);
    const bool fast_inj4_mlx = has_inj && inj_w != nullptr && (hc_ == 4) &&
        inj_w->is_mlx() && (inj_w->rows == 4u) && ((inj_w->cols & 31u) == 0u);
    const bool fast_inj4 = fast_inj4_bf16 || fast_inj4_q8 || fast_inj4_mlx;
    const bool use_xnh_only = m4_loaded_ && ntok >= 16 && ((n_embd_ & 3) == 0) &&
                              (down.rows > 128u) && (!has_inj || inj_w == nullptr || fast_inj4);
    FnxGrArgs a{
        static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), static_cast<uint32_t>(hc_lr_),
        static_cast<uint32_t>(ntok), apply_prev ? 1u : 0u, rms_eps_, has_inj ? 1u : 0u,
        use_xnh_only ? 1u : 0u
    };

    // 1. gr_norm across all ntok tokens (writes FP16 pf_.xnh; skips 20MB FP32 pf_.xn write when use_xnh_only!)
    id<MTLComputePipelineState> p_gn = ctx_.pipeline("flashnext", "fnx_gr_norm");
    [enc setComputePipelineState:p_gn];
    [enc setBuffer:(id<MTLBuffer>)pf_.R offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)pf_.bo offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)pf_.inj[cur_inj_] offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)norm.buf offset:static_cast<NSUInteger>(norm.offset) atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)pf_.xn offset:0 atIndex:4];
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)pf_.xnh offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 2. gr_down + fused SiLU(/hc) -> FP16 pf_.xh + fused 4-row FP16-input hc_inject!
    encode_gemm_pf(enc, down, pf_.xn, 0, pf_.lo, 0, ntok, pf_.xnh);
    const bool fast_up_f16 = m4_loaded_ && ntok >= 16 && (up.rows > 128u);
    {
        const uint32_t tot = static_cast<uint32_t>(ntok * hc_lr_);
        if (fast_up_f16) {
            id<MTLComputePipelineState> p_sl = ctx_.pipeline("flashnext", "fnx_gr_silu_f16_pf");
            [enc setComputePipelineState:p_sl];
            [enc setBuffer:(id<MTLBuffer>)pf_.lo offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.xh offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            id<MTLComputePipelineState> p_sl = ctx_.pipeline("flashnext", "fnx_gr_silu_pf");
            [enc setComputePipelineState:p_sl];
            [enc setBuffer:(id<MTLBuffer>)pf_.lo offset:0 atIndex:0];
            [enc setBytes:&a length:sizeof(a) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    if (has_inj && inj_w) {
        if (fast_inj4_mlx) {
            FnxG4MlxArgs ma{
                inj_w->cols, 4u, inj_w->row_bytes / 4u, inj_w->sb_row_bytes / 2u,
                static_cast<uint32_t>(ntok), fnx_mlx_group_shift(inj_w->mlx_group),
                inj_w->mlx_sb_f16, 0u
            };
            const std::string fn = std::string("g4_mlx_gr_inject4_f16_") + fnx_mlx_suffix(inj_w->mlx_bits);
            [enc setComputePipelineState:ctx_.pipeline("gemma4", fn)];
            [enc setBuffer:(id<MTLBuffer>)inj_w->buf        offset:static_cast<NSUInteger>(inj_w->offset)     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)inj_w->scales_buf offset:static_cast<NSUInteger>(inj_w->scales_off) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)inj_w->biases_buf offset:static_cast<NSUInteger>(inj_w->biases_off) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)pf_.xnh           offset:0                                          atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)pf_.inj[1 - cur_inj_] offset:0                                      atIndex:4];
            [enc setBytes:&ma length:sizeof(ma) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((ntok + 3) / 4), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (fast_inj4) {
            FnxGemvArgs ia{
                inj_w->cols, inj_w->rows, inj_w->row_bytes,
                inj_w->cols, inj_w->rows, static_cast<uint32_t>(ntok),
                static_cast<uint32_t>(hc_), rms_eps_
            };
            id<MTLComputePipelineState> p_in = ctx_.pipeline("flashnext",
                fast_inj4_q8 ? "fnx_gr_inject4_f16_q8" : "fnx_gr_inject4_f16_bf16");
            [enc setComputePipelineState:p_in];
            [enc setBuffer:(id<MTLBuffer>)inj_w->buf offset:static_cast<NSUInteger>(inj_w->offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.xnh offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)pf_.inj[1 - cur_inj_] offset:0 atIndex:2];
            [enc setBytes:&ia length:sizeof(ia) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((ntok + 3) / 4), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_gemm_pf(enc, *inj_w, pf_.xn, 0, pf_.inj[1 - cur_inj_], 0, ntok, pf_.xnh);
        }
    }

    // 3. gr_up via MPP GEMM (reusing pf_.xh directly!) + vectorized FP16-input/output stream mix
    const bool up_f16_out = use_xnh_only && fast_up_f16;
    encode_gemm_pf(enc, up, pf_.lo, 0, pf_.up, 0, ntok, fast_up_f16 ? pf_.xh : nil, up_f16_out);
    bool wrote_f16 = false;
    if (up_f16_out) {
        FnxGrArgs ma = a;
        ma.pad = (skip_f32_out && out_f16_buf != nil ? 1u : 0u) | (out_f16_buf != nil ? 2u : 0u);
        id<MTLComputePipelineState> p_mx = ctx_.pipeline("flashnext", "fnx_gr_mix_pf_hh");
        [enc setComputePipelineState:p_mx];
        [enc setBuffer:(id<MTLBuffer>)pf_.xnh offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.up  offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:2];
        [enc setBytes:&ma length:sizeof(ma) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)(out_f16_buf != nil ? out_f16_buf : out_buf) offset:0 atIndex:4];
        const uint32_t n4 = static_cast<uint32_t>(n_embd_ >> 2);
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, static_cast<NSUInteger>(ntok), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        wrote_f16 = (out_f16_buf != nil);
    } else if (use_xnh_only) {
        id<MTLComputePipelineState> p_mx = ctx_.pipeline("flashnext", "fnx_gr_mix_pf_h");
        [enc setComputePipelineState:p_mx];
        [enc setBuffer:(id<MTLBuffer>)pf_.xnh offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.up offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        const uint32_t n4 = static_cast<uint32_t>(n_embd_ >> 2);
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, static_cast<NSUInteger>(ntok), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        id<MTLComputePipelineState> p_mx = ctx_.pipeline("flashnext", "fnx_gr_mix_pf");
        [enc setComputePipelineState:p_mx];
        [enc setBuffer:(id<MTLBuffer>)pf_.xn offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.up offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(n_embd_) + 255u) / 256u, static_cast<NSUInteger>(ntok), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (has_inj) cur_inj_ = 1 - cur_inj_;
    return wrote_f16;
}

void FlashNextModel::alloc_prefill_scratch(int need_ntok) {
    int target_cap = 32;
    if (need_ntok <= 2048) {
        while (target_cap < need_ntok && target_cap < 2048) target_cap <<= 1;
    } else {
        target_cap = ((need_ntok + 511) / 512) * 512;
    }
    if (target_cap > MAX_PF) target_cap = MAX_PF;
    if (pf_.cap >= target_cap) return;

    const size_t CAP   = static_cast<size_t>(target_cap);
    const size_t HCD   = static_cast<size_t>(hc_ * n_embd_);
    const size_t CONV  = static_cast<size_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_);
    const size_t ZV    = static_cast<size_t>(ssm_v_heads_ * ssm_state_size_);
    const size_t QFULL = static_cast<size_t>(n_head_ * 2 * head_dim_);
    const size_t QOUT  = static_cast<size_t>(n_head_ * head_dim_);
    const size_t KV    = static_cast<size_t>(n_head_kv_ * head_dim_);
    const size_t max_blocks = static_cast<size_t>(max_seq_len_ / 4 + 2);
    const size_t max_dq = std::max({
        QFULL * static_cast<size_t>(n_embd_),
        CONV * static_cast<size_t>(n_embd_),
        HCD * static_cast<size_t>(hc_lr_),
        ZV * static_cast<size_t>(n_embd_),
        QOUT * static_cast<size_t>(n_embd_),
        static_cast<size_t>(2) * static_cast<size_t>(n_embd_) * static_cast<size_t>(n_embd_)
    });
    const size_t max_xk = std::max({HCD, ZV, QOUT, static_cast<size_t>(n_embd_)});

    if (pf_.wh == nil)       pf_.wh       = ctx_.alloc_private(max_dq * 2u);
    if (pf_.moe_plan == nil) {
        pf_.moe_plan = ctx_.alloc_shared(static_cast<size_t>(FNX_PF_PLAN_INTS) * 4u); // PF_INTS + 512 cnt + 512 cur for PF <= 1024
        std::memset([(id<MTLBuffer>)pf_.moe_plan contents], 0, static_cast<size_t>(FNX_PF_PLAN_INTS) * 4u);
    }
    const size_t qsa_sub_cap = static_cast<size_t>(std::min(target_cap, PF_QSA_SUB));
    if (pf_.qsa_part == nil || pf_.cap < PF_QSA_SUB) {
        pf_.qsa_part = ctx_.alloc_private(qsa_sub_cap * 33u * static_cast<size_t>(n_head_) * (static_cast<size_t>(head_dim_) + 2u) * 4u);
    }

    pf_.xh         = ctx_.alloc_private(CAP * max_xk * 2u);
    pf_.R          = ctx_.alloc_shared(CAP * HCD * 4u);
    pf_.xn         = ctx_.alloc_private(CAP * HCD * 4u);
    pf_.xnh        = ctx_.alloc_private(CAP * HCD * 2u);
    pf_.lo         = ctx_.alloc_private(CAP * static_cast<size_t>(hc_lr_) * 4u);
    pf_.up         = ctx_.alloc_private(CAP * HCD * 4u);
    pf_.inj[0]     = ctx_.alloc_private(CAP * static_cast<size_t>(hc_) * 4u);
    pf_.inj[1]     = ctx_.alloc_private(CAP * static_cast<size_t>(hc_) * 4u);
    pf_.x_attn     = ctx_.alloc_private(CAP * static_cast<size_t>(n_embd_) * 4u);
    pf_.x_ffn      = ctx_.alloc_private(CAP * static_cast<size_t>(n_embd_) * 4u);
    pf_.bo         = ctx_.alloc_private(CAP * static_cast<size_t>(n_embd_) * 4u);
    pf_.qkv        = ctx_.alloc_private(CAP * CONV * 4u);
    pf_.z          = ctx_.alloc_private(CAP * ZV * 4u);
    pf_.alpha      = ctx_.alloc_private(CAP * static_cast<size_t>(ssm_v_heads_) * 4u);
    pf_.beta       = ctx_.alloc_private(CAP * static_cast<size_t>(ssm_v_heads_) * 4u);
    pf_.gdn_y      = ctx_.alloc_private(CAP * ZV * 4u);
    pf_.qfull      = ctx_.alloc_private(CAP * QFULL * 4u);
    pf_.kcur       = ctx_.alloc_private(CAP * KV * 4u);
    pf_.vcur       = ctx_.alloc_private(CAP * KV * 4u);
    pf_.iqr        = ctx_.alloc_private(CAP * 512u * 4u);
    pf_.ikr        = ctx_.alloc_private(CAP * 128u * 4u);
    pf_.qcur       = ctx_.alloc_private(CAP * QOUT * 4u);
    pf_.qidx       = ctx_.alloc_private(CAP * 512u * 4u);
    pf_.qsa_scores = ctx_.alloc_private(CAP * max_blocks * 4u);
    pf_.qsa_ids    = ctx_.alloc_private(CAP * 2051u * 4u);
    pf_.qsa_y      = ctx_.alloc_private(CAP * QOUT * 4u);
    pf_.rt_logits  = ctx_.alloc_private(CAP * static_cast<size_t>(n_expert_) * 4u);
    pf_.rt_ids     = mlx_ssd_moe_
        ? ctx_.alloc_shared(CAP * static_cast<size_t>(topk_) * 4u)
        : ctx_.alloc_private(CAP * static_cast<size_t>(topk_) * 4u);
    pf_.rt_wts     = ctx_.alloc_private(CAP * static_cast<size_t>(topk_) * 4u);
    pf_.moe_h      = ctx_.alloc_private(CAP * static_cast<size_t>(topk_) * static_cast<size_t>(n_ff_) * 4u);
    pf_.moe_ye     = ctx_.alloc_private(CAP * static_cast<size_t>(topk_) * static_cast<size_t>(n_embd_) * 4u);
    pf_.sh_gate    = ctx_.alloc_private(CAP * static_cast<size_t>(n_ff_) * 4u);
    pf_.sh_up      = ctx_.alloc_private(CAP * static_cast<size_t>(n_ff_) * 4u);
    pf_.sh_h       = ctx_.alloc_private(CAP * static_cast<size_t>(n_ff_) * 4u);
    pf_.sh_y       = ctx_.alloc_private(CAP * static_cast<size_t>(n_embd_) * 4u);
    pf_.sh_sg      = ctx_.alloc_private(CAP * 4u);
    pf_.ple_emb    = ctx_.alloc_shared(CAP * static_cast<size_t>(n_embd_) * 4u);
    pf_.ple_emb_bg = ctx_.alloc_shared(CAP * static_cast<size_t>(n_embd_) * 4u);
    pf_.ple_kn     = (ple_on_ || mtp_loaded_) ? ctx_.alloc_private(CAP * HCD * 4u) : ctx_.alloc_private(64u);
    pf_.ple_pkey   = ple_on_ ? ctx_.alloc_private(CAP * HCD * 4u) : ctx_.alloc_private(64u);
    pf_.ple_pval   = ple_on_ ? ctx_.alloc_private(CAP * static_cast<size_t>(n_embd_) * 4u) : ctx_.alloc_private(64u);
    pf_.ple_qn     = ple_on_ ? ctx_.alloc_private(CAP * HCD * 4u) : ctx_.alloc_private(64u);
    pf_.ple_gated  = ple_on_ ? ctx_.alloc_private(CAP * HCD * 4u) : ctx_.alloc_private(64u);
    pf_.ple_normw  = ple_on_ ? ctx_.alloc_shared(CAP * HCD * 4u) : ctx_.alloc_shared(64u);
    pf_.taps       = df2_loaded_ ? ctx_.alloc_shared(CAP * 5u * static_cast<size_t>(n_embd_) * 4u) : ctx_.alloc_shared(64u);
    pf_.cap        = target_cap;
}

void FlashNextModel::encode_gr_read(id enc_id, const TensorRef& norm, const TensorRef& down,
                                    const TensorRef& up, const TensorRef* inj_w,
                                    bool apply_prev, id out_buf, int ntok, bool has_inj,
                                    bool concurrent, bool fused_moe_combine) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    auto bar = [&]() {
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    const auto is_fast_gr = [](const TensorRef& t) {
        return !t.is_mlx() &&
               ((t.ggml_type == static_cast<uint32_t>(GgmlType::BF16) && (t.offset & 15ull) == 0ull) ||
                t.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0));
    };
    const bool fast_dn = is_fast_gr(down) && (!has_inj || !inj_w || is_fast_gr(*inj_w)) &&
                         !(down.ggml_type == static_cast<uint32_t>(GgmlType::BF16) && has_inj && inj_w &&
                           inj_w->ggml_type == static_cast<uint32_t>(GgmlType::Q8_0));
    const bool fast_up = is_fast_gr(up);
    const bool fast_dn_mlx = down.is_mlx() && (ntok >= 1 && ntok <= MAX_WIN) && ((down.cols & 31u) == 0u);
    const bool fast_dn_mlx_inj_ok = (!has_inj || !inj_w ||
         (inj_w->is_mlx() && inj_w->cols == down.cols &&
          inj_w->mlx_bits == down.mlx_bits && inj_w->mlx_group == down.mlx_group &&
          inj_w->mlx_sb_f16 == down.mlx_sb_f16 &&
          inj_w->row_bytes == down.row_bytes && inj_w->sb_row_bytes == down.sb_row_bytes));
    const bool fast_up_mlx = up.is_mlx() && (ntok >= 1 && ntok <= MAX_WIN) && ((up.cols & 31u) == 0u) &&
        (up.rows == static_cast<uint32_t>(hc_ * n_embd_));
    const bool dn_q8   = (down.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0));
    const bool need_xnh = fast_dn && !dn_q8 && (ntok > 1); // Only BF16 MMA gr_down reads FP16 buf_xnh_!

    FnxGrArgs a{
        static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), static_cast<uint32_t>(hc_lr_),
        static_cast<uint32_t>(ntok),
        fused_moe_combine ? static_cast<uint32_t>(topk_) : (apply_prev ? 1u : 0u),
        rms_eps_, has_inj ? 1u : 0u,
        need_xnh ? 0u : 2u
    };

    // 1. gr_norm (or fused MoE combine + gr_norm eliminating buf_bo_ round-trip & combine barrier!)
    if (fused_moe_combine) {
        id<MTLComputePipelineState> p_cg = ctx_.pipeline("flashnext", "fnx_moe_combine_gr_norm");
        [enc setComputePipelineState:p_cg];
        [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_y_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_sg_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_inj_[cur_inj_] offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)norm.buf offset:static_cast<NSUInteger>(norm.offset) atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)buf_xnh_ offset:0 atIndex:8];
        [enc setBytes:&a length:sizeof(a) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        id<MTLComputePipelineState> p_gn = ctx_.pipeline("flashnext", "fnx_gr_norm");
        [enc setComputePipelineState:p_gn];
        [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_bo_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_inj_[cur_inj_] offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)norm.buf offset:static_cast<NSUInteger>(norm.offset) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:4];
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_xnh_ offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    bar();

    // 2. gr_down + gr_up: coalesced zero-barrier Q8_0 (M=1..8) / BF16 MMA fast paths, universal GEMV fallback otherwise!
    if (fast_dn) {
        const bool inj_q8 = (has_inj && inj_w != nullptr && inj_w->ggml_type == static_cast<uint32_t>(GgmlType::Q8_0));
        const char* dn_suf = dn_q8 ? (inj_q8 ? "q8q8" : "q8") : "bf16";
        const std::string nt_tag = dn_q8
            ? (std::to_string(ntok) + "_")
            : std::string((ntok == 1) ? "1_" : ((ntok <= 4) ? "4_" : "8_"));
        const std::string dn_fn = std::string("fnx_gr_down") + nt_tag + dn_suf;
        id<MTLComputePipelineState> p_dn = ctx_.pipeline("flashnext", dn_fn);
        const TensorRef& iw = (has_inj && inj_w) ? *inj_w : down;
        const uint32_t n_rows = static_cast<uint32_t>(hc_lr_ + (has_inj ? hc_ : 0));
        const bool use_mma = (!dn_q8 && ntok > 1);
        const uint32_t dn_rpt = dn_q8 ? 2u : ((ntok == 1) ? 2u : 8u);
        const NSUInteger dn_gx = static_cast<NSUInteger>((n_rows + dn_rpt - 1u) / dn_rpt);
        const NSUInteger dn_th = dn_q8 ? 128 : ((ntok == 1) ? 64 : 256);
        [enc setComputePipelineState:p_dn];
        [enc setBuffer:(id<MTLBuffer>)down.buf offset:static_cast<NSUInteger>(down.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)iw.buf offset:static_cast<NSUInteger>(iw.offset) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)(use_mma ? buf_xnh_ : buf_xn_) offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_lo_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_inj_[1 - cur_inj_] offset:0 atIndex:4];
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(dn_gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(dn_th, 1, 1)];
    } else if (fast_dn_mlx) {
        const bool fuse_inj = has_inj && inj_w && fast_dn_mlx_inj_ok;
        const TensorRef& iw = fuse_inj ? *inj_w : down;
        const uint32_t n_rows = static_cast<uint32_t>(hc_lr_ + (fuse_inj ? hc_ : 0));
        FnxG4MlxArgs ma{
            down.cols, n_rows, down.row_bytes / 4u, down.sb_row_bytes / 2u,
            static_cast<uint32_t>(ntok), fnx_mlx_group_shift(down.mlx_group), down.mlx_sb_f16,
            (static_cast<uint32_t>(hc_lr_) & 0xFFFFu) | ((static_cast<uint32_t>(hc_) & 0xFFu) << 16)
        };
        const bool has_m_spec = (ntok >= 1 && ntok <= 4) &&
                                (down.mlx_bits == 4u || down.mlx_bits == 6u || down.mlx_bits == 8u);
        const std::string dn_fn = has_m_spec
            ? ("g4_mlx_gr_down" + std::to_string(ntok) + "_" + fnx_mlx_suffix(down.mlx_bits))
            : (std::string("g4_mlx_gr_down_") + fnx_mlx_suffix(down.mlx_bits));
        [enc setComputePipelineState:ctx_.pipeline("gemma4", dn_fn)];
        [enc setBuffer:(id<MTLBuffer>)down.buf        offset:static_cast<NSUInteger>(down.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)down.scales_buf offset:static_cast<NSUInteger>(down.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)down.biases_buf offset:static_cast<NSUInteger>(down.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_xn_         offset:0                                        atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_lo_         offset:0                                        atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_inj_[1 - cur_inj_] offset:0                                 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)iw.buf          offset:static_cast<NSUInteger>(iw.offset)       atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)iw.scales_buf   offset:static_cast<NSUInteger>(iw.scales_off)   atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)iw.biases_buf   offset:static_cast<NSUInteger>(iw.biases_off)   atIndex:8];
        [enc setBytes:&ma length:sizeof(ma) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_rows + 1u) / 2u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (has_inj && inj_w && !fuse_inj) {
            encode_gemv(enc, *inj_w, buf_xn_, 0, buf_inj_[1 - cur_inj_], 0, ntok, /*use_nr1=*/true);
        }
    } else {
        encode_gemv(enc, down, buf_xn_, 0, buf_lo_, 0, ntok);
        if (has_inj && inj_w) {
            encode_gemv(enc, *inj_w, buf_xn_, 0, buf_inj_[1 - cur_inj_], 0, ntok, /*use_nr1=*/true);
        }
        bar();
        const uint32_t tot = static_cast<uint32_t>(ntok * hc_lr_);
        id<MTLComputePipelineState> p_sl = ctx_.pipeline("flashnext", "fnx_gr_silu_pf");
        [enc setComputePipelineState:p_sl];
        [enc setBuffer:(id<MTLBuffer>)buf_lo_ offset:0 atIndex:0];
        [enc setBytes:&a length:sizeof(a) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    bar();

    if (fast_up) {
        // 3. gr_up -> flat mixed[ntok, n_embd] (Q8_0 zero-barrier coalesced 128th for all M=1..8; BF16 128/256th!)
        const bool up_q8 = (up.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0));
        const std::string up_fn = "fnx_gr_up" + std::to_string(ntok) + "_" + (up_q8 ? "q8" : "bf16");
        id<MTLComputePipelineState> p_up = ctx_.pipeline("flashnext", up_fn);
        const uint32_t up_rpt = up_q8 ? ((ntok == 1) ? 16u : ((ntok == 2) ? 8u : 4u)) : 16u;
        const NSUInteger up_th = up_q8 ? 128 : (ntok == 1 ? 128 : 256);
        [enc setComputePipelineState:p_up];
        [enc setBuffer:(id<MTLBuffer>)up.buf offset:static_cast<NSUInteger>(up.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_lo_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((static_cast<uint32_t>(n_embd_) + up_rpt - 1u) / up_rpt), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(up_th, 1, 1)];
    } else if (fast_up_mlx) {
        FnxG4MlxArgs ma{
            up.cols, static_cast<uint32_t>(n_embd_), up.row_bytes / 4u, up.sb_row_bytes / 2u,
            static_cast<uint32_t>(ntok), fnx_mlx_group_shift(up.mlx_group), up.mlx_sb_f16,
            static_cast<uint32_t>(hc_)
        };
        const bool has_m_spec = (ntok >= 1 && ntok <= 4) &&
                                (up.mlx_bits == 4u || up.mlx_bits == 6u || up.mlx_bits == 8u);
        const std::string up_fn = has_m_spec
            ? ("g4_mlx_gr_up" + std::to_string(ntok) + "_" + fnx_mlx_suffix(up.mlx_bits))
            : (std::string("g4_mlx_gr_up_") + fnx_mlx_suffix(up.mlx_bits));
        [enc setComputePipelineState:ctx_.pipeline("gemma4", up_fn)];
        [enc setBuffer:(id<MTLBuffer>)up.buf        offset:static_cast<NSUInteger>(up.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)up.scales_buf offset:static_cast<NSUInteger>(up.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)up.biases_buf offset:static_cast<NSUInteger>(up.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_lo_       offset:0                                      atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_xn_       offset:0                                      atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)out_buf       offset:0                                      atIndex:5];
        [enc setBytes:&ma length:sizeof(ma) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((static_cast<uint32_t>(n_embd_) + 15u) / 16u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_gemv(enc, up, buf_lo_, 0, buf_up_, 0, ntok);
        bar();
        id<MTLComputePipelineState> p_mx = ctx_.pipeline("flashnext", "fnx_gr_mix_pf");
        [enc setComputePipelineState:p_mx];
        [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_up_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(n_embd_) + 255u) / 256u, static_cast<NSUInteger>(ntok), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (has_inj) cur_inj_ = 1 - cur_inj_;
}

// =================================================================================================
// Native MLX / HF Safetensors MoE Dispatch (Window M=1..8 & Prefill M=9..512, Mixed Bits + SiLU)
// =================================================================================================
void FlashNextModel::encode_g4_moe_window(G4MoeCmd& cmd, int layer_idx,
                                          const LayerWeights& lw, int ntok, bool concurrent) {
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)cmd.cb;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)cmd.enc;
    auto bar = [&]() {
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    const uint32_t H  = static_cast<uint32_t>(n_embd_);
    const uint32_t FF = static_cast<uint32_t>(n_ff_);
    const uint32_t T  = static_cast<uint32_t>(ntok);
    const uint32_t K  = static_cast<uint32_t>(topk_);
    const uint32_t NE = static_cast<uint32_t>(n_expert_);
    uint32_t max_act = static_cast<uint32_t>(std::min(n_expert_, ntok * topk_));
    const bool rt_nr1 = (ntok == 1 && lw.router_w.rows <= 512u);

    // Wave 1 (CONCURRENT): Router GEMV || Shared Expert (fused M=1 MLX gate+up+SiLU or separate) + shexp scalar gate
    encode_gemv(enc, lw.router_w, buf_x_ffn_, 0, buf_rt_logits_, 0, ntok, rt_nr1);
    encode_gemv(enc, lw.shexp_gate_inp, buf_x_ffn_, 0, buf_sh_sg_, 0, ntok, true);
    const bool sh_m_ok = (lw.shexp_gate.mlx_bits == 4u || lw.shexp_gate.mlx_bits == 6u || lw.shexp_gate.mlx_bits == 8u);
    const bool can_fuse_sh_mlx = (ntok == 1 || (ntok >= 2 && ntok <= 4 && sh_m_ok)) &&
                                 lw.shexp_gate.is_mlx() && lw.shexp_up.is_mlx() &&
                                 (lw.shexp_gate.mlx_bits == lw.shexp_up.mlx_bits) &&
                                 (lw.shexp_gate.mlx_group == lw.shexp_up.mlx_group) &&
                                 (lw.shexp_gate.mlx_sb_f16 == lw.shexp_up.mlx_sb_f16);
    if (can_fuse_sh_mlx) {
        FnxG4MlxArgs sa{lw.shexp_gate.cols, lw.shexp_gate.rows,
                        lw.shexp_gate.row_bytes / 4u, lw.shexp_gate.sb_row_bytes / 2u,
                        static_cast<uint32_t>(ntok), fnx_mlx_group_shift(lw.shexp_gate.mlx_group),
                        lw.shexp_gate.mlx_sb_f16, 1u /*SiLU*/};
        const std::string fn = "g4_mlx_ffn_gu" + std::to_string(ntok) + "_" + fnx_mlx_suffix(lw.shexp_gate.mlx_bits);
        [enc setComputePipelineState:ctx_.pipeline("gemma4", fn)];
        [enc setBuffer:(id<MTLBuffer>)lw.shexp_gate.buf        offset:static_cast<NSUInteger>(lw.shexp_gate.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.shexp_gate.scales_buf offset:static_cast<NSUInteger>(lw.shexp_gate.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.shexp_gate.biases_buf offset:static_cast<NSUInteger>(lw.shexp_gate.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.shexp_up.buf          offset:static_cast<NSUInteger>(lw.shexp_up.offset)       atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.shexp_up.scales_buf   offset:static_cast<NSUInteger>(lw.shexp_up.scales_off)   atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.shexp_up.biases_buf   offset:static_cast<NSUInteger>(lw.shexp_up.biases_off)   atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_x_ffn_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_h_  offset:0 atIndex:7];
        [enc setBytes:&sa length:sizeof(sa) atIndex:8];
        if (ntok == 1) {
            [enc dispatchThreadgroups:MTLSizeMake((FF + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((FF + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        encode_gemv(enc, lw.shexp_gate, buf_x_ffn_, 0, buf_sh_gate_, 0, ntok);
        encode_gemv(enc, lw.shexp_up,   buf_x_ffn_, 0, buf_sh_up_,   0, ntok);
    }
    bar();

    // Wave 2 (CONCURRENT): g4_moe_route_topk || (shexp_down [if fused] or fnx_swiglu)
    FnxG4MoeArgs ma{};
    ma.gate_off       = 0ull;
    ma.up_off         = 0ull;
    ma.gu_stride      = lw.exp_gu_stride;
    ma.d_stride       = lw.exp_dn_stride;
    ma.gu_row         = lw.exp_gate_ref.row_bytes;
    ma.d_row          = lw.exp_down_ref.row_bytes;
    ma.n_embd         = H;
    ma.n_ff_exp       = FF;
    ma.n_tok          = T;
    ma.topk           = K;
    ma.n_expert       = NE;
    ma.gx_gu          = (FF + 15u) / 16u;
    ma.gx_dn          = (H + 31u) / 32u;
    ma.has_down_scale = 0u;
    ma.separate_up    = 1u;
    ma.tile_m         = (1u << 16); // bit 16 = SiLU activation

    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_route_topk")];
    [enc setBuffer:(id<MTLBuffer>)buf_rt_logits_   offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_dummy_f32_   offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_      offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_      offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:4];
    [enc setBytes:&ma length:sizeof(ma) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (can_fuse_sh_mlx) {
        encode_gemv(enc, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
    } else {
        [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_swiglu")];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_gate_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_up_   offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_h_    offset:0 atIndex:2];
        [enc setBytes:&FF length:sizeof(FF) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((FF + 63u) / 64u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    bar();

    LayerWeights ssd_eff{};
    const LayerWeights* use_lw = &lw;
    uint32_t eff_ne = NE;
    bool sh_down_done = can_fuse_sh_mlx;
    if (mlx_ssd_moe_ && layer_idx >= 0 && cb != nil) {
        if (!sh_down_done) {
            encode_gemv(enc, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
            sh_down_done = true;
        }
        [enc endEncoding];
        ctx_.commit_and_wait(cb, "fnx_mlx_win_rt");

        const int32_t* raw_rids = static_cast<const int32_t*>([(id<MTLBuffer>)buf_rt_ids_ contents]);
        int32_t* loc_rids = static_cast<int32_t*>([(id<MTLBuffer>)buf_mlx_rids_local_ contents]);
        SsdActiveWeights act = mlx_ssd_arena_->gather_layer(
            static_cast<uint32_t>(layer_idx), raw_rids, T * K, loc_rids);

        auto to_tref = [](const LinearWeight& w) -> TensorRef {
            TensorRef r{};
            r.buf = w.buf; r.offset = w.offset; r.bytes = w.bytes;
            r.ggml_type = w.type; r.rows = w.rows; r.cols = w.cols; r.row_bytes = w.row_bytes;
            r.scales_buf = w.scales_buf; r.scales_off = w.scales_off;
            r.biases_buf = w.biases_buf; r.biases_off = w.biases_off;
            r.mlx_bits = w.mlx_bits; r.mlx_group = w.mlx_group; r.mlx_sb_f16 = w.mlx_sb_f16;
            r.sb_row_bytes = w.sb_row_bytes; r.sb_exp_stride = w.sb_exp_stride;
            return r;
        };
        ssd_eff = lw;
        ssd_eff.exp_gate_ref     = to_tref(act.gate);
        ssd_eff.exp_up_ref       = to_tref(act.up);
        ssd_eff.exp_down_ref     = to_tref(act.down);
        ssd_eff.exp_gu_stride    = act.gate.exp_stride;
        ssd_eff.exp_dn_stride    = act.down.exp_stride;
        ssd_eff.exp_gu_row_bytes = act.gate.row_bytes;
        ssd_eff.exp_dn_row_bytes = act.down.row_bytes;
        use_lw  = &ssd_eff;
        eff_ne  = act.n_unique;
        max_act = act.n_unique;

        cb = ctx_.new_command_buffer();
        enc = concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                         : [cb computeCommandEncoder];
        cmd.cb  = cb;
        cmd.enc = enc;

        ma.n_expert  = eff_ne;
        ma.gu_stride = use_lw->exp_gu_stride;
        ma.d_stride  = use_lw->exp_dn_stride;
        ma.gu_row    = use_lw->exp_gate_ref.row_bytes;
        ma.d_row     = use_lw->exp_down_ref.row_bytes;
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
        [enc setBuffer:(id<MTLBuffer>)buf_mlx_rids_local_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_    offset:0 atIndex:1];
        [enc setBytes:&ma length:sizeof(ma) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();
    } else if (ntok >= 2) {
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
        [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_      offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:1];
        [enc setBytes:&ma length:sizeof(ma) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (!sh_down_done) {
            encode_gemv(enc, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
            sh_down_done = true;
        }
        bar();
    }

    // Wave 3 (CONCURRENT): MoE Gate+Up+SiLU (direct grid avoids concurrent indirect-buffer hazard!)
    if (use_lw->exp_gate_ref.is_mlx()) {
        FnxG4MlxMoeArgs mma{};
        mma.w_gu_stride_u32  = use_lw->exp_gu_stride / 4ull;
        mma.sb_gu_stride_u16 = use_lw->exp_gate_ref.sb_exp_stride / 2ull;
        mma.w_dn_stride_u32  = use_lw->exp_dn_stride / 4ull;
        mma.sb_dn_stride_u16 = use_lw->exp_down_ref.sb_exp_stride / 2ull;
        mma.w_gu_row_u32     = use_lw->exp_gate_ref.row_bytes / 4u;
        mma.sb_gu_row_u16    = use_lw->exp_gate_ref.sb_row_bytes / 2u;
        mma.w_dn_row_u32     = use_lw->exp_down_ref.row_bytes / 4u;
        mma.sb_dn_row_u16    = use_lw->exp_down_ref.sb_row_bytes / 2u;
        mma.n_embd           = H;
        mma.n_ff_exp         = FF;
        mma.n_tok            = T;
        mma.topk             = K;
        mma.n_expert         = eff_ne;
        mma.group_shift      = fnx_mlx_group_shift(use_lw->exp_gate_ref.mlx_group);
        mma.sb_is_f16        = use_lw->exp_gate_ref.mlx_sb_f16;
        mma.tile_m           = (1u << 16); // SiLU
        const std::string fn = std::string(ntok == 1 ? "g4_mlx_moe_gu1_" : "g4_mlx_moe_gu_") +
                               fnx_mlx_suffix(use_lw->exp_gate_ref.mlx_bits);
        [enc setComputePipelineState:ctx_.pipeline("gemma4", fn)];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_gate_ref.buf        offset:static_cast<NSUInteger>(use_lw->exp_gate_ref.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_gate_ref.scales_buf offset:static_cast<NSUInteger>(use_lw->exp_gate_ref.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_gate_ref.biases_buf offset:static_cast<NSUInteger>(use_lw->exp_gate_ref.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_up_ref.buf          offset:static_cast<NSUInteger>(use_lw->exp_up_ref.offset)       atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_up_ref.scales_buf   offset:static_cast<NSUInteger>(use_lw->exp_up_ref.scales_off)   atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_up_ref.biases_buf   offset:static_cast<NSUInteger>(use_lw->exp_up_ref.biases_off)   atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_x_ffn_       offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_h_       offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:8];
        [enc setBytes:&mma length:sizeof(mma) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_gu, max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        const std::string fn = std::string(ntok == 1 ? "g4_moe_gu1_" : "g4_moe_gu_") +
                               gemv_kernel_suffix(use_lw->exp_gate_ref.ggml_type);
        [enc setComputePipelineState:ctx_.pipeline("gemma4", fn)];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_gate_ref.buf offset:static_cast<NSUInteger>(use_lw->exp_gate_ref.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_x_ffn_       offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_h_       offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_up_ref.buf offset:static_cast<NSUInteger>(use_lw->exp_up_ref.offset) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_gu, max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (ntok == 1 && !sh_down_done) {
        encode_gemv(enc, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
    }
    bar();

    // Wave 4: MoE Down (supports independent bit-width / format, e.g. 5-bit down + 4-bit gate/up!)
    if (use_lw->exp_down_ref.is_mlx()) {
        FnxG4MlxMoeArgs mma{};
        mma.w_gu_stride_u32  = use_lw->exp_gu_stride / 4ull;
        mma.sb_gu_stride_u16 = use_lw->exp_gate_ref.sb_exp_stride / 2ull;
        mma.w_dn_stride_u32  = use_lw->exp_dn_stride / 4ull;
        mma.sb_dn_stride_u16 = use_lw->exp_down_ref.sb_exp_stride / 2ull;
        mma.w_gu_row_u32     = use_lw->exp_gate_ref.row_bytes / 4u;
        mma.sb_gu_row_u16    = use_lw->exp_gate_ref.sb_row_bytes / 2u;
        mma.w_dn_row_u32     = use_lw->exp_down_ref.row_bytes / 4u;
        mma.sb_dn_row_u16    = use_lw->exp_down_ref.sb_row_bytes / 2u;
        mma.n_embd           = H;
        mma.n_ff_exp         = FF;
        mma.n_tok            = T;
        mma.topk             = K;
        mma.n_expert         = eff_ne;
        mma.group_shift      = fnx_mlx_group_shift(use_lw->exp_down_ref.mlx_group);
        mma.sb_is_f16        = use_lw->exp_down_ref.mlx_sb_f16;
        mma.tile_m           = (1u << 16);
        const std::string fn = std::string(ntok == 1 ? "g4_mlx_moe_dn1_" : "g4_mlx_moe_dn_") +
                               fnx_mlx_suffix(use_lw->exp_down_ref.mlx_bits);
        [enc setComputePipelineState:ctx_.pipeline("gemma4", fn)];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_down_ref.buf        offset:static_cast<NSUInteger>(use_lw->exp_down_ref.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_down_ref.scales_buf offset:static_cast<NSUInteger>(use_lw->exp_down_ref.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_down_ref.biases_buf offset:static_cast<NSUInteger>(use_lw->exp_down_ref.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_h_       offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_      offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:5];
        [enc setBytes:&mma length:sizeof(mma) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_dn, max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        const std::string fn = std::string(ntok == 1 ? "g4_moe_dn1_" : "g4_moe_dn_") +
                               gemv_kernel_suffix(use_lw->exp_down_ref.ggml_type);
        [enc setComputePipelineState:ctx_.pipeline("gemma4", fn)];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_down_ref.buf offset:static_cast<NSUInteger>(use_lw->exp_down_ref.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_h_       offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_      offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_dn, max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    bar();

    // Wave 5: Combine routed experts + sigmoid(sh_sg) * sh_y -> buf_bo_
    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_combine_shexp")];
    [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_sh_y_   offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)buf_sh_sg_  offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)buf_bo_     offset:0 atIndex:4];
    [enc setBytes:&ma length:sizeof(ma) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((T * H + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    bar();
}

void FlashNextModel::encode_g4_moe_pf(G4MoeCmd& cmd, int layer_idx,
                                      const LayerWeights& lw, int ntok, id xh_ready_buf) {
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)cmd.cb;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)cmd.enc;
    const uint32_t H  = static_cast<uint32_t>(n_embd_);
    const uint32_t FF = static_cast<uint32_t>(n_ff_);
    const uint32_t T  = static_cast<uint32_t>(ntok);
    const uint32_t K  = static_cast<uint32_t>(topk_);
    const uint32_t NE = static_cast<uint32_t>(n_expert_);

    // 1. Cast pf_.x_ffn -> FP16 pf_.xh once for router + shared expert + Metal 4 MoE GU (skipped if mHC wrote pf_.xh!)
    id xh_ffn = xh_ready_buf;
    if (xh_ffn == nil && m4_loaded_ && ntok >= 16) {
        const uint32_t n_elems = T * H;
        [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_act_f16")];
        [enc setBuffer:(id<MTLBuffer>)pf_.x_ffn offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.xh    offset:0 atIndex:1];
        [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
        const uint32_t n4 = (n_elems + 3u) / 4u;
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        xh_ffn = pf_.xh;
    }

    // 2. Router + Shared Expert projections (reusing pf_.xh!)
    encode_gemm_pf(enc, lw.router_w,       pf_.x_ffn, 0, pf_.rt_logits, 0, ntok, xh_ffn);
    encode_gemm_pf(enc, lw.shexp_gate,     pf_.x_ffn, 0, pf_.sh_gate,   0, ntok, xh_ffn);
    encode_gemm_pf(enc, lw.shexp_up,       pf_.x_ffn, 0, pf_.sh_up,     0, ntok, xh_ffn);
    encode_gemm_pf(enc, lw.shexp_gate_inp, pf_.x_ffn, 0, pf_.sh_sg,     0, ntok, xh_ffn);

    const bool fast_sh_f16 = m4_loaded_ && ntok >= 16 && (lw.shexp_down.rows > 128u);
    if (fast_sh_f16) {
        [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_swiglu_f16")];
        [enc setBuffer:(id<MTLBuffer>)pf_.sh_gate offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.sh_up   offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)pf_.sh_h    offset:0 atIndex:2];
        [enc setBytes:&FF length:sizeof(FF) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((FF + 63u) / 64u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        encode_gemm_pf(enc, lw.shexp_down, pf_.sh_h, 0, pf_.sh_y, 0, ntok, pf_.sh_h);
    } else {
        [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_swiglu")];
        [enc setBuffer:(id<MTLBuffer>)pf_.sh_gate offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.sh_up   offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)pf_.sh_h    offset:0 atIndex:2];
        [enc setBytes:&FF length:sizeof(FF) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((FF + 63u) / 64u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        encode_gemm_pf(enc, lw.shexp_down, pf_.sh_h, 0, pf_.sh_y, 0, ntok);
    }

    // 3. Route + Tile-Split Plan Build (supports up to 512 experts!)
    const bool m4_dims_ok = m4_loaded_ && (ntok >= 16) && ((H & 31u) == 0u) && ((FF & 31u) == 0u);
    const bool use_m4_gu = m4_dims_ok && (lw.exp_gate_ref.is_mlx() || linear_g4_fused_supported(lw.exp_gate_ref.ggml_type));
    const bool use_m4_dn = m4_dims_ok && (lw.exp_down_ref.is_mlx() || linear_g4_fused_supported(lw.exp_down_ref.ggml_type));
    static const int kFnxTileMEnv = [] {
        const char* e = std::getenv("RAWMETAL_FNX_MOE_TILE_M");
        return (e && *e) ? std::atoi(e) : -1;
    }();
    const uint32_t base_tile_m = (use_m4_gu || use_m4_dn)
        ? ((kFnxTileMEnv >= 0) ? static_cast<uint32_t>(kFnxTileMEnv) : 64u)
        : 0u;
    const bool moe_h16 = use_m4_gu && use_m4_dn && lw.exp_gate_ref.is_mlx() && lw.exp_down_ref.is_mlx();

    FnxG4MoeArgs ma{};
    ma.gate_off       = 0ull;
    ma.up_off         = 0ull;
    ma.gu_stride      = lw.exp_gu_stride;
    ma.d_stride       = lw.exp_dn_stride;
    ma.gu_row         = lw.exp_gate_ref.row_bytes;
    ma.d_row          = lw.exp_down_ref.row_bytes;
    ma.n_embd         = H;
    ma.n_ff_exp       = FF;
    ma.n_tok          = T;
    ma.topk           = K;
    ma.n_expert       = NE;
    ma.gx_gu          = use_m4_gu ? ((FF + 31u) / 32u) : ((FF + 15u) / 16u);
    ma.gx_dn          = use_m4_dn ? ((H + 63u) / 64u)  : ((H + 31u) / 32u);
    ma.has_down_scale = 0u;
    ma.separate_up    = 1u;
    ma.tile_m         = base_tile_m | (1u << 16); // bit 16 = SiLU activation

    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_route_topk")];
    [enc setBuffer:(id<MTLBuffer>)pf_.rt_logits    offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_dummy_f32_   offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)pf_.rt_ids       offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)pf_.rt_wts       offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:4];
    [enc setBytes:&ma length:sizeof(ma) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    LayerWeights ssd_eff{};
    const LayerWeights* use_lw = &lw;
    uint32_t eff_ne = NE;
    if (mlx_ssd_moe_ && layer_idx >= 0 && cb != nil) {
        [enc endEncoding];
        ctx_.commit_and_wait(cb, "fnx_mlx_pf_rt");

        const int32_t* raw_rids = static_cast<const int32_t*>([(id<MTLBuffer>)pf_.rt_ids contents]);
        int32_t* loc_rids = static_cast<int32_t*>([(id<MTLBuffer>)buf_mlx_rids_local_ contents]);
        SsdActiveWeights act = mlx_ssd_arena_->gather_layer(
            static_cast<uint32_t>(layer_idx), raw_rids, T * K, loc_rids);

        auto to_tref = [](const LinearWeight& w) -> TensorRef {
            TensorRef r{};
            r.buf = w.buf; r.offset = w.offset; r.bytes = w.bytes;
            r.ggml_type = w.type; r.rows = w.rows; r.cols = w.cols; r.row_bytes = w.row_bytes;
            r.scales_buf = w.scales_buf; r.scales_off = w.scales_off;
            r.biases_buf = w.biases_buf; r.biases_off = w.biases_off;
            r.mlx_bits = w.mlx_bits; r.mlx_group = w.mlx_group; r.mlx_sb_f16 = w.mlx_sb_f16;
            r.sb_row_bytes = w.sb_row_bytes; r.sb_exp_stride = w.sb_exp_stride;
            return r;
        };
        ssd_eff = lw;
        ssd_eff.exp_gate_ref     = to_tref(act.gate);
        ssd_eff.exp_up_ref       = to_tref(act.up);
        ssd_eff.exp_down_ref     = to_tref(act.down);
        ssd_eff.exp_gu_stride    = act.gate.exp_stride;
        ssd_eff.exp_dn_stride    = act.down.exp_stride;
        ssd_eff.exp_gu_row_bytes = act.gate.row_bytes;
        ssd_eff.exp_dn_row_bytes = act.down.row_bytes;
        use_lw = &ssd_eff;
        eff_ne = act.n_unique;

        cb = ctx_.new_command_buffer();
        enc = [cb computeCommandEncoder];
        cmd.cb  = cb;
        cmd.enc = enc;

        ma.n_expert  = eff_ne;
        ma.gu_stride = use_lw->exp_gu_stride;
        ma.d_stride  = use_lw->exp_dn_stride;
        ma.gu_row    = use_lw->exp_gate_ref.row_bytes;
        ma.d_row     = use_lw->exp_down_ref.row_bytes;
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
        [enc setBuffer:(id<MTLBuffer>)buf_mlx_rids_local_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_    offset:0 atIndex:1];
        [enc setBytes:&ma length:sizeof(ma) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (ntok >= 2) {
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
        [enc setBuffer:(id<MTLBuffer>)pf_.rt_ids       offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:1];
        [enc setBytes:&ma length:sizeof(ma) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Re-ensure pf_.xh holds FP16 pf_.x_ffn if shexp_down overwrote pf_.xh
    if (use_m4_gu && !fast_sh_f16) {
        const uint32_t n_elems = T * H;
        [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_act_f16")];
        [enc setBuffer:(id<MTLBuffer>)pf_.x_ffn offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.xh    offset:0 atIndex:1];
        [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
        const uint32_t n4 = (n_elems + 3u) / 4u;
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 4. Routed MoE Gate + Up + SiLU
    if (use_lw->exp_gate_ref.is_mlx()) {
        FnxG4MlxMoeArgs mma{};
        mma.w_gu_stride_u32  = use_lw->exp_gu_stride / 4ull;
        mma.sb_gu_stride_u16 = use_lw->exp_gate_ref.sb_exp_stride / 2ull;
        mma.w_dn_stride_u32  = use_lw->exp_dn_stride / 4ull;
        mma.sb_dn_stride_u16 = use_lw->exp_down_ref.sb_exp_stride / 2ull;
        mma.w_gu_row_u32     = use_lw->exp_gate_ref.row_bytes / 4u;
        mma.sb_gu_row_u16    = use_lw->exp_gate_ref.sb_row_bytes / 2u;
        mma.w_dn_row_u32     = use_lw->exp_down_ref.row_bytes / 4u;
        mma.sb_dn_row_u16    = use_lw->exp_down_ref.sb_row_bytes / 2u;
        mma.n_embd           = H;
        mma.n_ff_exp         = FF;
        mma.n_tok            = T;
        mma.topk             = K;
        mma.n_expert         = eff_ne;
        mma.group_shift      = fnx_mlx_group_shift(use_lw->exp_gate_ref.mlx_group);
        mma.sb_is_f16        = use_lw->exp_gate_ref.mlx_sb_f16;
        mma.tile_m           = base_tile_m | (1u << 16) | (moe_h16 ? (1u << 17) : 0u);
        const char* lib_name = use_m4_gu ? "fnx_m4" : "gemma4";
        const std::string fn = use_m4_gu
            ? (std::string("g4_m4_moe_gu_pf_mlx_") + fnx_mlx_suffix(use_lw->exp_gate_ref.mlx_bits))
            : (std::string(ntok == 1 ? "g4_mlx_moe_gu1_" : "g4_mlx_moe_gu_") + fnx_mlx_suffix(use_lw->exp_gate_ref.mlx_bits));
        [enc setComputePipelineState:ctx_.pipeline(lib_name, fn)];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_gate_ref.buf        offset:static_cast<NSUInteger>(use_lw->exp_gate_ref.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_gate_ref.scales_buf offset:static_cast<NSUInteger>(use_lw->exp_gate_ref.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_gate_ref.biases_buf offset:static_cast<NSUInteger>(use_lw->exp_gate_ref.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_up_ref.buf          offset:static_cast<NSUInteger>(use_lw->exp_up_ref.offset)       atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_up_ref.scales_buf   offset:static_cast<NSUInteger>(use_lw->exp_up_ref.scales_off)   atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_up_ref.biases_buf   offset:static_cast<NSUInteger>(use_lw->exp_up_ref.biases_off)   atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)(use_m4_gu ? pf_.xh : pf_.x_ffn) offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)pf_.moe_h        offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:8];
        [enc setBytes:&mma length:sizeof(mma) atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_g4_moe_plan_
                               indirectBufferOffset:(FNX_G4_P_IGU * 4u)
                              threadsPerThreadgroup:MTLSizeMake(use_m4_gu ? 128 : 256, 1, 1)];
    } else {
        const char* lib_name = use_m4_gu ? "fnx_m4" : "gemma4";
        const std::string fn = use_m4_gu
            ? (std::string("g4_m4_moe_gu_pf_") + gemv_kernel_suffix(use_lw->exp_gate_ref.ggml_type))
            : (std::string(ntok == 1 ? "g4_moe_gu1_" : "g4_moe_gu_") + gemv_kernel_suffix(use_lw->exp_gate_ref.ggml_type));
        [enc setComputePipelineState:ctx_.pipeline(lib_name, fn)];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_gate_ref.buf offset:static_cast<NSUInteger>(use_lw->exp_gate_ref.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)(use_m4_gu ? pf_.xh : pf_.x_ffn) offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)pf_.moe_h        offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_up_ref.buf offset:static_cast<NSUInteger>(use_lw->exp_up_ref.offset) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_g4_moe_plan_
                               indirectBufferOffset:(FNX_G4_P_IGU * 4u)
                              threadsPerThreadgroup:MTLSizeMake(use_m4_gu ? 128 : 256, 1, 1)];
    }

    // 5. Routed MoE Down (independent bit-width / format!)
    if (use_lw->exp_down_ref.is_mlx()) {
        FnxG4MlxMoeArgs mma{};
        mma.w_gu_stride_u32  = use_lw->exp_gu_stride / 4ull;
        mma.sb_gu_stride_u16 = use_lw->exp_gate_ref.sb_exp_stride / 2ull;
        mma.w_dn_stride_u32  = use_lw->exp_dn_stride / 4ull;
        mma.sb_dn_stride_u16 = use_lw->exp_down_ref.sb_exp_stride / 2ull;
        mma.w_gu_row_u32     = use_lw->exp_gate_ref.row_bytes / 4u;
        mma.sb_gu_row_u16    = use_lw->exp_gate_ref.sb_row_bytes / 2u;
        mma.w_dn_row_u32     = use_lw->exp_down_ref.row_bytes / 4u;
        mma.sb_dn_row_u16    = use_lw->exp_down_ref.sb_row_bytes / 2u;
        mma.n_embd           = H;
        mma.n_ff_exp         = FF;
        mma.n_tok            = T;
        mma.topk             = K;
        mma.n_expert         = eff_ne;
        mma.group_shift      = fnx_mlx_group_shift(use_lw->exp_down_ref.mlx_group);
        mma.sb_is_f16        = use_lw->exp_down_ref.mlx_sb_f16;
        mma.tile_m           = base_tile_m | (1u << 16) | (moe_h16 ? (1u << 17) : 0u);
        const char* lib_name = use_m4_dn ? "fnx_m4" : "gemma4";
        const std::string fn = use_m4_dn
            ? (std::string("g4_m4_moe_dn_pf_mlx_") + fnx_mlx_suffix(use_lw->exp_down_ref.mlx_bits))
            : (std::string(ntok == 1 ? "g4_mlx_moe_dn1_" : "g4_mlx_moe_dn_") + fnx_mlx_suffix(use_lw->exp_down_ref.mlx_bits));
        [enc setComputePipelineState:ctx_.pipeline(lib_name, fn)];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_down_ref.buf        offset:static_cast<NSUInteger>(use_lw->exp_down_ref.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_down_ref.scales_buf offset:static_cast<NSUInteger>(use_lw->exp_down_ref.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_down_ref.biases_buf offset:static_cast<NSUInteger>(use_lw->exp_down_ref.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)pf_.moe_h        offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)pf_.moe_ye       offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:5];
        [enc setBytes:&mma length:sizeof(mma) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_g4_moe_plan_
                               indirectBufferOffset:(FNX_G4_P_IDN * 4u)
                              threadsPerThreadgroup:MTLSizeMake(use_m4_dn ? 128 : 256, 1, 1)];
    } else {
        const char* lib_name = use_m4_dn ? "fnx_m4" : "gemma4";
        const std::string fn = use_m4_dn
            ? (std::string("g4_m4_moe_down_pf_") + gemv_kernel_suffix(use_lw->exp_down_ref.ggml_type))
            : (std::string(ntok == 1 ? "g4_moe_dn1_" : "g4_moe_dn_") + gemv_kernel_suffix(use_lw->exp_down_ref.ggml_type));
        [enc setComputePipelineState:ctx_.pipeline(lib_name, fn)];
        [enc setBuffer:(id<MTLBuffer>)use_lw->exp_down_ref.buf offset:static_cast<NSUInteger>(use_lw->exp_down_ref.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.moe_h        offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)pf_.moe_ye       offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_g4_moe_plan_ offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_g4_moe_plan_
                               indirectBufferOffset:(FNX_G4_P_IDN * 4u)
                              threadsPerThreadgroup:MTLSizeMake(use_m4_dn ? 128 : 256, 1, 1)];
    }

    // 6. Combine routed experts + sigmoid(sh_sg) * sh_y -> pf_.bo
    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_combine_shexp")];
    [enc setBuffer:(id<MTLBuffer>)pf_.moe_ye offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)pf_.rt_wts offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)pf_.sh_y   offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)pf_.sh_sg  offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)pf_.bo     offset:0 atIndex:4];
    [enc setBytes:&ma length:sizeof(ma) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((T * H + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// =================================================================================================
// Native Flash-Next DFlash2 (DF2P) Drafter Loader, Context Ring, and Block Runner
// =================================================================================================
namespace {

bool df2_is_magic_file(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    uint32_t hdr[2] = {};
    const bool ok = (std::fread(hdr, 4, 2, f) == 2 && std::memcmp(hdr, "DF2P", 4) == 0 && hdr[1] == 1u);
    std::fclose(f);
    return ok;
}

std::string df2_find_pack_in_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return "";
    // Rank deterministically: tuned strata1 > selq4 > q4_0 > any other DF2P pack
    auto rank_pack = [](const std::string& p) -> int {
        std::string fn = fs::path(p).filename().string();
        if (fn.find("strata1") != std::string::npos) return 400;
        if (fn.find("selq4") != std::string::npos)   return 300;
        if (fn.find("q4_0") != std::string::npos)    return 200;
        return 100;
    };
    std::string best;
    int best_rank = -1;
    auto consider = [&](const fs::path& p) {
        const std::string s = p.string();
        if (!df2_is_magic_file(s)) return;
        const int r = rank_pack(s);
        if (r > best_rank || (r == best_rank && s < best)) {
            best = s;
            best_rank = r;
        }
    };
    // Direct files first, then 1-level subdirectories
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec)) consider(entry.path());
    }
    if (!best.empty()) return best;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_directory(ec)) {
            for (const auto& sub : fs::directory_iterator(entry.path(), ec)) {
                if (sub.is_regular_file(ec)) consider(sub.path());
            }
        }
    }
    return best;
}

std::string df2_resolve_pack_path(const std::string& req, const std::string& model_spec) {
    namespace fs = std::filesystem;
    if (req == "off" || req == "none") return "";
    if (!req.empty() && req != "auto") {
        std::error_code ec;
        if (fs::is_regular_file(req, ec)) return df2_is_magic_file(req) ? req : "";
        if (fs::is_directory(req, ec)) return df2_find_pack_in_dir(req);
        return "";
    }
    // Auto-discover DF2P pack beside model or inside ~/.cache/rawmetal/dflash2
    std::vector<std::string> dirs;
    std::error_code ec;
    fs::path mp(model_spec);
    if (fs::is_regular_file(mp, ec)) mp = mp.parent_path();
    if (!mp.empty()) {
        dirs.push_back((mp / "dflash2").string());
        dirs.push_back((mp.parent_path() / "dflash2").string());
        dirs.push_back((mp.parent_path().parent_path() / "dflash2").string());
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        dirs.push_back((fs::path(home) / ".cache" / "rawmetal" / "dflash2").string());
    }
    for (const auto& d : dirs) {
        std::string found = df2_find_pack_in_dir(d);
        if (!found.empty()) return found;
    }
    return "";
}

std::string df2_find_draft_vocab(const std::string& pack_path, const std::string& model_spec) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (const char* env = std::getenv("RAWMETAL_FNX_DRAFT_VOCAB")) {
        if (std::string(env) == "full" || std::string(env) == "off") return "";
        if (fs::is_regular_file(env, ec)) return env;
    }
    std::vector<fs::path> cands;
    fs::path pp = fs::path(pack_path).parent_path();
    fs::path mp(model_spec);
    if (fs::is_regular_file(mp, ec)) mp = mp.parent_path();
    // Prefer Cyrillic+English superset (59K tokens = 100% EN+code + 100% Cyrillic, 2x faster draft head!)
    cands.push_back(pp / "draft_vocab_cyrillic.bin");
    cands.push_back(pp / "draft_vocab.bin");
    cands.push_back(pp.parent_path() / "draft_vocab_cyrillic.bin");
    cands.push_back(pp.parent_path() / "draft_vocab.bin");
    cands.push_back(mp / "draft_vocab_cyrillic.bin");
    cands.push_back(mp / "draft_vocab.bin");
    cands.push_back(mp.parent_path().parent_path() / "draft_vocab_cyrillic.bin");
    cands.push_back(mp.parent_path().parent_path() / "draft_vocab.bin");
    if (const char* home = std::getenv("HOME"); home && *home) {
        cands.push_back(fs::path(home) / ".cache" / "rawmetal" / "dflash2" / "draft_vocab_cyrillic.bin");
        cands.push_back(fs::path(home) / ".cache" / "rawmetal" / "dflash2" / "draft_vocab.bin");
    }
    for (const auto& c : cands) {
        if (!c.empty() && fs::is_regular_file(c, ec)) return c.string();
    }
    return "";
}

void df2_rope_rows(const int32_t* pos, int rows, float theta, float* table) {
    constexpr double two_pi = 6.283185307179586476925286766559;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < 64; ++i) {
            const double inv = std::pow(static_cast<double>(theta), -static_cast<double>(2 * i) / 128.0);
            double ang = static_cast<double>(pos[r]) * inv;
            ang -= two_pi * std::rint(ang / two_pi);
            table[(r * 2 + 0) * 64 + i] = static_cast<float>(std::cos(ang));
            table[(r * 2 + 1) * 64 + i] = static_cast<float>(std::sin(ang));
        }
    }
}

void quantize_f32_to_q8_0_row(const float* src, int n, uint8_t* dst) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        __fp16 dh = static_cast<__fp16>(d);
        uint8_t* out = dst + b * 34;
        std::memcpy(out, &dh, 2);
        int8_t* q = reinterpret_cast<int8_t*>(out + 2);
        for (int j = 0; j < 32; ++j) {
            int v = static_cast<int>(std::lrintf(x[j] * id));
            q[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

} // namespace

void FlashNextModel::init_dflash2(const std::string& dflash_path, const std::string& model_spec) {
    df2_loaded_ = false;
    df2_.reset();
    for (int i = 0; i < 64; ++i) tap_slot_[i] = -1;

    const std::string pack_path = df2_resolve_pack_path(dflash_path, model_spec);
    if (pack_path.empty()) return;

    // Adaptive tok/ms + BTV tree drafting up to DF2_DRAFTS (7) by default;
    // explicit RAWMETAL_FNX_DF2_CONF / RAWMETAL_FNX_DF2_SPEC / RAWMETAL_FNX_NO_TREE overrides are honored!
    const bool is_tuned_pack = (pack_path.find("strata1") != std::string::npos);
    df2_conf_ = is_tuned_pack ? 0.70f : 0.50f;
    df2_conf_override_ = false;
    df2_spec_len_ = DF2_DRAFTS;
    if (const char* e = std::getenv("RAWMETAL_FNX_NO_TREE"); e && std::atoi(e) != 0) {
        tree_enabled_ = false;
    }
    if (const char* e = std::getenv("RAWMETAL_FNX_DF2_CONF")) {
        df2_conf_ = std::clamp(static_cast<float>(std::atof(e)), 0.0f, 0.99f);
        df2_conf_override_ = true;
        if (!std::getenv("RAWMETAL_FNX_DF2_SPEC")) df2_spec_len_ = is_tuned_pack ? 4 : 3;
    }
    if (const char* e = std::getenv("RAWMETAL_FNX_DF2_SPEC")) {
        df2_spec_len_ = std::clamp(std::atoi(e), 1, DF2_DRAFTS);
    }

    const double t0 = now_ms();
    std::FILE* f = std::fopen(pack_path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "[flashnext] Warning: cannot open DFlash2 pack %s\n", pack_path.c_str());
        return;
    }
    uint32_t hdr[3] = {};
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1u) {
        std::fclose(f);
        std::fprintf(stderr, "[flashnext] Warning: %s is not a DF2P v1 pack; DFlash2 disabled\n", pack_path.c_str());
        return;
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) {
        std::fclose(f);
        return;
    }
    const uint64_t data_off = 12ull + static_cast<uint64_t>(hdr[2]);

    auto d = std::make_unique<DFlash2State>();
    d->path = pack_path;
    std::map<std::string, std::string> cfg;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            cfg[b] = c;
            if (std::string(b) == "taps") {
                d->taps.clear();
                for (const char* q = c; *q;) {
                    d->taps.push_back(std::atoi(q));
                    while (*q && *q != ',') ++q;
                    if (*q == ',') ++q;
                }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            Df2Tensor t;
            t.name = a;
            const std::string dt = b;
            if (dt == "q8_0")      t.ggml_type = static_cast<uint32_t>(GgmlType::Q8_0);
            else if (dt == "q4_0") t.ggml_type = static_cast<uint32_t>(GgmlType::Q4_0);
            else if (dt == "f32")  t.ggml_type = static_cast<uint32_t>(GgmlType::F32);
            else if (dt == "bf16") t.ggml_type = static_cast<uint32_t>(GgmlType::BF16);
            else { std::fclose(f); return; }
            t.rows   = static_cast<uint64_t>(v1);
            t.cols   = static_cast<uint64_t>(v2);
            t.offset = static_cast<uint64_t>(v3);
            t.bytes  = static_cast<uint64_t>(v4);
            d->ten[t.name] = t;
        }
    }

    auto geti = [&](const char* k, int def) { auto it = cfg.find(k); return it == cfg.end() ? def : std::atoi(it->second.c_str()); };
    d->L          = geti("layers", 5);
    d->NH         = geti("heads", 32);
    d->NKV        = geti("kv_heads", 8);
    d->I          = geti("inter", 7680);
    d->window     = geti("window", 2048);
    d->group      = geti("conv_group", 16);
    d->rank       = geti("rank", 256);
    d->mask_token = geti("mask_token", 0);
    if (cfg.count("rope_theta")) d->theta = static_cast<float>(std::atof(cfg["rope_theta"].c_str()));
    if (cfg.count("eps"))        d->eps   = static_cast<float>(std::atof(cfg["eps"].c_str()));

    if (geti("hidden", 0) != n_embd_ || d->NH != 32 || d->NKV != 8 || geti("head_dim", 0) != 128 ||
        d->rank != 256 || d->L > 8 || d->taps.empty() || d->taps.size() > 5) {
        std::fclose(f);
        if (!dflash_path.empty() && dflash_path != "auto") {
            std::fprintf(stderr, "[flashnext] Warning: DF2P pack shape mismatch; DFlash2 disabled\n");
        }
        return;
    }

    // Compile DFlash2 Metal shader library
    ctx_.load_shader_file("fnx_df2", std::string(RAWMETAL_SHADER_DIR) + "/flashnext_dflash2.metal");

    // Layout repacked matrices (Q4_0 fragment-order for MMA or Q8_0 separated) and misc tensors
    auto is_codebook = [](const std::string& n) { return n.find("codebook") != std::string::npos; };
    uint64_t wq_bytes = 0, misc_bytes = 0;
    struct LoadJob { std::string name; uint64_t file_off; uint64_t bytes; uint64_t w_off; uint64_t s_off; bool is_mat; };
    std::vector<LoadJob> jobs;
    for (const auto& [n, t] : d->ten) {
        if (t.ggml_type == static_cast<uint32_t>(GgmlType::Q4_0) && is_codebook(n)) {
            jobs.push_back({n, data_off + t.offset, t.bytes, misc_bytes, 0, false});
            misc_bytes += align_up(t.bytes, 256ull);
        } else if (t.ggml_type == static_cast<uint32_t>(GgmlType::Q4_0)) {
            const uint64_t wo = wq_bytes;
            wq_bytes += align_up(t.rows * t.cols / 2ull, 256ull);
            const uint64_t so = wq_bytes;
            wq_bytes += align_up(t.rows * (t.cols / 32ull) * 2ull, 256ull);
            jobs.push_back({n, data_off + t.offset, t.bytes, wo, so, true});
        } else if (t.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0)) {
            const uint64_t wo = wq_bytes;
            wq_bytes += align_up(t.rows * t.cols, 256ull);
            const uint64_t so = wq_bytes;
            wq_bytes += align_up(t.rows * (t.cols / 32ull) * 2ull, 256ull);
            jobs.push_back({n, data_off + t.offset, t.bytes, wo, so, true});
        } else {
            jobs.push_back({n, data_off + t.offset, t.bytes, misc_bytes, 0, false});
            misc_bytes += align_up(t.bytes, 256ull);
        }
    }

    d->wq   = ctx_.alloc_shared_uninit(static_cast<size_t>(wq_bytes + 4096ull));
    d->pack = ctx_.alloc_shared_uninit(static_cast<size_t>(misc_bytes + 4096ull));
    d->wq_bytes = wq_bytes;
    d->pack_bytes = misc_bytes;
    d->total_bytes += wq_bytes + misc_bytes;

    // Read & repack all DF2P tensors in parallel using pread!
    int df2_fd = ::fileno(f);
    uint8_t* wq_base   = static_cast<uint8_t*>([(id<MTLBuffer>)d->wq contents]);
    uint8_t* pack_base = static_cast<uint8_t*>([(id<MTLBuffer>)d->pack contents]);
    std::atomic<bool> read_ok{true};
    parallel_for_io(static_cast<int>(jobs.size()), [&](int ji) {
        const LoadJob& jb = jobs[static_cast<size_t>(ji)];
        Df2Tensor& t = d->ten.at(jb.name);
        if (!jb.is_mat) {
            if (!pread_all(df2_fd, pack_base + jb.w_off, static_cast<size_t>(jb.bytes), jb.file_off)) {
                read_ok.store(false, std::memory_order_relaxed);
                return;
            }
            t.offset = jb.w_off;
            return;
        }
        std::vector<uint8_t> tmp(static_cast<size_t>(jb.bytes));
        if (!pread_all(df2_fd, tmp.data(), static_cast<size_t>(jb.bytes), jb.file_off)) {
            read_ok.store(false, std::memory_order_relaxed);
            return;
        }
        const uint64_t K = t.cols, rows = t.rows, nb = K / 32ull;
        if (t.ggml_type == static_cast<uint32_t>(GgmlType::Q4_0)) {
            // Fragment order for fnx_df2_mma4s
            const uint64_t nrt = rows / 8ull;
            uint32_t* qw = reinterpret_cast<uint32_t*>(wq_base + jb.w_off);
            uint16_t* sc = reinterpret_cast<uint16_t*>(wq_base + jb.s_off);
            auto code = [&](uint64_t r, uint64_t b, int j) -> uint32_t {
                const uint8_t* blk = tmp.data() + (r * nb + b) * 18ull;
                return (j < 16) ? (blk[2 + j] & 15u) : (blk[2 + j - 16] >> 4);
            };
            for (uint64_t rt = 0; rt < nrt; ++rt) {
                for (uint64_t b = 0; b < nb; ++b) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int qid = lane >> 2;
                        const int fm = (qid & 4) + ((lane >> 1) & 3);
                        const int fn = (qid & 2) * 2 + (lane & 1) * 2;
                        const uint64_t r = rt * 8ull + static_cast<uint64_t>(fm);
                        uint32_t w = 0u;
                        for (int s2 = 0; s2 < 4; ++s2) {
                            for (int e = 0; e < 2; ++e) {
                                w |= code(r, b, 8 * s2 + fn + e) << (4 * (2 * s2 + e));
                            }
                        }
                        qw[(rt * nb + b) * 32ull + static_cast<uint64_t>(lane)] = w;
                    }
                    for (int r8 = 0; r8 < 8; ++r8) {
                        std::memcpy(&sc[(rt * nb + b) * 8ull + static_cast<uint64_t>(r8)],
                                    tmp.data() + ((rt * 8ull + static_cast<uint64_t>(r8)) * nb + b) * 18ull, 2);
                    }
                }
            }
        } else {
            // Repacked Q8_0 for fnx_df2_mm_q8
            int8_t* qs   = reinterpret_cast<int8_t*>(wq_base + jb.w_off);
            uint16_t* sc = reinterpret_cast<uint16_t*>(wq_base + jb.s_off);
            for (uint64_t r = 0; r < rows; ++r) {
                for (uint64_t b = 0; b < nb; ++b) {
                    const uint8_t* src = tmp.data() + (r * nb + b) * 34ull;
                    std::memcpy(&sc[r * nb + b], src, 2);
                    std::memcpy(qs + r * K + b * 32ull, src + 2, 32);
                }
            }
        }
        t.offset = jb.w_off;
        t.sc_offset = jb.s_off;
    });
    std::fclose(f);
    if (!read_ok.load()) {
        std::fprintf(stderr, "[flashnext] Warning: truncated DF2P pack %s; DFlash2 disabled\n", pack_path.c_str());
        return;
    }

    auto cb_it = d->ten.find("candidate_selector.predecessor_codebook");
    d->cb_q4 = (cb_it != d->ten.end() && cb_it->second.ggml_type == static_cast<uint32_t>(GgmlType::Q4_0));

    // Load draft_vocab.bin (if available) and build Q8_0 fragment-order MMA draft head in parallel
    std::vector<int32_t> vocab;
    const std::string vpath = df2_find_draft_vocab(pack_path, model_spec);
    if (!vpath.empty()) {
        if (std::FILE* vf = std::fopen(vpath.c_str(), "rb")) {
            int32_t id = 0;
            while (std::fread(&id, 4, 1, vf) == 1) {
                if (id >= 0 && id < vocab_size_) vocab.push_back(id);
            }
            std::fclose(vf);
        }
    }
    d->nd = vocab.empty() ? vocab_size_ : static_cast<int64_t>(vocab.size());
    d->use_map = !vocab.empty();
    d->vmap = ctx_.alloc_shared(vocab.empty() ? 16u : (4u * vocab.size()));
    if (!vocab.empty()) std::memcpy([(id<MTLBuffer>)d->vmap contents], vocab.data(), 4u * vocab.size());

    const uint64_t nrow = static_cast<uint64_t>(d->nd);
    const uint64_t nb = static_cast<uint64_t>(n_embd_ / 32);
    const uint64_t nrt = (nrow + 7ull) / 8ull;
    const size_t hq_sz  = static_cast<size_t>(nrt * nb * 32ull * 8ull + 4096ull);
    const size_t hsc_sz = static_cast<size_t>(nrt * nb * 8ull * 2ull + 4096ull);
    d->hq  = ctx_.alloc_shared_uninit(hq_sz);
    d->hsc = ctx_.alloc_shared_uninit(hsc_sz);
    std::memset([(id<MTLBuffer>)d->hq contents], 0, hq_sz);
    std::memset([(id<MTLBuffer>)d->hsc contents], 0, hsc_sz);
    d->total_bytes += hq_sz + hsc_sz;

    const uint8_t* lm_base = static_cast<const uint8_t*>([(id<MTLBuffer>)lm_head_.buf contents]) + lm_head_.offset;
    uint8_t* hq_ptr  = static_cast<uint8_t*>([(id<MTLBuffer>)d->hq contents]);
    uint8_t* hsc_ptr = static_cast<uint8_t*>([(id<MTLBuffer>)d->hsc contents]);
    const int n_chunks = 64;
    parallel_for_io(n_chunks, [&](int ci) {
        const uint64_t i0 = (nrow * static_cast<uint64_t>(ci)) / static_cast<uint64_t>(n_chunks);
        const uint64_t i1 = (nrow * static_cast<uint64_t>(ci + 1)) / static_cast<uint64_t>(n_chunks);
        std::vector<float> tmpf(static_cast<size_t>(n_embd_));
        std::vector<uint8_t> blk(static_cast<size_t>(nb * 34ull));
        for (uint64_t i = i0; i < i1; ++i) {
            const uint64_t tok = vocab.empty() ? i : static_cast<uint64_t>(vocab[static_cast<size_t>(i)]);
            gguf_dequantize_row_to_f32(lm_head_.ggml_type, lm_base + tok * lm_head_.row_bytes,
                                       tmpf.data(), static_cast<size_t>(n_embd_));
            quantize_f32_to_q8_0_row(tmpf.data(), n_embd_, blk.data());
            const uint64_t rt = i / 8ull, fmr = i % 8ull;
            for (uint64_t b = 0; b < nb; ++b) {
                std::memcpy(hsc_ptr + ((rt * nb + b) * 8ull + fmr) * 2ull, blk.data() + b * 34ull, 2);
                const int8_t* q8 = reinterpret_cast<const int8_t*>(blk.data() + b * 34ull + 2ull);
                for (int lane = 0; lane < 32; ++lane) {
                    const int qid = lane >> 2;
                    const int fm = (qid & 4) + ((lane >> 1) & 3);
                    if (static_cast<uint64_t>(fm) != fmr) continue;
                    const int fn = (qid & 2) * 2 + (lane & 1) * 2;
                    int8_t* dst = reinterpret_cast<int8_t*>(hq_ptr + ((rt * nb + b) * 32ull + static_cast<uint64_t>(lane)) * 8ull);
                    for (int s2 = 0; s2 < 4; ++s2) {
                        for (int e = 0; e < 2; ++e) dst[2 * s2 + e] = q8[8 * s2 + fn + e];
                    }
                }
            }
        }
    });

    // Constant mask token embedding
    d->mask_emb.resize(static_cast<size_t>(n_embd_));
    {
        const uint8_t* emb_base = static_cast<const uint8_t*>([(id<MTLBuffer>)tok_embd_.buf contents]) + tok_embd_.offset;
        const int mt = std::clamp(d->mask_token, 0, vocab_size_ - 1);
        gguf_dequantize_row_to_f32(tok_embd_.ggml_type, emb_base + static_cast<uint64_t>(mt) * tok_embd_.row_bytes,
                                   d->mask_emb.data(), static_cast<size_t>(n_embd_));
    }

    // Working buffers & K/V ring
    auto A = [&](size_t bytes) -> id {
        d->total_bytes += bytes;
        return ctx_.alloc_shared(bytes);
    };
    const size_t N = static_cast<size_t>(n_embd_);
    const size_t B = static_cast<size_t>(DF2_ROWS);
    for (int l = 0; l < d->L; ++l) {
        d->kring[l] = A(static_cast<size_t>(DF2_RING) * 8u * 128u * 4u);
        d->vring[l] = A(static_cast<size_t>(DF2_RING) * 8u * 128u * 4u);
    }
    d->ctxpos = A(4u * DF2_CTX_MAX);
    d->rtctx  = A(4u * DF2_CTX_MAX * 128u);
    d->dpos   = A(4u * 8u);
    d->rtd    = A(4u * 8u * 128u);
    d->bpos   = A(4u * 8u);
    d->rtb    = A(4u * 8u * 128u);
    d->anchor = A(4u * 8u);
    d->fcy    = A(4u * B * N);
    d->hctx   = A(4u * B * N);
    d->kc     = A(4u * B * 1024u);
    d->vc     = A(4u * B * 1024u);
    d->h      = A(4u * B * N);
    d->xn     = A(4u * B * N);
    d->xc     = A(4u * B * N);
    d->dyn    = A(4u * B * 640u);
    d->q      = A(4u * B * 4096u);
    d->qn     = A(4u * B * 4096u);
    d->k      = A(4u * B * 1024u);
    d->v      = A(4u * B * 1024u);
    d->kblk   = A(4u * B * 1024u);
    d->ao     = A(4u * B * 4096u);
    d->o      = A(4u * B * N);
    d->gate   = A(4u * B * static_cast<size_t>(d->I));
    d->up     = A(4u * B * static_cast<size_t>(d->I));
    d->sw     = A(4u * B * static_cast<size_t>(d->I));
    d->mlp    = A(4u * B * N);
    d->fn     = A(4u * (B + 1u) * N);
    d->hsel   = A(4u * B * 256u);
    d->xh     = A(2u * (B + 1u) * std::max<size_t>(d->taps.size() * N, static_cast<size_t>(d->I)) + 4096u);
    d->logits = A(4u * B * static_cast<size_t>(d->nd));
    d->topval = A(4u * DF2_DRAFTS * 16u);
    d->toptok = A(4u * DF2_DRAFTS * 16u);
    d->tkv    = A(4u * DF2_DRAFTS * DF2_TOPB * 16u);
    d->tki    = A(4u * DF2_DRAFTS * DF2_TOPB * 16u);
    d->part   = A(4u * DF2_MAXCH * 8u * 32u * 130u);
    d->outbuf = A(4u * 64u); // [0..31] int32 tok (primary, alt2, alt3, branch1), [32..63] float prob
    d->ndraft = df2_spec_len_;

    for (size_t i = 0; i < d->taps.size(); ++i) {
        if (d->taps[i] >= 0 && d->taps[i] < n_layers_) {
            tap_slot_[d->taps[i]] = static_cast<int>(i);
        }
    }

    std::fprintf(stderr,
                 "[flashnext] Loaded DFlash2 DF2P drafter (%dL, %zu taps, %lld-tok MMA Q8 head, cb=%s, spec=%d, conf=%.2f) | %.1f MiB in %.1f ms\n",
                 d->L, d->taps.size(), static_cast<long long>(d->nd),
                 d->cb_q4 ? "Q4_0" : "BF16", df2_spec_len_, df2_conf_,
                 double(d->total_bytes) / 1048576.0, now_ms() - t0);

    df2_ = std::move(d);
    df2_loaded_ = true;
}

// Encode DFlash2 context update for n <= 8 rows inside an existing compute encoder
static void df2_encode_mmn(MetalContext& ctx, id<MTLComputeCommandEncoder> enc,
                           const FlashNextModel::DFlash2State& d, const std::string& name,
                           id x_buf, uint64_t x_off, uint32_t x_stride,
                           id y_buf, uint32_t y_stride, int ncol, bool reuse_xh) {
    const Df2Tensor& t = d.ten.at(name);
    if (t.ggml_type == static_cast<uint32_t>(GgmlType::Q4_0)) {
        if (!reuse_xh) {
            const uint32_t cnt = static_cast<uint32_t>(ncol) * static_cast<uint32_t>(t.cols);
            id<MTLComputePipelineState> pf = ctx.pipeline("fnx_df2", "fnx_df2_f16");
            [enc setComputePipelineState:pf];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.xh offset:0 atIndex:1];
            [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((cnt + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        const uint64_t xh_off = reuse_xh ? (x_off / 2ull) : 0ull;
        Df2MmArgs ma{static_cast<uint32_t>(t.cols), static_cast<uint32_t>(t.rows), y_stride, static_cast<uint32_t>(t.cols)};
        id<MTLComputePipelineState> pm = ctx.pipeline("fnx_df2", "fnx_df2_mma4s");
        [enc setComputePipelineState:pm];
        [enc setBuffer:(id<MTLBuffer>)d.wq offset:static_cast<NSUInteger>(t.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)d.wq offset:static_cast<NSUInteger>(t.sc_offset) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)d.xh offset:static_cast<NSUInteger>(xh_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        const NSUInteger gx = static_cast<NSUInteger>(((t.rows + 7ull) / 8ull + 1ull) / 2ull);
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        Df2MmArgs ma{static_cast<uint32_t>(t.cols), static_cast<uint32_t>(t.rows), y_stride, x_stride};
        id<MTLComputePipelineState> pm = ctx.pipeline_u32_constants(
            "fnx_df2", "fnx_df2_mm_q8", "df2_mm_q8#c" + std::to_string(ncol), {{0u, static_cast<uint32_t>(ncol)}});
        [enc setComputePipelineState:pm];
        [enc setBuffer:(id<MTLBuffer>)d.wq offset:static_cast<NSUInteger>(t.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)d.wq offset:static_cast<NSUInteger>(t.sc_offset) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((t.rows + 15ull) / 16ull), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void df2_encode_rms_h(MetalContext& ctx, id<MTLComputeCommandEncoder> enc,
                             const FlashNextModel::DFlash2State& d, uint32_t N,
                             id x_buf, id y_buf, const char* wname, int rows) {
    Df2RmsArgs ra{N, d.eps};
    id<MTLComputePipelineState> pr = ctx.pipeline("fnx_df2", "fnx_df2_rms_h");
    [enc setComputePipelineState:pr];
    [enc setBuffer:(id<MTLBuffer>)x_buf offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)d.pack offset:static_cast<NSUInteger>(d.ten.at(wname).offset) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y_buf offset:0 atIndex:2];
    [enc setBytes:&ra length:sizeof(ra) atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)d.xh offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void df2_encode_ctx_chunk(MetalContext& ctx, id<MTLComputeCommandEncoder> enc,
                                 const FlashNextModel::DFlash2State& d, uint32_t N,
                                 id taps_buf, uint64_t taps_off, int n,
                                 id pos_buf, uint64_t pos_off, id rt_buf, uint64_t rt_off) {
    const uint32_t tap_n = static_cast<uint32_t>(d.taps.size()) * N;
    df2_encode_mmn(ctx, enc, d, "fc.weight", taps_buf, taps_off, tap_n, d.fcy, N, n, false);
    df2_encode_rms_h(ctx, enc, d, N, d.fcy, d.hctx, "hidden_norm.weight", n);
    id<MTLComputePipelineState> p_nr = ctx.pipeline("fnx_df2", "fnx_df2_norm_rope");
    id<MTLComputePipelineState> p_cp = ctx.pipeline("fnx_df2", "fnx_df2_copy_rows");
    for (int l = 0; l < d.L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        df2_encode_mmn(ctx, enc, d, p + "self_attn.k_proj.weight", d.hctx, 0, N, d.kc, 1024u, n, true);
        df2_encode_mmn(ctx, enc, d, p + "self_attn.v_proj.weight", d.hctx, 0, N, d.vc, 1024u, n, true);

        Df2NrArgs na{1024u, static_cast<uint32_t>(DF2_RING), 8u, d.eps, 1u};
        [enc setComputePipelineState:p_nr];
        [enc setBuffer:(id<MTLBuffer>)d.kc offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)d.pack offset:static_cast<NSUInteger>(d.ten.at(p + "self_attn.k_norm.weight").offset) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)pos_buf offset:static_cast<NSUInteger>(pos_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)rt_buf offset:static_cast<NSUInteger>(rt_off) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)d.kring[l] offset:0 atIndex:4];
        [enc setBytes:&na length:sizeof(na) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n), 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        Df2CopyArgs ca{static_cast<uint32_t>(DF2_RING), static_cast<uint32_t>(n), 1024u};
        [enc setComputePipelineState:p_cp];
        [enc setBuffer:(id<MTLBuffer>)d.vc offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)d.vring[l] offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)pos_buf offset:static_cast<NSUInteger>(pos_off) atIndex:2];
        [enc setBytes:&ca length:sizeof(ca) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n * 1024 + 255) / 256), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void FlashNextModel::df2_context(id taps_buf, uint64_t taps_off, int n, int pos0) {
    if (!df2_loaded_ || n <= 0) return;
    DFlash2State& d = *df2_;
    int32_t* pos = static_cast<int32_t*>([(id<MTLBuffer>)d.dpos contents]);
    float* rt    = static_cast<float*>([(id<MTLBuffer>)d.rtd contents]);
    for (int i = 0; i < n; ++i) pos[i] = static_cast<int32_t>(pos0 + i);
    df2_rope_rows(pos, n, d.theta, rt);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        df2_encode_ctx_chunk(ctx_, enc, d, static_cast<uint32_t>(n_embd_),
                             taps_buf, taps_off, n, d.dpos, 0, d.rtd, 0);
        [enc endEncoding];
        ctx_.commit_and_wait(cb, "fnx_df2_ctx");
    }
}

void FlashNextModel::df2_draft(int n_new, int pos0, int anchor_tok, Df2DraftOut& out,
                               bool overlap_anchor_ple) {
    const double t_dr0 = now_ms();
    DFlash2State& d = *df2_;
    const int s = pos0 + n_new;
    const uint32_t N = static_cast<uint32_t>(n_embd_);

    // Prepare positions & RoPE tables
    if (n_new > 0) {
        int32_t* dp = static_cast<int32_t*>([(id<MTLBuffer>)d.dpos contents]);
        for (int i = 0; i < 8; ++i) dp[i] = static_cast<int32_t>(pos0 + std::min(i, n_new - 1));
        df2_rope_rows(dp, 8, d.theta, static_cast<float*>([(id<MTLBuffer>)d.rtd contents]));
    }
    int32_t* bp = static_cast<int32_t*>([(id<MTLBuffer>)d.bpos contents]);
    for (int i = 0; i < 8; ++i) bp[i] = static_cast<int32_t>(s + i);
    df2_rope_rows(bp, 8, d.theta, static_cast<float*>([(id<MTLBuffer>)d.rtb contents]));

    int32_t* an = static_cast<int32_t*>([(id<MTLBuffer>)d.anchor contents]);
    an[0] = static_cast<int32_t>(anchor_tok);
    an[1] = static_cast<int32_t>(s);
    an[2] = static_cast<int32_t>(d.floor);

    // Fill 8 block embeddings: row 0 = anchor_tok, rows 1..7 = mask_emb
    // Also mirror row 0 straight into buf_R_[0] when overlapping anchor PLE so run_window skips row 0!
    {
        float* h = static_cast<float*>([(id<MTLBuffer>)d.h contents]);
        const uint8_t* emb_base = static_cast<const uint8_t*>([(id<MTLBuffer>)tok_embd_.buf contents]) + tok_embd_.offset;
        const int tok = std::clamp(anchor_tok, 0, vocab_size_ - 1);
        gguf_dequantize_row_to_f32(tok_embd_.ggml_type, emb_base + static_cast<uint64_t>(tok) * tok_embd_.row_bytes,
                                   h, static_cast<size_t>(n_embd_));
        if (overlap_anchor_ple) {
            float* R_ptr = static_cast<float*>([(id<MTLBuffer>)buf_R_ contents]);
            for (int c = 0; c < hc_; ++c) {
                std::memcpy(R_ptr + static_cast<size_t>(c * n_embd_), h, static_cast<size_t>(n_embd_) * sizeof(float));
            }
        }
        for (int i = 1; i < DF2_ROWS; ++i) {
            std::memcpy(h + static_cast<size_t>(i) * N, d.mask_emb.data(), N * 4u);
        }
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (n_new > 0) {
            df2_encode_ctx_chunk(ctx_, enc, d, N, buf_taps_, 0, n_new, d.dpos, 0, d.rtd, 0);
        }

        const int B = DF2_ROWS;
        id<MTLComputePipelineState> p_cv  = ctx_.pipeline("fnx_df2", "fnx_df2_conv");
        id<MTLComputePipelineState> p_cvh = ctx_.pipeline("fnx_df2", "fnx_df2_conv_h");
        id<MTLComputePipelineState> p_nr  = ctx_.pipeline("fnx_df2", "fnx_df2_norm_rope");
        id<MTLComputePipelineState> p_ap  = ctx_.pipeline("fnx_df2", "fnx_df2_attn_part");
        id<MTLComputePipelineState> p_amh = ctx_.pipeline("fnx_df2", "fnx_df2_attn_merge_h");
        id<MTLComputePipelineState> p_swh = ctx_.pipeline("fnx_df2", "fnx_df2_swiglu_h");

        auto enc_conv = [&](id x_buf, id dyn_buf, uint64_t dyn_off, uint64_t base_off, id resid_buf, id out_buf, bool fuse_h) {
            Df2ConvArgs ca{static_cast<uint32_t>(B), N, static_cast<uint32_t>(d.group), 640u, resid_buf ? 1u : 0u};
            [enc setComputePipelineState:(fuse_h ? p_cvh : p_cv)];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)dyn_buf offset:static_cast<NSUInteger>(dyn_off) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.pack offset:static_cast<NSUInteger>(base_off) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)(resid_buf ? resid_buf : x_buf) offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:4];
            [enc setBytes:&ca length:sizeof(ca) atIndex:5];
            if (fuse_h) [enc setBuffer:(id<MTLBuffer>)d.xh offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(B) * N + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        for (int l = 0; l < d.L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const uint64_t base_a = d.ten.at(p + "attention_conv.base_kernel").offset;
            const uint64_t base_m = d.ten.at(p + "mlp_conv.base_kernel").offset;

            df2_encode_rms_h(ctx_, enc, d, N, d.h, d.xn, (p + "input_layernorm.weight").c_str(), B);
            df2_encode_mmn(ctx_, enc, d, p + "attention_conv.kernel_projection.weight", d.xn, 0, N, d.dyn, 640u, B, true);
            enc_conv(d.xn, d.dyn, 0, base_a, nil, d.xc, true);

            df2_encode_mmn(ctx_, enc, d, p + "self_attn.q_proj.weight", d.xc, 0, N, d.q, 4096u, B, true);
            df2_encode_mmn(ctx_, enc, d, p + "self_attn.k_proj.weight", d.xc, 0, N, d.k, 1024u, B, true);
            df2_encode_mmn(ctx_, enc, d, p + "self_attn.v_proj.weight", d.xc, 0, N, d.v, 1024u, B, true);

            Df2NrArgs qa{4096u, 0u, 32u, d.eps, 1u};
            Df2NrArgs ka{1024u, 0u, 8u,  d.eps, 1u};
            [enc setComputePipelineState:p_nr];
            [enc setBuffer:(id<MTLBuffer>)d.q offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.pack offset:static_cast<NSUInteger>(d.ten.at(p + "self_attn.q_norm.weight").offset) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.bpos offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)d.rtb offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)d.qn offset:0 atIndex:4];
            [enc setBytes:&qa length:sizeof(qa) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setBuffer:(id<MTLBuffer>)d.k offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.pack offset:static_cast<NSUInteger>(d.ten.at(p + "self_attn.k_norm.weight").offset) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.bpos offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)d.rtb offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)d.kblk offset:0 atIndex:4];
            [enc setBytes:&ka length:sizeof(ka) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(B), 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            Df2AttnArgs aa{static_cast<uint32_t>(DF2_RING), static_cast<uint32_t>(d.window)};
            [enc setComputePipelineState:p_ap];
            [enc setBuffer:(id<MTLBuffer>)d.qn offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.kring[l] offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.vring[l] offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)d.kblk offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)d.v offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)d.anchor offset:4 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)d.part offset:0 atIndex:6];
            [enc setBytes:&aa length:sizeof(aa) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(8, static_cast<NSUInteger>(DF2_MAXCH), 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:p_amh];
            [enc setBuffer:(id<MTLBuffer>)d.part offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.anchor offset:4 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.ao offset:0 atIndex:2];
            [enc setBytes:&aa length:sizeof(aa) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)d.xh offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            df2_encode_mmn(ctx_, enc, d, p + "self_attn.o_proj.weight", d.ao, 0, 4096u, d.o, N, B, true);
            enc_conv(d.o, d.dyn, 320u * 4u, base_a + 2ull * N * 4ull, d.h, d.h, false);

            df2_encode_rms_h(ctx_, enc, d, N, d.h, d.xn, (p + "post_attention_layernorm.weight").c_str(), B);
            df2_encode_mmn(ctx_, enc, d, p + "mlp_conv.kernel_projection.weight", d.xn, 0, N, d.dyn, 640u, B, true);
            enc_conv(d.xn, d.dyn, 0, base_m, nil, d.xc, true);

            df2_encode_mmn(ctx_, enc, d, p + "mlp.gate_proj.weight", d.xc, 0, N, d.gate, static_cast<uint32_t>(d.I), B, true);
            df2_encode_mmn(ctx_, enc, d, p + "mlp.up_proj.weight",   d.xc, 0, N, d.up,   static_cast<uint32_t>(d.I), B, true);

            Df2SwArgs swa{static_cast<uint32_t>(B * d.I)};
            [enc setComputePipelineState:p_swh];
            [enc setBuffer:(id<MTLBuffer>)d.gate offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.up offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.sw offset:0 atIndex:2];
            [enc setBytes:&swa length:sizeof(swa) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)d.xh offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((swa.n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            df2_encode_mmn(ctx_, enc, d, p + "mlp.down_proj.weight", d.sw, 0, static_cast<uint32_t>(d.I), d.mlp, N, B, true);
            enc_conv(d.mlp, d.dyn, 320u * 4u, base_m + 2ull * N * 4ull, d.h, d.h, false);
        }

        // Final norm (writes both fn and xh) -> Q8_0 MMA draft head -> top-16 -> candidate selector
        df2_encode_rms_h(ctx_, enc, d, N, d.h, d.fn, "norm.weight", B);
        const int ND = d.ndraft;

        {
            Df2MmArgs ha{N, static_cast<uint32_t>(d.nd), static_cast<uint32_t>(d.nd), N};
            id<MTLComputePipelineState> ph = ctx_.pipeline("fnx_df2", "fnx_df2_mma8");
            [enc setComputePipelineState:ph];
            [enc setBuffer:(id<MTLBuffer>)d.hq offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.hsc offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.xh offset:static_cast<NSUInteger>(N * 2u) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)d.logits offset:0 atIndex:3];
            [enc setBytes:&ha length:sizeof(ha) atIndex:4];
            const NSUInteger gx = static_cast<NSUInteger>(((static_cast<uint64_t>(d.nd) + 7ull) / 8ull + 7ull) / 8ull);
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        {
            Df2TkArgs ta{static_cast<int32_t>(d.nd)};
            Df2TkMArgs tma{d.use_map ? 1 : 0};
            id<MTLComputePipelineState> p_tp = ctx_.pipeline("fnx_df2", "fnx_df2_topk_part");
            id<MTLComputePipelineState> p_tm = ctx_.pipeline("fnx_df2", "fnx_df2_topk_merge");
            [enc setComputePipelineState:p_tp];
            [enc setBuffer:(id<MTLBuffer>)d.logits offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.tkv offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.tki offset:0 atIndex:2];
            [enc setBytes:&ta length:sizeof(ta) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ND), static_cast<NSUInteger>(DF2_TOPB), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_tm];
            [enc setBuffer:(id<MTLBuffer>)d.tkv offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.tki offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.vmap offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)d.topval offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)d.toptok offset:0 atIndex:4];
            [enc setBytes:&tma length:sizeof(tma) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ND), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        df2_encode_mmn(ctx_, enc, d, "candidate_selector.hidden_projection.weight",
                       d.fn, static_cast<uint64_t>(N) * 4ull, N, d.hsel, 256u, ND, true);

        {
            Df2SelArgs sa{static_cast<uint32_t>(d.rank), static_cast<uint32_t>(ND)};
            id<MTLComputePipelineState> ps = ctx_.pipeline("fnx_df2", d.cb_q4 ? "fnx_df2_select_q4" : "fnx_df2_select_bf16");
            [enc setComputePipelineState:ps];
            [enc setBuffer:(id<MTLBuffer>)d.hsel offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)d.topval offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)d.toptok offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)d.pack offset:static_cast<NSUInteger>(d.ten.at("candidate_selector.predecessor_codebook").offset) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)d.pack offset:static_cast<NSUInteger>(d.ten.at("candidate_selector.successor_codebook").offset) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)d.anchor offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)d.outbuf offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)d.outbuf offset:(32 * 4) atIndex:7];
            [enc setBytes:&sa length:sizeof(sa) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        if (overlap_anchor_ple && ple_on_) {
            // Overlap anchor PLE NVMe gather on CPU while GPU runs the ~4.5 ms DFlash2 block!
            [cb commit];
            gather_ple_rows(&anchor_tok, 1, static_cast<float*>([(id<MTLBuffer>)buf_ple_emb_ contents]), 0);
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) {
                NSError* err = [cb error];
                throw std::runtime_error(std::string("Metal command buffer error in fnx_df2_draft: ") +
                                         (err ? [[err localizedDescription] UTF8String] : "unknown"));
            }
        } else {
            ctx_.commit_and_wait(cb, "fnx_df2_draft");
        }
    }

    const double dt_dr = now_ms() - t_dr0;
    if (dt_dr > 0.5 && dt_dr < 40.0) draft_ema_ms_ = 0.85 * draft_ema_ms_ + 0.15 * dt_dr;

    const int32_t* ot = static_cast<const int32_t*>([(id<MTLBuffer>)d.outbuf contents]);
    const float*   op = static_cast<const float*>([(id<MTLBuffer>)d.outbuf contents]) + 32;
    out = Df2DraftOut{};
    for (int i = 0; i < d.ndraft; ++i) {
        out.tok[i]  = static_cast<int>(ot[i]);
        out.prob[i] = op[i];
        out.alt2[i] = static_cast<int>(ot[8 + i]);
        out.p2[i]   = op[8 + i];
        out.alt3[i] = static_cast<int>(ot[16 + i]);
        out.p3[i]   = op[16 + i];
        out.b1[i]   = static_cast<int>(ot[24 + i]);
        out.pb1[i]  = op[24 + i];
    }
}

void FlashNextModel::alloc_tree_scratch() {
    if (buf_gdn_fork_st_ != nil) return;
    const size_t st_elem_b = gdn_bf16_ ? 2u : 4u;
    buf_gdn_fork_st_     = ctx_.alloc_private(4u * 128u * static_cast<size_t>(ssm_v_heads_) * 128u * st_elem_b);
    buf_gdn_fork_hst_    = ctx_.alloc_private(4u * static_cast<size_t>(ssm_v_heads_) * 384u * 3u * 4u);
    buf_qsa_tree_pooled_ = ctx_.alloc_private(static_cast<size_t>(MAX_WIN) * 2u * 128u * 2u);
}

// =================================================================================================
// Native qwen4exp GGUF MTP Sidecar Loader, KV Catch-Up & Chained Drafter
// Supports both embedded blk.<n_layers>.* in Shard 1 and external --mtp <sidecar.gguf> (zero-copy mmap).
// =================================================================================================
namespace {

struct SidecarGgufTensor {
    std::string name;
    std::vector<uint64_t> dims; // row-major (reversed GGML ne[])
    uint32_t ggml_type = 0;
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
};

static bool gguf_skip_val(std::FILE* f, uint32_t vtype, std::string* str_out = nullptr, uint64_t* u64_out = nullptr) {
    auto rd = [&](void* p, size_t n) -> bool { return std::fread(p, 1, n, f) == n; };
    switch (vtype) {
        case 0: case 1: case 7: { uint8_t v = 0; if (!rd(&v, 1)) return false; if (u64_out) *u64_out = v; return true; }
        case 2: case 3:         { uint16_t v = 0; if (!rd(&v, 2)) return false; if (u64_out) *u64_out = v; return true; }
        case 4: case 5: case 6: { uint32_t v = 0; if (!rd(&v, 4)) return false; if (u64_out) *u64_out = v; return true; }
        case 10: case 11: case 12: { uint64_t v = 0; if (!rd(&v, 8)) return false; if (u64_out) *u64_out = v; return true; }
        case 8: {
            uint64_t len = 0;
            if (!rd(&len, 8) || len > (64ull << 20)) return false;
            if (str_out) {
                str_out->resize(static_cast<size_t>(len));
                if (len > 0 && !rd(str_out->data(), static_cast<size_t>(len))) return false;
            } else if (len > 0 && ::fseeko(f, static_cast<off_t>(len), SEEK_CUR) != 0) {
                return false;
            }
            return true;
        }
        case 9: {
            uint32_t etype = 0; uint64_t count = 0;
            if (!rd(&etype, 4) || !rd(&count, 8)) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!gguf_skip_val(f, etype)) return false;
            }
            return true;
        }
        default: return false;
    }
}

static bool parse_sidecar_gguf_header(const std::string& path,
                                      std::unordered_map<std::string, SidecarGgufTensor>& out_map) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    auto rd = [&](void* p, size_t n) -> bool { return std::fread(p, 1, n, f) == n; };
    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !rd(&ver, 4) || (ver != 2 && ver != 3) ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8) || n_tensors > 100000) {
        std::fclose(f);
        return false;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        if (!gguf_skip_val(f, 8, &key)) { std::fclose(f); return false; }
        uint32_t vtype = 0;
        if (!rd(&vtype, 4)) { std::fclose(f); return false; }
        uint64_t u64v = 0;
        if (!gguf_skip_val(f, vtype, nullptr, (key == "general.alignment") ? &u64v : nullptr)) {
            std::fclose(f);
            return false;
        }
        if (key == "general.alignment" && u64v >= 1 && (u64v & (u64v - 1)) == 0) alignment = u64v;
    }
    std::vector<SidecarGgufTensor> list;
    list.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        SidecarGgufTensor t;
        if (!gguf_skip_val(f, 8, &t.name)) { std::fclose(f); return false; }
        uint32_t nd = 0;
        if (!rd(&nd, 4) || nd == 0 || nd > 4) { std::fclose(f); return false; }
        uint64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd; ++d) {
            if (!rd(&ne[d], 8)) { std::fclose(f); return false; }
        }
        uint64_t rel_off = 0;
        if (!rd(&t.ggml_type, 4) || !rd(&rel_off, 8)) { std::fclose(f); return false; }
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.dims[d] = ne[nd - 1 - d];
        uint64_t outer = 1;
        for (uint32_t d = 1; d < nd; ++d) outer *= ne[d];
        t.nbytes = outer * ggml_row_bytes(t.ggml_type, ne[0]);
        t.file_offset = rel_off; // shifted by data_off below
        list.push_back(std::move(t));
    }
    const uint64_t hdr_end = static_cast<uint64_t>(::ftello(f));
    std::fclose(f);
    const uint64_t data_off = align_up(hdr_end, alignment);
    for (auto& t : list) {
        t.file_offset += data_off;
        out_map[t.name] = std::move(t);
    }
    return true;
}

static std::string find_mtp_sidecar_gguf(const std::string& req_path, const std::string& model_spec) {
    namespace fs = std::filesystem;
    if (req_path == "off" || req_path == "none") return "";
    if (!req_path.empty() && req_path != "auto") {
        if (fs::is_regular_file(req_path)) return req_path;
        if (fs::is_directory(req_path)) {
            for (const auto& e : fs::directory_iterator(req_path)) {
                if (e.is_regular_file() && e.path().extension() == ".gguf") return e.path().string();
            }
        }
        return "";
    }
    if (const char* env = std::getenv("RAWMETAL_FNX_MTP"); env && *env) {
        std::string s(env);
        if (s == "off" || s == "none") return "";
        if (fs::is_regular_file(s)) return s;
    }
    // Auto-check beside model & ../../mtp directories for *mtp*.gguf
    std::vector<fs::path> dirs;
    fs::path mp(model_spec);
    fs::path base = fs::is_directory(mp) ? mp : mp.parent_path();
    if (!base.empty()) {
        dirs.push_back(base);
        dirs.push_back(base.parent_path() / "mtp");
        dirs.push_back(base.parent_path().parent_path() / "mtp");
    }
    for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (const auto& e : fs::directory_iterator(d, ec)) {
            if (!e.is_regular_file(ec)) continue;
            const std::string fn = e.path().filename().string();
            if (e.path().extension() == ".gguf" &&
                (fn.find("mtp") != std::string::npos || fn.find("MTP") != std::string::npos ||
                 fn.find("nextn") != std::string::npos)) {
                return e.path().string();
            }
        }
    }
    return "";
}

} // namespace

void FlashNextModel::init_mtp(const GgufModelMeta& meta, const std::string& mtp_path,
                              const std::string& model_spec, int req_depth) {
    if (mtp_path == "off" || mtp_path == "none") return;
    if (const char* e = std::getenv("RAWMETAL_FNX_MTP"); e && (std::string(e) == "off" || std::string(e) == "none")) {
        return;
    }

    const double t0 = now_ms();
    const std::string emb_prefix = "blk." + std::to_string(n_layers_) + ".";
    const bool has_embedded = (!streaming_) && (meta.by_canonical.find(emb_prefix + "nextn.eh_proj.weight") != meta.by_canonical.end());
    const std::string sidecar_path = find_mtp_sidecar_gguf(mtp_path, model_spec);
    const bool use_sidecar = !sidecar_path.empty() && ((mtp_path != "auto" && !mtp_path.empty()) || !has_embedded);
    if (!use_sidecar && !has_embedded) return;

    auto m = std::make_unique<MtpState>();
    std::string prefix = emb_prefix;
    std::unordered_map<std::string, SidecarGgufTensor> side_map;

    auto bind_sidecar_range = [&](uint64_t file_off, uint64_t span) -> std::pair<id, uint64_t> {
        for (const auto& c : m->sidecar_chunks) {
            if (file_off >= c.base && file_off + span <= c.base + c.len) {
                return {c.buf, file_off - c.base};
            }
        }
        throw std::runtime_error("FlashNext MTP: sidecar range does not fit mmap chunk");
    };

    if (use_sidecar) {
        if (!parse_sidecar_gguf_header(sidecar_path, side_map)) {
            std::fprintf(stderr, "[flashnext] Warning: cannot parse MTP sidecar GGUF %s\n", sidecar_path.c_str());
            return;
        }
        // Detect block prefix (e.g. blk.48. or blk.4. or blk.0.)
        std::string found_p;
        for (const auto& kv : side_map) {
            const std::string suf = "nextn.eh_proj.weight";
            if (kv.first.size() >= suf.size() &&
                kv.first.compare(kv.first.size() - suf.size(), suf.size(), suf) == 0) {
                found_p = kv.first.substr(0, kv.first.size() - suf.size());
                break;
            }
        }
        if (found_p.empty()) {
            std::fprintf(stderr, "[flashnext] Warning: MTP sidecar %s missing nextn.eh_proj.weight\n", sidecar_path.c_str());
            return;
        }
        prefix = found_p;
        m->from_sidecar = true;
        m->source_path = sidecar_path;
        m->sidecar_fd = ::open(sidecar_path.c_str(), O_RDONLY);
        if (m->sidecar_fd < 0) return;
        struct stat st{};
        if (fstat(m->sidecar_fd, &st) != 0) return;
        m->sidecar_mmap_len = static_cast<size_t>(align_up(static_cast<uint64_t>(st.st_size), kPage16K));
        m->sidecar_mmap = ::mmap(nullptr, m->sidecar_mmap_len, PROT_READ, MAP_SHARED, m->sidecar_fd, 0);
        if (m->sidecar_mmap == MAP_FAILED) { m->sidecar_mmap = nullptr; return; }
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        const uint64_t max_buf = ([dev maxBufferLength] / kPage16K) * kPage16K;
        const uint64_t overlap = std::min<uint64_t>(max_buf / 4ull, 1ull << 30);
        const uint64_t stride = ((max_buf - overlap) / kPage16K) * kPage16K;
        for (uint64_t base = 0; base < m->sidecar_mmap_len; ) {
            const uint64_t len = std::min<uint64_t>(max_buf, m->sidecar_mmap_len - base);
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(static_cast<uint8_t*>(m->sidecar_mmap) + base)
                                                     length:static_cast<NSUInteger>(len)
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
            if (!b) return;
            m->sidecar_chunks.push_back({base, len, b});
            if (base + len >= m->sidecar_mmap_len) break;
            base += stride;
        }
        m->total_bytes = static_cast<uint64_t>(st.st_size);
    } else {
        m->source_path = meta.shard_paths[0] + " (embedded " + prefix + ")";
    }

    auto make_ref = [&](const std::string& name, bool required = true) -> TensorRef {
        TensorRef tr;
        if (use_sidecar) {
            auto it = side_map.find(name);
            if (it == side_map.end()) {
                if (required) throw std::runtime_error("FlashNext MTP: missing sidecar tensor " + name);
                return tr;
            }
            const auto& e = it->second;
            tr.ggml_type = e.ggml_type;
            tr.bytes = e.nbytes;
            tr.file_offset = e.file_offset;
            if (e.dims.size() >= 2) {
                tr.cols = static_cast<uint32_t>(e.dims.back());
                uint64_t outer = 1;
                for (size_t d = 0; d + 1 < e.dims.size(); ++d) outer *= e.dims[d];
                tr.rows = static_cast<uint32_t>(outer);
                tr.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, tr.cols));
            } else if (e.dims.size() == 1) {
                tr.rows = 1;
                tr.cols = static_cast<uint32_t>(e.dims[0]);
                tr.row_bytes = static_cast<uint32_t>(e.nbytes);
            }
            auto [b, off] = bind_sidecar_range(e.file_offset, e.nbytes);
            tr.buf = b;
            tr.offset = off;
            return tr;
        }
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) {
            if (required) throw std::runtime_error("FlashNext MTP: missing embedded tensor " + name);
            return tr;
        }
        return make_tensor_ref(meta.tensors[it->second], false);
    };

    try {
        m->eh_proj      = make_ref(prefix + "nextn.eh_proj.weight");
        m->enorm        = make_ref(prefix + "nextn.enorm.weight");
        m->hnorm        = make_ref(prefix + "nextn.hnorm.weight");
        m->hc_head_norm = make_ref(prefix + "nextn.hc_head_norm.weight");
        m->hc_head_down = make_ref(prefix + "nextn.hc_head_down.weight");
        m->hc_head_up   = make_ref(prefix + "nextn.hc_head_up.weight");
        m->lm_head_override = make_ref(prefix + "nextn.shared_head_head.weight", false);

        auto slice_rows = [](const TensorRef& base, uint32_t row0, uint32_t nrows) -> TensorRef {
            TensorRef r = base;
            const uint64_t byte_off = static_cast<uint64_t>(row0) * static_cast<uint64_t>(base.row_bytes);
            r.offset      = base.offset + byte_off;
            r.file_offset = base.file_offset + byte_off;
            r.rows        = nrows;
            r.bytes       = static_cast<uint64_t>(nrows) * static_cast<uint64_t>(base.row_bytes);
            return r;
        };

        LayerWeights& lw = m->layer;
        lw.is_qsa = true;
        lw.sub_idx = 0;
        lw.hc_attn_norm   = make_ref(prefix + "hc_attn_norm.weight");
        lw.hc_attn_up     = make_ref(prefix + "hc_attn_up.weight");
        {
            const TensorRef merged = make_ref(prefix + "hc_attn_down_inject.weight", false);
            if (merged.buf != nil) {
                lw.hc_attn_down   = slice_rows(merged, 0u, static_cast<uint32_t>(hc_lr_));
                lw.hc_attn_inject = slice_rows(merged, static_cast<uint32_t>(hc_lr_), static_cast<uint32_t>(hc_));
            } else {
                lw.hc_attn_down   = make_ref(prefix + "hc_attn_down.weight");
                lw.hc_attn_inject = make_ref(prefix + "hc_attn_inject.weight");
            }
        }

        lw.attn_q         = make_ref(prefix + "attn_q.weight");
        lw.attn_k         = make_ref(prefix + "attn_k.weight");
        lw.attn_v         = make_ref(prefix + "attn_v.weight");
        lw.idx_q_proj     = make_ref(prefix + "indexer.q_proj.weight");
        lw.idx_k_proj     = make_ref(prefix + "indexer.k_proj.weight");
        lw.attn_q_norm    = make_ref(prefix + "attn_q_norm.weight");
        lw.attn_k_norm    = make_ref(prefix + "attn_k_norm.weight");
        lw.idx_q_norm     = make_ref(prefix + "indexer.q_norm.weight");
        lw.idx_k_norm     = make_ref(prefix + "indexer.k_norm.weight");
        lw.attn_output    = make_ref(prefix + "attn_output.weight");

        lw.hc_ffn_norm    = make_ref(prefix + "hc_ffn_norm.weight");
        lw.hc_ffn_up      = make_ref(prefix + "hc_ffn_up.weight");
        {
            const TensorRef merged = make_ref(prefix + "hc_ffn_down_inject.weight", false);
            if (merged.buf != nil) {
                lw.hc_ffn_down   = slice_rows(merged, 0u, static_cast<uint32_t>(hc_lr_));
                lw.hc_ffn_inject = slice_rows(merged, static_cast<uint32_t>(hc_lr_), static_cast<uint32_t>(hc_));
            } else {
                lw.hc_ffn_down   = make_ref(prefix + "hc_ffn_down.weight");
                lw.hc_ffn_inject = make_ref(prefix + "hc_ffn_inject.weight");
            }
        }

        lw.router_w       = make_ref(prefix + "ffn_gate_inp.weight");
        lw.shexp_gate_inp = make_ref(prefix + "ffn_gate_inp_shexp.weight");
        lw.shexp_gate     = make_ref(prefix + "ffn_gate_shexp.weight");
        lw.shexp_up       = make_ref(prefix + "ffn_up_shexp.weight");
        lw.shexp_down     = make_ref(prefix + "ffn_down_shexp.weight");

        const TensorRef ge = make_ref(prefix + "ffn_gate_exps.weight");
        const TensorRef ue = make_ref(prefix + "ffn_up_exps.weight");
        const TensorRef de = make_ref(prefix + "ffn_down_exps.weight");
        lw.exp_gu_type      = ge.ggml_type;
        lw.exp_dn_type      = de.ggml_type;
        lw.exp_gu_row_bytes = static_cast<uint32_t>(ggml_row_bytes(ge.ggml_type, static_cast<uint64_t>(n_embd_)));
        lw.exp_dn_row_bytes = static_cast<uint32_t>(ggml_row_bytes(de.ggml_type, static_cast<uint64_t>(n_ff_)));
        lw.exp_gu_stride    = static_cast<uint64_t>(n_ff_) * static_cast<uint64_t>(lw.exp_gu_row_bytes);
        lw.exp_dn_stride    = static_cast<uint64_t>(n_embd_) * static_cast<uint64_t>(lw.exp_dn_row_bytes);
        const uint64_t lo   = std::min({ge.file_offset, ue.file_offset, de.file_offset});
        const uint64_t hi   = std::max({ge.file_offset + ge.bytes, ue.file_offset + ue.bytes, de.file_offset + de.bytes});
        auto [cbuf, cbase]  = use_sidecar ? bind_sidecar_range(lo, hi - lo) : bind_mmap_range(lo, hi - lo);
        lw.exp_chunk_buf    = cbuf;
        lw.exp_chunk_base_off = cbase;
        lw.exp_gate_rel     = cbase + (ge.file_offset - lo);
        lw.exp_up_rel       = cbase + (ue.file_offset - lo);
        lw.exp_down_rel     = cbase + (de.file_offset - lo);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[flashnext] Warning: MTP init skipped (%s)\n", ex.what());
        return;
    }

    // Allocate single-layer MTP QSA KV cache + scratch
    const size_t max_blocks = static_cast<size_t>(max_seq_len_ / 4 + 2);
    const size_t HCD = static_cast<size_t>(hc_ * n_embd_);
    m->qsa_kq         = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_));
    m->qsa_vq         = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_));
    m->qsa_ksc        = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * 4u * 2u);
    m->qsa_vsc        = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * 4u * 2u);
    m->qsa_tail       = ctx_.alloc_shared(4u * 128u * 4u);
    m->qsa_dead       = ctx_.alloc_shared(128u * 2u);
    m->qsa_pooled     = ctx_.alloc_private(max_blocks * 128u * 2u);
    m->buf_tok_emb    = ctx_.alloc_shared(static_cast<size_t>(MAX_WIN + 1) * static_cast<size_t>(n_embd_) * 4u);
    m->buf_h_seq      = ctx_.alloc_shared(static_cast<size_t>(MAX_WIN) * HCD * 4u);
    m->buf_eh_in      = ctx_.alloc_private(static_cast<size_t>(MAX_WIN) * HCD * 2u * 4u);
    m->buf_pending_h  = ctx_.alloc_shared(HCD * 4u);
    m->buf_tgt_h_save = ctx_.alloc_shared(static_cast<size_t>(MAX_WIN) * HCD * 4u);
    m->buf_prob_part  = ctx_.alloc_private(128u * 4u);
    m->buf_prob_out   = ctx_.alloc_shared(16u * 4u);
    m->qsa_tail_snap  = ctx_.alloc_shared(4u * 128u * 4u);

    // Optional GPU-repacked Q4_0 shadow lm_head for MTP drafting (opt-in RAWMETAL_FNX_MTP_Q4_HEAD=1; saves 286 MB RAM when off)
    const bool want_q4_head = [] {
        const char* e = std::getenv("RAWMETAL_FNX_MTP_Q4_HEAD");
        return e && std::atoi(e) != 0;
    }();
    if (want_q4_head && m->lm_head_override.buf == nil &&
        lm_head_.ggml_type == static_cast<uint32_t>(GgmlType::Q6_K) &&
        (lm_head_.cols % 256u) == 0u) {
        const uint32_t dst_rb = static_cast<uint32_t>(ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q4_0), lm_head_.cols));
        const uint64_t dst_bytes = static_cast<uint64_t>(lm_head_.rows) * static_cast<uint64_t>(dst_rb);
        m->buf_q4_head = ctx_.alloc_private(static_cast<size_t>(dst_bytes));
        struct FnxRepackArgs { uint32_t rows, cols, src_rb, dst_rb; } ra{
            lm_head_.rows, lm_head_.cols, lm_head_.row_bytes, dst_rb
        };
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            id<MTLComputePipelineState> p_rp = ctx_.pipeline("flashnext", "fnx_repack_q6k_to_q4_0");
            [enc setComputePipelineState:p_rp];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.buf offset:static_cast<NSUInteger>(lm_head_.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)m->buf_q4_head offset:0 atIndex:1];
            [enc setBytes:&ra length:sizeof(ra) atIndex:2];
            const uint32_t tot_blk = lm_head_.rows * (lm_head_.cols >> 5);
            [enc dispatchThreadgroups:MTLSizeMake((tot_blk + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "fnx_mtp_q4_head");
        }
        m->lm_head_override.buf       = m->buf_q4_head;
        m->lm_head_override.offset    = 0;
        m->lm_head_override.bytes     = dst_bytes;
        m->lm_head_override.rows      = lm_head_.rows;
        m->lm_head_override.cols      = lm_head_.cols;
        m->lm_head_override.ggml_type = static_cast<uint32_t>(GgmlType::Q4_0);
        m->lm_head_override.row_bytes = dst_rb;
    }

    m->depth = (req_depth > 0) ? std::clamp(req_depth, 1, MAX_WIN - 1) : ((n_embd_ <= 2048) ? 2 : 5);
    if (const char* e = std::getenv("RAWMETAL_FNX_MTP_DEPTH"); e && std::atoi(e) > 0) {
        m->depth = std::clamp(std::atoi(e), 1, MAX_WIN - 1);
    }
    m->conf = 0.0f;
    m->conf_override = false;
    if (const char* e = std::getenv("RAWMETAL_FNX_MTP_CONF"); e && *e) {
        m->conf = std::clamp(static_cast<float>(std::atof(e)), 0.0f, 0.99f);
        m->conf_override = true;
    }
    m->step_ema_ms = ctx_.is_apple10_m5()
        ? ((m->buf_q4_head != nil) ? 0.85 : 1.1)
        : ((m->buf_q4_head != nil) ? 1.4 : ((m->layer.exp_gu_type == static_cast<uint32_t>(GgmlType::Q8_0)) ? 1.8 : 2.1));

    mtp_depth_ = m->depth;
    mtp_ = std::move(m);
    mtp_loaded_ = true;

    std::fprintf(stderr,
                 "[flashnext] Loaded native GGUF MTP block (%s, prefix=%s, depth=%d, mode=%s) in %.1f ms\n",
                 use_sidecar ? sidecar_path.c_str() : "embedded",
                 prefix.c_str(), mtp_depth_,
                 mtp_->conf_override ? "fixed-conf" : "adaptive-tok/ms", now_ms() - t0);
}

void FlashNextModel::encode_mtp_fuse_eh(id enc_id, id tok_emb_buf, uint64_t tok_emb_off,
                                        id h_buf, uint64_t h_off, id dst_R_buf, uint64_t dst_R_off,
                                        int sub, bool concurrent) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    auto bar = [&]() {
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    MtpState& m = *mtp_;
    const uint32_t en_bf16 = (m.enorm.ggml_type == static_cast<uint32_t>(GgmlType::BF16)) ? 1u : 0u;
    const uint32_t hn_bf16 = (m.hnorm.ggml_type == static_cast<uint32_t>(GgmlType::BF16)) ? 1u : 0u;
    FnxMtpEhArgs ea{static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_),
                    static_cast<uint32_t>(sub), rms_eps_, en_bf16, hn_bf16};
    if (m.split_fc) {
        const uint64_t H_B        = static_cast<uint64_t>(n_embd_) * 4ull;
        const uint64_t norm_e_off = 0ull;
        const uint64_t proj_e_off = static_cast<uint64_t>(MAX_WIN) * H_B;
        const uint64_t norm_h_off = 2ull * static_cast<uint64_t>(MAX_WIN) * H_B;

        id<MTLComputePipelineState> p_sn = ctx_.pipeline("flashnext", "fnx_mtp_eh_split_norm");
        [enc setComputePipelineState:p_sn];
        [enc setBuffer:(id<MTLBuffer>)tok_emb_buf   offset:static_cast<NSUInteger>(tok_emb_off) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)h_buf         offset:static_cast<NSUInteger>(h_off)       atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)m.enorm.buf   offset:static_cast<NSUInteger>(m.enorm.offset) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)m.hnorm.buf   offset:static_cast<NSUInteger>(m.hnorm.offset) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)m.buf_eh_in   offset:static_cast<NSUInteger>(norm_e_off)  atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)m.buf_eh_in   offset:static_cast<NSUInteger>(norm_h_off)  atIndex:5];
        [enc setBytes:&ea length:sizeof(ea) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(2, static_cast<NSUInteger>(sub), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();

        encode_gemv(enc, m.fc_embedding, m.buf_eh_in, norm_e_off, m.buf_eh_in, proj_e_off, sub);
        encode_gemv(enc, m.fc_hidden,    m.buf_eh_in, norm_h_off, dst_R_buf,   dst_R_off,  sub * hc_);
        bar();

        id<MTLComputePipelineState> p_add = ctx_.pipeline("flashnext", "fnx_mtp_add_emb_bcast");
        [enc setComputePipelineState:p_add];
        [enc setBuffer:(id<MTLBuffer>)m.buf_eh_in offset:static_cast<NSUInteger>(proj_e_off) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)dst_R_buf   offset:static_cast<NSUInteger>(dst_R_off)  atIndex:1];
        [enc setBytes:&ea length:sizeof(ea) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(n_embd_) + 255u) / 256u,
                                              static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(sub))
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        id<MTLComputePipelineState> p_eh = ctx_.pipeline("flashnext", "fnx_mtp_eh_concat");
        [enc setComputePipelineState:p_eh];
        [enc setBuffer:(id<MTLBuffer>)tok_emb_buf offset:static_cast<NSUInteger>(tok_emb_off) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)h_buf       offset:static_cast<NSUInteger>(h_off)       atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)m.enorm.buf offset:static_cast<NSUInteger>(m.enorm.offset) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)m.hnorm.buf offset:static_cast<NSUInteger>(m.hnorm.offset) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)m.buf_eh_in offset:0 atIndex:4];
        [enc setBytes:&ea length:sizeof(ea) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(sub), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();
        encode_gemv(enc, m.eh_proj, m.buf_eh_in, 0, dst_R_buf, dst_R_off, sub * hc_);
    }
}

void FlashNextModel::mtp_encode_block(id enc_id, int ntok, int pos0, bool need_logits, bool need_argmax, bool concurrent) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    auto bar = [&]() {
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    MtpState& m = *mtp_;
    const LayerWeights& lw = m.layer;
    cur_inj_ = 0;

    // A. QSA Mixer on MTP's dedicated single-layer KV cache
    encode_gr_read(enc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, &lw.hc_attn_inject,
                   /*apply_prev=*/false, buf_x_attn_, ntok, true, concurrent, false);
    bar();
    const bool kv_only = (!need_logits && !need_argmax);
    if (!kv_only) {
        encode_gemv(enc, lw.attn_q,     buf_x_attn_, 0, buf_qfull_, 0, ntok);
        encode_gemv(enc, lw.idx_q_proj, buf_x_attn_, 0, buf_iqr_,   0, ntok);
    }
    encode_gemv(enc, lw.attn_k,     buf_x_attn_, 0, buf_kcur_,  0, ntok);
    encode_gemv(enc, lw.attn_v,     buf_x_attn_, 0, buf_vcur_,  0, ntok);
    encode_gemv(enc, lw.idx_k_proj, buf_x_attn_, 0, buf_ikr_,   0, ntok, true);
    bar();

    FnxQsaArgs qa{static_cast<uint32_t>(pos0), static_cast<uint32_t>(max_seq_len_), static_cast<uint32_t>(ntok),
                  rms_eps_, static_cast<uint32_t>(n_head_)};
    {
        id<MTLComputePipelineState> p_qp = ctx_.pipeline("flashnext", "fnx_qsa_prep");
        [enc setComputePipelineState:p_qp];
        [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_kcur_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_vcur_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_iqr_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_ikr_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.attn_q_norm.buf offset:static_cast<NSUInteger>(lw.attn_q_norm.offset) atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)lw.attn_k_norm.buf offset:static_cast<NSUInteger>(lw.attn_k_norm.offset) atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)lw.idx_q_norm.buf offset:static_cast<NSUInteger>(lw.idx_q_norm.offset) atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)lw.idx_k_norm.buf offset:static_cast<NSUInteger>(lw.idx_k_norm.offset) atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)buf_rope_cs_ offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)buf_qcur_ offset:0 atIndex:10];
        [enc setBuffer:(id<MTLBuffer>)buf_qidx_ offset:0 atIndex:11];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_kq offset:0 atIndex:12];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_vq offset:0 atIndex:13];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_ksc offset:0 atIndex:14];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_vsc offset:0 atIndex:15];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_tail offset:0 atIndex:16];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_dead offset:0 atIndex:17];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_pooled offset:0 atIndex:18];
        [enc setBytes:&qa length:sizeof(qa) atIndex:19];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + 2 * n_head_kv_ + 4 + 1), static_cast<NSUInteger>(ntok), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();

        // Catch-up mode ONLY populates MTP's QSA KV cache + indexer tail/pooled -> skip attention & MoE (~10x faster!)
        if (kv_only) return;

        if (pos0 + ntok > 2051) {
            id<MTLComputePipelineState> p_sc = ctx_.pipeline("flashnext", "fnx_qsa_score");
            [enc setComputePipelineState:p_sc];
            [enc setBuffer:(id<MTLBuffer>)buf_qidx_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)m.qsa_pooled offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)m.qsa_dead offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_scores_ offset:0 atIndex:3];
            [enc setBytes:&qa length:sizeof(qa) atIndex:4];
            const uint32_t n_blk_tg = static_cast<uint32_t>(((pos0 + ntok) / 4 + 1 + 7) / 8);
            [enc dispatchThreadgroups:MTLSizeMake(n_blk_tg, static_cast<NSUInteger>(ntok), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar();

            id<MTLComputePipelineState> p_tk = ctx_.pipeline("flashnext", "fnx_qsa_topk");
            [enc setComputePipelineState:p_tk];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_scores_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_ids_ offset:0 atIndex:1];
            [enc setBytes:&qa length:sizeof(qa) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ntok), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            bar();
        }

        id<MTLComputePipelineState> p_at = ctx_.pipeline("flashnext", (n_head_ == 16) ? "fnx_qsa_attn_h16" : "fnx_qsa_attn");
        [enc setComputePipelineState:p_at];
        [enc setBuffer:(id<MTLBuffer>)buf_qcur_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_kq offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_vq offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_ksc offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)m.qsa_vsc offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_qsa_ids_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_qsa_part_ offset:0 atIndex:6];
        [enc setBytes:&qa length:sizeof(qa) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(33, static_cast<NSUInteger>(n_head_kv_), static_cast<NSUInteger>(ntok))
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();

        id<MTLComputePipelineState> p_mg = ctx_.pipeline("flashnext", "fnx_qsa_merge");
        [enc setComputePipelineState:p_mg];
        [enc setBuffer:(id<MTLBuffer>)buf_qsa_part_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_qsa_y_ offset:0 atIndex:2];
        [enc setBytes:&qa length:sizeof(qa) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_), static_cast<NSUInteger>(ntok), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();
    }
    encode_gemv(enc, lw.attn_output, buf_qsa_y_, 0, buf_bo_, 0, ntok);
    bar();

    // B. MoE FFN (Router + Shared Expert + Top-K Resident Experts)
    encode_gr_read(enc, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, &lw.hc_ffn_inject,
                   /*apply_prev=*/true, buf_x_ffn_, ntok, true, concurrent, false);
    bar();
    if (lw.use_g4_moe) {
        G4MoeCmd cmd{nil, enc};
        encode_g4_moe_window(cmd, -1, lw, ntok, concurrent);
    } else {
    FnxMoeArgs ma{};
    ma.gate_off  = lw.exp_gate_rel;
    ma.up_off    = lw.exp_up_rel;
    ma.down_off  = lw.exp_down_rel;
    ma.gu_stride = lw.exp_gu_stride;
    ma.d_stride  = lw.exp_dn_stride;
    ma.gu_row    = lw.exp_gu_row_bytes;
    ma.d_row     = lw.exp_dn_row_bytes;
    ma.n_embd    = static_cast<uint32_t>(n_embd_);
    ma.n_ff      = static_cast<uint32_t>(n_ff_);
    ma.n_tok     = static_cast<uint32_t>(ntok);
    ma.topk      = static_cast<uint32_t>(topk_);
    ma.n_expert  = static_cast<uint32_t>(n_expert_);
    ma.gx_gu     = static_cast<uint32_t>((n_ff_ + 15) / 16);
    const uint32_t dn_rpt = moe_down_rows_per_tg(lw.exp_dn_type);
    ma.gx_dn     = static_cast<uint32_t>((n_embd_ + static_cast<int>(dn_rpt) - 1) / static_cast<int>(dn_rpt));
    ma.hc        = static_cast<uint32_t>(hc_);
    ma.eps       = rms_eps_;

    const int sg_code = shexp_sg_type_code(lw.shexp_gate_inp.ggml_type);
    const bool can_fuse_shexp = (ntok == 1) && (sg_code >= 0) &&
        (lw.shexp_gate.ggml_type == lw.shexp_up.ggml_type) &&
        (lw.shexp_gate.row_bytes == lw.shexp_up.row_bytes) &&
        shexp_gu1_supported(lw.shexp_gate.ggml_type);
    const bool rt_nr1 = (ntok == 1 && lw.router_w.rows <= 512u);

    encode_gemv(enc, lw.router_w, buf_x_ffn_, 0, buf_rt_logits_, 0, ntok, rt_nr1);
    if (can_fuse_shexp) {
        FnxShexpGuArgs sa{static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(n_ff_),
                          lw.shexp_gate.row_bytes, static_cast<uint32_t>(sg_code)};
        const std::string fn = std::string("fnx_shexp_gu1_") + gemv_kernel_suffix(lw.shexp_gate.ggml_type);
        id<MTLComputePipelineState> p_sg = ctx_.pipeline("flashnext", fn);
        [enc setComputePipelineState:p_sg];
        [enc setBuffer:(id<MTLBuffer>)lw.shexp_gate.buf offset:static_cast<NSUInteger>(lw.shexp_gate.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.shexp_up.buf   offset:static_cast<NSUInteger>(lw.shexp_up.offset)   atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.shexp_gate_inp.buf offset:static_cast<NSUInteger>(lw.shexp_gate_inp.offset) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_x_ffn_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_h_  offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_sg_ offset:0 atIndex:5];
        [enc setBytes:&sa length:sizeof(sa) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_ff_ + 7) / 8 + 1), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_gemv(enc, lw.shexp_gate,     buf_x_ffn_, 0, buf_sh_gate_,   0, ntok);
        encode_gemv(enc, lw.shexp_up,       buf_x_ffn_, 0, buf_sh_up_,     0, ntok);
        encode_gemv(enc, lw.shexp_gate_inp, buf_x_ffn_, 0, buf_sh_sg_,     0, ntok, true);
    }
    bar();
    {
        id<MTLComputePipelineState> p_rt = ctx_.pipeline("flashnext", "fnx_moe_route");
        [enc setComputePipelineState:p_rt];
        [enc setBuffer:(id<MTLBuffer>)buf_rt_logits_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
    if (can_fuse_shexp) {
        encode_gemv(enc, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
    } else {
        const uint32_t nff_u = static_cast<uint32_t>(n_ff_);
        id<MTLComputePipelineState> p_sw = ctx_.pipeline("flashnext", "fnx_swiglu");
        [enc setComputePipelineState:p_sw];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_gate_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_up_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_sh_h_ offset:0 atIndex:2];
        [enc setBytes:&nff_u length:sizeof(nff_u) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((nff_u + 63u) / 64u, static_cast<NSUInteger>(ntok), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    bar();
    {
        const std::string gu_fn = std::string(ntok == 1 ? "fnx_moe_gu1_" : "fnx_moe_gu_") + gemv_kernel_suffix(lw.exp_gu_type);
        const std::string dn_fn = std::string(ntok == 1 ? "fnx_moe_down1_" : "fnx_moe_down_") + gemv_kernel_suffix(lw.exp_dn_type);
        id<MTLComputePipelineState> p_gu = ctx_.pipeline_u32_constants("flashnext", gu_fn, gu_fn + "#a0", {}, {{1u, false}});
        id<MTLComputePipelineState> p_dn = ctx_.pipeline_u32_constants("flashnext", dn_fn, dn_fn + "#a0", {}, {{1u, false}});
        [enc setComputePipelineState:p_gu];
        [enc setBuffer:(id<MTLBuffer>)lw.exp_chunk_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_x_ffn_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        // Use direct grid in concurrent encoder (MTLBarrierScopeBuffers does not order indirect-buffer
        // command-processor reads inside MTLDispatchTypeConcurrent); kernels guard `g >= plan[P_NG]`.
        const NSUInteger max_ng = static_cast<NSUInteger>(std::min(n_expert_, ntok * topk_));
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_gu, max_ng, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (!can_fuse_shexp) {
            encode_gemv(enc, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
        }
        bar();

        [enc setComputePipelineState:p_dn];
        [enc setBuffer:(id<MTLBuffer>)lw.exp_chunk_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_dn, max_ng, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();
    }
    }

    // C. Fused MoE combine + Final MTP mHC Head (updates buf_R_ in-place to next step's res_hc!) + LM Head + Argmax + Top1 Prob
    encode_gr_read(enc, m.hc_head_norm, m.hc_head_down, m.hc_head_up, nullptr,
                   /*apply_prev=*/true, buf_x_attn_, ntok, false, concurrent, /*fused_moe_combine=*/!lw.use_g4_moe);
    bar();
    const TensorRef& head_w = (m.lm_head_override.buf != nil) ? m.lm_head_override : lm_head_;
    const uint64_t lm_x_off = (ntok > 1) ? (static_cast<uint64_t>(ntok - 1) * static_cast<uint64_t>(n_embd_) * 4ull) : 0ull;
    encode_gemv(enc, head_w, buf_x_attn_, lm_x_off, buf_logits_, 0, 1);

    if (need_argmax) {
        bar();
        FnxArgmaxArgs aa{static_cast<uint32_t>(vocab_size_), 128u};
        id<MTLComputePipelineState> p_ap = ctx_.pipeline("flashnext", "fnx_mtp_argmax_prob_part");
        id<MTLComputePipelineState> p_af = ctx_.pipeline("flashnext", "fnx_mtp_argmax_prob_final");
        [enc setComputePipelineState:p_ap];
        [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)m.buf_prob_part offset:0 atIndex:3];
        [enc setBytes:&aa length:sizeof(aa) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();

        [enc setComputePipelineState:p_af];
        [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)m.buf_prob_part offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)m.buf_prob_out offset:0 atIndex:4];
        [enc setBytes:&aa length:sizeof(aa) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void FlashNextModel::mtp_catchup(const int* toks, int n, int pos0, const float* tgt_h_rows, bool use_pending_first) {
    if (!mtp_loaded_ || !mtp_ || n <= 0) return;
    MtpState& m = *mtp_;
    const size_t HCD = static_cast<size_t>(hc_ * n_embd_);

    // Fast batched prefill catch-up path: processes up to pf_.cap tokens in ONE single Metal CB
    // using Metal 4 MPP/GEMM kernels + GPU blit (eliminates ~345 serial MAX_WIN=8 CBs during pp2048+!).
    const bool tgt_in_pf_R = (pf_.R != nil &&
                              tgt_h_rows == static_cast<const float*>([(id<MTLBuffer>)pf_.R contents]));
    if (n > MAX_WIN && tgt_in_pf_R && pf_.cap >= n && use_pending_first) {
        float* emb_pf = static_cast<float*>([(id<MTLBuffer>)pf_.ple_emb_bg contents]);
        if (n >= 64) {
            const int n_blk = (n + 15) / 16;
            parallel_for_io(n_blk, [&](int bi) {
                const int a = bi * 16;
                const int b = std::min(n, a + 16);
                for (int i = a; i < b; ++i) {
                    const int tok = std::clamp(toks[i], 0, vocab_size_ - 1);
                    dequant_tensor_row(tok_embd_, static_cast<uint32_t>(tok),
                                       emb_pf + static_cast<size_t>(i) * static_cast<size_t>(n_embd_));
                }
            });
        } else {
            for (int i = 0; i < n; ++i) {
                const int tok = std::clamp(toks[i], 0, vocab_size_ - 1);
                dequant_tensor_row(tok_embd_, static_cast<uint32_t>(tok),
                                   emb_pf + static_cast<size_t>(i) * static_cast<size_t>(n_embd_));
            }
        }

        const uint32_t en_bf16 = (m.enorm.ggml_type == static_cast<uint32_t>(GgmlType::BF16)) ? 1u : 0u;
        const uint32_t hn_bf16 = (m.hnorm.ggml_type == static_cast<uint32_t>(GgmlType::BF16)) ? 1u : 0u;
        const int batch_cap = m.split_fc ? pf_.cap : std::max(1, pf_.cap / 2);
        const LayerWeights& lw = m.layer;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            // Shift tgt_h into pf_.ple_kn [pend_h, tgt_h[0..n-2]] and save tgt_h[n-1] -> pend_h on GPU
            // BEFORE overwriting pf_.R with fused MTP hidden states!
            {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:(id<MTLBuffer>)m.buf_pending_h sourceOffset:0
                            toBuffer:(id<MTLBuffer>)pf_.ple_kn destinationOffset:0
                                size:HCD * sizeof(float)];
                if (n > 1) {
                    [blit copyFromBuffer:(id<MTLBuffer>)pf_.R sourceOffset:0
                                toBuffer:(id<MTLBuffer>)pf_.ple_kn destinationOffset:HCD * sizeof(float)
                                    size:static_cast<size_t>(n - 1) * HCD * sizeof(float)];
                }
                [blit copyFromBuffer:(id<MTLBuffer>)pf_.R
                        sourceOffset:static_cast<size_t>(n - 1) * HCD * sizeof(float)
                            toBuffer:(id<MTLBuffer>)m.buf_pending_h destinationOffset:0
                                size:HCD * sizeof(float)];
                [blit endEncoding];
            }

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int off = 0; off < n; off += batch_cap) {
                const int take = std::min(batch_cap, n - off);
                FnxMtpEhArgs ea{static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_),
                                static_cast<uint32_t>(take), rms_eps_, en_bf16, hn_bf16};
                const uint64_t emb_off = static_cast<uint64_t>(off) * static_cast<uint64_t>(n_embd_) * 4ull;
                const uint64_t h_off   = static_cast<uint64_t>(off) * HCD * 4ull;

                if (m.split_fc) {
                    id<MTLComputePipelineState> p_sn = ctx_.pipeline("flashnext", "fnx_mtp_eh_split_norm");
                    [enc setComputePipelineState:p_sn];
                    [enc setBuffer:(id<MTLBuffer>)pf_.ple_emb_bg offset:static_cast<NSUInteger>(emb_off) atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.ple_kn     offset:static_cast<NSUInteger>(h_off)   atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)m.enorm.buf    offset:static_cast<NSUInteger>(m.enorm.offset) atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)m.hnorm.buf    offset:static_cast<NSUInteger>(m.hnorm.offset) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)pf_.x_attn     offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)pf_.xn         offset:0 atIndex:5];
                    [enc setBytes:&ea length:sizeof(ea) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(2, static_cast<NSUInteger>(take), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_gemm_pf(enc, m.fc_embedding, pf_.x_attn, 0, pf_.x_ffn, 0, take);
                    encode_gemm_pf(enc, m.fc_hidden,    pf_.xn,     0, pf_.R,     0, take * hc_);

                    id<MTLComputePipelineState> p_add = ctx_.pipeline("flashnext", "fnx_mtp_add_emb_bcast");
                    [enc setComputePipelineState:p_add];
                    [enc setBuffer:(id<MTLBuffer>)pf_.x_ffn offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.R     offset:0 atIndex:1];
                    [enc setBytes:&ea length:sizeof(ea) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(n_embd_) + 255u) / 256u,
                                                          static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(take))
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    id<MTLComputePipelineState> p_eh = ctx_.pipeline("flashnext", "fnx_mtp_eh_concat");
                    [enc setComputePipelineState:p_eh];
                    [enc setBuffer:(id<MTLBuffer>)pf_.ple_emb_bg offset:static_cast<NSUInteger>(emb_off) atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.ple_kn     offset:static_cast<NSUInteger>(h_off)   atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)m.enorm.buf    offset:static_cast<NSUInteger>(m.enorm.offset) atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)m.hnorm.buf    offset:static_cast<NSUInteger>(m.hnorm.offset) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)pf_.xn         offset:0 atIndex:4];
                    [enc setBytes:&ea length:sizeof(ea) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(take), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_gemm_pf(enc, m.eh_proj, pf_.xn, 0, pf_.R, 0, take * hc_);
                }

                cur_inj_ = 0;
                encode_gr_read_pf(enc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, nullptr,
                                  /*apply_prev=*/false, pf_.x_attn, take, /*has_inj=*/false);

                id xh_attn = nil;
                if (m4_loaded_ && take >= 16) {
                    const uint32_t n_elems = static_cast<uint32_t>(take * n_embd_);
                    [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_act_f16")];
                    [enc setBuffer:(id<MTLBuffer>)pf_.x_attn offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.xh     offset:0 atIndex:1];
                    [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
                    const uint32_t n4 = (n_elems + 3u) / 4u;
                    [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    xh_attn = pf_.xh;
                }
                encode_gemm_pf(enc, lw.attn_k,     pf_.x_attn, 0, pf_.kcur, 0, take, xh_attn);
                encode_gemm_pf(enc, lw.attn_v,     pf_.x_attn, 0, pf_.vcur, 0, take, xh_attn);
                encode_gemm_pf(enc, lw.idx_k_proj, pf_.x_attn, 0, pf_.ikr,  0, take, xh_attn);

                FnxQsaArgs qa{static_cast<uint32_t>(pos0 + off), static_cast<uint32_t>(max_seq_len_),
                              static_cast<uint32_t>(take), rms_eps_, static_cast<uint32_t>(n_head_)};
                id<MTLComputePipelineState> p_qp = ctx_.pipeline("flashnext", "fnx_qsa_prep");
                [enc setComputePipelineState:p_qp];
                [enc setBuffer:(id<MTLBuffer>)pf_.qfull offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.kcur  offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.vcur  offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.iqr   offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)pf_.ikr   offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_q_norm.buf offset:static_cast<NSUInteger>(lw.attn_q_norm.offset) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_k_norm.buf offset:static_cast<NSUInteger>(lw.attn_k_norm.offset) atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)lw.idx_q_norm.buf  offset:static_cast<NSUInteger>(lw.idx_q_norm.offset)  atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)lw.idx_k_norm.buf  offset:static_cast<NSUInteger>(lw.idx_k_norm.offset)  atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)buf_rope_cs_ offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)pf_.qcur offset:0 atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)pf_.qidx offset:0 atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)m.qsa_kq     offset:0 atIndex:12];
                [enc setBuffer:(id<MTLBuffer>)m.qsa_vq     offset:0 atIndex:13];
                [enc setBuffer:(id<MTLBuffer>)m.qsa_ksc    offset:0 atIndex:14];
                [enc setBuffer:(id<MTLBuffer>)m.qsa_vsc    offset:0 atIndex:15];
                [enc setBuffer:(id<MTLBuffer>)m.qsa_tail   offset:0 atIndex:16];
                [enc setBuffer:(id<MTLBuffer>)m.qsa_dead   offset:0 atIndex:17];
                [enc setBuffer:(id<MTLBuffer>)m.qsa_pooled offset:0 atIndex:18];
                [enc setBytes:&qa length:sizeof(qa) atIndex:19];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + 2 * n_head_kv_ + 4 + 1),
                                                      static_cast<NSUInteger>(take), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "fnx_mtp_catchup_pf");
        }
        m.kv_pos = pos0 + n;
        return;
    }

    float* emb_dst = static_cast<float*>([(id<MTLBuffer>)m.buf_tok_emb contents]);
    float* h_dst   = static_cast<float*>([(id<MTLBuffer>)m.buf_h_seq contents]);
    float* pend_h  = static_cast<float*>([(id<MTLBuffer>)m.buf_pending_h contents]);

    const int step_cap = std::max(1, MAX_WIN / std::max(1, hc_)); // 2 tokens => 2*4 = 8 rows for eh_proj

    for (int off = 0; off < n; off += MAX_WIN) {
        const int take = std::min(MAX_WIN, n - off);
        for (int i = 0; i < take; ++i) {
            const int g = off + i;
            const int tok = std::clamp(toks[g], 0, vocab_size_ - 1);
            dequant_tensor_row(tok_embd_, static_cast<uint32_t>(tok),
                               emb_dst + static_cast<size_t>(i) * static_cast<size_t>(n_embd_));
            const float* h_src = (g == 0 && use_pending_first) ? pend_h : (tgt_h_rows + static_cast<size_t>(g - 1) * HCD);
            std::memcpy(h_dst + static_cast<size_t>(i) * HCD, h_src, HCD * sizeof(float));
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int i = 0; i < take; i += step_cap) {
                const int sub = std::min(step_cap, take - i);
                encode_mtp_fuse_eh(enc,
                                   m.buf_tok_emb, static_cast<uint64_t>(i) * static_cast<uint64_t>(n_embd_) * 4ull,
                                   m.buf_h_seq,   static_cast<uint64_t>(i) * HCD * 4ull,
                                   buf_R_,        static_cast<uint64_t>(i) * HCD * 4ull,
                                   sub, /*concurrent=*/false);
            }
            mtp_encode_block(enc, take, pos0 + off, /*need_logits=*/false, /*need_argmax=*/false);
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "fnx_mtp_catchup");
        }
    }

    // Save last token's target final residual as pending_h for the next anchor!
    std::memcpy(pend_h, tgt_h_rows + static_cast<size_t>(n - 1) * HCD, HCD * sizeof(float));
    m.kv_pos = pos0 + n;
}

void FlashNextModel::mtp_draft(int anchor_tok, int cap, int* out_toks, float* out_probs, int& out_n) {
    out_n = 0;
    if (!mtp_loaded_ || !mtp_ || cap <= 0) return;
    MtpState& m = *mtp_;

    const int n_steps = std::min(cap, m.depth);
    if (n_steps <= 0 || pos_ + n_steps >= max_seq_len_) {
        if (m.pend_n > 0) {
            const float* saved_h = static_cast<const float*>([(id<MTLBuffer>)m.buf_tgt_h_save contents]);
            mtp_catchup(m.pend_toks, m.pend_n, m.pend_pos0, saved_h, /*use_pending_first=*/true);
            m.pend_n = 0;
        }
        return;
    }

    const size_t HCD = static_cast<size_t>(hc_ * n_embd_);
    float* emb_dst = static_cast<float*>([(id<MTLBuffer>)m.buf_tok_emb contents]);
    float* h_dst   = static_cast<float*>([(id<MTLBuffer>)m.buf_h_seq contents]);
    float* pend_h  = static_cast<float*>([(id<MTLBuffer>)m.buf_pending_h contents]);
    const int step_cap = std::max(1, MAX_WIN / std::max(1, hc_));

    // Prepare fused (optional deferred catch-up) + draft step 0 in ONE single Metal Command Buffer!
    const int pn = m.pend_n;
    const int ppos0 = m.pend_pos0;
    if (pn > 0) {
        const float* saved_h = static_cast<const float*>([(id<MTLBuffer>)m.buf_tgt_h_save contents]);
        for (int i = 0; i < pn; ++i) {
            const int tok = std::clamp(m.pend_toks[i], 0, vocab_size_ - 1);
            dequant_tensor_row(tok_embd_, static_cast<uint32_t>(tok),
                               emb_dst + static_cast<size_t>(i) * static_cast<size_t>(n_embd_));
            const float* h_src = (i == 0) ? pend_h : (saved_h + static_cast<size_t>(i - 1) * HCD);
            std::memcpy(h_dst + static_cast<size_t>(i) * HCD, h_src, HCD * sizeof(float));
        }
        // Update pend_h to saved_h[pn - 1] for draft step 0 right after catchup reads h_dst!
        std::memcpy(pend_h, saved_h + static_cast<size_t>(pn - 1) * HCD, HCD * sizeof(float));
        m.pend_n = 0;
        m.kv_pos = ppos0 + pn;
    }
    const int atok = std::clamp(anchor_tok, 0, vocab_size_ - 1);
    dequant_tensor_row(tok_embd_, static_cast<uint32_t>(atok),
                       emb_dst + static_cast<size_t>(pn) * static_cast<size_t>(n_embd_));

    constexpr double kFoldMs = 0.4;
    double prod = 1.0;
    double eacc = 1.0;
    double draft_ms = 0.0;

    int cur_tok = anchor_tok;
    for (int s = 0; s < n_steps; ++s) {
        const double ts0 = now_ms();
        if (s > 0) {
            const int tok = std::clamp(cur_tok, 0, vocab_size_ - 1);
            dequant_tensor_row(tok_embd_, static_cast<uint32_t>(tok), emb_dst);
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            if (s == 0 && pn > 0) {
                // Fused catch-up inside CB #0!
                id<MTLComputeCommandEncoder> enc0 = [cb computeCommandEncoder];
                for (int i = 0; i < pn; i += step_cap) {
                    const int sub = std::min(step_cap, pn - i);
                    encode_mtp_fuse_eh(enc0,
                                       m.buf_tok_emb, static_cast<uint64_t>(i) * static_cast<uint64_t>(n_embd_) * 4ull,
                                       m.buf_h_seq,   static_cast<uint64_t>(i) * HCD * 4ull,
                                       buf_R_,        static_cast<uint64_t>(i) * HCD * 4ull,
                                       sub, /*concurrent=*/false);
                }
                mtp_encode_block(enc0, pn, ppos0, /*need_logits=*/false, /*need_argmax=*/false);
                [enc0 endEncoding];
            }
            if (s == 0) {
                // GPU-side 2 KB snapshot of post-catchup QSA tail (zero extra CB!)
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:(id<MTLBuffer>)m.qsa_tail sourceOffset:0
                            toBuffer:(id<MTLBuffer>)m.qsa_tail_snap destinationOffset:0
                                size:512u * sizeof(float)];
                [blit endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            id cur_h_buf = (s == 0) ? m.buf_pending_h : buf_R_;
            const uint64_t tok_off = (s == 0) ? (static_cast<uint64_t>(pn) * static_cast<uint64_t>(n_embd_) * 4ull) : 0ull;
            encode_mtp_fuse_eh(enc, m.buf_tok_emb, tok_off, cur_h_buf, 0ull, buf_R_, 0ull, 1, /*concurrent=*/true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            mtp_encode_block(enc, /*ntok=*/1, pos_ + s, /*need_logits=*/true, /*need_argmax=*/true, /*concurrent=*/true);
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "fnx_mtp_draft");
        }
        const double dt_s = now_ms() - ts0;
        draft_ms += dt_s;
        if (s > 0 && dt_s > 0.3 && dt_s < 15.0) {
            m.step_ema_ms = 0.85 * m.step_ema_ms + 0.15 * dt_s;
        }

        const int next_tok = static_cast<int>(static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents])[0]);
        const float prob = static_cast<const float*>([(id<MTLBuffer>)m.buf_prob_out contents])[0];
        if (m.conf_override) {
            if (m.conf > 0.0f && prob < m.conf) break;
            out_toks[out_n] = next_tok;
            out_probs[out_n] = prob;
            ++out_n;
            cur_tok = next_tok;
            continue;
        }

        // Exact cumulative reach probability + marginal tok/ms stopping rule!
        // Step 0 uses true 40L target hidden state (~86-90% agreement); step 1 feeds 1L MTP state (~72%);
        // steps >= 2 chain 2+ autoregressive 1L MTP states where raw softmax is overconfident (~62% cap -> fires only on near-1.0 boilerplate!).
        const double p_raw = std::clamp(static_cast<double>(prob), 0.0, 1.0);
        const double p_cal = (s == 0) ? std::pow(p_raw, 0.45)
                           : ((s == 1) ? (0.72 * p_raw) : (0.62 * p_raw));
        prod *= p_cal;
        const int m_cur = out_n + 1;
        const int m_new = out_n + 2;
        const double eacc_new = eacc + prod;
        const double t_cur = draft_ms + verify_ema_ms_[m_cur] + (out_n > 0 ? kFoldMs : 0.0);
        const double t_new = draft_ms + verify_ema_ms_[m_new] + kFoldMs;
        if (eacc_new / t_new <= eacc / t_cur) break;

        out_toks[out_n] = next_tok;
        out_probs[out_n] = prob;
        ++out_n;
        eacc = eacc_new;
        cur_tok = next_tok;

        // Early stop BEFORE launching autoregressive step s+1 if even an optimistic next token cannot raise tok/ms!
        if (s + 1 < n_steps && out_n + 2 <= MAX_WIN) {
            const double opt_p = (s == 0) ? 0.78 : ((s == 1) ? 0.62 : 0.55);
            const double opt_eacc = eacc + prod * opt_p;
            const double opt_t = draft_ms + m.step_ema_ms + verify_ema_ms_[out_n + 2] + kFoldMs;
            if (opt_eacc / opt_t <= eacc / t_new) break;
        }
    }

    // Restore post-catchup MTP QSA tail (KV slots >= pos_ will be overwritten by next catch-up at pos_)
    std::memcpy([(id<MTLBuffer>)m.qsa_tail contents], [(id<MTLBuffer>)m.qsa_tail_snap contents], 512u * sizeof(float));
}

// =================================================================================================
// Flash-Next ANE Co-Execution (48L Shared-Expert SwiGLU on Apple Neural Engine, overlapped with MoE)
// =================================================================================================
void FlashNextModel::init_ane(const std::string& ane_models_dir, const std::string& model_spec) {
    if (ane_models_dir == "off" || ane_models_dir == "none") return;
    if (const char* e = std::getenv("RAWMETAL_FNX_NO_ANE"); e && std::atoi(e) != 0) return;

    const bool force_ane = [] {
        const char* e = std::getenv("RAWMETAL_FNX_ANE");
        return e && std::atoi(e) != 0;
    }();
    const bool is_auto = (ane_models_dir.empty() || ane_models_dir == "auto");
    if (is_auto && !force_ane) {
        // Empirical chip-aware policy: on 32+ core Max/Ultra (h13-h15), Flash-Next's tiny 2560->640 shexp
        // takes only ~41 ms on GPU MPP, which is smaller than 96 CB-handoff gaps (~127 ms) + MoE fabric contention.
        // Auto-enable on <=16 GPU core chips where GPU shexp exceeds handoff cost; explicit --ane-models <dir>
        // or RAWMETAL_FNX_ANE=1 always enables ANE co-execution on any Apple Silicon chip.
        const AneChipProfile prof = AneMlpEngine::detect_chip_profile(ctx_);
        if (prof.gpu_cores > 16) return;
    }

    const std::string want_fmt = resolve_ane_build_format("auto");
    std::string want_tag = want_fmt;
    const int want_rows = default_ane_build_rows(); // 256 on M1-M3 (h13-h15), 64 on M4/M5+

    std::string resolved;
    std::string reason;
    if (is_auto) {
        std::string c_c4d = default_ane_cache_dir(model_spec, want_fmt, want_rows, /*conv4d=*/true);
        if (verify_ane_pack_matches_model(model_spec, c_c4d, want_tag, /*require_meta=*/true, want_rows, 1, &reason)) {
            resolved = c_c4d;
        }
    } else if (std::filesystem::is_directory(ane_models_dir)) {
        // Auto-detect pack tag in explicit directory (prefer chip default, then fall back to lut4/nf4/hf4)
        const std::string tags[] = {want_fmt, "lut4", "nf4", "hf4"};
        for (const auto& t : tags) {
            std::string r;
            if (verify_ane_pack_matches_model(model_spec, ane_models_dir, t, /*require_meta=*/false, 0, -1, &r)) {
                resolved = ane_models_dir;
                want_tag = t;
                break;
            }
            if (reason.empty()) reason = r;
        }
        if (resolved.empty()) {
            std::fprintf(stderr, "[flashnext] Warning: ignoring ANE pack %s (%s)\n",
                         ane_models_dir.c_str(), reason.c_str());
        }
    }
    if (resolved.empty()) return;

    try {
        ane_ = std::make_unique<AneMlpEngine>(ctx_, resolved, n_layers_, n_embd_, want_tag,
                                              /*defer_warmup=*/false, /*max_half_tokens=*/std::min(1024, MAX_PF));
        if (!ane_ || !ane_->ready() || !ane_->has_mtl_buffers() || !ane_->is_conv4d()) {
            std::fprintf(stderr, "[flashnext] Warning: ANE pack %s lacks zero-copy conv4d MTLBuffers; falling back to GPU\n",
                         resolved.c_str());
            ane_.reset();
            return;
        }
        std::fprintf(stderr, "[flashnext] Loaded Flash-Next %dL ANE shexp co-exec (%s, r%d-c4d, %s) in %.1f ms\n",
                     n_layers_, ane_->ane_arch().c_str(), ane_->block_rows(), ane_->tag().c_str(), ane_->load_time_ms());
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[flashnext] Warning: ANE init failed (%s); falling back to GPU\n", ex.what());
        ane_.reset();
    }
}

// =================================================================================================
// Deferred GDN Prefix-Fold & QSA Tree KV Commit (commits n_keep accepted tokens with 0 extra CBs)
// =================================================================================================
void FlashNextModel::encode_pending_fold(id enc_id) {
    if (pend_fold_n_ <= 0 && pend_qsa_n_ <= 0) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    if (pend_fold_n_ > 0) {
        const uint32_t n_keep = static_cast<uint32_t>(pend_fold_n_);
        const uint32_t conv_ch = static_cast<uint32_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_);
        const uint64_t qkv_layer_b = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(conv_ch) * 4ull;
        const uint64_t ab_layer_b  = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(ssm_v_heads_) * 4ull;
        const uint64_t z_layer_b   = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(ssm_v_heads_ * ssm_state_size_) * 4ull;

        const uint32_t gmap = (pend_fold_map_ != 0x76543210u) ? (0x80000000u | pend_fold_map_) : 0u;
        const uint32_t hk_flags = static_cast<uint32_t>(ssm_k_heads_) | (gdn_grouped_v_ ? 0x80000000u : 0u);
        FnxGdnArgs ga{hk_flags, static_cast<uint32_t>(ssm_v_heads_), conv_ch, 1u, rms_eps_, gmap};
        id<MTLComputePipelineState> p_gdn = ctx_.pipeline_u32_constants(
            "flashnext", "fnx_gdn_step", "gdn#t" + std::to_string(n_keep) + (gdn_bf16_ ? "#b16" : "#f32"),
            {{0u, n_keep}}, {{2u, gdn_bf16_}});
        const int hp = gdn_hp_;
        [enc setComputePipelineState:p_gdn];
        for (int l = 0; l < n_layers_; ++l) {
            const LayerWeights& lw = layers_[static_cast<size_t>(l)];
            if (lw.is_qsa) continue;
            const int gi = lw.sub_idx;
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_state_[gi] offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[hp][gi] offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_qkvL_ offset:static_cast<NSUInteger>(gi * qkv_layer_b) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_alL_  offset:static_cast<NSUInteger>(gi * ab_layer_b) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_beL_  offset:static_cast<NSUInteger>(gi * ab_layer_b) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_zL_   offset:static_cast<NSUInteger>(gi * z_layer_b) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)lw.ssm_conv1d.buf offset:static_cast<NSUInteger>(lw.ssm_conv1d.offset) atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)lw.ssm_dt_bias.buf offset:static_cast<NSUInteger>(lw.ssm_dt_bias.offset) atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)lw.ssm_a.buf offset:static_cast<NSUInteger>(lw.ssm_a.offset) atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)lw.ssm_norm.buf offset:static_cast<NSUInteger>(lw.ssm_norm.offset) atIndex:9];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_y_ offset:0 atIndex:10];
            [enc setBytes:&ga length:sizeof(ga) atIndex:11];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[1 - hp][gi] offset:0 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        }
        gdn_hp_ = 1 - gdn_hp_;
        pend_fold_n_ = 0;
        pend_fold_map_ = 0x76543210u;
    }
    if (pend_qsa_n_ > 0) {
        const uint64_t ikr_layer_b = static_cast<uint64_t>(MAX_WIN) * 128ull * 4ull;
        FnxQsaArgs qa{static_cast<uint32_t>(pend_qsa_old_pos_), static_cast<uint32_t>(max_seq_len_),
                      static_cast<uint32_t>(pend_qsa_n_), rms_eps_, static_cast<uint32_t>(n_head_)};
        FnxTreeArgs tr{};
        tr.n_keep = static_cast<uint32_t>(pend_qsa_n_);
        tr.gather_map = pend_qsa_map_;
        id<MTLComputePipelineState> p_qc = ctx_.pipeline("flashnext", "fnx_qsa_commit_tree");
        [enc setComputePipelineState:p_qc];
        for (int l = 0; l < n_layers_; ++l) {
            const LayerWeights& lw = layers_[static_cast<size_t>(l)];
            if (!lw.is_qsa) continue;
            const int qi = lw.sub_idx;
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi] offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi] offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi] offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi] offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_ikr_save_ offset:static_cast<NSUInteger>(qi * ikr_layer_b) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.idx_k_norm.buf offset:static_cast<NSUInteger>(lw.idx_k_norm.offset) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_rope_cs_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_tail_[qi] offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_dead_[qi] offset:0 atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)buf_qsa_pooled_[qi] offset:0 atIndex:9];
            [enc setBytes:&qa length:sizeof(qa) atIndex:10];
            [enc setBytes:&tr length:sizeof(tr) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        pend_qsa_n_ = 0;
        pend_qsa_map_ = 0x76543210u;
    }
}

void FlashNextModel::flush_pending_fold() {
    if (pend_fold_n_ <= 0 && pend_qsa_n_ <= 0) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_pending_fold(enc);
        [enc endEncoding];
        ctx_.commit_and_wait(cb, "fnx_gdn_fold");
    }
}

// =================================================================================================
// Core Forward Window (M = 1..8 tokens)
// =================================================================================================
void FlashNextModel::run_window(const int* tokens, int ntok, bool need_logits, bool need_argmax,
                                bool head_last_only, int commit_n, bool capture_taps, bool save_gdn_qsa,
                                StepStats* stats, bool row0_prefetched, bool commit_df2_ctx,
                                const int* tree_parent) {
    if (ntok < 1 || ntok > MAX_WIN) throw std::runtime_error("FlashNext: invalid window size");
    if (pos_ + ntok > max_seq_len_) throw std::runtime_error("FlashNext: sequence exceeded max_seq_len");
    const bool is_tree = (tree_parent != nullptr && ntok > 1);
    FnxTreeArgs tree_args{};
    if (is_tree) {
        alloc_tree_scratch();
        fnx_build_tree_args(ntok, tree_parent, pos_, tree_args);
    }
    const double t0 = now_ms();
    static const bool kFnxProfile = [] {
        const char* e = std::getenv("RAWMETAL_FNX_PROFILE");
        return e && std::atoi(e) != 0;
    }();
    double t_emb_ple = 0.0, t_fold = 0.0, t_mhc = 0.0, t_gdn_gemv = 0.0, t_gdn_rec = 0.0;
    double t_qsa_gemv = 0.0, t_qsa_attn = 0.0, t_moe_rt_sh = 0.0, t_moe_gu = 0.0, t_moe_dn = 0.0, t_head = 0.0;

    // Pre-compute DFlash2 RoPE tables on CPU so pending/new df2_context piggybacks inside this CB (0 extra waits!)
    const int flush_pend_df2 = (df2_loaded_ && df2_pend_taps_ > 0 && capture_taps) ? df2_pend_taps_ : 0;
    const int flush_pend_pos0 = df2_pend_pos0_;
    if (flush_pend_df2 > 0) {
        DFlash2State& d = *df2_;
        int32_t* dp = static_cast<int32_t*>([(id<MTLBuffer>)d.dpos contents]);
        for (int i = 0; i < flush_pend_df2; ++i) dp[i] = static_cast<int32_t>(flush_pend_pos0 + i);
        df2_rope_rows(dp, flush_pend_df2, d.theta, static_cast<float*>([(id<MTLBuffer>)d.rtd contents]));
        df2_pend_taps_ = 0;
    }
    const bool do_post_df2 = (commit_df2_ctx && capture_taps && df2_loaded_);
    if (do_post_df2) {
        DFlash2State& d = *df2_;
        int32_t* cp = static_cast<int32_t*>([(id<MTLBuffer>)d.ctxpos contents]);
        for (int i = 0; i < ntok; ++i) cp[i] = static_cast<int32_t>(pos_ + i);
        df2_rope_rows(cp, ntok, d.theta, static_cast<float*>([(id<MTLBuffer>)d.rtctx contents]));
    }

    // 1. CPU embedding dequantization into shared buf_R_ [ntok, 4, 2560]
    // PLE NVMe gather is overlapped behind GPU Layer 0 (PLE is not consumed until Layer 1!)
    const int ple_t_start = row0_prefetched ? 1 : 0;
    const bool overlap_ple_l0 = ple_on_ && (n_layers_ > 1) && !kFnxProfile && (ple_t_start < ntok);
    {
        float* R_ptr = static_cast<float*>([(id<MTLBuffer>)buf_R_ contents]);
        for (int t = ple_t_start; t < ntok; ++t) {
            const int tok = std::clamp(tokens[t], 0, vocab_size_ - 1);
            float* r = R_ptr + static_cast<size_t>(t * hc_ * n_embd_);
            dequant_tensor_row(tok_embd_, static_cast<uint32_t>(tok), r);
            for (int c = 1; c < hc_; ++c) {
                std::memcpy(r + static_cast<size_t>(c * n_embd_), r, static_cast<size_t>(n_embd_) * sizeof(float));
            }
        }
        if (ple_on_ && !overlap_ple_l0) {
            gather_ple_rows(tokens, ntok, static_cast<float*>([(id<MTLBuffer>)buf_ple_emb_ contents]), ple_t_start,
                            is_tree ? tree_parent : nullptr);
        }
    }
    if (kFnxProfile) t_emb_ple = now_ms() - t0;

    const uint32_t conv_ch = static_cast<uint32_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_);
    const uint64_t qkv_layer_b = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(conv_ch) * 4ull;
    const uint64_t ab_layer_b  = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(ssm_v_heads_) * 4ull;
    const uint64_t z_layer_b   = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(ssm_v_heads_ * ssm_state_size_) * 4ull;
    const uint64_t ikr_layer_b = static_cast<uint64_t>(MAX_WIN) * 128ull * 4ull;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        auto new_conc_enc = [&]() {
            return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        };
        auto bar = [&](id<MTLComputeCommandEncoder> e) {
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        id<MTLComputeCommandEncoder> enc = nil;
        if (flush_pend_df2 > 0) {
            id<MTLComputeCommandEncoder> s_enc = [cb computeCommandEncoder];
            df2_encode_ctx_chunk(ctx_, s_enc, *df2_, static_cast<uint32_t>(n_embd_),
                                 buf_taps_, 0, flush_pend_df2, df2_->dpos, 0, df2_->rtd, 0);
            [s_enc endEncoding];
        }
        enc = new_conc_enc();
        auto prof_mark = [&](double& acc) {
            if (!kFnxProfile) return;
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "fnx_prof");
            acc += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            cb = ctx_.new_command_buffer();
            enc = new_conc_enc();
        };

        // Piggyback deferred GDN fold & pending QSA commits concurrently across all layers (0 extra CBs!)
        const bool had_fold = (pend_fold_n_ > 0 || pend_qsa_n_ > 0);
        encode_pending_fold(enc);
        if (had_fold) {
            bar(enc);
            prof_mark(t_fold);
        }

        // Optional PLE key/value projections (concurrently!)
        if (ple_on_ && !overlap_ple_l0) {
            encode_gemv(enc, ple_key_,   buf_ple_emb_, 0, buf_ple_pkey_, 0, ntok);
            encode_gemv(enc, ple_value_, buf_ple_emb_, 0, buf_ple_pval_, 0, ntok);
        }

        const uint32_t gdn_commit_flag =
            (commit_n <= 0) ? 0u : ((commit_n >= ntok) ? 1u : (0x100u | static_cast<uint32_t>(commit_n)));
        const int hp = gdn_hp_;
        cur_inj_ = 0;
        bool prev_moe_uncombined = false;

        for (int l = 0; l < n_layers_; ++l) {
            // PLE block runs right after layer 0 FFN (before layer 1 mixer)
            if (l == 1 && ple_on_) {
                if (overlap_ple_l0) {
                    // Kick off Layer 0 (+ deferred fold) on GPU non-blocking, run CPU 12T PLE NVMe gather
                    // concurrently while GPU computes Layer 0, then continue seamlessly on the serial queue!
                    [enc endEncoding];
                    [cb commit];
                    gather_ple_rows(tokens, ntok, static_cast<float*>([(id<MTLBuffer>)buf_ple_emb_ contents]), ple_t_start,
                                    is_tree ? tree_parent : nullptr);
                    cb = ctx_.new_command_buffer();
                    enc = new_conc_enc();
                    encode_gemv(enc, ple_key_,   buf_ple_emb_, 0, buf_ple_pkey_, 0, ntok);
                    encode_gemv(enc, ple_value_, buf_ple_emb_, 0, buf_ple_pval_, 0, ntok);
                }
                FnxGrArgs ga{
                    static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), static_cast<uint32_t>(hc_lr_),
                    static_cast<uint32_t>(ntok), 1u, rms_eps_, 0u, (ntok == 1) ? 2u : 0u
                };
                id<MTLComputePipelineState> p_gn = ctx_.pipeline("flashnext", "fnx_gr_norm");
                [enc setComputePipelineState:p_gn];
                [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_bo_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_inj_[cur_inj_] offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)layers_[1].hc_attn_norm.buf offset:static_cast<NSUInteger>(layers_[1].hc_attn_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_xnh_ offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);

                FnxPleArgs pa{static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), rms_eps_, 0u};
                id<MTLComputePipelineState> p_pgn = ctx_.pipeline("flashnext", "fnx_ple_gnorm");
                id<MTLComputePipelineState> p_pgt = ctx_.pipeline("flashnext", "fnx_ple_gate_norm");
                id<MTLComputePipelineState> p_pcv = ctx_.pipeline("flashnext", is_tree ? "fnx_ple_conv_add_tree" : "fnx_ple_conv_add");

                [enc setComputePipelineState:p_pgn];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_pkey_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ple_norm_key_.buf offset:static_cast<NSUInteger>(ple_norm_key_.offset) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_kn_ offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ple_norm_query_.buf offset:static_cast<NSUInteger>(ple_norm_query_.offset) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_qn_ offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);

                [enc setComputePipelineState:p_pgt];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_kn_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_qn_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_pval_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)ple_norm_conv_.buf offset:static_cast<NSUInteger>(ple_norm_conv_.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_gated_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_normw_ offset:0 atIndex:5];
                [enc setBytes:&pa length:sizeof(pa) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);

                [enc setComputePipelineState:p_pcv];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_hist_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_normw_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)ple_conv1d_.buf offset:static_cast<NSUInteger>(ple_conv1d_.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_gated_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:4];
                [enc setBytes:&pa length:sizeof(pa) atIndex:5];
                if (is_tree) [enc setBytes:&tree_args length:sizeof(tree_args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((hc_ * n_embd_) / 256), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            }

            const LayerWeights& lw = layers_[static_cast<size_t>(l)];

            // ---- A. Mixer (GDN or QSA) ----
            const bool apply_attn_prev = (l > 0) && !(l == 1 && ple_on_);
            encode_gr_read(enc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, &lw.hc_attn_inject,
                           apply_attn_prev, buf_x_attn_, ntok, true, /*concurrent=*/true,
                           /*fused_moe_combine=*/prev_moe_uncombined);
            prev_moe_uncombined = false;
            bar(enc);
            prof_mark(t_mhc);

            if (!lw.is_qsa) {
                const int gi = lw.sub_idx;
                id qkv_b = save_gdn_qsa ? buf_gdn_qkvL_ : buf_qkv_;
                id z_b   = save_gdn_qsa ? buf_gdn_zL_   : buf_z_;
                id al_b  = save_gdn_qsa ? buf_gdn_alL_  : buf_alpha_;
                id be_b  = save_gdn_qsa ? buf_gdn_beL_  : buf_beta_;
                const uint64_t qkv_o = save_gdn_qsa ? (static_cast<uint64_t>(gi) * qkv_layer_b) : 0ull;
                const uint64_t z_o   = save_gdn_qsa ? (static_cast<uint64_t>(gi) * z_layer_b)   : 0ull;
                const uint64_t ab_o  = save_gdn_qsa ? (static_cast<uint64_t>(gi) * ab_layer_b)  : 0ull;

                // All 4 GDN input projections launch CONCURRENTLY with zero barrier between them!
                encode_gemv(enc, lw.attn_qkv,  buf_x_attn_, 0, qkv_b, qkv_o, ntok);
                encode_gemv(enc, lw.attn_gate, buf_x_attn_, 0, z_b,   z_o,   ntok);
                encode_gemv(enc, lw.ssm_alpha, buf_x_attn_, 0, al_b,  ab_o,  ntok, true);
                encode_gemv(enc, lw.ssm_beta,  buf_x_attn_, 0, be_b,  ab_o,  ntok, true);
                bar(enc);
                prof_mark(t_gdn_gemv);

                FnxGdnArgs ga{
                    static_cast<uint32_t>(ssm_k_heads_) | (gdn_grouped_v_ ? 0x80000000u : 0u),
                    static_cast<uint32_t>(ssm_v_heads_),
                    conv_ch, gdn_commit_flag, rms_eps_, 0u
                };
                id<MTLComputePipelineState> p_gdn = is_tree
                    ? ctx_.pipeline_u32_constants(
                        "flashnext", "fnx_gdn_step_tree",
                        std::string("gdntr#dyn") + (gdn_bf16_ ? "#b16" : "#f32"),
                        {{0u, 0u}}, {{2u, gdn_bf16_}})
                    : ctx_.pipeline_u32_constants(
                        "flashnext", "fnx_gdn_step",
                        "gdn#t" + std::to_string(ntok) + (gdn_bf16_ ? "#b16" : "#f32"),
                        {{0u, static_cast<uint32_t>(ntok)}}, {{2u, gdn_bf16_}});
                [enc setComputePipelineState:p_gdn];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_state_[gi] offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[hp][gi] offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)qkv_b offset:static_cast<NSUInteger>(qkv_o) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)al_b  offset:static_cast<NSUInteger>(ab_o)  atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)be_b  offset:static_cast<NSUInteger>(ab_o)  atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)z_b   offset:static_cast<NSUInteger>(z_o)   atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_conv1d.buf offset:static_cast<NSUInteger>(lw.ssm_conv1d.offset) atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_dt_bias.buf offset:static_cast<NSUInteger>(lw.ssm_dt_bias.offset) atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_a.buf offset:static_cast<NSUInteger>(lw.ssm_a.offset) atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_norm.buf offset:static_cast<NSUInteger>(lw.ssm_norm.offset) atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_y_ offset:0 atIndex:10];
                [enc setBytes:&ga length:sizeof(ga) atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[1 - hp][gi] offset:0 atIndex:12];
                if (is_tree) {
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_fork_st_ offset:0 atIndex:13];
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_fork_hst_ offset:0 atIndex:14];
                    [enc setBytes:&tree_args length:sizeof(tree_args) atIndex:15];
                }
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                bar(enc);
                prof_mark(t_gdn_rec);

                encode_gemv(enc, lw.ssm_out, buf_gdn_y_, 0, buf_bo_, 0, ntok);
                bar(enc);
                prof_mark(t_gdn_gemv);
            } else {
                const int qi = lw.sub_idx;
                id ikr_b = save_gdn_qsa ? buf_qsa_ikr_save_ : buf_ikr_;
                const uint64_t ikr_o = save_gdn_qsa ? (static_cast<uint64_t>(qi) * ikr_layer_b) : 0ull;

                // All 5 QSA input projections launch CONCURRENTLY with zero barrier between them!
                encode_gemv(enc, lw.attn_q,     buf_x_attn_, 0, buf_qfull_, 0, ntok);
                encode_gemv(enc, lw.attn_k,     buf_x_attn_, 0, buf_kcur_,  0, ntok);
                encode_gemv(enc, lw.attn_v,     buf_x_attn_, 0, buf_vcur_,  0, ntok);
                encode_gemv(enc, lw.idx_q_proj, buf_x_attn_, 0, buf_iqr_,   0, ntok);
                encode_gemv(enc, lw.idx_k_proj, buf_x_attn_, 0, ikr_b, ikr_o, ntok, true);
                bar(enc);
                prof_mark(t_qsa_gemv);

                FnxQsaArgs qa{static_cast<uint32_t>(pos_), static_cast<uint32_t>(max_seq_len_), static_cast<uint32_t>(ntok),
                              rms_eps_, static_cast<uint32_t>(n_head_)};
                if (!is_tree) {
                    id<MTLComputePipelineState> p_qp = ctx_.pipeline("flashnext", "fnx_qsa_prep");
                    [enc setComputePipelineState:p_qp];
                    [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_kcur_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_vcur_ offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_iqr_ offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)ikr_b offset:static_cast<NSUInteger>(ikr_o) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)lw.attn_q_norm.buf offset:static_cast<NSUInteger>(lw.attn_q_norm.offset) atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)lw.attn_k_norm.buf offset:static_cast<NSUInteger>(lw.attn_k_norm.offset) atIndex:6];
                    [enc setBuffer:(id<MTLBuffer>)lw.idx_q_norm.buf offset:static_cast<NSUInteger>(lw.idx_q_norm.offset) atIndex:7];
                    [enc setBuffer:(id<MTLBuffer>)lw.idx_k_norm.buf offset:static_cast<NSUInteger>(lw.idx_k_norm.offset) atIndex:8];
                    [enc setBuffer:(id<MTLBuffer>)buf_rope_cs_ offset:0 atIndex:9];
                    [enc setBuffer:(id<MTLBuffer>)buf_qcur_ offset:0 atIndex:10];
                    [enc setBuffer:(id<MTLBuffer>)buf_qidx_ offset:0 atIndex:11];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi] offset:0 atIndex:12];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi] offset:0 atIndex:13];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi] offset:0 atIndex:14];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi] offset:0 atIndex:15];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_tail_[qi] offset:0 atIndex:16];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_dead_[qi] offset:0 atIndex:17];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_pooled_[qi] offset:0 atIndex:18];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:19];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + 2 * n_head_kv_ + 4 + 1), static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);

                    if (pos_ + ntok > 2051) {
                        id<MTLComputePipelineState> p_sc = ctx_.pipeline("flashnext", "fnx_qsa_score");
                        [enc setComputePipelineState:p_sc];
                        [enc setBuffer:(id<MTLBuffer>)buf_qidx_ offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_pooled_[qi] offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_dead_[qi] offset:0 atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_scores_ offset:0 atIndex:3];
                        [enc setBytes:&qa length:sizeof(qa) atIndex:4];
                        const uint32_t n_blk_tg = static_cast<uint32_t>(((pos_ + ntok) / 4 + 1 + 7) / 8);
                        [enc dispatchThreadgroups:MTLSizeMake(n_blk_tg, static_cast<NSUInteger>(ntok), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        bar(enc);

                        id<MTLComputePipelineState> p_tk = ctx_.pipeline("flashnext", "fnx_qsa_topk");
                        [enc setComputePipelineState:p_tk];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_scores_ offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_ids_ offset:0 atIndex:1];
                        [enc setBytes:&qa length:sizeof(qa) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ntok), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                        bar(enc);
                    }

                    id<MTLComputePipelineState> p_at = ctx_.pipeline("flashnext", (n_head_ == 16) ? "fnx_qsa_attn_h16" : "fnx_qsa_attn");
                    [enc setComputePipelineState:p_at];
                    [enc setBuffer:(id<MTLBuffer>)buf_qcur_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi] offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi] offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi] offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi] offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_ids_ offset:0 atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_part_ offset:0 atIndex:6];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(33, static_cast<NSUInteger>(n_head_kv_), static_cast<NSUInteger>(ntok))
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);

                    id<MTLComputePipelineState> p_mg = ctx_.pipeline("flashnext", "fnx_qsa_merge");
                    [enc setComputePipelineState:p_mg];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_part_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_y_ offset:0 atIndex:2];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_), static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);
                } else {
                    id<MTLComputePipelineState> p_qp = ctx_.pipeline("flashnext", "fnx_qsa_prep_tree");
                    [enc setComputePipelineState:p_qp];
                    [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_kcur_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_vcur_ offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_iqr_ offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)ikr_b offset:static_cast<NSUInteger>(ikr_o) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)lw.attn_q_norm.buf offset:static_cast<NSUInteger>(lw.attn_q_norm.offset) atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)lw.attn_k_norm.buf offset:static_cast<NSUInteger>(lw.attn_k_norm.offset) atIndex:6];
                    [enc setBuffer:(id<MTLBuffer>)lw.idx_q_norm.buf offset:static_cast<NSUInteger>(lw.idx_q_norm.offset) atIndex:7];
                    [enc setBuffer:(id<MTLBuffer>)lw.idx_k_norm.buf offset:static_cast<NSUInteger>(lw.idx_k_norm.offset) atIndex:8];
                    [enc setBuffer:(id<MTLBuffer>)buf_rope_cs_ offset:0 atIndex:9];
                    [enc setBuffer:(id<MTLBuffer>)buf_qcur_ offset:0 atIndex:10];
                    [enc setBuffer:(id<MTLBuffer>)buf_qidx_ offset:0 atIndex:11];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi] offset:0 atIndex:12];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi] offset:0 atIndex:13];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi] offset:0 atIndex:14];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi] offset:0 atIndex:15];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_tail_[qi] offset:0 atIndex:16];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_tree_pooled_ offset:0 atIndex:17];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:18];
                    [enc setBytes:&tree_args length:sizeof(tree_args) atIndex:19];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + 2 * n_head_kv_ + 4 + 1), static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);

                    if (pos_ + ntok > 2051) {
                        id<MTLComputePipelineState> p_sc = ctx_.pipeline("flashnext", "fnx_qsa_score_tree");
                        [enc setComputePipelineState:p_sc];
                        [enc setBuffer:(id<MTLBuffer>)buf_qidx_ offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_pooled_[qi] offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_dead_[qi] offset:0 atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_scores_ offset:0 atIndex:3];
                        [enc setBytes:&qa length:sizeof(qa) atIndex:4];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_tree_pooled_ offset:0 atIndex:5];
                        [enc setBytes:&tree_args length:sizeof(tree_args) atIndex:6];
                        const uint32_t n_blk_tg = static_cast<uint32_t>(((pos_ + ntok) / 4 + 1 + 7) / 8);
                        [enc dispatchThreadgroups:MTLSizeMake(n_blk_tg, static_cast<NSUInteger>(ntok), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        bar(enc);

                        id<MTLComputePipelineState> p_tk = ctx_.pipeline("flashnext", "fnx_qsa_topk_tree");
                        [enc setComputePipelineState:p_tk];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_scores_ offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_ids_ offset:0 atIndex:1];
                        [enc setBytes:&qa length:sizeof(qa) atIndex:2];
                        [enc setBytes:&tree_args length:sizeof(tree_args) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ntok), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                        bar(enc);
                    }

                    id<MTLComputePipelineState> p_at = ctx_.pipeline("flashnext", (n_head_ == 16) ? "fnx_qsa_attn_tree_h16" : "fnx_qsa_attn_tree");
                    [enc setComputePipelineState:p_at];
                    [enc setBuffer:(id<MTLBuffer>)buf_qcur_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi] offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi] offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi] offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi] offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_ids_ offset:0 atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_part_ offset:0 atIndex:6];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:7];
                    [enc setBytes:&tree_args length:sizeof(tree_args) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(33, static_cast<NSUInteger>(n_head_kv_), static_cast<NSUInteger>(ntok))
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);

                    id<MTLComputePipelineState> p_mg = ctx_.pipeline("flashnext", "fnx_qsa_merge_tree");
                    [enc setComputePipelineState:p_mg];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_part_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_y_ offset:0 atIndex:2];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:3];
                    [enc setBytes:&tree_args length:sizeof(tree_args) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_), static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);
                }
                prof_mark(t_qsa_attn);

                encode_gemv(enc, lw.attn_output, buf_qsa_y_, 0, buf_bo_, 0, ntok);
                bar(enc);
                prof_mark(t_qsa_gemv);
            }

            // ---- B. MoE FFN (Router + Shared Expert + Top-K Routed Experts) ----
            encode_gr_read(enc, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, &lw.hc_ffn_inject,
                           true, buf_x_ffn_, ntok, true, /*concurrent=*/true, /*fused_moe_combine=*/false);
            bar(enc);
            prof_mark(t_mhc);

            const bool has_tap = (capture_taps && df2_loaded_ && tap_slot_[l] >= 0);
            if (lw.use_g4_moe) {
                G4MoeCmd cmd{cb, enc};
                encode_g4_moe_window(cmd, l, lw, ntok, /*concurrent=*/true);
                cb  = (id<MTLCommandBuffer>)cmd.cb;
                enc = (id<MTLComputeCommandEncoder>)cmd.enc;
                prof_mark(t_moe_dn);
            } else {
            FnxMoeArgs ma{};
            ma.gate_off  = lw.exp_gate_rel;
            ma.up_off    = lw.exp_up_rel;
            ma.down_off  = lw.exp_down_rel;
            ma.gu_stride = lw.exp_gu_stride;
            ma.d_stride  = lw.exp_dn_stride;
            ma.gu_row    = lw.exp_gu_row_bytes;
            ma.d_row     = lw.exp_dn_row_bytes;
            ma.n_embd    = static_cast<uint32_t>(n_embd_);
            ma.n_ff      = static_cast<uint32_t>(n_ff_);
            ma.n_tok     = static_cast<uint32_t>(ntok);
            ma.topk      = static_cast<uint32_t>(topk_);
            ma.n_expert  = static_cast<uint32_t>(n_expert_);
            ma.gx_gu     = static_cast<uint32_t>((n_ff_ + 15) / 16);
            const uint32_t dn_rpt = moe_down_rows_per_tg(lw.exp_dn_type);
            ma.gx_dn     = static_cast<uint32_t>((n_embd_ + static_cast<int>(dn_rpt) - 1) / static_cast<int>(dn_rpt));
            ma.hc        = static_cast<uint32_t>(hc_);
            ma.eps       = rms_eps_;

            const int sg_code = shexp_sg_type_code(lw.shexp_gate_inp.ggml_type);
            const bool can_fuse_shexp = (ntok == 1) && (sg_code >= 0) &&
                (lw.shexp_gate.ggml_type == lw.shexp_up.ggml_type) &&
                (lw.shexp_gate.row_bytes == lw.shexp_up.row_bytes) &&
                shexp_gu1_supported(lw.shexp_gate.ggml_type);
            const bool rt_nr1 = (ntok == 1 && lw.router_w.rows <= 512u);

            auto encode_shexp_gu = [&](id<MTLComputeCommandEncoder> e_sh) {
                if (can_fuse_shexp) {
                    FnxShexpGuArgs sa{static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(n_ff_),
                                      lw.shexp_gate.row_bytes, static_cast<uint32_t>(sg_code)};
                    const std::string fn = std::string("fnx_shexp_gu1_") + gemv_kernel_suffix(lw.shexp_gate.ggml_type);
                    id<MTLComputePipelineState> p_sg = ctx_.pipeline("flashnext", fn);
                    [e_sh setComputePipelineState:p_sg];
                    [e_sh setBuffer:(id<MTLBuffer>)lw.shexp_gate.buf offset:static_cast<NSUInteger>(lw.shexp_gate.offset) atIndex:0];
                    [e_sh setBuffer:(id<MTLBuffer>)lw.shexp_up.buf   offset:static_cast<NSUInteger>(lw.shexp_up.offset)   atIndex:1];
                    [e_sh setBuffer:(id<MTLBuffer>)lw.shexp_gate_inp.buf offset:static_cast<NSUInteger>(lw.shexp_gate_inp.offset) atIndex:2];
                    [e_sh setBuffer:(id<MTLBuffer>)buf_x_ffn_ offset:0 atIndex:3];
                    [e_sh setBuffer:(id<MTLBuffer>)buf_sh_h_  offset:0 atIndex:4];
                    [e_sh setBuffer:(id<MTLBuffer>)buf_sh_sg_ offset:0 atIndex:5];
                    [e_sh setBytes:&sa length:sizeof(sa) atIndex:6];
                    [e_sh dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_ff_ + 7) / 8 + 1), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    encode_gemv(e_sh, lw.shexp_gate,     buf_x_ffn_, 0, buf_sh_gate_,   0, ntok);
                    encode_gemv(e_sh, lw.shexp_up,       buf_x_ffn_, 0, buf_sh_up_,     0, ntok);
                    encode_gemv(e_sh, lw.shexp_gate_inp, buf_x_ffn_, 0, buf_sh_sg_,     0, ntok, true);
                }
            };

            bool shexp_down_deferred = false;
            if (!streaming_) {
                // Wave 1 (concurrent!): router GEMV (64 TGs) || fused shexp_gu1 (65 TGs) [or gate||up||sg]
                encode_gemv(enc, lw.router_w, buf_x_ffn_, 0, buf_rt_logits_, 0, ntok, rt_nr1);
                encode_shexp_gu(enc);
                bar(enc);

                // Wave 2 (concurrent!): 1-TG fnx_moe_route || shexp_down (64 TGs filling the 31 idle cores!) [or swiglu]
                id<MTLComputePipelineState> p_rt = ctx_.pipeline("flashnext", "fnx_moe_route");
                [enc setComputePipelineState:p_rt];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                if (can_fuse_shexp) {
                    encode_gemv(enc, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
                } else {
                    const uint32_t nff_u = static_cast<uint32_t>(n_ff_);
                    id<MTLComputePipelineState> p_sw = ctx_.pipeline("flashnext", "fnx_swiglu");
                    [enc setComputePipelineState:p_sw];
                    [enc setBuffer:(id<MTLBuffer>)buf_sh_gate_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_sh_up_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_sh_h_ offset:0 atIndex:2];
                    [enc setBytes:&nff_u length:sizeof(nff_u) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((nff_u + 63u) / 64u, static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    shexp_down_deferred = true;
                }
                bar(enc);
                prof_mark(t_moe_rt_sh);
            } else {
                // Zero-bubble GPU pipelining: commit cb (router+route), IMMEDIATELY commit cb_sh (shexp,
                // touching ONLY dense_buf_) BEFORE waiting on cb -> GPU executes shexp with ZERO idle
                // bubble during CPU wakeup + plan check + concurrent 12-thread NVMe miss reads!
                encode_gemv(enc, lw.router_w, buf_x_ffn_, 0, buf_rt_logits_, 0, ntok, rt_nr1);
                bar(enc);
                id<MTLComputePipelineState> p_rt = ctx_.pipeline("flashnext", "fnx_moe_route");
                [enc setComputePipelineState:p_rt];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                [enc endEncoding];
                [cb commit];

                id<MTLCommandBuffer> cb_sh = ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc_sh = [cb_sh computeCommandEncoder];
                encode_shexp_gu(enc_sh);
                if (!can_fuse_shexp) {
                    const uint32_t nff_u = static_cast<uint32_t>(n_ff_);
                    id<MTLComputePipelineState> p_sw = ctx_.pipeline("flashnext", "fnx_swiglu");
                    [enc_sh setComputePipelineState:p_sw];
                    [enc_sh setBuffer:(id<MTLBuffer>)buf_sh_gate_ offset:0 atIndex:0];
                    [enc_sh setBuffer:(id<MTLBuffer>)buf_sh_up_ offset:0 atIndex:1];
                    [enc_sh setBuffer:(id<MTLBuffer>)buf_sh_h_ offset:0 atIndex:2];
                    [enc_sh setBytes:&nff_u length:sizeof(nff_u) atIndex:3];
                    [enc_sh dispatchThreadgroups:MTLSizeMake((nff_u + 63u) / 64u, static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                encode_gemv(enc_sh, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
                [enc_sh endEncoding];
                [cb_sh commit];

                [cb waitUntilCompleted];
                if ([cb status] == MTLCommandBufferStatusError) {
                    throw std::runtime_error("Metal error in fnx_stream_route: " +
                                             std::string([[cb error].localizedDescription UTF8String]));
                }
                auto miss_tasks = plan_layer_experts_resident(l, static_cast<const int*>([(id<MTLBuffer>)buf_moe_plan_ contents]));
                if (!miss_tasks.empty()) {
                    fault_in_layer_experts(miss_tasks);
                }
                cb = ctx_.new_command_buffer();
                enc = new_conc_enc();
            }

            const std::string gu_fn = std::string(ntok == 1 ? "fnx_moe_gu1_" : "fnx_moe_gu_") + gemv_kernel_suffix(lw.exp_gu_type);
            const std::string dn_fn = std::string(ntok == 1 ? "fnx_moe_down1_" : "fnx_moe_down_") + gemv_kernel_suffix(lw.exp_dn_type);
            const std::string moe_tag = streaming_ ? "#a1" : "#a0";
            id<MTLComputePipelineState> p_gu = ctx_.pipeline_u32_constants(
                "flashnext", gu_fn, gu_fn + moe_tag, {}, {{1u, streaming_}});
            id<MTLComputePipelineState> p_dn = ctx_.pipeline_u32_constants(
                "flashnext", dn_fn, dn_fn + moe_tag, {}, {{1u, streaming_}});

            id<MTLBuffer> w0_buf = streaming_ ? (id<MTLBuffer>)arena_chunks_[0] : (id<MTLBuffer>)lw.exp_chunk_buf;
            const NSUInteger w0_off = streaming_ ? 0 : static_cast<NSUInteger>(lw.exp_chunk_base_off);
            auto bind_arena_extras = [&]() {
                if (!streaming_) return;
                [enc setBuffer:(id<MTLBuffer>)buf_smap_ offset:static_cast<NSUInteger>(l * n_expert_ * 4) atIndex:5];
                for (size_t ci = 1; ci <= 3; ++ci) {
                    id<MTLBuffer> cb_extra = (ci < arena_chunks_.size()) ? (id<MTLBuffer>)arena_chunks_[ci] : (id<MTLBuffer>)arena_chunks_[0];
                    [enc setBuffer:cb_extra offset:0 atIndex:(5 + ci)];
                }
            };

            const NSUInteger max_ng = static_cast<NSUInteger>(std::min(n_expert_, ntok * topk_));
            [enc setComputePipelineState:p_gu];
            [enc setBuffer:w0_buf offset:w0_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_x_ffn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
            bind_arena_extras();
            if (streaming_) {
                [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_
                                       indirectBufferOffset:(P_IGU * 4)
                                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                // Direct grid avoids MTLDispatchTypeConcurrent indirect-buffer hazard (kernels guard g >= plan[P_NG]).
                [enc dispatchThreadgroups:MTLSizeMake(ma.gx_gu, max_ng, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (shexp_down_deferred) {
                // Overlaps shexp_down directly behind moeGU on M=2..8!
                encode_gemv(enc, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
            }
            bar(enc);
            prof_mark(t_moe_gu);

            [enc setComputePipelineState:p_dn];
            [enc setBuffer:w0_buf offset:w0_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
            bind_arena_extras();
            if (streaming_) {
                [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_
                                       indirectBufferOffset:(P_IDN * 4)
                                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(ma.gx_dn, max_ng, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar(enc);

            const bool need_bo_now = streaming_ || (l == 0 && ple_on_) || has_tap ||
                                     (l == n_layers_ - 1 && !need_logits && !need_argmax);
            if (need_bo_now) {
                id<MTLComputePipelineState> p_cb = ctx_.pipeline("flashnext", "fnx_moe_combine");
                [enc setComputePipelineState:p_cb];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_sh_y_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_sh_sg_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_bo_ offset:0 atIndex:4];
                [enc setBytes:&ma length:sizeof(ma) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((ntok * n_embd_ + 255) / 256), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            } else {
                prev_moe_uncombined = true;
            }
            prof_mark(t_moe_dn);
            } // !lw.use_g4_moe

            // Capture DFlash2 tap of this layer's completed output: mean_c(R + bo * 2*sigmoid(inj/hc))
            if (has_tap) {
                FnxTapArgs ta{
                    static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_),
                    static_cast<uint32_t>(df2_->taps.size()), static_cast<uint32_t>(tap_slot_[l])
                };
                id<MTLComputePipelineState> p_tp = ctx_.pipeline("flashnext", "fnx_df2_tap");
                [enc setComputePipelineState:p_tp];
                [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_bo_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_inj_[cur_inj_] offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_taps_ offset:0 atIndex:3];
                [enc setBytes:&ta length:sizeof(ta) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_embd_ / 256), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            }
        }

        // ---- C. Final Output mHC Mix + LM Head + Optional GPU Argmax ----
        if (need_logits || need_argmax) {
            encode_gr_read(enc, out_hc_norm_, out_hc_down_, out_hc_up_, nullptr, true, buf_x_attn_, ntok, false,
                           /*concurrent=*/true, /*fused_moe_combine=*/prev_moe_uncombined);
            prev_moe_uncombined = false;
            bar(enc);
            const int lm_rows = (head_last_only && ntok > 1) ? 1 : ntok;
            const uint64_t lm_x_off = (head_last_only && ntok > 1)
                ? (static_cast<uint64_t>(ntok - 1) * static_cast<uint64_t>(n_embd_) * 4ull)
                : 0ull;
            encode_gemv(enc, lm_head_, buf_x_attn_, lm_x_off, buf_logits_, 0, lm_rows);

            if (need_argmax) {
                bar(enc);
                FnxArgmaxArgs aa{static_cast<uint32_t>(vocab_size_), 128u};
                id<MTLComputePipelineState> p_ap = ctx_.pipeline("flashnext", "fnx_argmax_part");
                id<MTLComputePipelineState> p_af = ctx_.pipeline("flashnext", "fnx_argmax_final");
                [enc setComputePipelineState:p_ap];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
                [enc setBytes:&aa length:sizeof(aa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(128, static_cast<NSUInteger>(lm_rows), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);

                [enc setComputePipelineState:p_af];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:2];
                [enc setBytes:&aa length:sizeof(aa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(lm_rows), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else if (mtp_active()) {
            // Finalize buf_R_ in-place to completed trunk residual res_hc for MTP catch-up!
            FnxGrArgs ga{
                static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), static_cast<uint32_t>(hc_lr_),
                static_cast<uint32_t>(ntok), 1u, rms_eps_, 0u, (ntok == 1) ? 2u : 0u
            };
            id<MTLComputePipelineState> p_gn = ctx_.pipeline("flashnext", "fnx_gr_norm");
            [enc setComputePipelineState:p_gn];
            [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_bo_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_inj_[cur_inj_] offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)out_hc_norm_.buf offset:static_cast<NSUInteger>(out_hc_norm_.offset) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_xnh_ offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (do_post_df2) {
            [enc endEncoding];
            enc = [cb computeCommandEncoder];
            df2_encode_ctx_chunk(ctx_, enc, *df2_, static_cast<uint32_t>(n_embd_),
                                 buf_taps_, 0, ntok, df2_->ctxpos, 0, df2_->rtctx, 0);
        }

        [enc endEncoding];
        ctx_.commit_and_wait(cb, "fnx_window");
        if (kFnxProfile) {
            t_head += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            const double gpu_tot = t_fold + t_mhc + t_gdn_gemv + t_gdn_rec + t_qsa_gemv + t_qsa_attn + t_moe_rt_sh + t_moe_gu + t_moe_dn + t_head;
            std::fprintf(stderr,
                "[fnx-prof M=%d pos=%d] gpu=%.2fms | emb+PLE=%.2f fold=%.2f mHC=%.2f gdnGEMV=%.2f gdnRec=%.2f qsaGEMV=%.2f qsaAttn=%.2f rt+sh=%.2f moeGU=%.2f moeDN=%.2f head=%.2f\n",
                ntok, pos_, gpu_tot, t_emb_ple, t_fold, t_mhc, t_gdn_gemv, t_gdn_rec,
                t_qsa_gemv, t_qsa_attn, t_moe_rt_sh, t_moe_gu, t_moe_dn, t_head);
        }
    }

    // Commit GDN parity, PLE history, MTP catch-up (if active), and sequence position
    if (commit_n > 0) {
        if (mtp_active()) {
            const float* tgt_h = static_cast<const float*>([(id<MTLBuffer>)buf_R_ contents]);
            mtp_catchup(tokens, commit_n, pos_, tgt_h, /*use_pending_first=*/true);
        }
        gdn_hp_ = 1 - gdn_hp_;
        commit_ple_history(commit_n, tokens);
        pos_ += commit_n;
    }

    const double dt_win = now_ms() - t0;
    if (!kFnxProfile && !is_tree && ntok >= 1 && ntok <= MAX_WIN && dt_win > 1.0 && dt_win < 1.8 * verify_ema_ms_[ntok]) {
        verify_ema_ms_[ntok] = 0.85 * verify_ema_ms_[ntok] + 0.15 * dt_win;
    }

    if (stats) {
        stats->gpu_ms += dt_win;
        stats->tokens_processed += ntok;
    }
}

// =================================================================================================
// Fast Chunked Prefill (PF = 9..64 tokens): Apple7 MMA GEMM + Grouped MoE + Batched GDN/QSA/PLE
// =================================================================================================
void FlashNextModel::run_prefill_chunk(const int* tokens, int ntok, bool need_logits, bool need_argmax,
                                       bool capture_taps, StepStats* stats, int df2_ctx_min_pos,
                                       bool ple_preloaded, const int* next_ple_tokens, int next_ple_ntok,
                                       bool* out_next_ple_ready) {
    if (out_next_ple_ready) *out_next_ple_ready = false;
    if (ntok < 1 || ntok > MAX_PF) throw std::runtime_error("FlashNext: invalid prefill chunk size");
    if (pos_ + ntok > max_seq_len_) throw std::runtime_error("FlashNext: sequence exceeded max_seq_len");
    alloc_prefill_scratch(std::max(ntok, next_ple_ntok));
    const double t0 = now_ms();
    static const int kFnxProfileLvl = [] {
        const char* e = std::getenv("RAWMETAL_FNX_PROFILE");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    const bool kFnxProfile = (kFnxProfileLvl != 0);
    double t_emb = 0.0, t_mhc = 0.0, t_gdn = 0.0, t_qsa = 0.0, t_sh = 0.0, t_moe_gu = 0.0, t_moe_dn = 0.0;
    double t_gdn_proj = 0.0, t_gdn_cn = 0.0, t_gdn_rec = 0.0, t_gdn_po = 0.0;

    // Pre-compute DFlash2 RoPE tables so all context chunks fuse into this CB (0 extra waits vs 64!)
    const int flush_pend_df2 = (df2_loaded_ && df2_pend_taps_ > 0) ? df2_pend_taps_ : 0;
    const int flush_pend_pos0 = df2_pend_pos0_;
    if (flush_pend_df2 > 0) {
        DFlash2State& d = *df2_;
        int32_t* dp = static_cast<int32_t*>([(id<MTLBuffer>)d.dpos contents]);
        for (int i = 0; i < flush_pend_df2; ++i) dp[i] = static_cast<int32_t>(flush_pend_pos0 + i);
        df2_rope_rows(dp, flush_pend_df2, d.theta, static_cast<float*>([(id<MTLBuffer>)d.rtd contents]));
        df2_pend_taps_ = 0;
    }
    const bool do_post_df2 = (capture_taps && df2_loaded_ && df2_ctx_min_pos >= 0);
    if (do_post_df2) {
        DFlash2State& d = *df2_;
        int32_t* cp = static_cast<int32_t*>([(id<MTLBuffer>)d.ctxpos contents]);
        for (int i = 0; i < ntok; ++i) cp[i] = static_cast<int32_t>(pos_ + i);
        df2_rope_rows(cp, ntok, d.theta, static_cast<float*>([(id<MTLBuffer>)d.rtctx contents]));
    }

    // 1. CPU embedding dequantization into shared pf_.R [ntok, 4, 2560]
    // Overlap PLE NVMe gather behind GPU Layer 0 (or skip entirely if preloaded asynchronously during prior chunk!)
    const bool overlap_ple_l0 = ple_on_ && !ple_preloaded && (n_layers_ > 1) && !kFnxProfile;
    {
        float* R_ptr = static_cast<float*>([(id<MTLBuffer>)pf_.R contents]);
        auto fill_emb = [&](int t) {
            const int tok = std::clamp(tokens[t], 0, vocab_size_ - 1);
            float* r = R_ptr + static_cast<size_t>(t * hc_ * n_embd_);
            dequant_tensor_row(tok_embd_, static_cast<uint32_t>(tok), r);
            for (int c = 1; c < hc_; ++c) {
                std::memcpy(r + static_cast<size_t>(c * n_embd_), r, static_cast<size_t>(n_embd_) * sizeof(float));
            }
        };
        if (ntok >= 64) {
            const int n_blk = (ntok + 15) / 16;
            parallel_for_io(n_blk, [&](int bi) {
                const int a = bi * 16;
                const int b = std::min(ntok, a + 16);
                for (int t = a; t < b; ++t) fill_emb(t);
            });
        } else {
            for (int t = 0; t < ntok; ++t) fill_emb(t);
        }
        if (ple_on_ && !ple_preloaded && !overlap_ple_l0) {
            gather_ple_rows(tokens, ntok, static_cast<float*>([(id<MTLBuffer>)pf_.ple_emb contents]), 0);
        }
    }
    if (kFnxProfile) t_emb = now_ms() - t0;

    // Async background PLE prefetch for the NEXT chunk in multi-chunk resident prefill (hides 100% of PLE behind 48L GPU!)
    struct PleBgJoiner {
        std::thread th;
        ~PleBgJoiner() { if (th.joinable()) th.join(); }
    } ple_bg;
    bool ple_bg_started = false;
    auto maybe_start_next_ple = [&]() {
        if (ple_bg_started || !ple_on_ || streaming_ || kFnxProfile || !next_ple_tokens || next_ple_ntok <= 0) return;
        const int32_t next_p0 = (ntok >= 2) ? static_cast<int32_t>(tokens[ntok - 2]) : ple_prev_[1];
        const int32_t next_p1 = static_cast<int32_t>(tokens[ntok - 1]);
        float* bg_dst = static_cast<float*>([(id<MTLBuffer>)pf_.ple_emb_bg contents]);
        ple_bg_started = true;
        ple_bg.th = std::thread([this, next_ple_tokens, next_ple_ntok, next_p0, next_p1, bg_dst]() {
            const int32_t p2[2] = {next_p0, next_p1};
            gather_ple_rows_with_prev(next_ple_tokens, next_ple_ntok, p2, bg_dst, 0, nullptr);
        });
    };
    if (!overlap_ple_l0) maybe_start_next_ple();

    // Ensure PF_CNT histogram slots in pf_.moe_plan start clean (2 KB shared memset)
    std::memset(static_cast<int32_t*>([(id<MTLBuffer>)pf_.moe_plan contents]) + FNX_PF_PLAN_CNT_OFF, 0, 512u * sizeof(int32_t));

    const uint32_t conv_ch = static_cast<uint32_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        auto pf_mark = [&](double& acc) {
            if (!kFnxProfile) return;
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "fnx_pf_prof");
            acc += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            cb = ctx_.new_command_buffer();
            enc = [cb computeCommandEncoder];
        };
        auto pf_mark2 = [&](double& acc) {
            if (kFnxProfileLvl < 2) return;
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "fnx_pf_prof2");
            acc += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            cb = ctx_.new_command_buffer();
            enc = [cb computeCommandEncoder];
        };

        encode_pending_fold(enc);
        if (flush_pend_df2 > 0) {
            df2_encode_ctx_chunk(ctx_, enc, *df2_, static_cast<uint32_t>(n_embd_),
                                 buf_taps_, 0, flush_pend_df2, df2_->dpos, 0, df2_->rtd, 0);
        }

        if (ple_on_ && !overlap_ple_l0) {
            encode_gemm_pf(enc, ple_key_,   pf_.ple_emb, 0, pf_.ple_pkey, 0, ntok);
            encode_gemm_pf(enc, ple_value_, pf_.ple_emb, 0, pf_.ple_pval, 0, ntok,
                           (ple_key_.rows > 128u) ? pf_.xh : nil);
        }

        const int hp = gdn_hp_;
        cur_inj_ = 0;

        // Bounded 8-deep CB ring for GPU<->ANE overlap (matches qwen38.mm: never exceeds Metal's 64-CB limit,
        // and places encodeSignalEvent at CB end / encodeWaitForEvent at CB start for zero intra-CB stall!)
        static const bool kAneProf = [] {
            const char* e = std::getenv("RAWMETAL_FNX_ANE_PROF");
            return e && std::atoi(e) != 0;
        }();
        double ane_gpu_pre_ms = 0.0, ane_gpu_moe_ms = 0.0, ane_wall_gap_ms = 0.0;
        double prev_gpu_end = 0.0;
        id<MTLCommandBuffer> ane_ring[8] = {nil, nil, nil, nil, nil, nil, nil, nil};
        bool ane_ring_is_moe[8] = {};
        int ane_ring_idx = 0;
        auto harvest_cb = [&](id<MTLCommandBuffer> c, bool is_moe) {
            if (!c) return;
            [c waitUntilCompleted];
            if ([c status] == MTLCommandBufferStatusError) {
                NSError* err = [c error];
                throw std::runtime_error(std::string("Metal error in fnx_pf_ane: ") +
                                         (err ? [[err localizedDescription] UTF8String] : "unknown"));
            }
            if (kAneProf) {
                const double s = [c GPUStartTime], e = [c GPUEndTime];
                const double dt = (e - s) * 1000.0;
                if (is_moe) ane_gpu_moe_ms += dt; else ane_gpu_pre_ms += dt;
                if (prev_gpu_end > 0.0 && s > prev_gpu_end) ane_wall_gap_ms += (s - prev_gpu_end) * 1000.0;
                prev_gpu_end = e;
            }
        };
        auto commit_ane_ring_cb = [&](id<MTLCommandBuffer> c, bool is_moe) {
            [c commit];
            const int slot = ane_ring_idx & 7;
            harvest_cb(ane_ring[slot], ane_ring_is_moe[slot]);
            ane_ring[slot] = c;
            ane_ring_is_moe[slot] = is_moe;
            ++ane_ring_idx;
        };

        for (int l = 0; l < n_layers_; ++l) {
            if (l == 1 && ple_on_) {
                if (overlap_ple_l0) {
                    [enc endEncoding];
                    [cb commit];
                    gather_ple_rows(tokens, ntok, static_cast<float*>([(id<MTLBuffer>)pf_.ple_emb contents]), 0);
                    maybe_start_next_ple();
                    cb = ctx_.new_command_buffer();
                    enc = [cb computeCommandEncoder];
                    encode_gemm_pf(enc, ple_key_,   pf_.ple_emb, 0, pf_.ple_pkey, 0, ntok);
                    encode_gemm_pf(enc, ple_value_, pf_.ple_emb, 0, pf_.ple_pval, 0, ntok,
                                   (ple_key_.rows > 128u) ? pf_.xh : nil);
                }
                FnxGrArgs ga{
                    static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), static_cast<uint32_t>(hc_lr_),
                    static_cast<uint32_t>(ntok), 1u, rms_eps_, 0u, 0u
                };
                id<MTLComputePipelineState> p_gn = ctx_.pipeline("flashnext", "fnx_gr_norm");
                [enc setComputePipelineState:p_gn];
                [enc setBuffer:(id<MTLBuffer>)pf_.R offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.bo offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.inj[cur_inj_] offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)layers_[1].hc_attn_norm.buf offset:static_cast<NSUInteger>(layers_[1].hc_attn_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)pf_.xn offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)pf_.xnh offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                FnxPleArgs pa{static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), rms_eps_, 0u};
                id<MTLComputePipelineState> p_pgn = ctx_.pipeline("flashnext", "fnx_ple_gnorm");
                id<MTLComputePipelineState> p_pgt = ctx_.pipeline("flashnext", "fnx_ple_gate_norm");
                id<MTLComputePipelineState> p_pcv = ctx_.pipeline("flashnext", "fnx_ple_conv_add");

                [enc setComputePipelineState:p_pgn];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_pkey offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ple_norm_key_.buf offset:static_cast<NSUInteger>(ple_norm_key_.offset) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_kn offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setBuffer:(id<MTLBuffer>)pf_.R offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ple_norm_query_.buf offset:static_cast<NSUInteger>(ple_norm_query_.offset) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_qn offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_pgt];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_kn offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_qn offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_pval offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)ple_norm_conv_.buf offset:static_cast<NSUInteger>(ple_norm_conv_.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_gated offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_normw offset:0 atIndex:5];
                [enc setBytes:&pa length:sizeof(pa) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_pcv];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_hist_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_normw offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)ple_conv1d_.buf offset:static_cast<NSUInteger>(ple_conv1d_.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_gated offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)pf_.R offset:0 atIndex:4];
                [enc setBytes:&pa length:sizeof(pa) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((hc_ * n_embd_) / 256), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            const LayerWeights& lw = layers_[static_cast<size_t>(l)];

            // ---- A. Mixer (GDN or QSA) ----
            const bool apply_attn_prev = (l > 0) && !(l == 1 && ple_on_);
            const bool attn_skip_f32 = m4_loaded_ && ntok >= 16 &&
                (lw.is_qsa ? (lw.attn_q.is_mlx() && lw.attn_k.is_mlx() && lw.attn_v.is_mlx() &&
                              lw.idx_q_proj.is_mlx() && lw.idx_k_proj.is_mlx())
                           : (lw.attn_qkv.is_mlx() && lw.attn_gate.is_mlx() &&
                              lw.ssm_alpha.is_mlx() && lw.ssm_beta.is_mlx()));
            const bool attn_xh_ok = encode_gr_read_pf(
                enc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, &lw.hc_attn_inject,
                apply_attn_prev, pf_.x_attn, ntok, true,
                (m4_loaded_ && ntok >= 16) ? pf_.xh : nil, attn_skip_f32);
            id xh_attn = attn_xh_ok ? pf_.xh : nil;
            pf_mark(t_mhc);

            if (!lw.is_qsa) {
                const int gi = lw.sub_idx;
                const bool gdn_f16_z = m4_loaded_ && ntok >= 16 && (lw.attn_gate.rows > 128u);
                encode_gemm_pf(enc, lw.attn_qkv,  pf_.x_attn, 0, pf_.qkv,   0, ntok, xh_attn);
                encode_gemm_pf(enc, lw.attn_gate, pf_.x_attn, 0, pf_.z,     0, ntok, pf_.xh, gdn_f16_z);
                encode_gemm_pf(enc, lw.ssm_alpha, pf_.x_attn, 0, pf_.alpha, 0, ntok, pf_.xh);
                encode_gemm_pf(enc, lw.ssm_beta,  pf_.x_attn, 0, pf_.beta,  0, ntok, pf_.xh);
                pf_mark2(t_gdn_proj);

                // Fast parallel GDN prefill: fused 1-pass Conv1D+SiLU+Q/K-norm (into pf_.qfull!) -> Recurrence -> Post-norm
                FnxGdnArgs ga{
                    static_cast<uint32_t>(ssm_k_heads_) | (gdn_grouped_v_ ? 0x80000000u : 0u),
                    static_cast<uint32_t>(ssm_v_heads_),
                    conv_ch, 1u, rms_eps_, static_cast<uint32_t>(ntok)
                };
                const bool can_fuse_cn = (static_cast<uint32_t>(n_head_ * 2 * head_dim_) >= conv_ch);
                id qkv_rec_buf = pf_.qkv;
                if (can_fuse_cn) {
                    id<MTLComputePipelineState> p_cn = ctx_.pipeline("flashnext", "fnx_gdn_conv_norm_pf");
                    [enc setComputePipelineState:p_cn];
                    [enc setBuffer:(id<MTLBuffer>)pf_.qkv offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.qfull offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[hp][gi] offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[1 - hp][gi] offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)lw.ssm_conv1d.buf offset:static_cast<NSUInteger>(lw.ssm_conv1d.offset) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)pf_.alpha offset:0 atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)pf_.beta offset:0 atIndex:6];
                    [enc setBuffer:(id<MTLBuffer>)lw.ssm_dt_bias.buf offset:static_cast<NSUInteger>(lw.ssm_dt_bias.offset) atIndex:7];
                    [enc setBuffer:(id<MTLBuffer>)lw.ssm_a.buf offset:static_cast<NSUInteger>(lw.ssm_a.offset) atIndex:8];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(2 * ssm_k_heads_ + ssm_v_heads_ + 1),
                                                          static_cast<NSUInteger>((ntok + 31) / 32), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    qkv_rec_buf = pf_.qfull;
                } else {
                    id<MTLComputePipelineState> p_gc = ctx_.pipeline("flashnext", "fnx_gdn_conv_pf");
                    id<MTLComputePipelineState> p_gn = ctx_.pipeline("flashnext", "fnx_gdn_norm_pf");
                    [enc setComputePipelineState:p_gc];
                    [enc setBuffer:(id<MTLBuffer>)pf_.qkv offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[hp][gi] offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[1 - hp][gi] offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)lw.ssm_conv1d.buf offset:static_cast<NSUInteger>(lw.ssm_conv1d.offset) atIndex:3];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((conv_ch + 63u) / 64u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:p_gn];
                    [enc setBuffer:(id<MTLBuffer>)pf_.qkv offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.alpha offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)pf_.beta offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)lw.ssm_dt_bias.buf offset:static_cast<NSUInteger>(lw.ssm_dt_bias.offset) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)lw.ssm_a.buf offset:static_cast<NSUInteger>(lw.ssm_a.offset) atIndex:4];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(2 * ssm_k_heads_ + 1), static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                pf_mark2(t_gdn_cn);

                static const bool kDisableGdnM4 = [] {
                    const char* e = std::getenv("RAWMETAL_FNX_NO_GDN_M4");
                    return e && std::atoi(e) != 0;
                }();
                const uint32_t n_gdn_chunks = static_cast<uint32_t>((ntok + 31) / 32);
                const size_t need_uw_b = static_cast<size_t>(n_gdn_chunks) * static_cast<size_t>(ssm_v_heads_) * 32u * 128u * 4u;
                const size_t need_mg_b = static_cast<size_t>(n_gdn_chunks) * static_cast<size_t>(ssm_v_heads_) * (32u * 32u * 2u + 4u);
                const size_t cap_qkv_b  = static_cast<size_t>(pf_.cap) * static_cast<size_t>(conv_ch) * 4u;
                const size_t cap_up_b   = static_cast<size_t>(pf_.cap) * static_cast<size_t>(hc_ * n_embd_) * 4u;
                const size_t cap_qcur_b = static_cast<size_t>(pf_.cap) * static_cast<size_t>(n_head_ * head_dim_) * 4u;
                const bool use_gdn_m4 = m4_loaded_ && !kDisableGdnM4 && can_fuse_cn && (ntok >= 64) &&
                                        (ssm_state_size_ == 128) &&
                                        (need_uw_b <= cap_qkv_b) && (need_uw_b <= cap_up_b) && (need_mg_b <= cap_qcur_b);
                if (use_gdn_m4) {
                    FnxGdnArgs gm = ga;
                    gm.commit = gdn_bf16_ ? 1u : 0u;
                    id<MTLComputePipelineState> p_gp1 = ctx_.pipeline("fnx_m4", "fnx_gdn_chunk_prep_m4");
                    id<MTLComputePipelineState> p_gr2 = ctx_.pipeline("fnx_m4", "fnx_gdn_chunk_rec_m4");
                    [enc setComputePipelineState:p_gp1];
                    [enc setBuffer:(id<MTLBuffer>)qkv_rec_buf offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.alpha   offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)pf_.beta    offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)pf_.qkv     offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)pf_.up      offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)pf_.qcur    offset:0 atIndex:5];
                    [enc setBytes:&gm length:sizeof(gm) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_gdn_chunks),
                                                          static_cast<NSUInteger>(ssm_v_heads_), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    pf_mark2(t_gdn_cn);

                    [enc setComputePipelineState:p_gr2];
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_state_[gi] offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.qkv            offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)pf_.up             offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)pf_.qcur           offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)pf_.gdn_y          offset:0 atIndex:4];
                    [enc setBytes:&gm length:sizeof(gm) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    id<MTLComputePipelineState> p_gr = ctx_.pipeline_u32_constants(
                        "flashnext", "fnx_gdn_rec_pf", gdn_bf16_ ? "fnx_gdn_rec_pf#b16" : "fnx_gdn_rec_pf#f32",
                        {}, {{2u, gdn_bf16_}});
                    [enc setComputePipelineState:p_gr];
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_state_[gi] offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)qkv_rec_buf offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)pf_.alpha offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)pf_.beta offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)pf_.gdn_y offset:0 atIndex:4];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                pf_mark2(t_gdn_rec);

                if (gdn_f16_z) {
                    id<MTLComputePipelineState> p_gp = ctx_.pipeline("flashnext", "fnx_gdn_post_pf_f16");
                    [enc setComputePipelineState:p_gp];
                    [enc setBuffer:(id<MTLBuffer>)pf_.gdn_y offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.z offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)lw.ssm_norm.buf offset:static_cast<NSUInteger>(lw.ssm_norm.offset) atIndex:2];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)pf_.xh offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    encode_gemm_pf(enc, lw.ssm_out, pf_.gdn_y, 0, pf_.bo, 0, ntok, pf_.xh);
                } else {
                    id<MTLComputePipelineState> p_gp = ctx_.pipeline("flashnext", "fnx_gdn_post_pf");
                    [enc setComputePipelineState:p_gp];
                    [enc setBuffer:(id<MTLBuffer>)pf_.gdn_y offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.z offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)lw.ssm_norm.buf offset:static_cast<NSUInteger>(lw.ssm_norm.offset) atIndex:2];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    encode_gemm_pf(enc, lw.ssm_out, pf_.gdn_y, 0, pf_.bo, 0, ntok);
                }
                if (kFnxProfileLvl >= 2) pf_mark2(t_gdn_po);
                else pf_mark(t_gdn);
            } else {
                const int qi = lw.sub_idx;
                encode_gemm_pf(enc, lw.attn_q,     pf_.x_attn, 0, pf_.qfull, 0, ntok, xh_attn);
                encode_gemm_pf(enc, lw.attn_k,     pf_.x_attn, 0, pf_.kcur,  0, ntok, pf_.xh);
                encode_gemm_pf(enc, lw.attn_v,     pf_.x_attn, 0, pf_.vcur,  0, ntok, pf_.xh);
                encode_gemm_pf(enc, lw.idx_q_proj, pf_.x_attn, 0, pf_.iqr,   0, ntok, pf_.xh);
                encode_gemm_pf(enc, lw.idx_k_proj, pf_.x_attn, 0, pf_.ikr,   0, ntok, pf_.xh);

                FnxQsaArgs qa{static_cast<uint32_t>(pos_), static_cast<uint32_t>(max_seq_len_), static_cast<uint32_t>(ntok),
                              rms_eps_, static_cast<uint32_t>(n_head_)};
                id<MTLComputePipelineState> p_qp = ctx_.pipeline("flashnext", "fnx_qsa_prep");
                [enc setComputePipelineState:p_qp];
                [enc setBuffer:(id<MTLBuffer>)pf_.qfull offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.kcur offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.vcur offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.iqr offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)pf_.ikr offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_q_norm.buf offset:static_cast<NSUInteger>(lw.attn_q_norm.offset) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_k_norm.buf offset:static_cast<NSUInteger>(lw.attn_k_norm.offset) atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)lw.idx_q_norm.buf offset:static_cast<NSUInteger>(lw.idx_q_norm.offset) atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)lw.idx_k_norm.buf offset:static_cast<NSUInteger>(lw.idx_k_norm.offset) atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)buf_rope_cs_ offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)pf_.qcur offset:0 atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)pf_.qidx offset:0 atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi] offset:0 atIndex:12];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi] offset:0 atIndex:13];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi] offset:0 atIndex:14];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi] offset:0 atIndex:15];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_tail_[qi] offset:0 atIndex:16];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_dead_[qi] offset:0 atIndex:17];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_pooled_[qi] offset:0 atIndex:18];
                [enc setBytes:&qa length:sizeof(qa) atIndex:19];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + 2 * n_head_kv_ + 4 + 1), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                static const bool kDisableQsaM4 = [] {
                    const char* e = std::getenv("RAWMETAL_FNX_NO_QSA_M4");
                    return e && std::atoi(e) != 0;
                }();
                const bool can_qsa_m4 = m4_loaded_ && !kDisableQsaM4 && n_head_kv_ == 2 && head_dim_ == 256;
                int qsa_t0 = 0;
                if (can_qsa_m4 && pos_ < 2051) {
                    const int n_dense = std::min(ntok, 2051 - pos_);
                    const uint32_t q_stride = static_cast<uint32_t>((n_dense + 31) & ~31);
                    const size_t xh_cap_h = static_cast<size_t>(pf_.cap) *
                        std::max({static_cast<size_t>(hc_ * n_embd_),
                                  static_cast<size_t>(ssm_v_heads_ * ssm_state_size_),
                                  static_cast<size_t>(n_head_ * head_dim_),
                                  static_cast<size_t>(n_embd_)});
                    const bool can_bq32 = (n_dense >= 64) &&
                        (static_cast<size_t>(n_head_) * static_cast<size_t>(q_stride) * 256u <= xh_cap_h);
                    if (can_bq32) {
                        // Single-pass BQ=32, BK=32, 8-SG, 0-KB Q_s reverse-tiled NAX QSA prefill!
                        FnxQsaArgs qa_dn{static_cast<uint32_t>(pos_), q_stride,
                                         static_cast<uint32_t>(n_dense), rms_eps_, static_cast<uint32_t>(n_head_)};
                        id<MTLComputePipelineState> p_q2h = ctx_.pipeline("fnx_m4", "fnx_qsa_q_to_f16");
                        [enc setComputePipelineState:p_q2h];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qcur offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)pf_.xh   offset:0 atIndex:1];
                        [enc setBytes:&qa_dn length:sizeof(qa_dn) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(q_stride),
                                                              static_cast<NSUInteger>(n_head_), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        id<MTLComputePipelineState> p_q32 = ctx_.pipeline("fnx_m4", "fnx_qsa_pf_m4_32");
                        [enc setComputePipelineState:p_q32];
                        [enc setBuffer:(id<MTLBuffer>)pf_.xh            offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi]   offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi]   offset:0 atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi]  offset:0 atIndex:3];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi]  offset:0 atIndex:4];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qfull         offset:0 atIndex:5];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qsa_y         offset:0 atIndex:6];
                        [enc setBytes:&qa_dn length:sizeof(qa_dn) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(q_stride / 32u),
                                                              static_cast<NSUInteger>(n_head_), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        qsa_t0 = n_dense;
                    } else if (n_dense >= 16) {
                        // Single-pass Metal 4 MPP/NAX Dense Causal FlashAttention2 QSA prefill (0 score/topk work!)
                        FnxQsaArgs qa_dn{static_cast<uint32_t>(pos_), static_cast<uint32_t>(max_seq_len_),
                                         static_cast<uint32_t>(n_dense), rms_eps_, static_cast<uint32_t>(n_head_)};
                        id<MTLComputePipelineState> p_qfa = ctx_.pipeline("fnx_m4", "fnx_qsa_pf_m4");
                        [enc setComputePipelineState:p_qfa];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qcur          offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi]   offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi]   offset:0 atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi]  offset:0 atIndex:3];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi]  offset:0 atIndex:4];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qfull         offset:0 atIndex:5];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qsa_y         offset:0 atIndex:6];
                        [enc setBytes:&qa_dn length:sizeof(qa_dn) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_),
                                                              static_cast<NSUInteger>((n_dense + 15) / 16), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        qsa_t0 = n_dense;
                    }
                }
                const int qsa_rem = ntok - qsa_t0;
                if (qsa_rem > 0) {
                    const size_t QOUT_B  = static_cast<size_t>(n_head_ * head_dim_) * 4u;
                    const size_t QFULL_B = static_cast<size_t>(n_head_ * 2 * head_dim_) * 4u;
                    const size_t QIDX_B  = 512u * 4u;
                    const size_t QIDS_B  = 2051u * 4u;
                    FnxQsaArgs qa_sp{static_cast<uint32_t>(pos_ + qsa_t0), static_cast<uint32_t>(max_seq_len_),
                                     static_cast<uint32_t>(qsa_rem), rms_eps_, static_cast<uint32_t>(n_head_)};
                    if (pos_ + ntok > 2051) {
                        id<MTLComputePipelineState> p_sc = ctx_.pipeline("flashnext", "fnx_qsa_score");
                        [enc setComputePipelineState:p_sc];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qidx offset:static_cast<NSUInteger>(qsa_t0 * QIDX_B) atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_pooled_[qi] offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_dead_[qi] offset:0 atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qsa_scores offset:0 atIndex:3];
                        [enc setBytes:&qa_sp length:sizeof(qa_sp) atIndex:4];
                        const uint32_t n_blk_tg = static_cast<uint32_t>(((pos_ + ntok) / 4 + 1 + 7) / 8);
                        [enc dispatchThreadgroups:MTLSizeMake(n_blk_tg, static_cast<NSUInteger>(qsa_rem), 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        id<MTLComputePipelineState> p_tk = ctx_.pipeline("flashnext", "fnx_qsa_topk");
                        [enc setComputePipelineState:p_tk];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qsa_scores offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qsa_ids offset:0 atIndex:1];
                        [enc setBytes:&qa_sp length:sizeof(qa_sp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(qsa_rem), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                    }
                    if (can_qsa_m4 && qsa_rem >= 16 && (pos_ + ntok) > 2051 && (n_head_ / 2) <= 16) {
                        // Single-pass Metal 4 MPP/NAX Sparse Top-2051 QSA prefill (BQ=16 aligns with native Apple10 NAX tile!)
                        id<MTLComputePipelineState> p_qsp = ctx_.pipeline("fnx_m4", "fnx_qsa_sparse_pf_m4_16");
                        [enc setComputePipelineState:p_qsp];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qcur          offset:static_cast<NSUInteger>(qsa_t0 * QOUT_B) atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi]   offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi]   offset:0 atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi]  offset:0 atIndex:3];
                        [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi]  offset:0 atIndex:4];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qsa_ids       offset:0 atIndex:5];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qfull         offset:static_cast<NSUInteger>(qsa_t0 * QFULL_B) atIndex:6];
                        [enc setBuffer:(id<MTLBuffer>)pf_.qsa_y         offset:static_cast<NSUInteger>(qsa_t0 * QOUT_B) atIndex:7];
                        [enc setBytes:&qa_sp length:sizeof(qa_sp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_kv_),
                                                              static_cast<NSUInteger>(qsa_rem), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        id<MTLComputePipelineState> p_at = ctx_.pipeline("flashnext", (n_head_ == 16) ? "fnx_qsa_attn_h16" : "fnx_qsa_attn");
                        id<MTLComputePipelineState> p_mg = ctx_.pipeline("flashnext", "fnx_qsa_merge");
                        for (int t0 = 0; t0 < qsa_rem; t0 += PF_QSA_SUB) {
                            const int sub = std::min(PF_QSA_SUB, qsa_rem - t0);
                            const int abs_t0 = qsa_t0 + t0;
                            FnxQsaArgs sqa{static_cast<uint32_t>(pos_ + abs_t0), static_cast<uint32_t>(max_seq_len_),
                                           static_cast<uint32_t>(sub), rms_eps_, static_cast<uint32_t>(n_head_)};
                            [enc setComputePipelineState:p_at];
                            [enc setBuffer:(id<MTLBuffer>)pf_.qcur offset:static_cast<NSUInteger>(abs_t0 * QOUT_B) atIndex:0];
                            [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi] offset:0 atIndex:1];
                            [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi] offset:0 atIndex:2];
                            [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi] offset:0 atIndex:3];
                            [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi] offset:0 atIndex:4];
                            [enc setBuffer:(id<MTLBuffer>)pf_.qsa_ids offset:static_cast<NSUInteger>(t0 * QIDS_B) atIndex:5];
                            [enc setBuffer:(id<MTLBuffer>)pf_.qsa_part offset:0 atIndex:6];
                            [enc setBytes:&sqa length:sizeof(sqa) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(33, static_cast<NSUInteger>(n_head_kv_), static_cast<NSUInteger>(sub))
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setComputePipelineState:p_mg];
                            [enc setBuffer:(id<MTLBuffer>)pf_.qsa_part offset:0 atIndex:0];
                            [enc setBuffer:(id<MTLBuffer>)pf_.qfull offset:static_cast<NSUInteger>(abs_t0 * QFULL_B) atIndex:1];
                            [enc setBuffer:(id<MTLBuffer>)pf_.qsa_y offset:static_cast<NSUInteger>(abs_t0 * QOUT_B) atIndex:2];
                            [enc setBytes:&sqa length:sizeof(sqa) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_), static_cast<NSUInteger>(sub), 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                }

                encode_gemm_pf(enc, lw.attn_output, pf_.qsa_y, 0, pf_.bo, 0, ntok);
                pf_mark(t_qsa);
            }

            // ---- B. MoE FFN (Router + Shared Expert + Grouped Top-10 Routed Experts) ----
            const bool ffn_skip_f32 = m4_loaded_ && ntok >= 16 && lw.use_g4_moe && !ane_ &&
                lw.shexp_gate_inp.is_mlx() && (lw.router_w.rows > 64u) && (lw.shexp_down.rows > 128u) &&
                ((n_embd_ & 31) == 0) && ((n_ff_ & 31) == 0) &&
                (lw.exp_gate_ref.is_mlx() || linear_g4_fused_supported(lw.exp_gate_ref.ggml_type));
            const bool ffn_xh_ok = encode_gr_read_pf(
                enc, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, &lw.hc_ffn_inject,
                true, pf_.x_ffn, ntok, true,
                (m4_loaded_ && ntok >= 16) ? pf_.xh : nil, ffn_skip_f32);
            id xh_ffn = ffn_xh_ok ? pf_.xh : nil;
            pf_mark(t_mhc);

            if (lw.use_g4_moe) {
                G4MoeCmd cmd{cb, enc};
                encode_g4_moe_pf(cmd, l, lw, ntok, xh_ffn);
                cb  = (id<MTLCommandBuffer>)cmd.cb;
                enc = (id<MTLComputeCommandEncoder>)cmd.enc;
                pf_mark(t_moe_dn);
            } else {
            FnxMoeArgs ma{};
            ma.gate_off  = lw.exp_gate_rel;
            ma.up_off    = lw.exp_up_rel;
            ma.down_off  = lw.exp_down_rel;
            ma.gu_stride = lw.exp_gu_stride;
            ma.d_stride  = lw.exp_dn_stride;
            ma.gu_row    = lw.exp_gu_row_bytes;
            ma.d_row     = lw.exp_dn_row_bytes;
            ma.n_embd    = static_cast<uint32_t>(n_embd_);
            ma.n_ff      = static_cast<uint32_t>(n_ff_);
            ma.n_tok     = static_cast<uint32_t>(ntok);
            ma.topk      = static_cast<uint32_t>(topk_);
            ma.n_expert  = static_cast<uint32_t>(n_expert_);
            static const bool kDisableM4Moe = [] {
                const char* e = std::getenv("RAWMETAL_FNX_M4_MOE");
                return e && std::atoi(e) == 0;
            }();
            static const bool kUseM4Gu = [] {
                const char* e = std::getenv("RAWMETAL_FNX_M4_GU");
                return !e || std::atoi(e) != 0;
            }();
            const bool use_m4_gu = m4_loaded_ && !kDisableM4Moe && kUseM4Gu &&
                                   (ntok >= 16) && (lw.router_w.rows > 128u) &&
                                   ((n_embd_ & 31) == 0) && ((n_ff_ & 31) == 0) &&
                                   m4_dec16_supported(lw.exp_gu_type);
            const bool use_m4_dn = m4_loaded_ && !kDisableM4Moe &&
                                   ((n_embd_ & 31) == 0) && ((n_ff_ & 31) == 0) &&
                                   m4_dec16_supported(lw.exp_dn_type);
            ma.gx_gu     = static_cast<uint32_t>((n_ff_ + 31) / 32);
            const uint32_t dn_rpt = moe_down_rows_per_tg(lw.exp_dn_type);
            ma.gx_dn     = use_m4_dn ? static_cast<uint32_t>((n_embd_ + 63) / 64)
                                     : static_cast<uint32_t>((n_embd_ + static_cast<int>(dn_rpt) - 1) / static_cast<int>(dn_rpt));
            ma.hc        = static_cast<uint32_t>(hc_);
            ma.eps       = rms_eps_;

            auto encode_shared_expert_pf = [&](id<MTLComputeCommandEncoder> e_sh) {
                encode_gemm_pf(e_sh, lw.shexp_gate,     pf_.x_ffn, 0, pf_.sh_gate, 0, ntok,
                               (lw.router_w.rows > 128u) ? pf_.xh : nil);
                encode_gemm_pf(e_sh, lw.shexp_up,       pf_.x_ffn, 0, pf_.sh_up,   0, ntok, pf_.xh);
                encode_gemm_pf(e_sh, lw.shexp_gate_inp, pf_.x_ffn, 0, pf_.sh_sg,   0, ntok, pf_.xh);
                const uint32_t nff_u = static_cast<uint32_t>(n_ff_);
                const bool fast_sh_f16 = m4_loaded_ && ntok >= 16 && (lw.shexp_down.rows > 128u);
                if (fast_sh_f16) {
                    // Write FP16 SwiGLU into pf_.sh_h (preserving FP16 pf_.xh = x_ffn for fnx_m4_moe_gu_pf!)
                    id<MTLComputePipelineState> p_sw = ctx_.pipeline("flashnext", "fnx_swiglu_f16");
                    [e_sh setComputePipelineState:p_sw];
                    [e_sh setBuffer:(id<MTLBuffer>)pf_.sh_gate offset:0 atIndex:0];
                    [e_sh setBuffer:(id<MTLBuffer>)pf_.sh_up offset:0 atIndex:1];
                    [e_sh setBuffer:(id<MTLBuffer>)pf_.sh_h offset:0 atIndex:2];
                    [e_sh setBytes:&nff_u length:sizeof(nff_u) atIndex:3];
                    [e_sh dispatchThreadgroups:MTLSizeMake((nff_u + 63u) / 64u, static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    encode_gemm_pf(e_sh, lw.shexp_down, pf_.sh_h, 0, pf_.sh_y, 0, ntok, pf_.sh_h);
                } else {
                    id<MTLComputePipelineState> p_sw = ctx_.pipeline("flashnext", "fnx_swiglu");
                    [e_sh setComputePipelineState:p_sw];
                    [e_sh setBuffer:(id<MTLBuffer>)pf_.sh_gate offset:0 atIndex:0];
                    [e_sh setBuffer:(id<MTLBuffer>)pf_.sh_up offset:0 atIndex:1];
                    [e_sh setBuffer:(id<MTLBuffer>)pf_.sh_h offset:0 atIndex:2];
                    [e_sh setBytes:&nff_u length:sizeof(nff_u) atIndex:3];
                    [e_sh dispatchThreadgroups:MTLSizeMake((nff_u + 63u) / 64u, static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    encode_gemm_pf(e_sh, lw.shexp_down, pf_.sh_h, 0, pf_.sh_y, 0, ntok);
                }
            };

            const bool use_ane_shexp = (ane_ && ane_->ready() && ane_->has_mtl_buffers() && ane_->is_conv4d() &&
                                        ntok >= 128 && ntok <= ane_->max_half_tokens());
            const int ane_rows = use_ane_shexp ? ane_->block_rows() : 256;
            const int ane_subs = use_ane_shexp ? ((ntok + ane_rows - 1) / ane_rows) : 0;
            uint64_t ane_ev_out = 0;

            if (use_ane_shexp) {
                // Coalesced 32x32 SRAM-transpose pack into zero-copy conv4d ANE IOSurface MTLBuffers!
                // CB-boundary signal + bounded 8-deep CB ring -> true hardware GPU(MoE) || ANE(shexp) overlap!
                id<MTLComputePipelineState> p_rm = ctx_.pipeline("flashnext", "fnx_ane_rmax_c4d");
                id<MTLComputePipelineState> p_pk = ctx_.pipeline("flashnext", "fnx_ane_pack_c4d");
                id inv1_b = ane_->inv1_buffer(l);
                const uint32_t has_inv1 = (inv1_b != nil) ? 1u : 0u;
                for (int s = 0; s < ane_subs; ++s) {
                    FnxAnePackArgs pk{
                        static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(ntok),
                        static_cast<uint32_t>(s * ane_rows), static_cast<uint32_t>(ane_rows),
                        static_cast<uint32_t>(ane_->input_row_stride_elems(0, s)), has_inv1
                    };
                    [enc setComputePipelineState:p_rm];
                    [enc setBuffer:(id<MTLBuffer>)pf_.x_ffn offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)(has_inv1 ? inv1_b : pf_.x_ffn) offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(0, s) offset:0 atIndex:2];
                    [enc setBytes:&pk length:sizeof(pk) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ane_rows), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_pk];
                    [enc setBuffer:(id<MTLBuffer>)pf_.x_ffn offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)(has_inv1 ? inv1_b : pf_.x_ffn) offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(0, s) offset:0 atIndex:2];
                    [enc setBytes:&pk length:sizeof(pk) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_embd_ / 32),
                                                          static_cast<NSUInteger>(ane_rows / 32), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                id<MTLSharedEvent> ev = (id<MTLSharedEvent>)ane_->shared_event(0);
                const uint64_t ev_in = ++ane_ev_seq_;
                ane_ev_out = ++ane_ev_seq_;
                [enc endEncoding];
                [cb encodeSignalEvent:ev value:ev_in];
                commit_ane_ring_cb(cb, false);
                ane_->submit_slot_async_event(l, /*slot=*/0, ane_subs, ev, ev_in, ane_ev_out);
                cb = ctx_.new_command_buffer();
                enc = [cb computeCommandEncoder];
            }

            encode_gemm_pf(enc, lw.router_w, pf_.x_ffn, 0, pf_.rt_logits, 0, ntok);
            if (use_ane_shexp) {
                // Reuse pf_.xh already converted by router_w for the tiny 1-row scalar shared-expert sigmoid gate!
                encode_gemm_pf(enc, lw.shexp_gate_inp, pf_.x_ffn, 0, pf_.sh_sg, 0, ntok,
                               (lw.router_w.rows > 128u) ? pf_.xh : nil);
            }
            // 3-Stage 100%-parallel MoE router + histogram + scatter (25x faster than 1-TG serial scan!)
            id<MTLComputePipelineState> p_tk = ctx_.pipeline("flashnext", "fnx_moe_topk_pf");
            [enc setComputePipelineState:p_tk];
            [enc setBuffer:(id<MTLBuffer>)pf_.rt_logits offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.rt_ids offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)pf_.rt_wts offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_plan offset:0 atIndex:3];
            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((ntok + 3) / 4), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            id<MTLComputePipelineState> p_sc = ctx_.pipeline("flashnext", "fnx_moe_plan_scan_pf");
            [enc setComputePipelineState:p_sc];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_plan offset:0 atIndex:0];
            [enc setBytes:&ma length:sizeof(ma) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            id<MTLComputePipelineState> p_st = ctx_.pipeline("flashnext", "fnx_moe_scatter_pf");
            [enc setComputePipelineState:p_st];
            [enc setBuffer:(id<MTLBuffer>)pf_.rt_ids offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.rt_wts offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_plan offset:0 atIndex:2];
            [enc setBytes:&ma length:sizeof(ma) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((ntok * topk_ + 255) / 256), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (!streaming_) {
                if (!use_ane_shexp) {
                    encode_shared_expert_pf(enc);
                }
                pf_mark(t_sh);
            } else {
                [enc endEncoding];
                [cb commit];

                if (!use_ane_shexp) {
                    id<MTLCommandBuffer> cb_sh = ctx_.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc_sh = [cb_sh computeCommandEncoder];
                    encode_shared_expert_pf(enc_sh);
                    [enc_sh endEncoding];
                    [cb_sh commit];
                }

                [cb waitUntilCompleted];
                if ([cb status] == MTLCommandBufferStatusError) {
                    throw std::runtime_error("Metal error in fnx_pf_stream_route: " +
                                             std::string([[cb error].localizedDescription UTF8String]));
                }
                auto miss_tasks = plan_layer_experts_resident(l, static_cast<const int*>([(id<MTLBuffer>)pf_.moe_plan contents]));
                if (!miss_tasks.empty()) {
                    fault_in_layer_experts(miss_tasks);
                }
                cb = ctx_.new_command_buffer();
                enc = [cb computeCommandEncoder];
            }

            const bool moe_h16 = use_m4_gu && use_m4_dn;
            const std::string moe_tag = std::string(streaming_ ? "#a1" : "#a0") + (moe_h16 ? "#h16" : "");

            id<MTLBuffer> w0_buf = streaming_ ? (id<MTLBuffer>)arena_chunks_[0] : (id<MTLBuffer>)lw.exp_chunk_buf;
            const NSUInteger w0_off = streaming_ ? 0 : static_cast<NSUInteger>(lw.exp_chunk_base_off);
            auto bind_arena_extras = [&]() {
                if (!streaming_) return;
                [enc setBuffer:(id<MTLBuffer>)buf_smap_ offset:static_cast<NSUInteger>(l * n_expert_ * 4) atIndex:5];
                for (size_t ci = 1; ci <= 3; ++ci) {
                    id<MTLBuffer> cb_extra = (ci < arena_chunks_.size()) ? (id<MTLBuffer>)arena_chunks_[ci] : (id<MTLBuffer>)arena_chunks_[0];
                    [enc setBuffer:cb_extra offset:0 atIndex:(5 + ci)];
                }
            };

            const std::string gu_lib = use_m4_gu ? "fnx_m4" : "flashnext";
            const std::string gu_fn = std::string(use_m4_gu ? "fnx_m4_moe_gu_pf_" : "fnx_moe_gu_pf_") + gemv_kernel_suffix(lw.exp_gu_type);
            id<MTLComputePipelineState> p_gu = use_m4_gu
                ? ctx_.pipeline_u32_constants(gu_lib, gu_fn, gu_fn + moe_tag, {}, {{1u, streaming_}, {2u, moe_h16}})
                : ctx_.pipeline_u32_constants(gu_lib, gu_fn, gu_fn + (streaming_ ? "#a1" : "#a0"), {}, {{1u, streaming_}});
            [enc setComputePipelineState:p_gu];
            [enc setBuffer:w0_buf offset:w0_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)(use_m4_gu ? pf_.xh : pf_.x_ffn) offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_h offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_plan offset:0 atIndex:3];
            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
            bind_arena_extras();
            [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)pf_.moe_plan
                                   indirectBufferOffset:(P_IGU * 4)
                                  threadsPerThreadgroup:MTLSizeMake(use_m4_gu ? 128 : 256, 1, 1)];
            pf_mark(t_moe_gu);

            const std::string dn_lib = use_m4_dn ? "fnx_m4" : "flashnext";
            const std::string dn_fn = std::string(use_m4_dn ? "fnx_m4_moe_down_pf_" : "fnx_moe_down_pf_") + gemv_kernel_suffix(lw.exp_dn_type);
            id<MTLComputePipelineState> p_dn = use_m4_dn
                ? ctx_.pipeline_u32_constants(dn_lib, dn_fn, dn_fn + moe_tag, {}, {{1u, streaming_}, {2u, moe_h16}})
                : ctx_.pipeline_u32_constants(dn_lib, dn_fn, dn_fn + (streaming_ ? "#a1" : "#a0"), {}, {{1u, streaming_}});
            [enc setComputePipelineState:p_dn];
            [enc setBuffer:w0_buf offset:w0_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_h offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_ye offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_plan offset:0 atIndex:3];
            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
            bind_arena_extras();
            [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)pf_.moe_plan
                                   indirectBufferOffset:(P_IDN * 4)
                                  threadsPerThreadgroup:MTLSizeMake(use_m4_dn ? 128 : 256, 1, 1)];

            if (use_ane_shexp) {
                // CB-boundary wait on ANE completion (already signaled ~20 ms ago while GPU ran MoE!) + coalesced 32x32 unpack!
                id<MTLSharedEvent> ev = (id<MTLSharedEvent>)ane_->shared_event(0);
                [enc endEncoding];
                commit_ane_ring_cb(cb, true);
                cb = ctx_.new_command_buffer();
                [cb encodeWaitForEvent:ev value:ane_ev_out];
                enc = [cb computeCommandEncoder];

                id<MTLComputePipelineState> p_up = ctx_.pipeline("flashnext", "fnx_ane_unpack_c4d");
                [enc setComputePipelineState:p_up];
                for (int s = 0; s < ane_subs; ++s) {
                    const int sub_toks = std::min(ane_rows, ntok - s * ane_rows);
                    if (sub_toks <= 0) break;
                    FnxAnePackArgs up{
                        static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(ntok),
                        static_cast<uint32_t>(s * ane_rows), static_cast<uint32_t>(ane_rows),
                        static_cast<uint32_t>(ane_->output_row_stride_elems(0, s, 0)), 0u
                    };
                    [enc setBuffer:(id<MTLBuffer>)ane_->output_mtl_buffer(0, s, 0) offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.sh_y offset:0 atIndex:1];
                    [enc setBytes:&up length:sizeof(up) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_embd_ / 32),
                                                          static_cast<NSUInteger>((sub_toks + 31) / 32), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            id<MTLComputePipelineState> p_cb = ctx_.pipeline("flashnext", "fnx_moe_combine_pf");
            [enc setComputePipelineState:p_cb];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_ye offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.moe_plan offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)pf_.sh_y offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)pf_.sh_sg offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)pf_.bo offset:0 atIndex:4];
            [enc setBytes:&ma length:sizeof(ma) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((ntok * n_embd_ + 255) / 256), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            pf_mark(t_moe_dn);
            } // !lw.use_g4_moe

            if (capture_taps && df2_loaded_ && tap_slot_[l] >= 0) {
                FnxTapArgs ta{
                    static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_),
                    static_cast<uint32_t>(df2_->taps.size()), static_cast<uint32_t>(tap_slot_[l])
                };
                id<MTLComputePipelineState> p_tp = ctx_.pipeline("flashnext", "fnx_df2_tap");
                [enc setComputePipelineState:p_tp];
                [enc setBuffer:(id<MTLBuffer>)pf_.R offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.bo offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.inj[cur_inj_] offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.taps offset:0 atIndex:3];
                [enc setBytes:&ta length:sizeof(ta) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_embd_ / 256), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // ---- C. Final Output mHC Mix + LM Head (last token only -> M=1 GEMV at 307 GB/s!) ----
        if (need_logits || need_argmax) {
            encode_gr_read_pf(enc, out_hc_norm_, out_hc_down_, out_hc_up_, nullptr, true, pf_.x_attn, ntok, false);
            const uint64_t lm_x_off = static_cast<uint64_t>(ntok - 1) * static_cast<uint64_t>(n_embd_) * 4ull;
            encode_gemv(enc, lm_head_, pf_.x_attn, lm_x_off, buf_logits_, 0, 1);

            if (need_argmax) {
                FnxArgmaxArgs aa{static_cast<uint32_t>(vocab_size_), 128u};
                id<MTLComputePipelineState> p_ap = ctx_.pipeline("flashnext", "fnx_argmax_part");
                id<MTLComputePipelineState> p_af = ctx_.pipeline("flashnext", "fnx_argmax_final");
                [enc setComputePipelineState:p_ap];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
                [enc setBytes:&aa length:sizeof(aa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_af];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:2];
                [enc setBytes:&aa length:sizeof(aa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else if (mtp_active()) {
            // Finalize pf_.R in-place to completed trunk residual res_hc for MTP catch-up!
            FnxGrArgs ga{
                static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), static_cast<uint32_t>(hc_lr_),
                static_cast<uint32_t>(ntok), 1u, rms_eps_, 0u, 0u
            };
            id<MTLComputePipelineState> p_gn = ctx_.pipeline("flashnext", "fnx_gr_norm");
            [enc setComputePipelineState:p_gn];
            [enc setBuffer:(id<MTLBuffer>)pf_.R offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.bo offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)pf_.inj[cur_inj_] offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)out_hc_norm_.buf offset:static_cast<NSUInteger>(out_hc_norm_.offset) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)pf_.xn offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)pf_.xnh offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (do_post_df2) {
            const uint64_t tap_row_b = static_cast<uint64_t>(df2_->taps.size()) * static_cast<uint64_t>(n_embd_) * 4ull;
            for (int t = 0; t < ntok; t += MAX_WIN) {
                const int take = std::min(MAX_WIN, ntok - t);
                if (pos_ + t + take <= df2_ctx_min_pos) continue;
                df2_encode_ctx_chunk(ctx_, enc, *df2_, static_cast<uint32_t>(n_embd_),
                                     pf_.taps, static_cast<uint64_t>(t) * tap_row_b, take,
                                     df2_->ctxpos, static_cast<uint64_t>(t) * 4ull,
                                     df2_->rtctx, static_cast<uint64_t>(t) * 128ull * 4ull);
            }
        }

        [enc endEncoding];
        ctx_.commit_and_wait(cb, "fnx_prefill_chunk");
        if (ple_bg_started) {
            if (ple_bg.th.joinable()) ple_bg.th.join();
            std::swap(pf_.ple_emb, pf_.ple_emb_bg);
            if (out_next_ple_ready) *out_next_ple_ready = true;
        }
        if (ane_ring_idx > 0 && ane_ && ane_->has_slot_error(0)) {
            throw std::runtime_error("FlashNext ANE shexp error: " + ane_->take_slot_error(0));
        }
        if (kAneProf && ane_ring_idx > 0) {
            for (int k = std::max(0, ane_ring_idx - 8); k < ane_ring_idx; ++k) {
                harvest_cb(ane_ring[k & 7], ane_ring_is_moe[k & 7]);
                ane_ring[k & 7] = nil;
            }
            const double tail_gpu = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            std::fprintf(stderr,
                "[fnx-ane-prof M=%d] pre_gpu=%.1fms moe_gpu=%.1fms tail=%.1fms sum_gpu=%.1fms gaps=%.1fms wall=%.1fms\n",
                ntok, ane_gpu_pre_ms, ane_gpu_moe_ms, tail_gpu,
                ane_gpu_pre_ms + ane_gpu_moe_ms + tail_gpu, ane_wall_gap_ms, now_ms() - t0);
        }
        if (kFnxProfile) {
            const double tail_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            const double gdn_tot = (kFnxProfileLvl >= 2) ? (t_gdn_proj + t_gdn_cn + t_gdn_rec + t_gdn_po) : t_gdn;
            const double tot = t_mhc + gdn_tot + t_qsa + t_sh + t_moe_gu + t_moe_dn + tail_ms;
            std::fprintf(stderr,
                "[fnx-pf-prof M=%d pos=%d] gpu=%.1fms (%.1f tok/s) | emb+PLE=%.1f mHC=%.1f GDN=%.1f QSA=%.1f rt+sh=%.1f moeGU=%.1f moeDN=%.1f tail=%.1f\n",
                ntok, pos_, tot, ntok * 1000.0 / std::max(1.0, tot + t_emb),
                t_emb, t_mhc, gdn_tot, t_qsa, t_sh, t_moe_gu, t_moe_dn, tail_ms);
            if (kFnxProfileLvl >= 2) {
                std::fprintf(stderr,
                    "  [gdn-sub] proj=%.1f conv+norm=%.1f rec=%.1f post+out=%.1f\n",
                    t_gdn_proj, t_gdn_cn, t_gdn_rec, t_gdn_po);
            }
        }
    }

    if (mtp_active()) {
        const float* tgt_h = static_cast<const float*>([(id<MTLBuffer>)pf_.R contents]);
        mtp_catchup(tokens, ntok, pos_, tgt_h, /*use_pending_first=*/true);
    }
    gdn_hp_ = 1 - gdn_hp_;
    commit_ple_history(ntok, tokens, pf_.ple_normw);
    pos_ += ntok;

    const double dt_win = now_ms() - t0;
    if (!kFnxProfile && ntok >= 1 && ntok <= MAX_WIN && dt_win > 1.0 && dt_win < 1.8 * verify_ema_ms_[ntok]) {
        verify_ema_ms_[ntok] = 0.85 * verify_ema_ms_[ntok] + 0.15 * dt_win;
    }

    if (stats) {
        stats->gpu_ms += dt_win;
        stats->tokens_processed += ntok;
    }
}

// =================================================================================================
// Public Model Interface
// =================================================================================================
const float* FlashNextModel::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    prefill_cancelled_ = false;
    if (n_tokens <= 0) return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);

    const int final_pos = pos_ + n_tokens;
    const int df2_min_pos = df2_loaded_ ? std::max(0, final_pos - df2_->window) : final_pos;
    // If the first chunk will NOT capture taps (long prompt > df2.window), still flush any prior pending taps once
    if (df2_loaded_ && df2_pend_taps_ > 0 && final_pos - n_tokens + std::min(n_tokens, MAX_PF) <= df2_min_pos) {
        df2_context(buf_taps_, 0, df2_pend_taps_, df2_pend_pos0_);
        df2_pend_taps_ = 0;
    }
    if (mtp_active() && mtp_->pend_n > 0) {
        const float* saved_h = static_cast<const float*>([(id<MTLBuffer>)mtp_->buf_tgt_h_save contents]);
        mtp_catchup(mtp_->pend_toks, mtp_->pend_n, mtp_->pend_pos0, saved_h, /*use_pending_first=*/true);
        mtp_->pend_n = 0;
    }
    static const bool kDisablePf = [] {
        const char* e = std::getenv("RAWMETAL_FNX_NO_PF");
        return e && std::atoi(e) != 0;
    }();
    static const int kMaxPfEnv = [] {
        const char* e = std::getenv("RAWMETAL_FNX_MAX_PF");
        return (e && *e) ? std::clamp(std::atoi(e), 32, MAX_PF) : -1;
    }();
    // On >=48 GB Macs (working set >= 32 GiB) running H<=2048 resident models, allow up to 4096-tok single-pass chunks
    // (cuts 2.5K-4K prompts from 2 weight sweeps to 1 with lazy 512-tok scratch growth!); >=32 GB uses 2048.
    const bool res_small = !mlx_ssd_moe_ && !streaming_ && (n_embd_ <= 2048) && (!ane_);
    const uint64_t ws_bytes = ctx_.recommended_max_working_set_size();
    const int def_pf = (res_small && ws_bytes >= (32ull << 30)) ? MAX_PF
                     : (res_small && ws_bytes >= (24ull << 30)) ? std::min(2048, MAX_PF)
                     : std::min(1024, MAX_PF);
    int max_pf_chunk = kDisablePf ? MAX_WIN : ((kMaxPfEnv > 0) ? kMaxPfEnv : def_pf);
    if (is_mlx_safetensors_) {
        max_pf_chunk = std::min(max_pf_chunk, 32768 / std::max(1, topk_));
        if (mlx_ssd_moe_) max_pf_chunk = std::min(max_pf_chunk, 512);
    } else {
        max_pf_chunk = std::min(max_pf_chunk, 32768 / std::max(1, topk_));
    }
    if (streaming_ && !arena_classes_.empty()) {
        size_t min_slots = arena_classes_[0].slots.size();
        for (const auto& c : arena_classes_) min_slots = std::min(min_slots, c.slots.size());
        const int safe_pf = std::max(MAX_WIN, static_cast<int>(min_slots / static_cast<size_t>(std::max(1, topk_))));
        max_pf_chunk = std::min(max_pf_chunk, safe_pf);
    }

    int off = 0;
    bool ple_preloaded = false;
    while (off < n_tokens) {
        if (cancel_check_ && cancel_check_()) {
            prefill_cancelled_ = true;
            break;
        }
        const int rem = n_tokens - off;
        const bool use_pf = (rem >= 25) && (max_pf_chunk > MAX_WIN);
        const int chunk = use_pf ? std::min(max_pf_chunk, rem) : std::min(MAX_WIN, rem);
        const bool is_last = (off + chunk >= n_tokens);
        const int chunk_pos0 = pos_;
        const bool want_taps = df2_loaded_ && (chunk_pos0 + chunk > df2_min_pos);
        if (use_pf) {
            const int next_rem = n_tokens - (off + chunk);
            const bool next_use_pf = (next_rem >= 25) && (max_pf_chunk > MAX_WIN);
            const int next_chunk = next_use_pf ? std::min(max_pf_chunk, next_rem) : 0;
            bool next_ready = false;
            run_prefill_chunk(tokens + off, chunk, is_last, is_last && (out_argmax != nullptr),
                              want_taps, stats, want_taps ? df2_min_pos : -1,
                              ple_preloaded, next_use_pf ? (tokens + off + chunk) : nullptr,
                              next_chunk, &next_ready);
            ple_preloaded = next_ready;
        } else {
            ple_preloaded = false;
            run_window(tokens + off, chunk, is_last, is_last && (out_argmax != nullptr),
                       /*head_last_only=*/true, /*commit_n=*/chunk, /*capture_taps=*/want_taps,
                       /*save_gdn_qsa=*/false, stats, /*row0_prefetched=*/false, /*commit_df2_ctx=*/want_taps);
        }
        token_history_.insert(token_history_.end(), tokens + off, tokens + off + chunk);
        if (enable_pld_) suffix_cache_.push_session_tokens(tokens + off, static_cast<size_t>(chunk));
        off += chunk;
    }

    if (out_argmax && !prefill_cancelled_) {
        const int32_t* ao = static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
        *out_argmax = static_cast<int>(ao[0]);
    }
    return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int FlashNextModel::forward_greedy(int token, StepStats* stats) {
    int next_tok = 0;
    (void)forward(&token, 1, &next_tok, stats);
    return next_tok;
}

// =================================================================================================
// Adaptive tok/ms + BTV Optimal Tree Builder & Multi-Branch PLD Speculative Planner
// =================================================================================================
void FlashNextModel::plan_spec_window(int anchor_token, int cap, int* out_toks, int* out_parent, int& out_M,
                                      bool& out_is_tree, bool& out_used_pld, bool& out_row0_prefetched,
                                      SuffixResult& out_sr) {
    out_toks[0] = anchor_token;
    out_parent[0] = -1;
    out_M = 1;
    out_is_tree = false;
    out_used_pld = false;
    out_row0_prefetched = false;
    out_sr = SuffixResult{};
    if (cap <= 0) return;

    const bool allow_tree = tree_enabled_ && (pos_ >= 1);
    const char* force_env = std::getenv("RAWMETAL_FNX_TREE_FORCE");
    const bool force_tree = (force_env != nullptr && std::atoi(force_env) != 0 && allow_tree);

    // 1. Zero-cost SuffixCache (Prompt-Lookup) check (linear or 2-branch tree when runner-up is competitive!)
    if (enable_pld_ && cap >= 2 && !force_tree) {
        out_sr = suffix_cache_.lookup(token_history_, anchor_token, -1, cap, pld_cursor_, pld_cursor_sess_);
        const bool pld_cursor_active = (pld_cursor_ >= 0);
        const bool strong_hit = (out_sr.n_branches > 0) &&
            (df2_loaded_
                ? ((out_sr.b[0].match_len >= 4 && out_sr.b[0].cont_len >= 3) || (out_sr.b[0].match_len >= 3 && out_sr.b[0].cont_len >= 4))
                : (mtp_loaded_
                    ? (out_sr.b[0].match_len >= 8 && out_sr.b[0].cont_len >= 4)
                    : ((out_sr.b[0].match_len >= 4 && out_sr.b[0].cont_len >= 3) ||
                       (pld_cursor_active && out_sr.b[0].match_len >= 3 && out_sr.b[0].cont_len >= 2))));
        if (strong_hit) {
            // Fork 2-branch PLD tree only on a genuine match-length tie (never cut a strictly longer primary match short!)
            const bool want_pld_tree = allow_tree && out_sr.n_branches >= 2 && cap >= 4 &&
                out_sr.b[0].match_len >= 4 && out_sr.b[0].match_len <= 5 &&
                out_sr.b[1].match_len >= out_sr.b[0].match_len &&
                out_sr.b[1].cont_len >= 2 &&
                out_sr.b[1].cont[0] != out_sr.b[0].cont[0];
            if (want_pld_tree) {
                const int len0 = std::min(out_sr.b[0].cont_len, std::min(4, cap - 2));
                const int len1 = std::min(out_sr.b[1].cont_len, cap - len0);
                int idx = 1;
                for (int i = 0; i < len0; ++i, ++idx) {
                    out_toks[idx] = out_sr.b[0].cont[i];
                    out_parent[idx] = idx - 1;
                }
                for (int i = 0; i < len1; ++i, ++idx) {
                    out_toks[idx] = out_sr.b[1].cont[i];
                    out_parent[idx] = (i == 0) ? 0 : (idx - 1);
                }
                out_M = idx;
                out_is_tree = true;
                out_used_pld = true;
                return;
            }
            const int pld_max = (!df2_loaded_ && !mtp_loaded_ && out_sr.b[0].match_len < 5 && !pld_cursor_active)
                ? std::min(3, cap) : cap;
            const int nd = std::min(pld_max, out_sr.b[0].cont_len);
            for (int i = 0; i < nd; ++i) {
                out_toks[1 + i] = out_sr.b[0].cont[i];
                out_parent[1 + i] = i;
            }
            out_M = 1 + nd;
            out_used_pld = true;
            return;
        }
    }

    // 2. Neural DFlash2 draft pass (or Native GGUF MTP block when DFlash2 is not loaded)
    if (!df2_loaded_) {
        if (mtp_loaded_) {
            int mtp_toks[MAX_WIN] = {};
            float mtp_probs[MAX_WIN] = {};
            int n_d = 0;
            mtp_draft(anchor_token, cap, mtp_toks, mtp_probs, n_d);
            if (n_d > 0) {
                for (int i = 0; i < n_d; ++i) {
                    out_toks[1 + i] = mtp_toks[i];
                    out_parent[1 + i] = i;
                }
                out_M = 1 + n_d;
            }
        }
        return;
    }
    Df2DraftOut dr{};
    df2_draft(df2_pend_taps_, df2_pend_taps_ > 0 ? df2_pend_pos0_ : pos_, anchor_token, dr,
              /*overlap_anchor_ple=*/true);
    df2_pend_taps_ = 0;
    out_row0_prefetched = true;

    const int df2_cap = std::min(cap, df2_->ndraft);
    if (df2_cap <= 0) return;

    // Deterministic stress/verification mode: Branch 0 is perturbed, Branch 1 holds real DFlash2 chain!
    if (force_tree && df2_cap >= 3) {
        const int len_decoy = 2;
        const int len_real = std::min(df2_cap, cap - len_decoy);
        if (len_real >= 1) {
            int idx = 1;
            out_toks[idx] = (dr.tok[0] + 1) % vocab_size_;
            out_parent[idx] = 0;
            ++idx;
            out_toks[idx] = (dr.tok[1] + 2) % vocab_size_;
            out_parent[idx] = 1;
            ++idx;
            for (int i = 0; i < len_real; ++i, ++idx) {
                out_toks[idx] = dr.tok[i];
                out_parent[idx] = (i == 0) ? 0 : (idx - 1);
            }
            out_M = idx;
            out_is_tree = true;
            return;
        }
    }

    // Legacy explicit RAWMETAL_FNX_DF2_CONF cutoff override
    if (df2_conf_override_) {
        double prod = 1.0;
        int T = 1;
        for (int i = 0; i < df2_cap; ++i) {
            prod *= static_cast<double>(dr.prob[i]);
            if (df2_conf_ > 0.0f && prod < static_cast<double>(df2_conf_)) break;
            out_toks[1 + i] = dr.tok[i];
            out_parent[1 + i] = i;
            T = i + 2;
        }
        out_M = T;
        return;
    }

    // Adaptive tok/ms + Best-First BTV Optimal Tree Builder (compares pure linear vs branched tree!)
    // Calibrated to Apple7's HC-Q8 + MMA(M>=6) verify_ema_ms_[1..8] curve (28.6..89.0 ms):
    // strict entry (>=0.68) avoids wasted drafts on Cyrillic/OOV, M=2..4 stays strict (0.62) for code,
    // while M=5..8 unlocks cleanly (0.68/0.72/0.78) on high-confidence chains!
    auto cal = [](float p) -> float {
        return std::pow(std::clamp(p, 0.0f, 1.0f), 1.60f);
    };
    const int max_m = std::min(cap + 1, MAX_WIN);
    last_pred_eacc_ = 0.0;

    // Candidate A: Best pure linear DFlash2 chain (M=1 pays no deferred GDN fold, so M>=2 adds +1.5 ms fold)
    constexpr double kFoldMs = 1.5;
    double best_lin_score = 1.0 / (draft_ema_ms_ + verify_ema_ms_[1]);
    double best_lin_eacc = 0.0;
    int best_lin_m = 1;
    if (dr.prob[0] >= 0.68f) {
        double prod = 1.0;
        double eacc = 1.0;
        for (int m = 2; m <= max_m && (m - 2) < df2_cap; ++m) {
            prod *= static_cast<double>(std::clamp(dr.prob[m - 2], 0.0f, 1.0f));
            // HC-Q8 + fnx_gemv_mma8 (M>=6) smoothed M=5->6 (+5.3 ms) & M=7->8 (+3.6 ms):
            // keep strict entry for M<=4 (0.62) to avoid over-drafting on uncertain code/prose, while
            // unlocking M=6..8 (0.72/0.78) on high-confidence chains!
            const double min_prod = (m <= 4) ? 0.62 : ((m == 5) ? 0.68 : ((m == 6) ? 0.72 : 0.78));
            if (prod < min_prod) break;
            const double reach = std::pow(prod, 1.50);
            eacc += reach;
            const double sc = eacc / (draft_ema_ms_ + verify_ema_ms_[m] + kFoldMs);
            if (sc > best_lin_score) {
                best_lin_score = sc;
                best_lin_eacc = eacc - 1.0;
                best_lin_m = m;
            }
        }
    }

    // Candidate B: Best-First BTV tree (triggers on genuine 2-way root uncertainty where linear stalls,
    // or strong interior forks; must strictly beat best_lin_score after realistic +2.5 ms tree kernel cost!)
    struct Cand {
        int parent;
        int tok;
        float reach;
        int branch; // 0=primary DF2, 1=secondary DF2, 2=leaf alt, 3=weak PLD
        int step;
    };
    int   n_tok[MAX_WIN]  = {};
    int   n_par[MAX_WIN]  = {};
    n_tok[0] = anchor_token; n_par[0] = -1;

    const bool root_ambig = (dr.prob[0] >= 0.30f && dr.prob[0] < 0.72f &&
                             dr.pb1[0] >= 0.18f && (dr.prob[0] + dr.pb1[0]) >= 0.74f);
    std::vector<Cand> front;
    front.reserve(24);
    front.push_back({0, dr.tok[0], cal(dr.prob[0]), 0, 0});
    if (allow_tree) {
        if (root_ambig && dr.b1[0] != dr.tok[0]) {
            front.push_back({0, dr.b1[0], 0.92f * cal(dr.pb1[0]), 1, 0});
        }
        if (enable_pld_ && out_sr.n_branches > 0 && out_sr.b[0].match_len >= 2 && out_sr.b[0].cont_len >= 2 &&
            dr.prob[0] < 0.68f &&
            out_sr.b[0].cont[0] != dr.tok[0] && out_sr.b[0].cont[0] != dr.b1[0]) {
            front.push_back({0, out_sr.b[0].cont[0], 0.42f, 3, 0});
        }
    }

    constexpr double kTreePenMs = 2.0;
    double cur_eacc = 1.0;
    double best_tree_score = best_lin_score;
    double best_tree_eacc = 0.0;
    int best_tree_m = 0; // 0 => linear wins!
    int built_m = 1;
    bool has_branch = false;

    if (allow_tree && (root_ambig || front.size() > 1)) {
        const int tree_max_m = std::min(max_m, 6);
        for (int m = 2; m <= tree_max_m; ++m) {
            int best_fi = -1;
            float best_r = (m <= 4) ? 0.22f : 0.45f;
            for (int fi = 0; fi < static_cast<int>(front.size()); ++fi) {
                const Cand& c = front[static_cast<size_t>(fi)];
                if (c.reach <= best_r) continue;
                bool dup = false;
                for (int u = 1; u < built_m; ++u) {
                    if (n_par[u] == c.parent && n_tok[u] == c.tok) { dup = true; break; }
                }
                if (dup) continue;
                best_r = c.reach;
                best_fi = fi;
            }
            if (best_fi < 0) break;
            const Cand picked = front[static_cast<size_t>(best_fi)];
            front.erase(front.begin() + best_fi);

            const int u = built_m++;
            n_tok[u] = picked.tok;
            n_par[u] = picked.parent;
            if (picked.branch != 0) has_branch = true;
            cur_eacc += static_cast<double>(picked.reach);

            if (picked.branch == 0 && picked.step + 1 < std::min(df2_cap, 4)) {
                const int ns = picked.step + 1;
                front.push_back({u, dr.tok[ns], picked.reach * cal(dr.prob[ns]), 0, ns});
            } else if (picked.branch == 1 && picked.step + 1 < std::min(df2_cap, 3)) {
                const int ns = picked.step + 1;
                front.push_back({u, dr.b1[ns], picked.reach * cal(dr.pb1[ns]), 1, ns});
            } else if (picked.branch == 3 && picked.step + 1 < std::min(cap, out_sr.b[0].cont_len)) {
                const int ns = picked.step + 1;
                front.push_back({u, out_sr.b[0].cont[ns], picked.reach * 0.80f, 3, ns});
            }

            if (has_branch) {
                const double sc = cur_eacc / (draft_ema_ms_ + verify_ema_ms_[m] + kFoldMs + kTreePenMs);
                if (sc > best_tree_score) {
                    best_tree_score = sc;
                    best_tree_eacc = cur_eacc - 1.0;
                    best_tree_m = m;
                }
            }
        }
    }

    if (best_tree_m <= 1) {
        // Pure linear chain wins (zero tree kernel overhead!)
        out_M = best_lin_m;
        last_pred_eacc_ = best_lin_eacc;
        for (int i = 0; i < best_lin_m - 1; ++i) {
            out_toks[1 + i] = dr.tok[i];
            out_parent[1 + i] = i;
        }
        return;
    }

    last_pred_eacc_ = best_tree_eacc;

    // Reorder the selected best_tree_m nodes into DFS pre-order so linear edges stay adjacent & fork slots <= 3!
    const int best_m = best_tree_m;
    int dfs_cnt = 0;
    auto dfs = [&](auto& self, int u, int new_par) -> void {
        const int nid = dfs_cnt++;
        out_toks[nid] = n_tok[u];
        out_parent[nid] = new_par;
        for (int v = 1; v < best_m; ++v) {
            if (n_par[v] == u) self(self, v, nid);
        }
    };
    dfs(dfs, 0, -1);
    out_M = dfs_cnt;
    out_is_tree = false;
    for (int i = 1; i < out_M; ++i) {
        if (out_parent[i] != i - 1) { out_is_tree = true; break; }
    }
}

void FlashNextModel::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    if ((!df2_loaded_ && !mtp_loaded_ && !enable_pld_) || pos_ + 2 > max_seq_len_) {
        out_tokens.push_back(forward_greedy(anchor_token, stats));
        return;
    }
    const double t0 = now_ms();

    int cap = std::min(MAX_WIN - 1, max_seq_len_ - pos_ - 1);
    if (max_spec_tokens_ > 0) cap = std::min(cap, std::max(0, max_spec_tokens_ - 1));

    int win_toks[MAX_WIN] = {};
    int win_par[MAX_WIN] = {};
    int T = 1;
    bool is_tree = false;
    bool used_pld = false;
    bool row0_prefetched = false;
    SuffixResult sr;
    plan_spec_window(anchor_token, cap, win_toks, win_par, T, is_tree, used_pld, row0_prefetched, sr);

    const int old_pos = pos_;
    if (T == 1) {
        run_window(win_toks, 1, false, true, true, /*commit_n=*/1, /*capture_taps=*/df2_loaded_,
                   /*save_gdn_qsa=*/false, nullptr, row0_prefetched);
        const int32_t* ao = static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
        out_tokens.push_back(static_cast<int>(ao[0]));
        token_history_.push_back(anchor_token);
        if (enable_pld_) suffix_cache_.push_session_token(anchor_token);
        pld_cursor_ = -1;
        if (df2_loaded_) {
            df2_pend_taps_ = 1;
            df2_pend_pos0_ = old_pos;
        }
        if (mtp_active()) {
            if (mtp_->pend_n > 0) {
                const float* prev_h = static_cast<const float*>([(id<MTLBuffer>)mtp_->buf_tgt_h_save contents]);
                mtp_catchup(mtp_->pend_toks, mtp_->pend_n, mtp_->pend_pos0, prev_h, /*use_pending_first=*/true);
                mtp_->pend_n = 0;
            }
            const size_t HCD = static_cast<size_t>(hc_ * n_embd_);
            const float* R_ptr = static_cast<const float*>([(id<MTLBuffer>)buf_R_ contents]);
            float* h_save = static_cast<float*>([(id<MTLBuffer>)mtp_->buf_tgt_h_save contents]);
            std::memcpy(h_save, R_ptr, HCD * sizeof(float));
            mtp_->pend_toks[0] = anchor_token;
            mtp_->pend_n = 1;
            mtp_->pend_pos0 = old_pos;
        }
        if (stats) {
            stats->gpu_ms += now_ms() - t0;
            stats->tokens_processed += 1;
        }
        return;
    }

    // 3. Snapshot tiny QSA tail (24 KB -> ~1 us) for linear verify rollback (tree verify leaves tail untouched!)
    if (!is_tree) {
        for (int qi = 0; qi < n_qsa_; ++qi) {
            std::memcpy(qsa_tail_snap_.data() + static_cast<size_t>(qi) * 512u,
                        [(id<MTLBuffer>)buf_qsa_tail_[qi] contents], 512u * sizeof(float));
        }
    }

    // 4. Target parallel verify pass (linear or tree, M = T tokens, commit_n = 0)
    run_window(win_toks, T, false, true, /*head_last_only=*/false, /*commit_n=*/0,
               /*capture_taps=*/df2_loaded_, /*save_gdn_qsa=*/true, nullptr, row0_prefetched,
               /*commit_df2_ctx=*/false, is_tree ? win_par : nullptr);

    // 5. Walk winning path from root node 0
    const int32_t* ao = static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
    int win_nodes[MAX_WIN];
    int kept_toks[MAX_WIN];
    win_nodes[0] = 0;
    kept_toks[0] = anchor_token;
    int n_acc = 0;
    int cur = 0;
    while (true) {
        const int pred = static_cast<int>(ao[cur]);
        out_tokens.push_back(pred);
        int matched = -1;
        for (int v = cur + 1; v < T; ++v) {
            if (win_par[v] == cur && win_toks[v] == pred) { matched = v; break; }
        }
        if (matched < 0) break;
        ++n_acc;
        win_nodes[n_acc] = matched;
        kept_toks[n_acc] = pred;
        cur = matched;
    }
    const int n_keep = n_acc + 1;
    uint32_t gmap = 0x76543210u;
    bool non_contig = false;
    if (is_tree) {
        gmap = 0u;
        for (int t = 0; t < n_keep; ++t) {
            gmap |= (static_cast<uint32_t>(win_nodes[t]) & 7u) << (4u * t);
            if (win_nodes[t] != t) non_contig = true;
        }
    }

    // 6. Commit exact winning path across QSA, PLE, GDN fold, SuffixCache, and DFlash2 taps
    if (!is_tree) {
        const float* ikr_save = static_cast<const float*>([(id<MTLBuffer>)buf_qsa_ikr_save_ contents]);
        for (int qi = 0; qi < n_qsa_; ++qi) {
            float* tail_dst = static_cast<float*>([(id<MTLBuffer>)buf_qsa_tail_[qi] contents]);
            std::memcpy(tail_dst, qsa_tail_snap_.data() + static_cast<size_t>(qi) * 512u, 512u * sizeof(float));
            const float* ikr_q = ikr_save + static_cast<size_t>(qi) * MAX_WIN * 128u;
            for (int t = 0; t < n_keep; ++t) {
                const uint32_t slot = static_cast<uint32_t>(old_pos + t) & 3u;
                std::memcpy(tail_dst + slot * 128u, ikr_q + static_cast<size_t>(t) * 128u, 128u * sizeof(float));
            }
        }
        pend_qsa_n_ = 0;
        pend_fold_map_ = 0x76543210u;
    } else {
        pend_qsa_n_ = n_keep;
        pend_qsa_old_pos_ = old_pos;
        pend_qsa_map_ = gmap;
        pend_fold_map_ = non_contig ? gmap : 0x76543210u;
        // Compact DFlash2 taps in-place (win_nodes[t] >= t ALWAYS holds in topological order!)
        if (df2_loaded_ && non_contig) {
            const size_t row_b = df2_->taps.size() * static_cast<size_t>(n_embd_) * sizeof(float);
            uint8_t* tp = static_cast<uint8_t*>([(id<MTLBuffer>)buf_taps_ contents]);
            for (int t = 0; t < n_keep; ++t) {
                if (win_nodes[t] != t) {
                    std::memcpy(tp + static_cast<size_t>(t) * row_b,
                                tp + static_cast<size_t>(win_nodes[t]) * row_b, row_b);
                }
            }
        }
    }

    commit_ple_history(n_keep, kept_toks, nil, (is_tree && non_contig) ? win_nodes : nullptr);
    token_history_.insert(token_history_.end(), kept_toks, kept_toks + n_keep);
    if (enable_pld_) suffix_cache_.push_session_tokens(kept_toks, static_cast<size_t>(n_keep));
    if (used_pld && n_acc > 0) {
        const int won_br = (is_tree && non_contig && sr.n_branches >= 2) ? 1 : 0;
        if (sr.b[won_br].best_pos >= 0) {
            pld_cursor_ = sr.b[won_br].best_pos + n_acc;
            pld_cursor_sess_ = sr.b[won_br].from_session;
        } else {
            pld_cursor_ = -1;
        }
    } else {
        pld_cursor_ = -1;
    }
    pend_fold_n_ = n_keep;
    if (!used_pld && last_pred_eacc_ > 0.25) {
        // Gentle online empirical calibration: keep df2_cal_scale_ in [0.72, 1.05] around positional curve!
        const double ratio = std::clamp(static_cast<double>(n_acc) / last_pred_eacc_, 0.50, 1.25);
        df2_cal_scale_ = std::clamp(0.90 * df2_cal_scale_ + 0.10 * (df2_cal_scale_ * ratio), 0.72, 1.05);
    }
    if (df2_loaded_) {
        df2_pend_taps_ = n_keep;
        df2_pend_pos0_ = old_pos;
    }
    if (mtp_active()) {
        // Flush any prior pending MTP catch-up (e.g. if PLD bypassed mtp_draft this round) before overwriting save buf!
        if (mtp_->pend_n > 0) {
            const float* prev_h = static_cast<const float*>([(id<MTLBuffer>)mtp_->buf_tgt_h_save contents]);
            mtp_catchup(mtp_->pend_toks, mtp_->pend_n, mtp_->pend_pos0, prev_h, /*use_pending_first=*/true);
            mtp_->pend_n = 0;
        }
        const size_t HCD = static_cast<size_t>(hc_ * n_embd_);
        const float* R_ptr = static_cast<const float*>([(id<MTLBuffer>)buf_R_ contents]);
        float* h_save = static_cast<float*>([(id<MTLBuffer>)mtp_->buf_tgt_h_save contents]);
        for (int t = 0; t < n_keep; ++t) {
            std::memcpy(h_save + static_cast<size_t>(t) * HCD,
                        R_ptr + static_cast<size_t>(win_nodes[t]) * HCD, HCD * sizeof(float));
            mtp_->pend_toks[t] = kept_toks[t];
        }
        mtp_->pend_n = n_keep;
        mtp_->pend_pos0 = old_pos;
    }
    pos_ += n_keep;

    if (stats) {
        stats->gpu_ms += now_ms() - t0;
        stats->tokens_processed += n_keep;
        stats->mtp_drafted += (T - 1);
        stats->mtp_accepted += n_acc;
        if (used_pld) stats->pld_hits += n_acc;
    }
}

void FlashNextModel::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    if ((!df2_loaded_ && !mtp_loaded_ && !enable_pld_) || pos_ + 2 > max_seq_len_) {
        const float* logits = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(logits, vocab_size_));
        return;
    }
    const double t0 = now_ms();

    int cap = std::min(MAX_WIN - 1, max_seq_len_ - pos_ - 1);
    if (max_spec_tokens_ > 0) cap = std::min(cap, std::max(0, max_spec_tokens_ - 1));

    int win_toks[MAX_WIN] = {};
    int win_par[MAX_WIN] = {};
    int T = 1;
    bool is_tree = false;
    bool used_pld = false;
    bool row0_prefetched = false;
    SuffixResult sr;
    plan_spec_window(anchor_token, cap, win_toks, win_par, T, is_tree, used_pld, row0_prefetched, sr);

    const int old_pos = pos_;
    if (T == 1) {
        run_window(win_toks, 1, true, false, true, /*commit_n=*/1, /*capture_taps=*/df2_loaded_,
                   /*save_gdn_qsa=*/false, nullptr, row0_prefetched);
        const float* lg = static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
        out_tokens.push_back(sampler.sample(lg, vocab_size_));
        token_history_.push_back(anchor_token);
        if (enable_pld_) suffix_cache_.push_session_token(anchor_token);
        pld_cursor_ = -1;
        if (df2_loaded_) {
            df2_pend_taps_ = 1;
            df2_pend_pos0_ = old_pos;
        }
        if (mtp_active()) {
            if (mtp_->pend_n > 0) {
                const float* prev_h = static_cast<const float*>([(id<MTLBuffer>)mtp_->buf_tgt_h_save contents]);
                mtp_catchup(mtp_->pend_toks, mtp_->pend_n, mtp_->pend_pos0, prev_h, /*use_pending_first=*/true);
                mtp_->pend_n = 0;
            }
            const size_t HCD = static_cast<size_t>(hc_ * n_embd_);
            const float* R_ptr = static_cast<const float*>([(id<MTLBuffer>)buf_R_ contents]);
            float* h_save = static_cast<float*>([(id<MTLBuffer>)mtp_->buf_tgt_h_save contents]);
            std::memcpy(h_save, R_ptr, HCD * sizeof(float));
            mtp_->pend_toks[0] = anchor_token;
            mtp_->pend_n = 1;
            mtp_->pend_pos0 = old_pos;
        }
        if (stats) {
            stats->gpu_ms += now_ms() - t0;
            stats->tokens_processed += 1;
        }
        return;
    }

    if (!is_tree) {
        for (int qi = 0; qi < n_qsa_; ++qi) {
            std::memcpy(qsa_tail_snap_.data() + static_cast<size_t>(qi) * 512u,
                        [(id<MTLBuffer>)buf_qsa_tail_[qi] contents], 512u * sizeof(float));
        }
    }

    run_window(win_toks, T, true, false, /*head_last_only=*/false, /*commit_n=*/0,
               /*capture_taps=*/df2_loaded_, /*save_gdn_qsa=*/true, nullptr, row0_prefetched,
               /*commit_df2_ctx=*/false, is_tree ? win_par : nullptr);

    const float* lg_base = static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    int win_nodes[MAX_WIN];
    int kept_toks[MAX_WIN];
    win_nodes[0] = 0;
    kept_toks[0] = anchor_token;
    int n_acc = 0;
    int cur = 0;
    if (!is_tree) {
        bool all_accepted = true;
        for (int i = 0; i < T - 1; ++i) {
            bool accepted = false;
            const float* lg = lg_base + static_cast<size_t>(i) * static_cast<size_t>(vocab_size_);
            const int chosen = sampler.sample_or_accept_draft_dist(nullptr, 0, 0, lg, vocab_size_, win_toks[i + 1], nullptr, accepted);
            out_tokens.push_back(chosen);
            if (!accepted) {
                all_accepted = false;
                break;
            }
            sampler.observe(chosen);
            ++n_acc;
            win_nodes[n_acc] = i + 1;
            kept_toks[n_acc] = chosen;
        }
        if (all_accepted) {
            const float* lg_last = lg_base + static_cast<size_t>(T - 1) * static_cast<size_t>(vocab_size_);
            out_tokens.push_back(sampler.sample(lg_last, vocab_size_));
        }
    } else {
        // Exact lossless tree sampling: sample directly from target p(. | cur), accept iff a child matches!
        while (true) {
            const float* lg = lg_base + static_cast<size_t>(cur) * static_cast<size_t>(vocab_size_);
            const int chosen = sampler.sample(lg, vocab_size_);
            out_tokens.push_back(chosen);
            int matched = -1;
            for (int v = cur + 1; v < T; ++v) {
                if (win_par[v] == cur && win_toks[v] == chosen) { matched = v; break; }
            }
            if (matched < 0) break;
            sampler.observe(chosen);
            ++n_acc;
            win_nodes[n_acc] = matched;
            kept_toks[n_acc] = chosen;
            cur = matched;
        }
    }
    const int n_keep = n_acc + 1;
    uint32_t gmap = 0x76543210u;
    bool non_contig = false;
    if (is_tree) {
        gmap = 0u;
        for (int t = 0; t < n_keep; ++t) {
            gmap |= (static_cast<uint32_t>(win_nodes[t]) & 7u) << (4u * t);
            if (win_nodes[t] != t) non_contig = true;
        }
    }

    if (!is_tree) {
        const float* ikr_save = static_cast<const float*>([(id<MTLBuffer>)buf_qsa_ikr_save_ contents]);
        for (int qi = 0; qi < n_qsa_; ++qi) {
            float* tail_dst = static_cast<float*>([(id<MTLBuffer>)buf_qsa_tail_[qi] contents]);
            std::memcpy(tail_dst, qsa_tail_snap_.data() + static_cast<size_t>(qi) * 512u, 512u * sizeof(float));
            const float* ikr_q = ikr_save + static_cast<size_t>(qi) * MAX_WIN * 128u;
            for (int t = 0; t < n_keep; ++t) {
                const uint32_t slot = static_cast<uint32_t>(old_pos + t) & 3u;
                std::memcpy(tail_dst + slot * 128u, ikr_q + static_cast<size_t>(t) * 128u, 128u * sizeof(float));
            }
        }
        pend_qsa_n_ = 0;
        pend_fold_map_ = 0x76543210u;
    } else {
        pend_qsa_n_ = n_keep;
        pend_qsa_old_pos_ = old_pos;
        pend_qsa_map_ = gmap;
        pend_fold_map_ = non_contig ? gmap : 0x76543210u;
        if (df2_loaded_ && non_contig) {
            const size_t row_b = df2_->taps.size() * static_cast<size_t>(n_embd_) * sizeof(float);
            uint8_t* tp = static_cast<uint8_t*>([(id<MTLBuffer>)buf_taps_ contents]);
            for (int t = 0; t < n_keep; ++t) {
                if (win_nodes[t] != t) {
                    std::memcpy(tp + static_cast<size_t>(t) * row_b,
                                tp + static_cast<size_t>(win_nodes[t]) * row_b, row_b);
                }
            }
        }
    }

    commit_ple_history(n_keep, kept_toks, nil, (is_tree && non_contig) ? win_nodes : nullptr);
    token_history_.insert(token_history_.end(), kept_toks, kept_toks + n_keep);
    if (enable_pld_) suffix_cache_.push_session_tokens(kept_toks, static_cast<size_t>(n_keep));
    if (used_pld && n_acc > 0) {
        const int won_br = (is_tree && non_contig && sr.n_branches >= 2) ? 1 : 0;
        if (sr.b[won_br].best_pos >= 0) {
            pld_cursor_ = sr.b[won_br].best_pos + n_acc;
            pld_cursor_sess_ = sr.b[won_br].from_session;
        } else {
            pld_cursor_ = -1;
        }
    } else {
        pld_cursor_ = -1;
    }
    pend_fold_n_ = n_keep;
    if (!used_pld && last_pred_eacc_ > 0.25) {
        // Gentle online empirical calibration: keep df2_cal_scale_ in [0.72, 1.05] around positional curve!
        const double ratio = std::clamp(static_cast<double>(n_acc) / last_pred_eacc_, 0.50, 1.25);
        df2_cal_scale_ = std::clamp(0.90 * df2_cal_scale_ + 0.10 * (df2_cal_scale_ * ratio), 0.72, 1.05);
    }
    if (df2_loaded_) {
        df2_pend_taps_ = n_keep;
        df2_pend_pos0_ = old_pos;
    }
    if (mtp_active()) {
        // Flush any prior pending MTP catch-up (e.g. if PLD bypassed mtp_draft this round) before overwriting save buf!
        if (mtp_->pend_n > 0) {
            const float* prev_h = static_cast<const float*>([(id<MTLBuffer>)mtp_->buf_tgt_h_save contents]);
            mtp_catchup(mtp_->pend_toks, mtp_->pend_n, mtp_->pend_pos0, prev_h, /*use_pending_first=*/true);
            mtp_->pend_n = 0;
        }
        const size_t HCD = static_cast<size_t>(hc_ * n_embd_);
        const float* R_ptr = static_cast<const float*>([(id<MTLBuffer>)buf_R_ contents]);
        float* h_save = static_cast<float*>([(id<MTLBuffer>)mtp_->buf_tgt_h_save contents]);
        for (int t = 0; t < n_keep; ++t) {
            std::memcpy(h_save + static_cast<size_t>(t) * HCD,
                        R_ptr + static_cast<size_t>(win_nodes[t]) * HCD, HCD * sizeof(float));
            mtp_->pend_toks[t] = kept_toks[t];
        }
        mtp_->pend_n = n_keep;
        mtp_->pend_pos0 = old_pos;
    }
    pos_ += n_keep;

    if (stats) {
        stats->gpu_ms += now_ms() - t0;
        stats->tokens_processed += n_keep;
        stats->mtp_drafted += (T - 1);
        stats->mtp_accepted += n_acc;
        if (used_pld) stats->pld_hits += n_acc;
    }
}

// =================================================================================================
// Prefix & Multi-Turn State Caching (Sub-ms GPU Blit RAM Snapshot Ring + MICACHE3 Disk Serialization)
// =================================================================================================
namespace {
struct alignas(16) FnxStateHeader {
    char     magic[8];        // "FNXST01\0"
    uint32_t n_layers;
    uint32_t n_gdn;
    uint32_t n_qsa;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t pos;
    uint32_t gdn_hp;          // normalized to 0 on save
    uint32_t ple_on;
    int32_t  ple_prev0;
    int32_t  ple_prev1;
    uint32_t df2_saved;       // 1 if DFlash2 ring included
    uint32_t df2_layers;
    uint32_t df2_floor;
    uint32_t df2_rows;        // min(pos, DF2_RING)
    uint32_t qsa_pooled_blks; // pos / 4
    uint32_t pad[3];          // explicit zero-init padding to 80 bytes (16B aligned)
};
static_assert(sizeof(FnxStateHeader) == 80, "FnxStateHeader must be 80 bytes (16B aligned)");
} // namespace

void FlashNextModel::flush_state_for_snapshot() {
    flush_pending_fold();
    if (df2_loaded_ && df2_pend_taps_ > 0) {
        df2_context(buf_taps_, 0, df2_pend_taps_, df2_pend_pos0_);
        df2_pend_taps_ = 0;
    }
}

size_t FlashNextModel::compute_state_blob_bytes(int snap_pos, bool include_ple, bool include_df2,
                                                int df2_layers, int df2_rows) const {
    const size_t pos_u = static_cast<size_t>(std::max(0, snap_pos));
    const size_t conv_ch = static_cast<size_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_);
    const size_t gdn_st_b = 128u * static_cast<size_t>(ssm_v_heads_) * 128u * (gdn_bf16_ ? 2u : 4u);
    const size_t gdn_hs_b = conv_ch * 3u * 4u;
    const size_t kv_row_b = static_cast<size_t>(n_head_kv_ * head_dim_);
    const size_t sc_row_b = static_cast<size_t>(n_head_kv_) * 4u * 2u;
    const size_t pooled_blks = pos_u / 4u;

    size_t total = 0;
    total += static_cast<size_t>(n_gdn_) * (gdn_st_b + gdn_hs_b);
    total += static_cast<size_t>(n_qsa_) * (2u * pos_u * kv_row_b + 2u * pos_u * sc_row_b +
                                            4u * 128u * 4u + 128u * 2u + pooled_blks * 128u * 2u);
    if (include_ple) {
        total += 9u * static_cast<size_t>(hc_ * n_embd_) * 4u;
    }
    if (include_df2 && df2_layers > 0 && df2_rows > 0) {
        total += static_cast<size_t>(df2_layers) * 2u * static_cast<size_t>(df2_rows) * 8u * 128u * 4u;
    }
    return total;
}

size_t FlashNextModel::encode_state_blit(id blit_id, id flat_buf_id, size_t base_off, int snap_pos,
                                         bool include_ple, bool include_df2, int df2_layers, int df2_rows,
                                         bool to_flat) {
    id<MTLBlitCommandEncoder> blit = (id<MTLBlitCommandEncoder>)blit_id;
    id<MTLBuffer> flat = (id<MTLBuffer>)flat_buf_id;
    size_t off = base_off;

    auto xfer = [&](id live_id, size_t bytes) {
        if (bytes == 0) return;
        id<MTLBuffer> live = (id<MTLBuffer>)live_id;
        if (to_flat) {
            [blit copyFromBuffer:live sourceOffset:0 toBuffer:flat destinationOffset:off size:bytes];
        } else {
            [blit copyFromBuffer:flat sourceOffset:off toBuffer:live destinationOffset:0 size:bytes];
        }
        off += bytes;
    };

    const size_t pos_u = static_cast<size_t>(std::max(0, snap_pos));
    const size_t conv_ch = static_cast<size_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_);
    const size_t gdn_st_b = 128u * static_cast<size_t>(ssm_v_heads_) * 128u * (gdn_bf16_ ? 2u : 4u);
    const size_t gdn_hs_b = conv_ch * 3u * 4u;
    const size_t kv_b     = pos_u * static_cast<size_t>(n_head_kv_ * head_dim_);
    const size_t sc_b     = pos_u * static_cast<size_t>(n_head_kv_) * 4u * 2u;
    const size_t tail_b   = 4u * 128u * 4u;
    const size_t dead_b   = 128u * 2u;
    const size_t pool_b   = (pos_u / 4u) * 128u * 2u;
    const int hist_slot   = to_flat ? gdn_hp_ : 0;

    for (int i = 0; i < n_gdn_; ++i) {
        xfer(buf_gdn_state_[static_cast<size_t>(i)], gdn_st_b);
        xfer(buf_gdn_hist_[hist_slot][static_cast<size_t>(i)], gdn_hs_b);
    }
    for (int i = 0; i < n_qsa_; ++i) {
        const size_t ui = static_cast<size_t>(i);
        xfer(buf_qsa_kq_[ui], kv_b);
        xfer(buf_qsa_vq_[ui], kv_b);
        xfer(buf_qsa_ksc_[ui], sc_b);
        xfer(buf_qsa_vsc_[ui], sc_b);
        xfer(buf_qsa_tail_[ui], tail_b);
        xfer(buf_qsa_dead_[ui], dead_b);
        xfer(buf_qsa_pooled_[ui], pool_b);
    }
    if (include_ple) {
        xfer(buf_ple_hist_, 9u * static_cast<size_t>(hc_ * n_embd_) * 4u);
    }
    if (include_df2 && df2_loaded_ && df2_ && df2_layers == df2_->L && df2_rows > 0) {
        const size_t ring_b = static_cast<size_t>(df2_rows) * 8u * 128u * 4u;
        for (int l = 0; l < df2_->L; ++l) {
            xfer(df2_->kring[l], ring_b);
            xfer(df2_->vring[l], ring_b);
        }
    }
    return off - base_off;
}

void FlashNextModel::finalize_restored_host_state(const std::vector<int>& restored_tokens,
                                                  int32_t ple0, int32_t ple1,
                                                  bool restored_df2, int df2_floor) {
    pos_ = static_cast<int>(restored_tokens.size());
    gdn_hp_ = 0;
    cur_inj_ = 0;
    pend_fold_n_ = 0;
    pend_fold_map_ = 0x76543210u;
    pend_qsa_n_ = 0;
    pend_qsa_old_pos_ = 0;
    pend_qsa_map_ = 0x76543210u;
    df2_cal_scale_ = 1.00;
    last_pred_eacc_ = 0.0;
    df2_pend_taps_ = 0;
    df2_pend_pos0_ = 0;
    ple_prev_[0] = ple0;
    ple_prev_[1] = ple1;
    if (df2_loaded_ && df2_) {
        df2_->floor = restored_df2 ? df2_floor : pos_;
    }
    if (mtp_loaded_ && mtp_) {
        mtp_->pend_n = 0;
        mtp_->pend_pos0 = 0;
        mtp_->kv_pos = 0;
        std::memset([(id<MTLBuffer>)mtp_->buf_pending_h contents], 0,
                    static_cast<size_t>(hc_ * n_embd_) * sizeof(float));
        std::memset([(id<MTLBuffer>)mtp_->qsa_tail contents], 0, 4u * 128u * sizeof(float));
        std::memset([(id<MTLBuffer>)mtp_->qsa_dead contents], 0, 128u * 2u);
    }
    token_history_ = restored_tokens;
    pld_cursor_ = -1;
    pld_cursor_sess_ = true;
    suffix_cache_.begin_turn();
    if (enable_pld_ && !token_history_.empty()) {
        suffix_cache_.push_session_tokens(token_history_.data(), token_history_.size());
    }
}

void FlashNextModel::clear_ram_snapshots() {
    for (auto& s : ram_snapshots_) {
        s.save_cb = nil;
        s.state_buf = nil;
        s.tokens.clear();
        s.valid = false;
    }
    ram_snapshots_.clear();
}

bool FlashNextModel::save_ram_snapshot(const std::vector<int>& tokens,
                                       const std::vector<uint64_t>& image_hashes,
                                       int pin_priority) {
    if (!image_hashes.empty()) return false;
    flush_state_for_snapshot();
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;

    // Exact-match deduplication in O(1) without GPU blit
    for (auto& s : ram_snapshots_) {
        if (!s.valid) continue;
        if (s.save_cb != nil) {
            id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
            if (scb.status >= MTLCommandBufferStatusCompleted) {
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    s.valid = false;
                    continue;
                }
            }
        }
        if (s.position == pos_ && s.tokens == tokens) {
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++ram_snap_seq_;
            return true;
        }
    }

    const bool inc_df2 = df2_loaded_ && df2_;
    const int df2_l = inc_df2 ? df2_->L : 0;
    const int df2_r = inc_df2 ? std::min(pos_, DF2_RING) : 0;
    const size_t blob_bytes = compute_state_blob_bytes(pos_, ple_on_, inc_df2, df2_l, df2_r);
    if (blob_bytes == 0) return false;

    // Choose slot: invalid slot -> grow up to MAX_RAM_SNAPSHOTS -> evict lowest pin_priority LRU
    size_t target_idx = ram_snapshots_.size();
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        if (!ram_snapshots_[i].valid) {
            if (target_idx == ram_snapshots_.size() ||
                ram_snapshots_[i].last_used_seq < ram_snapshots_[target_idx].last_used_seq) {
                target_idx = i;
            }
        }
    }
    if (target_idx == ram_snapshots_.size()) {
        if (ram_snapshots_.size() < MAX_RAM_SNAPSHOTS) {
            ram_snapshots_.emplace_back();
            target_idx = ram_snapshots_.size() - 1;
        } else {
            target_idx = 0;
            for (size_t i = 1; i < ram_snapshots_.size(); ++i) {
                const auto& cur = ram_snapshots_[i];
                const auto& best = ram_snapshots_[target_idx];
                if (cur.pin_priority < best.pin_priority ||
                    (cur.pin_priority == best.pin_priority && cur.last_used_seq < best.last_used_seq)) {
                    target_idx = i;
                }
            }
        }
    }

    RamSnapshot& slot = ram_snapshots_[target_idx];
    slot.save_cb = nil;
    if (slot.state_buf == nil || [(id<MTLBuffer>)slot.state_buf length] < blob_bytes) {
        slot.state_buf = ctx_.alloc_private(blob_bytes);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_blit(blit, slot.state_buf, 0, pos_, ple_on_, inc_df2, df2_l, df2_r, /*to_flat=*/true);
        [blit endEncoding];
        slot.save_cb = cb;
        [cb commit]; // non-blocking on serial Metal queue!
    }

    slot.tokens = tokens;
    slot.position = pos_;
    slot.ple_prev[0] = ple_prev_[0];
    slot.ple_prev[1] = ple_prev_[1];
    slot.has_ple = ple_on_;
    slot.has_df2 = inc_df2;
    slot.df2_layers = df2_l;
    slot.df2_rows = df2_r;
    slot.df2_floor = inc_df2 ? df2_->floor : 0;
    slot.pin_priority = pin_priority;
    slot.last_used_seq = ++ram_snap_seq_;
    slot.valid = true;
    return true;
}

int FlashNextModel::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                              std::vector<int>& out_tokens,
                                              const std::vector<uint64_t>& target_image_hashes,
                                              std::vector<uint64_t>* out_image_hashes) {
    if (!target_image_hashes.empty()) return 0;
    if (target_tokens.size() <= 1 || ram_snapshots_.empty()) return 0;

    int best_idx = -1;
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        RamSnapshot& s = ram_snapshots_[i];
        if (!s.valid) continue;
        if (s.save_cb != nil) {
            id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
            if (scb.status >= MTLCommandBufferStatusCompleted) {
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    s.valid = false;
                    continue;
                }
            }
        }
        if (s.position <= 0 || s.position >= static_cast<int>(target_tokens.size())) continue;
        if (s.position > max_seq_len_) continue;
        if (s.tokens.size() != static_cast<size_t>(s.position)) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) continue;
        if (best_idx < 0 ||
            s.position > ram_snapshots_[static_cast<size_t>(best_idx)].position ||
            (s.position == ram_snapshots_[static_cast<size_t>(best_idx)].position &&
             s.last_used_seq > ram_snapshots_[static_cast<size_t>(best_idx)].last_used_seq)) {
            best_idx = static_cast<int>(i);
        }
    }
    if (best_idx < 0) return 0;

    RamSnapshot& best = ram_snapshots_[static_cast<size_t>(best_idx)];
    if (best.save_cb != nil) {
        id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)best.save_cb;
        [scb waitUntilCompleted];
        const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
        best.save_cb = nil;
        if (!ok) {
            best.valid = false;
            return 0;
        }
    }

    const bool restore_df2 = best.has_df2 && df2_loaded_ && df2_ && best.df2_layers == df2_->L;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_blit(blit, best.state_buf, 0, best.position, best.has_ple && ple_on_,
                          restore_df2, best.df2_layers, best.df2_rows, /*to_flat=*/false);
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "fnx_ram_restore");
    }

    finalize_restored_host_state(best.tokens, best.ple_prev[0], best.ple_prev[1], restore_df2, best.df2_floor);
    best.last_used_seq = ++ram_snap_seq_;
    out_tokens = best.tokens;
    if (out_image_hashes) out_image_hashes->clear();
    return best.position;
}

bool FlashNextModel::save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
    flush_state_for_snapshot();
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;

    const bool inc_df2 = df2_loaded_ && df2_;
    const int df2_l = inc_df2 ? df2_->L : 0;
    const int df2_r = inc_df2 ? std::min(pos_, DF2_RING) : 0;
    const int df2_fl = inc_df2 ? df2_->floor : 0;
    const size_t blob_bytes = compute_state_blob_bytes(pos_, ple_on_, inc_df2, df2_l, df2_r);
    const size_t payload_bytes = sizeof(FnxStateHeader) + blob_bytes;

    id staging_id = ctx_.alloc_shared_uninit(payload_bytes);
    uint8_t* staging_ptr = static_cast<uint8_t*>([(id<MTLBuffer>)staging_id contents]);

    FnxStateHeader sh{};
    std::memcpy(sh.magic, "FNXST02\0", 8);
    sh.n_layers = static_cast<uint32_t>(n_layers_);
    sh.n_gdn    = static_cast<uint32_t>(n_gdn_);
    sh.n_qsa    = static_cast<uint32_t>(n_qsa_);
    sh.n_embd   = static_cast<uint32_t>(n_embd_);
    sh.hc       = static_cast<uint32_t>(hc_);
    sh.pos      = static_cast<uint32_t>(pos_);
    sh.gdn_hp   = 0u;
    sh.ple_on   = ple_on_ ? 1u : 0u;
    sh.ple_prev0 = ple_prev_[0];
    sh.ple_prev1 = ple_prev_[1];
    sh.df2_saved  = inc_df2 ? 1u : 0u;
    sh.df2_layers = static_cast<uint32_t>(df2_l);
    sh.df2_floor  = static_cast<uint32_t>(df2_fl);
    sh.df2_rows   = static_cast<uint32_t>(df2_r);
    sh.qsa_pooled_blks = static_cast<uint32_t>(pos_ / 4);
    sh.pad[0]   = gdn_bf16_ ? 1u : 0u;
    std::memcpy(staging_ptr, &sh, sizeof(sh));

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_blit(blit, staging_id, sizeof(FnxStateHeader), pos_, ple_on_, inc_df2, df2_l, df2_r, /*to_flat=*/true);
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "fnx_disk_save");
    }

    PrefixCacheHeader hdr{};
    std::memcpy(hdr.magic, "MICACHE3", 8);
    hdr.model_hash = compute_model_hash(info_);
    hdr.pos = static_cast<uint32_t>(pos_);
    hdr.reserved = MICACHE_FLAG_ALIGNED16 | (inc_df2 ? 0x80000000u : 0u) |
                   (static_cast<uint32_t>(pos_) & 0x0FFFFFFFu);
    hdr.state_bytes = static_cast<uint64_t>(payload_bytes);

    MultimodalCacheMeta meta{0, 0u};
    MicacheV3Ext v3_ext{};
    v3_ext.df_ring_valid_from = static_cast<uint32_t>(df2_fl);
    v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;
    const size_t tok_bytes = tokens.size() * sizeof(int);
    v3_ext.payload_hash = compute_micache_v3_hash(
        hdr, v3_ext, tokens.data(), tok_bytes, meta, nullptr, 0, staging_ptr, payload_bytes);

    const uint64_t pre_pad = sizeof(hdr) + tok_bytes + sizeof(meta) + sizeof(v3_ext);
    const uint64_t pad_bytes = micache_align16(pre_pad) - pre_pad;
    static const uint8_t zeros[16] = {};

    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    std::FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr)) &&
              (std::fwrite(tokens.data(), 1, tok_bytes, f) == tok_bytes) &&
              (std::fwrite(&meta, 1, sizeof(meta), f) == sizeof(meta)) &&
              (std::fwrite(&v3_ext, 1, sizeof(v3_ext), f) == sizeof(v3_ext)) &&
              (pad_bytes == 0 || std::fwrite(zeros, 1, static_cast<size_t>(pad_bytes), f) == pad_bytes) &&
              (std::fwrite(staging_ptr, 1, payload_bytes, f) == payload_bytes) &&
              (std::fflush(f) == 0);
    std::fclose(f);
    if (!ok) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

bool FlashNextModel::load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    struct stat st{};
    if (::fstat(::fileno(f), &st) != 0 || st.st_size < static_cast<off_t>(sizeof(PrefixCacheHeader))) {
        std::fclose(f);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);

    PrefixCacheHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) { std::fclose(f); return false; }
    if (!is_micache_v3(hdr)) { std::fclose(f); return false; }
    if (hdr.model_hash != compute_model_hash(info_)) { std::fclose(f); return false; }
    if (hdr.pos == 0 || static_cast<int>(hdr.pos) > max_seq_len_) { std::fclose(f); return false; }

    const uint64_t tok_bytes = static_cast<uint64_t>(hdr.pos) * sizeof(int);
    uint64_t cursor = sizeof(hdr) + tok_bytes + sizeof(MultimodalCacheMeta) + sizeof(MicacheV3Ext);
    if (cursor > fsz) { std::fclose(f); return false; }

    std::vector<int> tokens(hdr.pos);
    MultimodalCacheMeta meta{};
    MicacheV3Ext v3_ext{};
    if (std::fread(tokens.data(), 1, static_cast<size_t>(tok_bytes), f) != tok_bytes ||
        std::fread(&meta, 1, sizeof(meta), f) != sizeof(meta) ||
        std::fread(&v3_ext, 1, sizeof(v3_ext), f) != sizeof(v3_ext)) {
        std::fclose(f);
        return false;
    }
    if (meta.num_images != 0u || (v3_ext.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) {
        std::fclose(f);
        return false;
    }
    const uint64_t aligned_off = micache_align16(cursor);
    if (aligned_off > fsz || hdr.state_bytes != fsz - aligned_off || hdr.state_bytes < sizeof(FnxStateHeader)) {
        std::fclose(f);
        return false;
    }
    if (aligned_off > cursor && std::fseek(f, static_cast<long>(aligned_off), SEEK_SET) != 0) {
        std::fclose(f);
        return false;
    }

    const size_t payload_bytes = static_cast<size_t>(hdr.state_bytes);
    id staging_id = ctx_.alloc_shared_uninit(payload_bytes);
    uint8_t* staging_ptr = static_cast<uint8_t*>([(id<MTLBuffer>)staging_id contents]);
    if (std::fread(staging_ptr, 1, payload_bytes, f) != payload_bytes) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);

    const uint64_t check_hash = compute_micache_v3_hash(
        hdr, v3_ext, tokens.data(), static_cast<size_t>(tok_bytes), meta, nullptr, 0, staging_ptr, payload_bytes);
    if (check_hash != v3_ext.payload_hash) {
        std::fprintf(stderr, "[flashnext] Warning: corrupt MICACHE3 checksum in %s; ignoring\n", path.c_str());
        return false;
    }

    FnxStateHeader sh{};
    std::memcpy(&sh, staging_ptr, sizeof(sh));
    if (std::memcmp(sh.magic, "FNXST02\0", 8) != 0 ||
        static_cast<int>(sh.n_layers) != n_layers_ ||
        static_cast<int>(sh.n_gdn) != n_gdn_ ||
        static_cast<int>(sh.n_qsa) != n_qsa_ ||
        static_cast<int>(sh.n_embd) != n_embd_ ||
        static_cast<int>(sh.hc) != hc_ ||
        sh.pos != hdr.pos ||
        sh.ple_on != (ple_on_ ? 1u : 0u) ||
        sh.pad[0] != (gdn_bf16_ ? 1u : 0u)) {
        return false;
    }

    const bool has_df2_in_file = (sh.df2_saved != 0u);
    const size_t expect_blob = compute_state_blob_bytes(
        static_cast<int>(sh.pos), sh.ple_on != 0u, has_df2_in_file,
        static_cast<int>(sh.df2_layers), static_cast<int>(sh.df2_rows));
    if (sizeof(FnxStateHeader) + expect_blob != payload_bytes) return false;

    const bool restore_df2 = has_df2_in_file && df2_loaded_ && df2_ &&
                             static_cast<int>(sh.df2_layers) == df2_->L &&
                             static_cast<int>(sh.df2_rows) <= DF2_RING;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_blit(blit, staging_id, sizeof(FnxStateHeader), static_cast<int>(sh.pos),
                          sh.ple_on != 0u, restore_df2, static_cast<int>(sh.df2_layers),
                          static_cast<int>(sh.df2_rows), /*to_flat=*/false);
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "fnx_disk_load");
    }

    finalize_restored_host_state(tokens, sh.ple_prev0, sh.ple_prev1, restore_df2, static_cast<int>(sh.df2_floor));
    out_tokens = std::move(tokens);
    return true;
}

} // namespace mi
