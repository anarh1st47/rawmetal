// tests/test_universal_llm.mm - Comprehensive GPU Unit + E2E Test Suite for UniversalLLM & SsdMoeArena
//   Suite A: Llama 4 (MLX 6-bit, Llama3 RoPE + NoPE layers + QK-norm + attn temp tuning, GPU vs CPU FP64, PF vs M1, Q8_0 KV)
//   Suite B: Qwen 3 MoE (mixed 4/5/8-bit MLX, QKV bias + QK-norm + shared expert, PF vs M1, RAM snapshot, MICACHE3 disk, PLD)
//   Suite C: Mixtral GGUF Q8_0 (interleaved RoPE, Sliding Window Attention W=8, 8E MoE, GPU vs CPU FP64, GGUF SSD MoE bit-exact!)
//   Suite D: DeepSeek-V3 MLA + Sigmoid Group-Limited MoE (decoupled RoPE MLA, e_score_correction_bias, n_group=4 topk_group=2, GPU vs CPU FP64)
//   Suite E: GLM-4-MoE (partial RoPE 0.5, post-norms, sigmoid MoE, MLX SSD MoE Streaming bit-exact parity!)
//   Suite F: ModelBlocks FA/Split-K + ALL 21 GGML dense & MoE formats (incl. Q2_K, Q3_K, Q4_1, IQ*) vs CPU FP64
//   Suite G: Gemma 3 (MLX 4-bit, add_one 4-norm, QK-norm, dual RoPE 10k/1M, 5:1 SWA, embed_scale, GeGLU, softcap)
//   Suite H: UniversalLLM Chat Templates & Tool Calling (gemma3, llama, mistral, deepseek_v3, glm4, qwen2)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "prefix_cache.hpp"
#include "tokenizer.hpp"
#include "universal_llm.hpp"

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

static void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static uint16_t f32_to_f16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0; std::memcpy(&u, &h, 2);
    return u;
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}
static float f16_to_f32(uint16_t h) {
    __fp16 v; std::memcpy(&v, &h, 2); return static_cast<float>(v);
}

static std::vector<float> rand_vec(size_t n, uint64_t seed, float scale = 0.05f) {
    std::mt19937 rng(static_cast<uint32_t>(seed ^ (seed >> 32)));
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct MlxPacked {
    std::vector<uint32_t> w;
    std::vector<uint16_t> s;
    std::vector<uint16_t> b;
    std::vector<float> deq; // exact quantized float values for CPU FP64 reference
    uint32_t w_u32 = 0, n_grp = 0;
};

static MlxPacked quantize_mlx(const std::vector<float>& src, uint32_t rows, uint32_t cols,
                              uint32_t bits, uint32_t grp, bool sb_f16) {
    MlxPacked out;
    out.w_u32 = (cols * bits) / 32u;
    out.n_grp = cols / grp;
    const uint32_t qmax = (1u << bits) - 1u;
    out.w.assign(static_cast<size_t>(rows) * out.w_u32, 0u);
    out.s.assign(static_cast<size_t>(rows) * out.n_grp, 0u);
    out.b.assign(static_cast<size_t>(rows) * out.n_grp, 0u);
    out.deq.assign(src.size(), 0.0f);

    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = src.data() + static_cast<size_t>(r) * cols;
        float* dr = out.deq.data() + static_cast<size_t>(r) * cols;
        uint32_t* wr = out.w.data() + static_cast<size_t>(r) * out.w_u32;
        uint16_t* sr = out.s.data() + static_cast<size_t>(r) * out.n_grp;
        uint16_t* br = out.b.data() + static_cast<size_t>(r) * out.n_grp;
        for (uint32_t g = 0; g < out.n_grp; ++g) {
            const float* xg = xr + g * grp;
            float mn = xg[0], mx = xg[0];
            for (uint32_t j = 1; j < grp; ++j) { mn = std::min(mn, xg[j]); mx = std::max(mx, xg[j]); }
            const float sc = (mx > mn) ? ((mx - mn) / static_cast<float>(qmax)) : 1e-4f;
            sr[g] = sb_f16 ? f32_to_f16(sc) : f32_to_bf16(sc);
            br[g] = sb_f16 ? f32_to_f16(mn) : f32_to_bf16(mn);
            const float sc_q = sb_f16 ? f16_to_f32(sr[g]) : bf16_to_f32(sr[g]);
            const float bi_q = sb_f16 ? f16_to_f32(br[g]) : bf16_to_f32(br[g]);
            const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            for (uint32_t j = 0; j < grp; ++j) {
                const uint32_t c = g * grp + j;
                int q = static_cast<int>(std::lrintf((xg[j] - bi_q) * inv));
                uint32_t qu = static_cast<uint32_t>(std::clamp(q, 0, static_cast<int>(qmax)));
                dr[c] = sc_q * static_cast<float>(qu) + bi_q;
                const uint32_t bit = c * bits;
                const uint32_t wi = bit >> 5, sh = bit & 31u;
                wr[wi] |= (qu << sh);
                if (sh + bits > 32u) wr[wi + 1u] |= (qu >> (32u - sh));
            }
        }
    }
    return out;
}

struct StWriter {
    struct Entry { std::string name, dtype; std::vector<int64_t> shape; std::vector<uint8_t> bytes; };
    std::vector<Entry> items;
    void add_raw(const std::string& n, const std::string& dt, std::vector<int64_t> sh, const void* p, size_t nb) {
        Entry e{n, dt, std::move(sh), {}};
        e.bytes.resize(nb);
        if (nb) std::memcpy(e.bytes.data(), p, nb);
        items.push_back(std::move(e));
    }
    void add_f32(const std::string& n, std::vector<int64_t> sh, const std::vector<float>& v) {
        add_raw(n, "F32", std::move(sh), v.data(), v.size() * 4u);
    }
    std::vector<float> add_bf16(const std::string& n, std::vector<int64_t> sh, const std::vector<float>& v) {
        std::vector<uint16_t> b(v.size());
        std::vector<float> deq(v.size());
        for (size_t i = 0; i < v.size(); ++i) { b[i] = f32_to_bf16(v[i]); deq[i] = bf16_to_f32(b[i]); }
        add_raw(n, "BF16", std::move(sh), b.data(), b.size() * 2u);
        return deq;
    }
    std::vector<float> add_mlx_2d(const std::string& base, uint32_t rows, uint32_t cols,
                                  uint32_t bits, uint32_t grp, bool sb_f16, uint64_t seed, float sc = 0.04f) {
        auto pk = quantize_mlx(rand_vec(static_cast<size_t>(rows) * cols, seed, sc), rows, cols, bits, grp, sb_f16);
        const char* dt = sb_f16 ? "F16" : "BF16";
        add_raw(base + ".weight", "U32", {rows, pk.w_u32}, pk.w.data(), pk.w.size() * 4u);
        add_raw(base + ".scales", dt,    {rows, pk.n_grp}, pk.s.data(), pk.s.size() * 2u);
        add_raw(base + ".biases", dt,    {rows, pk.n_grp}, pk.b.data(), pk.b.size() * 2u);
        return pk.deq;
    }
    std::vector<float> add_mlx_3d(const std::string& base, uint32_t ne, uint32_t rows, uint32_t cols,
                                  uint32_t bits, uint32_t grp, bool sb_f16, uint64_t seed, float sc = 0.04f) {
        auto pk = quantize_mlx(rand_vec(static_cast<size_t>(ne) * rows * cols, seed, sc), ne * rows, cols, bits, grp, sb_f16);
        const char* dt = sb_f16 ? "F16" : "BF16";
        add_raw(base + ".weight", "U32", {ne, rows, pk.w_u32}, pk.w.data(), pk.w.size() * 4u);
        add_raw(base + ".scales", dt,    {ne, rows, pk.n_grp}, pk.s.data(), pk.s.size() * 2u);
        add_raw(base + ".biases", dt,    {ne, rows, pk.n_grp}, pk.b.data(), pk.b.size() * 2u);
        return pk.deq;
    }
    void write(const std::string& path) const {
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        std::vector<uint64_t> offs;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& e = items[i];
            if (e.dtype == "U32" || e.dtype == "F32") off = (off + 3ull) & ~3ull;
            offs.push_back(off);
            const uint64_t end = off + e.bytes.size();
            if (i > 0) hdr << ",";
            hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (size_t d = 0; d < e.shape.size(); ++d) { if (d) hdr << ","; hdr << e.shape[d]; }
            hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
            off = end;
        }
        hdr << "}";
        std::string hs = hdr.str();
        while (((8u + hs.size()) & 3u) != 0u) hs.push_back(' ');
        std::ofstream f(path, std::ios::binary);
        uint64_t hlen = hs.size();
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
        uint64_t cur = 0;
        const uint8_t z[4] = {};
        for (size_t i = 0; i < items.size(); ++i) {
            if (offs[i] > cur) f.write(reinterpret_cast<const char*>(z), static_cast<std::streamsize>(offs[i] - cur));
            f.write(reinterpret_cast<const char*>(items[i].bytes.data()), static_cast<std::streamsize>(items[i].bytes.size()));
            cur = offs[i] + items[i].bytes.size();
        }
    }
};

// Minimal GGUF v3 writer (F32 + Q8_0)
struct GgufWriter {
    std::vector<uint8_t> kv_buf;
    uint64_t n_kv = 0;
    struct Ten { std::string name; std::vector<uint64_t> dims; uint32_t type; std::vector<uint8_t> data; };
    std::vector<Ten> tens;

    void put_u32(std::vector<uint8_t>& b, uint32_t v) { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 4); }
    void put_u64(std::vector<uint8_t>& b, uint64_t v) { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 8); }
    void put_f32(std::vector<uint8_t>& b, float v)    { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 4); }
    void put_str(std::vector<uint8_t>& b, const std::string& s) { put_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

    void kv_str(const std::string& k, const std::string& v) { put_str(kv_buf, k); put_u32(kv_buf, 8u); put_str(kv_buf, v); ++n_kv; }
    void kv_u32(const std::string& k, uint32_t v)           { put_str(kv_buf, k); put_u32(kv_buf, 4u); put_u32(kv_buf, v); ++n_kv; }
    void kv_f32(const std::string& k, float v)              { put_str(kv_buf, k); put_u32(kv_buf, 6u); put_f32(kv_buf, v); ++n_kv; }
    void kv_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        put_str(kv_buf, k); put_u32(kv_buf, 9u); put_u32(kv_buf, 8u); put_u64(kv_buf, arr.size());
        for (const auto& s : arr) put_str(kv_buf, s);
        ++n_kv;
    }

    void add_f32(const std::string& n, std::vector<uint64_t> dims, const std::vector<float>& v) {
        Ten t{n, std::move(dims), 0u /*F32*/, {}};
        t.data.resize(v.size() * 4u);
        std::memcpy(t.data.data(), v.data(), t.data.size());
        tens.push_back(std::move(t));
    }

    std::vector<float> add_q8_0(const std::string& n, std::vector<uint64_t> dims, const std::vector<float>& v) {
        const size_t nblk = v.size() / 32u;
        Ten t{n, std::move(dims), 8u /*Q8_0*/, {}};
        t.data.resize(nblk * 34u);
        std::vector<float> deq(v.size());
        for (size_t b = 0; b < nblk; ++b) {
            const float* src = v.data() + b * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
            float d = (amax > 0.0f) ? (amax / 127.0f) : 1e-6f;
            uint16_t dh = f32_to_f16(d);
            float dq = f16_to_f32(dh);
            uint8_t* dst = t.data.data() + b * 34u;
            std::memcpy(dst, &dh, 2);
            const float inv = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int q = std::clamp(static_cast<int>(std::lrintf(src[j] * inv)), -127, 127);
                dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
                deq[b * 32u + j] = static_cast<float>(q) * dq;
            }
        }
        tens.push_back(std::move(t));
        return deq;
    }

    void write(const std::string& path) const {
        std::vector<uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        auto w32 = [&](uint32_t v) { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); out.insert(out.end(), p, p + 4); };
        auto w64 = [&](uint64_t v) { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); out.insert(out.end(), p, p + 8); };
        w32(3u);
        w64(tens.size());
        w64(n_kv);
        out.insert(out.end(), kv_buf.begin(), kv_buf.end());

        uint64_t cur_off = 0;
        std::vector<uint64_t> toffs;
        for (const auto& t : tens) {
            cur_off = (cur_off + 31ull) & ~31ull;
            toffs.push_back(cur_off);
            w64(t.name.size());
            out.insert(out.end(), t.name.begin(), t.name.end());
            w32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) w64(d);
            w32(t.type);
            w64(cur_off);
            cur_off += t.data.size();
        }
        while ((out.size() & 31u) != 0u) out.push_back(0u);
        const size_t data_base = out.size();
        for (size_t i = 0; i < tens.size(); ++i) {
            const size_t target = data_base + static_cast<size_t>(toffs[i]);
            if (out.size() < target) out.resize(target, 0u);
            out.insert(out.end(), tens[i].data.begin(), tens[i].data.end());
        }
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    }
};

// CPU FP64 Reference helpers
static void cpu_rmsnorm(const std::vector<double>& x, const std::vector<float>* w, double eps, std::vector<double>& out) {
    const size_t n = x.size();
    out.resize(n);
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
    for (size_t i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? static_cast<double>((*w)[i]) : 1.0);
}

static std::vector<double> cpu_matvec(const std::vector<float>& W, uint32_t rows, uint32_t cols,
                                      const std::vector<double>& x, const std::vector<float>* bias = nullptr) {
    std::vector<double> y(rows, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
        double s = bias ? static_cast<double>((*bias)[r]) : 0.0;
        const float* wr = W.data() + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) s += static_cast<double>(wr[c]) * x[c];
        y[r] = s;
    }
    return y;
}

static double rel_l_inf(const std::vector<float>& a, const std::vector<double>& b) {
    double md = 0.0, mm = 1e-9;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(static_cast<double>(a[i]) - b[i]));
        mm = std::max(mm, std::fabs(b[i]));
    }
    return md / mm;
}

static double rel_l_inf_f(const std::vector<float>& a, const std::vector<float>& b) {
    double md = 0.0, mm = 1e-9;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        mm = std::max(mm, std::fabs(static_cast<double>(b[i])));
    }
    return md / mm;
}

// =================================================================================================
// Suite A: Llama 4 (MLX 6-bit, Llama3 RoPE + NoPE + QK-norm + attn temp tuning) GPU vs CPU FP64
// =================================================================================================
static void test_suite_a_llama4(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_universal_llm] === Suite A: Llama 4 (MLX 6-bit, Llama3 RoPE + NoPE + QK-norm + Temp Tuning) ===\n");
    const std::string dir = tmp + "/llama4_mlx6";
    std::filesystem::create_directories(dir);
    const int L = 2, H = 128, FF = 256, V = 256, NH = 4, NKV = 2, HD = 64;
    const double theta = 500000.0, eps = 1e-5;
    const double attn_scale = 0.1, floor_scale = 4.0;

    {
        std::ofstream cf(dir + "/config.json");
        cf << "{\n"
           << "  \"model_type\": \"llama4_text\",\n"
           << "  \"hidden_size\": " << H << ", \"intermediate_size\": " << FF << ",\n"
           << "  \"num_hidden_layers\": " << L << ", \"vocab_size\": " << V << ",\n"
           << "  \"num_attention_heads\": " << NH << ", \"num_key_value_heads\": " << NKV << ", \"head_dim\": " << HD << ",\n"
           << "  \"rms_norm_eps\": 1e-5, \"rope_theta\": 500000.0,\n"
           << "  \"use_qk_norm\": true, \"attn_temperature_tuning\": true,\n"
           << "  \"attn_scale\": 0.1, \"floor_scale\": 4.0,\n"
           << "  \"no_rope_layers\": [1, 0],\n"
           << "  \"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": 8.0, \"low_freq_factor\": 1.0, \"high_freq_factor\": 4.0, \"original_max_position_embeddings\": 8192},\n"
           << "  \"quantization\": {\"bits\": 6, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }

    StWriter st;
    uint64_t s = 0x1100ull;
    auto emb = st.add_mlx_2d("model.embed_tokens", V, H, 6u, 64u, false, s++, 0.12f);
    auto lmh = st.add_mlx_2d("lm_head", V, H, 6u, 64u, false, s++, 0.08f);
    std::vector<float> out_nw = rand_vec(H, s++, 0.2f);
    for (float& v : out_nw) v += 1.0f;
    out_nw = st.add_bf16("model.norm.weight", {H}, out_nw);

    struct L4Cpu {
        std::vector<float> an, fn, q, k, v, o, g, u, d;
        bool is_nope;
    };
    std::vector<L4Cpu> cl(L);
    for (int l = 0; l < L; ++l) {
        std::string lp = "model.layers." + std::to_string(l) + ".";
        cl[l].is_nope = (l == 1);
        auto an = rand_vec(H, s++, 0.15f); for (float& v : an) v += 1.0f;
        auto fn = rand_vec(H, s++, 0.15f); for (float& v : fn) v += 1.0f;
        cl[l].an = st.add_bf16(lp + "input_layernorm.weight", {H}, an);
        cl[l].fn = st.add_bf16(lp + "post_attention_layernorm.weight", {H}, fn);
        cl[l].q  = st.add_mlx_2d(lp + "self_attn.q_proj", NH * HD, H, 6u, 64u, false, s++, 0.05f);
        cl[l].k  = st.add_mlx_2d(lp + "self_attn.k_proj", NKV * HD, H, 6u, 64u, false, s++, 0.05f);
        cl[l].v  = st.add_mlx_2d(lp + "self_attn.v_proj", NKV * HD, H, 6u, 64u, false, s++, 0.05f);
        cl[l].o  = st.add_mlx_2d(lp + "self_attn.o_proj", H, NH * HD, 6u, 64u, false, s++, 0.05f);
        cl[l].g  = st.add_mlx_2d(lp + "mlp.gate_proj", FF, H, 6u, 64u, false, s++, 0.05f);
        cl[l].u  = st.add_mlx_2d(lp + "mlp.up_proj",   FF, H, 6u, 64u, false, s++, 0.05f);
        cl[l].d  = st.add_mlx_2d(lp + "mlp.down_proj", H, FF, 6u, 64u, false, s++, 0.05f);
    }
    st.write(dir + "/model.safetensors");

    // Independent CPU FP64 Llama-4 reference
    std::vector<double> inv_f(HD / 2);
    const double pi2 = 2.0 * M_PI;
    for (int i = 0; i < HD / 2; ++i) {
        double f = std::pow(theta, -2.0 * i / HD);
        double wlen = pi2 / f;
        double low_w = 8192.0 / 1.0, hi_w = 8192.0 / 4.0;
        if (wlen > low_w) f /= 8.0;
        else if (wlen >= hi_w) {
            double sm = (8192.0 / wlen - 1.0) / (4.0 - 1.0);
            f = (1.0 - sm) * (f / 8.0) + sm * f;
        }
        inv_f[i] = f;
    }

    const std::vector<int> toks = {5, 19, 42, 7, 103, 12, 88, 31, 64, 9, 27, 55, 14, 99, 2, 77, 18, 63, 41, 8};
    std::vector<std::vector<std::vector<double>>> kc(L), vc(L);
    std::vector<double> cpu_logits;
    for (size_t pos = 0; pos < toks.size(); ++pos) {
        std::vector<double> x(H);
        for (int i = 0; i < H; ++i) x[i] = emb[static_cast<size_t>(toks[pos]) * H + i];
        for (int l = 0; l < L; ++l) {
            std::vector<double> h;
            cpu_rmsnorm(x, &cl[l].an, eps, h);
            auto q = cpu_matvec(cl[l].q, NH * HD, H, h);
            auto k = cpu_matvec(cl[l].k, NKV * HD, H, h);
            auto v = cpu_matvec(cl[l].v, NKV * HD, H, h);
            // RoPE (layer 0) + QK weightless norm (layer 0) OR NoPE temp tuning (layer 1)
            if (!cl[l].is_nope) {
                for (int hh = 0; hh < NH; ++hh) {
                    std::vector<double> qh(q.begin() + hh * HD, q.begin() + (hh + 1) * HD);
                    for (int j = 0; j < HD / 2; ++j) {
                        double ang = static_cast<double>(pos) * inv_f[j];
                        double a = qh[j], b = qh[j + HD / 2];
                        qh[j]          = a * std::cos(ang) - b * std::sin(ang);
                        qh[j + HD / 2] = b * std::cos(ang) + a * std::sin(ang);
                    }
                    cpu_rmsnorm(qh, nullptr, eps, qh);
                    std::copy(qh.begin(), qh.end(), q.begin() + hh * HD);
                }
                for (int hh = 0; hh < NKV; ++hh) {
                    std::vector<double> kh(k.begin() + hh * HD, k.begin() + (hh + 1) * HD);
                    for (int j = 0; j < HD / 2; ++j) {
                        double ang = static_cast<double>(pos) * inv_f[j];
                        double a = kh[j], b = kh[j + HD / 2];
                        kh[j]          = a * std::cos(ang) - b * std::sin(ang);
                        kh[j + HD / 2] = b * std::cos(ang) + a * std::sin(ang);
                    }
                    cpu_rmsnorm(kh, nullptr, eps, kh);
                    std::copy(kh.begin(), kh.end(), k.begin() + hh * HD);
                }
            } else {
                double sc = std::log(std::floor((static_cast<double>(pos) + 1.0) / floor_scale) + 1.0) * attn_scale + 1.0;
                for (double& qv : q) qv *= sc;
            }
            kc[l].push_back(k);
            vc[l].push_back(v);
            std::vector<double> ao(NH * HD, 0.0);
            const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
            for (int hh = 0; hh < NH; ++hh) {
                int kh = hh / (NH / NKV);
                std::vector<double> scs(pos + 1);
                double mx = -1e30;
                for (size_t p = 0; p <= pos; ++p) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += q[hh * HD + d] * kc[l][p][kh * HD + d];
                    scs[p] = dot * scale;
                    mx = std::max(mx, scs[p]);
                }
                double ls = 0.0;
                for (size_t p = 0; p <= pos; ++p) { scs[p] = std::exp(scs[p] - mx); ls += scs[p]; }
                for (size_t p = 0; p <= pos; ++p) {
                    double w = scs[p] / ls;
                    for (int d = 0; d < HD; ++d) ao[hh * HD + d] += w * vc[l][p][kh * HD + d];
                }
            }
            auto op = cpu_matvec(cl[l].o, H, NH * HD, ao);
            for (int i = 0; i < H; ++i) x[i] += op[i];
            cpu_rmsnorm(x, &cl[l].fn, eps, h);
            auto fg = cpu_matvec(cl[l].g, FF, H, h);
            auto fu = cpu_matvec(cl[l].u, FF, H, h);
            std::vector<double> fm(FF);
            for (int i = 0; i < FF; ++i) fm[i] = (fg[i] / (1.0 + std::exp(-fg[i]))) * fu[i];
            auto fd = cpu_matvec(cl[l].d, H, FF, fm);
            for (int i = 0; i < H; ++i) x[i] += fd[i];
        }
        if (pos + 1 == toks.size()) {
            std::vector<double> hn;
            cpu_rmsnorm(x, &out_nw, eps, hn);
            cpu_logits = cpu_matvec(lmh, V, H, hn);
        }
    }
    int cpu_am = static_cast<int>(std::max_element(cpu_logits.begin(), cpu_logits.end()) - cpu_logits.begin());

    UniversalLLM m16(ctx, dir, 512, true, /*kv_bits=*/16);
    int am_pf = -1;
    const float* lg_pf = m16.forward(toks.data(), static_cast<int>(toks.size()), &am_pf);
    std::vector<float> v_pf(lg_pf, lg_pf + V);
    m16.reset();
    int am_m1 = -1;
    const float* lg_m1 = nullptr;
    for (int t : toks) lg_m1 = m16.forward(&t, 1, &am_m1);
    std::vector<float> v_m1(lg_m1, lg_m1 + V);

    double err_cpu = rel_l_inf(v_m1, cpu_logits);
    double err_pf  = rel_l_inf_f(v_pf, v_m1);
    require(am_m1 == cpu_am && am_pf == cpu_am && err_cpu < 3e-3 && err_pf < 2e-3,
            "Llama4 GPU vs CPU err=" + std::to_string(err_cpu) + " pf=" + std::to_string(err_pf) +
            " am=" + std::to_string(am_m1) + "/" + std::to_string(cpu_am));

    // Verify Q8_0 KV cache too!
    UniversalLLM m8(ctx, dir, 512, true, /*kv_bits=*/8);
    int am_q8 = -1;
    const float* lg_q8 = m8.forward(toks.data(), static_cast<int>(toks.size()), &am_q8);
    double err_q8 = rel_l_inf(std::vector<float>(lg_q8, lg_q8 + V), cpu_logits);
    require(am_q8 == cpu_am && err_q8 < 1.5e-2, "Llama4 Q8_0 KV err=" + std::to_string(err_q8));
    std::fprintf(stderr, "  [PASS] Llama 4 MLX-6bit (Llama3 RoPE + NoPE + QK-norm + Temp): CPU rel=%.5f, PF/M1=%.5f, Q8_KV=%.5f (am=%d)\n",
                 err_cpu, err_pf, err_q8, am_m1);
}

// =================================================================================================
// Suite B: Qwen 3 MoE (mixed 4/5/8-bit MLX, QKV bias, QK-norm, shared expert, RAM snap, MICACHE3, PLD)
// =================================================================================================
static void test_suite_b_qwen3_moe(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_universal_llm] === Suite B: Qwen 3 MoE (Mixed 4/5/8-bit + QKV Bias + MICACHE3 + PLD) ===\n");
    const std::string dir = tmp + "/qwen3_moe_mlx";
    std::filesystem::create_directories(dir);
    const int L = 2, H = 128, FF_EXP = 128, V = 256, NH = 4, NKV = 2, HD = 64, NE = 8, TOPK = 2;

    {
        std::ofstream cf(dir + "/config.json");
        cf << "{\n"
           << "  \"model_type\": \"qwen3_moe\",\n"
           << "  \"hidden_size\": " << H << ", \"moe_intermediate_size\": " << FF_EXP << ",\n"
           << "  \"shared_expert_intermediate_size\": " << FF_EXP << ",\n"
           << "  \"num_hidden_layers\": " << L << ", \"vocab_size\": " << V << ",\n"
           << "  \"num_attention_heads\": " << NH << ", \"num_key_value_heads\": " << NKV << ", \"head_dim\": " << HD << ",\n"
           << "  \"num_experts\": " << NE << ", \"num_experts_per_tok\": " << TOPK << ", \"norm_topk_prob\": true,\n"
           << "  \"rms_norm_eps\": 1e-6, \"rope_theta\": 1000000.0,\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }

    StWriter st;
    uint64_t s = 0x2200ull;
    st.add_mlx_2d("model.embed_tokens", V, H, 8u, 64u, false, s++, 0.1f);
    st.add_mlx_2d("lm_head", V, H, 8u, 64u, false, s++, 0.08f);
    st.add_bf16("model.norm.weight", {H}, std::vector<float>(H, 1.0f));
    for (int l = 0; l < L; ++l) {
        std::string lp = "model.layers." + std::to_string(l) + ".";
        st.add_bf16(lp + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        st.add_bf16(lp + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        st.add_mlx_2d(lp + "self_attn.q_proj", NH * HD, H, 8u, 64u, false, s++, 0.05f);
        st.add_mlx_2d(lp + "self_attn.k_proj", NKV * HD, H, 8u, 64u, false, s++, 0.05f);
        st.add_mlx_2d(lp + "self_attn.v_proj", NKV * HD, H, 8u, 64u, false, s++, 0.05f);
        st.add_mlx_2d(lp + "self_attn.o_proj", H, NH * HD, 8u, 64u, false, s++, 0.05f);
        st.add_bf16(lp + "self_attn.q_proj.bias", {NH * HD}, rand_vec(NH * HD, s++, 0.05f));
        st.add_bf16(lp + "self_attn.k_proj.bias", {NKV * HD}, rand_vec(NKV * HD, s++, 0.05f));
        st.add_bf16(lp + "self_attn.v_proj.bias", {NKV * HD}, rand_vec(NKV * HD, s++, 0.05f));
        st.add_bf16(lp + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        st.add_bf16(lp + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        st.add_bf16(lp + "mlp.gate.weight", {NE, H}, rand_vec(NE * H, s++, 0.08f));
        st.add_mlx_3d(lp + "mlp.switch_mlp.gate_proj", NE, FF_EXP, H, 4u, 64u, false, s++, 0.05f);
        st.add_mlx_3d(lp + "mlp.switch_mlp.up_proj",   NE, FF_EXP, H, 4u, 64u, false, s++, 0.05f);
        st.add_mlx_3d(lp + "mlp.switch_mlp.down_proj", NE, H, FF_EXP, 5u, 64u, false, s++, 0.05f);
        st.add_mlx_2d(lp + "mlp.shared_expert.gate_proj", FF_EXP, H, 8u, 64u, false, s++, 0.04f);
        st.add_mlx_2d(lp + "mlp.shared_expert.up_proj",   FF_EXP, H, 8u, 64u, false, s++, 0.04f);
        st.add_mlx_2d(lp + "mlp.shared_expert.down_proj", H, FF_EXP, 8u, 64u, false, s++, 0.04f);
        st.add_mlx_2d(lp + "mlp.shared_expert_gate", 1u, H, 8u, 64u, false, s++, 0.04f);
    }
    st.write(dir + "/model.safetensors");

    UniversalLLM m(ctx, dir, 512, true, 16);
    const std::vector<int> pfx = {3, 11, 27, 9, 44, 15, 8, 22, 3, 11, 27, 9, 44, 15, 8, 22};
    const std::vector<int> tail = {51, 62, 73, 84};
    std::vector<int> full = pfx;
    full.insert(full.end(), tail.begin(), tail.end());

    int am_pf = -1;
    const float* lg_pf = m.forward(full.data(), static_cast<int>(full.size()), &am_pf);
    std::vector<float> v_pf(lg_pf, lg_pf + V);

    m.reset();
    int am_m1 = -1;
    const float* lg_m1 = nullptr;
    for (int t : full) lg_m1 = m.forward(&t, 1, &am_m1);
    std::vector<float> v_m1(lg_m1, lg_m1 + V);
    double rel_pf = rel_l_inf_f(v_pf, v_m1);
    require(am_pf == am_m1 && rel_pf < 3e-3, "Qwen3-MoE PF vs M1 rel=" + std::to_string(rel_pf));

    // RAM Snapshot + MICACHE3 Disk Cache Round-trip!
    m.reset();
    (void)m.forward(pfx.data(), static_cast<int>(pfx.size()));
    require(m.save_ram_snapshot(pfx), "Qwen3-MoE save_ram_snapshot failed");
    const std::string cpath = tmp + "/qwen3_moe.micache";
    require(m.save_state_to_file(cpath, pfx), "Qwen3-MoE save_state_to_file failed");

    m.reset();
    std::vector<int> rest_toks;
    require(m.restore_best_ram_snapshot(full, rest_toks) == static_cast<int>(pfx.size()), "RAM snap restore mismatch");
    int am_ram = -1;
    const float* lg_ram = m.forward(tail.data(), static_cast<int>(tail.size()), &am_ram);
    double rel_ram = rel_l_inf_f(std::vector<float>(lg_ram, lg_ram + V), v_pf);
    require(am_ram == am_pf && rel_ram < 2e-3, "Qwen3-MoE RAM snap rel=" + std::to_string(rel_ram));

    m.reset();
    rest_toks.clear();
    require(m.load_state_from_file(cpath, rest_toks) && rest_toks == pfx, "MICACHE3 load failed");
    int am_disk = -1;
    const float* lg_disk = m.forward(tail.data(), static_cast<int>(tail.size()), &am_disk);
    double rel_disk = rel_l_inf_f(std::vector<float>(lg_disk, lg_disk + V), v_pf);
    require(am_disk == am_pf && rel_disk < 2e-3, "Qwen3-MoE MICACHE3 rel=" + std::to_string(rel_disk));

    // Verify full DiskPrefixCache server-restart discovery + 64-bit MICACHE3 V3 checksum corruption rejection!
    {
        const std::string ddir = tmp + "/qwen3_disk_cache";
        std::filesystem::create_directories(ddir);
        m.reset();
        (void)m.forward(pfx.data(), static_cast<int>(pfx.size()));
        PrefixCacheManager dpc_save(ddir, 0);
        require(dpc_save.save(m, pfx), "PrefixCacheManager::save failed for UniversalLLM");

        // Fresh PrefixCacheManager instance (simulating cold server restart) MUST discover & restore pfx!
        m.reset();
        PrefixCacheManager dpc_load(ddir, 0);
        std::vector<int> d_rest;
        const int n_hit = dpc_load.try_restore(m, full, d_rest);
        require(n_hit == static_cast<int>(pfx.size()) && d_rest == pfx,
                "DiskPrefixCache cold-restart miss for UniversalLLM: n_hit=" + std::to_string(n_hit));
        int am_dpc = -1;
        const float* lg_dpc = m.forward(tail.data(), static_cast<int>(tail.size()), &am_dpc);
        double rel_dpc = rel_l_inf_f(std::vector<float>(lg_dpc, lg_dpc + V), v_pf);
        require(am_dpc == am_pf && rel_dpc < 2e-3, "DiskPrefixCache cold-restart rel=" + std::to_string(rel_dpc));

        // Flip 1 byte in the last state byte of the .micache file -> V3 checksum MUST reject it!
        for (const auto& entry : std::filesystem::directory_iterator(ddir)) {
            if (entry.path().extension() == ".micache") {
                std::fstream cf(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
                cf.seekg(-1, std::ios::end);
                char b = 0;
                cf.read(&b, 1);
                b ^= 0xFF;
                cf.seekp(-1, std::ios::end);
                cf.write(&b, 1);
                cf.close();
                m.reset();
                std::vector<int> bad_toks;
                require(!m.load_state_from_file(entry.path().string(), bad_toks),
                        "MICACHE3 V3 checksum failed to reject 1-byte corruption!");
            }
        }
    }

    // PLD speculative == M=1 exact sequence
    m.reset();
    (void)m.forward(full.data(), static_cast<int>(full.size()));
    std::vector<int> seq_m1;
    int cur = am_m1;
    for (int i = 0; i < 12; ++i) { cur = m.forward_greedy(cur); seq_m1.push_back(cur); }
    m.reset();
    (void)m.forward(full.data(), static_cast<int>(full.size()));
    std::vector<int> seq_pld;
    cur = am_m1;
    while (seq_pld.size() < seq_m1.size()) {
        std::vector<int> out;
        m.forward_mtp_greedy(cur, out);
        for (int t : out) { if (seq_pld.size() < seq_m1.size()) seq_pld.push_back(t); cur = t; }
    }
    require(seq_pld == seq_m1, "Qwen3-MoE PLD != M=1 greedy");
    std::fprintf(stderr, "  [PASS] Qwen3-MoE (mixed 4/5/8 + QKV bias + shexp): PF/M1=%.5f, RAM=%.5f, MICACHE3=%.5f, PLD 12/12 exact\n",
                 rel_pf, rel_ram, rel_disk);
}

// =================================================================================================
// Suite C: Mixtral GGUF Q8_0 (Interleaved RoPE, SWA W=8, 8E MoE) + GGUF SSD MoE Streaming Bit-Parity
// =================================================================================================
static void test_suite_c_mixtral_gguf(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_universal_llm] === Suite C: Mixtral GGUF Q8_0 (Interleaved RoPE + SWA W=8 + GGUF SSD MoE) ===\n");
    const std::string gpath = tmp + "/mixtral_q8.gguf";
    const uint32_t L = 2, H = 128, FF = 128, V = 128, NH = 4, NKV = 2, HD = 32, NE = 8, TOPK = 2, SWA = 8;
    const double theta = 1000000.0, eps = 1e-5;

    GgufWriter g;
    g.kv_str("general.architecture", "mistral");
    g.kv_str("general.name", "mixtral-synth-q8");
    g.kv_u32("mistral.block_count", L);
    g.kv_u32("mistral.embedding_length", H);
    g.kv_u32("mistral.feed_forward_length", FF);
    g.kv_u32("mistral.attention.head_count", NH);
    g.kv_u32("mistral.attention.head_count_kv", NKV);
    g.kv_u32("mistral.attention.key_length", HD);
    g.kv_u32("mistral.attention.sliding_window", SWA);
    g.kv_u32("mistral.expert_count", NE);
    g.kv_u32("mistral.expert_used_count", TOPK);
    g.kv_f32("mistral.attention.layer_norm_rms_epsilon", static_cast<float>(eps));
    g.kv_f32("mistral.rope.freq_base", static_cast<float>(theta));
    std::vector<std::string> vocab(V);
    for (uint32_t i = 0; i < V; ++i) vocab[i] = "t" + std::to_string(i);
    g.kv_str_arr("tokenizer.ggml.tokens", vocab);
    g.kv_u32("tokenizer.ggml.eos_token_id", 2u);

    uint64_t s = 0x3300ull;
    auto emb = g.add_q8_0("token_embd.weight", {H, V}, rand_vec(V * H, s++, 0.1f));
    auto lmh = g.add_q8_0("output.weight", {H, V}, rand_vec(V * H, s++, 0.08f));
    std::vector<float> out_nw(H, 1.0f);
    g.add_f32("output_norm.weight", {H}, out_nw);

    struct MixCpu { std::vector<float> an, fn, q, k, v, o, rt, ge, ue, de; };
    std::vector<MixCpu> cl(L);
    for (uint32_t l = 0; l < L; ++l) {
        std::string bp = "blk." + std::to_string(l) + ".";
        cl[l].an.assign(H, 1.0f); cl[l].fn.assign(H, 1.0f);
        g.add_f32(bp + "attn_norm.weight", {H}, cl[l].an);
        g.add_f32(bp + "ffn_norm.weight",  {H}, cl[l].fn);
        cl[l].q  = g.add_q8_0(bp + "attn_q.weight",      {H, NH * HD}, rand_vec(NH * HD * H, s++, 0.05f));
        cl[l].k  = g.add_q8_0(bp + "attn_k.weight",      {H, NKV * HD}, rand_vec(NKV * HD * H, s++, 0.05f));
        cl[l].v  = g.add_q8_0(bp + "attn_v.weight",      {H, NKV * HD}, rand_vec(NKV * HD * H, s++, 0.05f));
        cl[l].o  = g.add_q8_0(bp + "attn_output.weight", {NH * HD, H}, rand_vec(H * NH * HD, s++, 0.05f));
        cl[l].rt = g.add_q8_0(bp + "ffn_gate_inp.weight",{H, NE}, rand_vec(NE * H, s++, 0.08f));
        cl[l].ge = g.add_q8_0(bp + "ffn_gate_exps.weight",{H, FF, NE}, rand_vec(NE * FF * H, s++, 0.05f));
        cl[l].ue = g.add_q8_0(bp + "ffn_up_exps.weight",  {H, FF, NE}, rand_vec(NE * FF * H, s++, 0.05f));
        cl[l].de = g.add_q8_0(bp + "ffn_down_exps.weight",{FF, H, NE}, rand_vec(NE * H * FF, s++, 0.05f));
    }
    g.write(gpath);

    // Independent CPU FP64 Mixtral reference with INTERLEAVED RoPE & SWA W=8 over T=16 > W!
    const std::vector<int> toks = {4, 17, 29, 8, 53, 12, 91, 6, 42, 77, 15, 3, 66, 21, 88, 10};
    std::vector<double> inv_f(HD / 2);
    for (uint32_t i = 0; i < HD / 2; ++i) inv_f[i] = std::pow(theta, -2.0 * i / HD);
    std::vector<std::vector<std::vector<double>>> kc(L), vc(L);
    std::vector<double> cpu_logits;

    for (size_t pos = 0; pos < toks.size(); ++pos) {
        std::vector<double> x(H);
        for (uint32_t i = 0; i < H; ++i) x[i] = emb[static_cast<size_t>(toks[pos]) * H + i];
        for (uint32_t l = 0; l < L; ++l) {
            std::vector<double> h;
            cpu_rmsnorm(x, &cl[l].an, eps, h);
            auto q = cpu_matvec(cl[l].q, NH * HD, H, h);
            auto k = cpu_matvec(cl[l].k, NKV * HD, H, h);
            auto v = cpu_matvec(cl[l].v, NKV * HD, H, h);
            for (uint32_t hh = 0; hh < NH; ++hh) {
                for (uint32_t j = 0; j < HD / 2; ++j) {
                    double ang = static_cast<double>(pos) * inv_f[j];
                    double a = q[hh * HD + 2 * j], b = q[hh * HD + 2 * j + 1];
                    q[hh * HD + 2 * j]     = a * std::cos(ang) - b * std::sin(ang);
                    q[hh * HD + 2 * j + 1] = b * std::cos(ang) + a * std::sin(ang);
                }
            }
            for (uint32_t hh = 0; hh < NKV; ++hh) {
                for (uint32_t j = 0; j < HD / 2; ++j) {
                    double ang = static_cast<double>(pos) * inv_f[j];
                    double a = k[hh * HD + 2 * j], b = k[hh * HD + 2 * j + 1];
                    k[hh * HD + 2 * j]     = a * std::cos(ang) - b * std::sin(ang);
                    k[hh * HD + 2 * j + 1] = b * std::cos(ang) + a * std::sin(ang);
                }
            }
            kc[l].push_back(k); vc[l].push_back(v);
            std::vector<double> ao(NH * HD, 0.0);
            const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
            const size_t lo = (pos + 1 > SWA) ? (pos + 1 - SWA) : 0;
            for (uint32_t hh = 0; hh < NH; ++hh) {
                uint32_t kh = hh / (NH / NKV);
                std::vector<double> scs(pos + 1, 0.0);
                double mx = -1e30;
                for (size_t p = lo; p <= pos; ++p) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) dot += q[hh * HD + d] * kc[l][p][kh * HD + d];
                    scs[p] = dot * scale;
                    mx = std::max(mx, scs[p]);
                }
                double ls = 0.0;
                for (size_t p = lo; p <= pos; ++p) { scs[p] = std::exp(scs[p] - mx); ls += scs[p]; }
                for (size_t p = lo; p <= pos; ++p) {
                    double w = scs[p] / ls;
                    for (uint32_t d = 0; d < HD; ++d) ao[hh * HD + d] += w * vc[l][p][kh * HD + d];
                }
            }
            auto op = cpu_matvec(cl[l].o, H, NH * HD, ao);
            for (uint32_t i = 0; i < H; ++i) x[i] += op[i];
            cpu_rmsnorm(x, &cl[l].fn, eps, h);
            auto rl = cpu_matvec(cl[l].rt, NE, H, h);
            double rmax = *std::max_element(rl.begin(), rl.end());
            double rsum = 0.0;
            std::vector<std::pair<double, uint32_t>> probs(NE);
            for (uint32_t e = 0; e < NE; ++e) { double pe = std::exp(rl[e] - rmax); rsum += pe; probs[e] = {pe, e}; }
            for (auto& pr : probs) pr.first /= rsum;
            std::sort(probs.begin(), probs.end(), [](auto a, auto b){ return a.first > b.first; });
            double wsum = 0.0;
            for (uint32_t k_i = 0; k_i < TOPK; ++k_i) wsum += probs[k_i].first;
            std::vector<double> moe_y(H, 0.0);
            for (uint32_t k_i = 0; k_i < TOPK; ++k_i) {
                uint32_t e = probs[k_i].second;
                double w = probs[k_i].first / wsum;
                std::vector<float> ge_e(cl[l].ge.begin() + e * FF * H, cl[l].ge.begin() + (e + 1) * FF * H);
                std::vector<float> ue_e(cl[l].ue.begin() + e * FF * H, cl[l].ue.begin() + (e + 1) * FF * H);
                std::vector<float> de_e(cl[l].de.begin() + e * H * FF, cl[l].de.begin() + (e + 1) * H * FF);
                auto fg = cpu_matvec(ge_e, FF, H, h);
                auto fu = cpu_matvec(ue_e, FF, H, h);
                std::vector<double> fm(FF);
                for (uint32_t i = 0; i < FF; ++i) fm[i] = (fg[i] / (1.0 + std::exp(-fg[i]))) * fu[i];
                auto fd = cpu_matvec(de_e, H, FF, fm);
                for (uint32_t i = 0; i < H; ++i) moe_y[i] += w * fd[i];
            }
            for (uint32_t i = 0; i < H; ++i) x[i] += moe_y[i];
        }
        if (pos + 1 == toks.size()) {
            std::vector<double> hn;
            cpu_rmsnorm(x, &out_nw, eps, hn);
            cpu_logits = cpu_matvec(lmh, V, H, hn);
        }
    }
    int cpu_am = static_cast<int>(std::max_element(cpu_logits.begin(), cpu_logits.end()) - cpu_logits.begin());

    // 1. Resident GGUF mmap
    ::setenv("RAWMETAL_EXPERT_CACHE_GB", "0", 1);
    UniversalLLM m_res(ctx, gpath, 512, true, 16);
    require(!m_res.ssd_streaming_active(), "Mixtral resident should not use SSD arena");
    int am_res = -1;
    const float* lg_res = m_res.forward(toks.data(), static_cast<int>(toks.size()), &am_res);
    std::vector<float> v_res(lg_res, lg_res + V);
    double err_cpu = rel_l_inf(v_res, cpu_logits);
    require(am_res == cpu_am && err_cpu < 3e-3, "Mixtral GGUF GPU vs CPU err=" + std::to_string(err_cpu));

    // 2. Forced GGUF SSD MoE Streaming Arena -> MUST be bit-exact vs resident mmap!
    ::setenv("RAWMETAL_EXPERT_CACHE_GB", "0.0001", 1);
    UniversalLLM m_ssd(ctx, gpath, 512, true, 16);
    ::unsetenv("RAWMETAL_EXPERT_CACHE_GB");
    require(m_ssd.ssd_streaming_active(), "Mixtral SSD mode should engage SsdMoeArena");
    int am_ssd = -1;
    const float* lg_ssd = m_ssd.forward(toks.data(), static_cast<int>(toks.size()), &am_ssd);
    std::vector<float> v_ssd(lg_ssd, lg_ssd + V);
    double err_ssd = rel_l_inf_f(v_ssd, v_res);
    require(am_ssd == am_res && err_ssd < 1e-4, "Mixtral GGUF SSD vs Resident err=" + std::to_string(err_ssd));
    require(m_ssd.ssd_hits() + m_ssd.ssd_misses() > 0, "Mixtral SSD arena recorded 0 accesses");
    std::fprintf(stderr, "  [PASS] Mixtral GGUF Q8_0 (Interleaved RoPE + SWA W=8): CPU rel=%.5f, SSD-MoE vs Resident=%.6f (hits=%llu misses=%llu)\n",
                 err_cpu, err_ssd, (unsigned long long)m_ssd.ssd_hits(), (unsigned long long)m_ssd.ssd_misses());
}

// =================================================================================================
// Suite D: DeepSeek-V3 MLA + Sigmoid Group-Limited MoE (e_score_correction_bias, n_group=4, topk_group=2)
// =================================================================================================
static void test_suite_d_deepseek_v3_mla(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_universal_llm] === Suite D: DeepSeek-V3 MLA + Sigmoid Group-Limited MoE ===\n");
    const std::string dir = tmp + "/deepseek_v3_bf16";
    std::filesystem::create_directories(dir);
    const int L = 2, H = 128, FF = 256, FF_EXP = 64, V = 128;
    const int NH = 4, QL = 64, KVL = 64, QK_NOPE = 32, QK_ROPE = 32, V_HD = 32;
    const int K_DIM = QK_NOPE + QK_ROPE; // 64
    const int NE = 8, TOPK = 2, NGRP = 4, TOPK_GRP = 2;
    const double theta = 10000.0, eps = 1e-6, rscale = 2.5;

    {
        std::ofstream cf(dir + "/config.json");
        cf << "{\n"
           << "  \"model_type\": \"deepseek_v3\",\n"
           << "  \"hidden_size\": " << H << ", \"intermediate_size\": " << FF << ",\n"
           << "  \"moe_intermediate_size\": " << FF_EXP << ", \"num_hidden_layers\": " << L << ", \"vocab_size\": " << V << ",\n"
           << "  \"num_attention_heads\": " << NH << ", \"num_key_value_heads\": " << NH << ",\n"
           << "  \"q_lora_rank\": " << QL << ", \"kv_lora_rank\": " << KVL << ",\n"
           << "  \"qk_nope_head_dim\": " << QK_NOPE << ", \"qk_rope_head_dim\": " << QK_ROPE << ", \"v_head_dim\": " << V_HD << ",\n"
           << "  \"first_k_dense_replace\": 1, \"n_routed_experts\": " << NE << ", \"num_experts_per_tok\": " << TOPK << ",\n"
           << "  \"n_group\": " << NGRP << ", \"topk_group\": " << TOPK_GRP << ", \"routed_scaling_factor\": " << rscale << ",\n"
           << "  \"n_shared_experts\": 1, \"scoring_func\": \"sigmoid\", \"norm_topk_prob\": true,\n"
           << "  \"rms_norm_eps\": 1e-6, \"rope_theta\": 10000.0\n"
           << "}\n";
    }

    StWriter st;
    uint64_t s = 0x4400ull;
    auto emb = st.add_bf16("model.embed_tokens.weight", {V, H}, rand_vec(V * H, s++, 0.12f));
    auto lmh = st.add_bf16("lm_head.weight", {V, H}, rand_vec(V * H, s++, 0.08f));
    auto out_nw = st.add_bf16("model.norm.weight", {H}, std::vector<float>(H, 1.0f));

    struct DsCpu {
        std::vector<float> an, fn, qa, qa_n, qb, kva, kva_n, kvb, o;
        std::vector<float> fg, fu, fd; // dense layer 0
        std::vector<float> rt, rbias, shg, shu, shd;
        std::vector<std::vector<float>> eg, eu, ed; // per-expert 2D HF layout!
    };
    std::vector<DsCpu> cl(L);
    for (int l = 0; l < L; ++l) {
        std::string lp = "model.layers." + std::to_string(l) + ".";
        cl[l].an    = st.add_bf16(lp + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        cl[l].fn    = st.add_bf16(lp + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        cl[l].qa    = st.add_bf16(lp + "self_attn.q_a_proj.weight", {QL, H}, rand_vec(QL * H, s++, 0.05f));
        cl[l].qa_n  = st.add_bf16(lp + "self_attn.q_a_layernorm.weight", {QL}, std::vector<float>(QL, 1.0f));
        cl[l].qb    = st.add_bf16(lp + "self_attn.q_b_proj.weight", {NH * K_DIM, QL}, rand_vec(NH * K_DIM * QL, s++, 0.05f));
        cl[l].kva   = st.add_bf16(lp + "self_attn.kv_a_proj_with_mqa.weight", {KVL + QK_ROPE, H}, rand_vec((KVL + QK_ROPE) * H, s++, 0.05f));
        cl[l].kva_n = st.add_bf16(lp + "self_attn.kv_a_layernorm.weight", {KVL}, std::vector<float>(KVL, 1.0f));
        cl[l].kvb   = st.add_bf16(lp + "self_attn.kv_b_proj.weight", {NH * (QK_NOPE + V_HD), KVL}, rand_vec(NH * (QK_NOPE + V_HD) * KVL, s++, 0.05f));
        cl[l].o     = st.add_bf16(lp + "self_attn.o_proj.weight", {H, NH * V_HD}, rand_vec(H * NH * V_HD, s++, 0.05f));
        if (l == 0) {
            cl[l].fg = st.add_bf16(lp + "mlp.gate_proj.weight", {FF, H}, rand_vec(FF * H, s++, 0.05f));
            cl[l].fu = st.add_bf16(lp + "mlp.up_proj.weight",   {FF, H}, rand_vec(FF * H, s++, 0.05f));
            cl[l].fd = st.add_bf16(lp + "mlp.down_proj.weight", {H, FF}, rand_vec(H * FF, s++, 0.05f));
        } else {
            cl[l].rt    = st.add_bf16(lp + "mlp.gate.weight", {NE, H}, rand_vec(NE * H, s++, 0.1f));
            cl[l].rbias = st.add_bf16(lp + "mlp.gate.e_score_correction_bias", {NE}, rand_vec(NE, s++, 0.25f));
            cl[l].shg   = st.add_bf16(lp + "mlp.shared_experts.gate_proj.weight", {FF_EXP, H}, rand_vec(FF_EXP * H, s++, 0.05f));
            cl[l].shu   = st.add_bf16(lp + "mlp.shared_experts.up_proj.weight",   {FF_EXP, H}, rand_vec(FF_EXP * H, s++, 0.05f));
            cl[l].shd   = st.add_bf16(lp + "mlp.shared_experts.down_proj.weight", {H, FF_EXP}, rand_vec(H * FF_EXP, s++, 0.05f));
            cl[l].eg.resize(NE); cl[l].eu.resize(NE); cl[l].ed.resize(NE);
            for (int e = 0; e < NE; ++e) {
                std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                cl[l].eg[e] = st.add_bf16(ep + "gate_proj.weight", {FF_EXP, H}, rand_vec(FF_EXP * H, s++, 0.05f));
                cl[l].eu[e] = st.add_bf16(ep + "up_proj.weight",   {FF_EXP, H}, rand_vec(FF_EXP * H, s++, 0.05f));
                cl[l].ed[e] = st.add_bf16(ep + "down_proj.weight", {H, FF_EXP}, rand_vec(H * FF_EXP, s++, 0.05f));
            }
        }
    }
    st.write(dir + "/model.safetensors");

    // Independent CPU FP64 DeepSeek-V3 MLA + Sigmoid Group-Limited MoE reference
    const std::vector<int> toks = {2, 9, 15, 31, 44, 7, 19, 88, 5, 23, 61, 12, 37, 94, 18, 4, 52, 71};
    std::vector<double> inv_f(QK_ROPE / 2);
    for (int i = 0; i < QK_ROPE / 2; ++i) inv_f[i] = std::pow(theta, -2.0 * i / QK_ROPE);
    std::vector<std::vector<std::vector<double>>> kc(L), vc(L);
    std::vector<double> cpu_logits;

    for (size_t pos = 0; pos < toks.size(); ++pos) {
        std::vector<double> x(H);
        for (int i = 0; i < H; ++i) x[i] = emb[static_cast<size_t>(toks[pos]) * H + i];
        for (int l = 0; l < L; ++l) {
            std::vector<double> h;
            cpu_rmsnorm(x, &cl[l].an, eps, h);
            auto qa = cpu_matvec(cl[l].qa, QL, H, h);
            std::vector<double> qa_n; cpu_rmsnorm(qa, &cl[l].qa_n, eps, qa_n);
            auto q = cpu_matvec(cl[l].qb, NH * K_DIM, QL, qa_n);
            auto kva = cpu_matvec(cl[l].kva, KVL + QK_ROPE, H, h);
            std::vector<double> ckv(kva.begin(), kva.begin() + KVL);
            std::vector<double> kpe(kva.begin() + KVL, kva.end());
            std::vector<double> ckv_n; cpu_rmsnorm(ckv, &cl[l].kva_n, eps, ckv_n);
            auto kvb = cpu_matvec(cl[l].kvb, NH * (QK_NOPE + V_HD), KVL, ckv_n);

            // Interleaved decoupled RoPE on q[..., QK_NOPE..K_DIM) and shared kpe[0..QK_ROPE)
            for (int j = 0; j < QK_ROPE / 2; ++j) {
                double ang = static_cast<double>(pos) * inv_f[j];
                double c = std::cos(ang), sn = std::sin(ang);
                double a = kpe[2 * j], b = kpe[2 * j + 1];
                kpe[2 * j] = a * c - b * sn; kpe[2 * j + 1] = b * c + a * sn;
                for (int hh = 0; hh < NH; ++hh) {
                    int base = hh * K_DIM + QK_NOPE;
                    double qa0 = q[base + 2 * j], qb0 = q[base + 2 * j + 1];
                    q[base + 2 * j]     = qa0 * c - qb0 * sn;
                    q[base + 2 * j + 1] = qb0 * c + qa0 * sn;
                }
            }
            std::vector<double> k_full(NH * K_DIM), v_full(NH * V_HD);
            for (int hh = 0; hh < NH; ++hh) {
                for (int d = 0; d < QK_NOPE; ++d) k_full[hh * K_DIM + d] = kvb[hh * (QK_NOPE + V_HD) + d];
                for (int d = 0; d < QK_ROPE; ++d) k_full[hh * K_DIM + QK_NOPE + d] = kpe[d];
                for (int d = 0; d < V_HD; ++d)    v_full[hh * V_HD + d] = kvb[hh * (QK_NOPE + V_HD) + QK_NOPE + d];
            }
            kc[l].push_back(k_full); vc[l].push_back(v_full);
            std::vector<double> ao(NH * V_HD, 0.0);
            const double scale = 1.0 / std::sqrt(static_cast<double>(K_DIM));
            for (int hh = 0; hh < NH; ++hh) {
                std::vector<double> scs(pos + 1);
                double mx = -1e30;
                for (size_t p = 0; p <= pos; ++p) {
                    double dot = 0.0;
                    for (int d = 0; d < K_DIM; ++d) dot += q[hh * K_DIM + d] * kc[l][p][hh * K_DIM + d];
                    scs[p] = dot * scale;
                    mx = std::max(mx, scs[p]);
                }
                double ls = 0.0;
                for (size_t p = 0; p <= pos; ++p) { scs[p] = std::exp(scs[p] - mx); ls += scs[p]; }
                for (size_t p = 0; p <= pos; ++p) {
                    double w = scs[p] / ls;
                    for (int d = 0; d < V_HD; ++d) ao[hh * V_HD + d] += w * vc[l][p][hh * V_HD + d];
                }
            }
            auto op = cpu_matvec(cl[l].o, H, NH * V_HD, ao);
            for (int i = 0; i < H; ++i) x[i] += op[i];
            cpu_rmsnorm(x, &cl[l].fn, eps, h);
            if (l == 0) {
                auto fg = cpu_matvec(cl[l].fg, FF, H, h);
                auto fu = cpu_matvec(cl[l].fu, FF, H, h);
                std::vector<double> fm(FF);
                for (int i = 0; i < FF; ++i) fm[i] = (fg[i] / (1.0 + std::exp(-fg[i]))) * fu[i];
                auto fd = cpu_matvec(cl[l].fd, H, FF, fm);
                for (int i = 0; i < H; ++i) x[i] += fd[i];
            } else {
                // DeepSeek-V3 sigmoid + e_score_correction_bias + group top-k + shared_experts
                auto rl = cpu_matvec(cl[l].rt, NE, H, h);
                std::vector<double> sig(NE), sel(NE);
                for (int e = 0; e < NE; ++e) {
                    sig[e] = 1.0 / (1.0 + std::exp(-rl[e]));
                    sel[e] = sig[e] + static_cast<double>(cl[l].rbias[e]);
                }
                const int gsz = NE / NGRP; // 2
                std::vector<std::pair<double, int>> gs(NGRP);
                for (int g = 0; g < NGRP; ++g) {
                    std::vector<double> gv;
                    for (int j = 0; j < gsz; ++j) gv.push_back(sel[g * gsz + j]);
                    std::sort(gv.begin(), gv.end(), std::greater<double>());
                    double top2 = gv[0] + (gv.size() > 1 ? gv[1] : 0.0);
                    gs[g] = {top2, g};
                }
                std::sort(gs.begin(), gs.end(), [](auto a, auto b){ return a.first > b.first; });
                std::vector<bool> gkeep(NGRP, false);
                for (int k = 0; k < TOPK_GRP; ++k) gkeep[gs[k].second] = true;
                std::vector<std::pair<double, int>> cands;
                for (int e = 0; e < NE; ++e) cands.push_back({gkeep[e / gsz] ? sel[e] : -1e30, e});
                std::sort(cands.begin(), cands.end(), [](auto a, auto b){ return a.first > b.first; });
                double wsum = 0.0;
                for (int k = 0; k < TOPK; ++k) wsum += sig[cands[k].second];
                std::vector<double> my(H, 0.0);
                for (int k = 0; k < TOPK; ++k) {
                    int e = cands[k].second;
                    double w = (sig[e] / std::max(wsum, 1e-20)) * rscale;
                    auto fg = cpu_matvec(cl[l].eg[e], FF_EXP, H, h);
                    auto fu = cpu_matvec(cl[l].eu[e], FF_EXP, H, h);
                    std::vector<double> fm(FF_EXP);
                    for (int i = 0; i < FF_EXP; ++i) fm[i] = (fg[i] / (1.0 + std::exp(-fg[i]))) * fu[i];
                    auto fd = cpu_matvec(cl[l].ed[e], H, FF_EXP, fm);
                    for (int i = 0; i < H; ++i) my[i] += w * fd[i];
                }
                auto sg = cpu_matvec(cl[l].shg, FF_EXP, H, h);
                auto su = cpu_matvec(cl[l].shu, FF_EXP, H, h);
                std::vector<double> sm(FF_EXP);
                for (int i = 0; i < FF_EXP; ++i) sm[i] = (sg[i] / (1.0 + std::exp(-sg[i]))) * su[i];
                auto sd = cpu_matvec(cl[l].shd, H, FF_EXP, sm);
                for (int i = 0; i < H; ++i) x[i] += my[i] + sd[i];
            }
        }
        if (pos + 1 == toks.size()) {
            std::vector<double> hn;
            cpu_rmsnorm(x, &out_nw, eps, hn);
            cpu_logits = cpu_matvec(lmh, V, H, hn);
        }
    }
    int cpu_am = static_cast<int>(std::max_element(cpu_logits.begin(), cpu_logits.end()) - cpu_logits.begin());

    UniversalLLM m(ctx, dir, 512, true, 16);
    int am_pf = -1;
    const float* lg_pf = m.forward(toks.data(), static_cast<int>(toks.size()), &am_pf);
    std::vector<float> v_pf(lg_pf, lg_pf + V);
    m.reset();
    int am_m1 = -1;
    const float* lg_m1 = nullptr;
    for (int t : toks) lg_m1 = m.forward(&t, 1, &am_m1);
    std::vector<float> v_m1(lg_m1, lg_m1 + V);

    double err_cpu = rel_l_inf(v_m1, cpu_logits);
    double err_pf  = rel_l_inf_f(v_pf, v_m1);
    require(am_m1 == cpu_am && am_pf == cpu_am && err_cpu < 3e-3 && err_pf < 2e-3,
            "DeepSeek-V3 MLA GPU vs CPU err=" + std::to_string(err_cpu) + " pf=" + std::to_string(err_pf));
    std::fprintf(stderr, "  [PASS] DeepSeek-V3 (MLA decoupled RoPE + Sigmoid Group-Limited MoE + 2D HF pack): CPU rel=%.5f, PF/M1=%.5f (am=%d)\n",
                 err_cpu, err_pf, am_m1);
}

// =================================================================================================
// Suite E: GLM-4-MoE (Partial RoPE 0.5 + Post-Norms + Sigmoid MoE) + MLX SSD MoE Streaming Bit-Parity
// =================================================================================================
static void test_suite_e_glm4_moe_ssd(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_universal_llm] === Suite E: GLM-4-MoE (Partial RoPE 0.5 + Post-Norms + MLX SSD MoE) ===\n");
    const std::string dir = tmp + "/glm4_moe_mlx4";
    std::filesystem::create_directories(dir);
    const int L = 2, H = 128, FF_EXP = 128, V = 128, NH = 4, NKV = 2, HD = 64, NE = 8, TOPK = 2;

    {
        std::ofstream cf(dir + "/config.json");
        cf << "{\n"
           << "  \"model_type\": \"glm4_moe\",\n"
           << "  \"hidden_size\": " << H << ", \"moe_intermediate_size\": " << FF_EXP << ",\n"
           << "  \"num_hidden_layers\": " << L << ", \"vocab_size\": " << V << ",\n"
           << "  \"num_attention_heads\": " << NH << ", \"num_key_value_heads\": " << NKV << ", \"head_dim\": " << HD << ",\n"
           << "  \"partial_rotary_factor\": 0.5, \"rope_theta\": 1000000.0, \"rms_norm_eps\": 1e-5,\n"
           << "  \"n_routed_experts\": " << NE << ", \"num_experts_per_tok\": " << TOPK << ",\n"
           << "  \"scoring_func\": \"sigmoid\", \"norm_topk_prob\": true,\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }

    StWriter st;
    uint64_t s = 0x5500ull;
    st.add_mlx_2d("model.embed_tokens", V, H, 4u, 64u, false, s++, 0.1f);
    st.add_mlx_2d("lm_head", V, H, 4u, 64u, false, s++, 0.08f);
    st.add_bf16("model.norm.weight", {H}, std::vector<float>(H, 1.0f));
    for (int l = 0; l < L; ++l) {
        std::string lp = "model.layers." + std::to_string(l) + ".";
        st.add_bf16(lp + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        st.add_bf16(lp + "post_self_attn_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        st.add_bf16(lp + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        st.add_bf16(lp + "post_mlp_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        st.add_mlx_2d(lp + "self_attn.q_proj", NH * HD, H, 4u, 64u, false, s++, 0.05f);
        st.add_mlx_2d(lp + "self_attn.k_proj", NKV * HD, H, 4u, 64u, false, s++, 0.05f);
        st.add_mlx_2d(lp + "self_attn.v_proj", NKV * HD, H, 4u, 64u, false, s++, 0.05f);
        st.add_mlx_2d(lp + "self_attn.o_proj", H, NH * HD, 4u, 64u, false, s++, 0.05f);
        st.add_bf16(lp + "mlp.gate.weight", {NE, H}, rand_vec(NE * H, s++, 0.08f));
        st.add_bf16(lp + "mlp.gate.e_score_correction_bias", {NE}, rand_vec(NE, s++, 0.1f));
        st.add_mlx_3d(lp + "mlp.switch_mlp.gate_proj", NE, FF_EXP, H, 4u, 64u, false, s++, 0.05f);
        st.add_mlx_3d(lp + "mlp.switch_mlp.up_proj",   NE, FF_EXP, H, 4u, 64u, false, s++, 0.05f);
        st.add_mlx_3d(lp + "mlp.switch_mlp.down_proj", NE, H, FF_EXP, 4u, 64u, false, s++, 0.05f);
    }
    st.write(dir + "/model.safetensors");

    const std::vector<int> toks = {1, 8, 19, 34, 55, 7, 12, 90, 22, 41, 63, 14, 28, 76, 5, 39};

    ::setenv("RAWMETAL_EXPERT_CACHE_GB", "0", 1);
    UniversalLLM m_res(ctx, dir, 512, true, 16);
    require(!m_res.ssd_streaming_active(), "GLM4 resident should not stream");
    int am_res = -1;
    const float* lg_res = m_res.forward(toks.data(), static_cast<int>(toks.size()), &am_res);
    std::vector<float> v_res(lg_res, lg_res + V);

    m_res.reset();
    int am_m1 = -1;
    const float* lg_m1 = nullptr;
    for (int t : toks) lg_m1 = m_res.forward(&t, 1, &am_m1);
    double rel_pf = rel_l_inf_f(v_res, std::vector<float>(lg_m1, lg_m1 + V));
    require(am_res == am_m1 && rel_pf < 3e-3, "GLM4-MoE PF vs M1 rel=" + std::to_string(rel_pf));

    // Forced MLX SSD MoE Streaming Arena -> MUST match resident mmap!
    ::setenv("RAWMETAL_EXPERT_CACHE_GB", "0.0001", 1);
    UniversalLLM m_ssd(ctx, dir, 512, true, 16);
    ::unsetenv("RAWMETAL_EXPERT_CACHE_GB");
    require(m_ssd.ssd_streaming_active(), "GLM4-MoE SSD mode should engage SsdMoeArena");
    int am_ssd = -1;
    const float* lg_ssd = m_ssd.forward(toks.data(), static_cast<int>(toks.size()), &am_ssd);
    std::vector<float> v_ssd(lg_ssd, lg_ssd + V);
    double err_ssd = rel_l_inf_f(v_ssd, v_res);
    require(am_ssd == am_res && err_ssd < 1e-4, "GLM4-MoE MLX SSD vs Resident err=" + std::to_string(err_ssd));
    std::fprintf(stderr, "  [PASS] GLM-4-MoE (Partial RoPE 0.5 + Post-Norms + Sigmoid): PF/M1=%.5f, MLX SSD-MoE vs Resident=%.6f (hits=%llu misses=%llu)\n",
                 rel_pf, err_ssd, (unsigned long long)m_ssd.ssd_hits(), (unsigned long long)m_ssd.ssd_misses());
}

// =================================================================================================
// Suite F: FlashAttention MMA Prefill (64/128/MLA-192x128/256, FP16+Q8_0, SWA, Softcap),
//          Split-K FlashDecoding (seq=512, M=1 & M=4), 2-Stage Batched Argmax,
//          Q4_K/Q5_K Flat Dequant + g4_sg_gemm + Superblock-Hoisted g4_m4_moe Parity
// =================================================================================================
static void test_suite_f_blocks_fa_splitk_and_q4k(MetalContext& ctx) {
    std::fprintf(stderr, "[test_universal_llm] === Suite F: FlashAttention MMA + Split-K Decode + Batched Argmax + Q4_K/Q5_K MoE ===\n");
    LinearOps lin(ctx);
    lin.init(true);
    ModelBlocks blk(ctx, lin);
    blk.init();

    // 1. Test all 4 FlashAttention MMA templates (64x64, 128x128, 192x128 MLA, 256x256) + Split-K Decode (seq=512)!
    struct AttnCase {
        const char* label;
        uint32_t dk, dv, nh, nkv, pos0, n_tok, kv_cap, swa_win, kv_bits;
        float softcap;
    };
    const AttnCase cases[] = {
        {"FA-64x64 FP16 causal",          64u,  64u,  4u, 2u,   0u, 48u, 128u,  0u, 16u,  0.0f},
        {"FA-64x64 Q8_0 softcap+pos0",    64u,  64u,  4u, 2u,  32u, 40u, 128u,  0u,  8u, 30.0f},
        {"FA-128x128 FP16 SWA+ring",     128u, 128u,  8u, 2u,  60u, 64u,  80u, 24u, 16u,  0.0f},
        {"FA-128x128 Q8_0 causal",       128u, 128u,  8u, 2u,   0u, 64u, 128u,  0u,  8u,  0.0f},
        {"FA-192x128 MLA FP16",          192u, 128u,  4u, 4u,   0u, 48u, 128u,  0u, 16u,  0.0f},
        {"FA-192x128 MLA Q8_0",          192u, 128u,  4u, 4u,  16u, 48u, 128u,  0u,  8u,  0.0f},
        {"FA-256x256 FP16 softcap",      256u, 256u,  4u, 2u,   0u, 48u, 128u,  0u, 16u, 50.0f},
        {"FA-256x256 Q8_0",              256u, 256u,  4u, 2u,   0u, 40u, 128u,  0u,  8u,  0.0f},
        {"SplitK-128 FP16 M=1 seq=512",  128u, 128u,  8u, 2u, 511u,  1u, 600u,  0u, 16u,  0.0f},
        {"SplitK-128 Q8_0 M=4 seq=512",  128u, 128u,  8u, 2u, 508u,  4u, 600u,  0u,  8u, 30.0f},
        {"SplitK-192x128 MLA M=4 s=512", 192u, 128u,  4u, 4u, 508u,  4u, 600u,  0u, 16u,  0.0f},
        {"SplitK-128 SWA W=300 ring",    128u, 128u,  4u, 2u, 450u,  4u, 384u, 300u, 16u, 0.0f},
    };

    uint64_t seed = 0xF100ull;
    for (const auto& c : cases) {
        const uint32_t total_kv = c.pos0 + c.n_tok;
        const uint32_t gqa = c.nh / c.nkv;
        auto q_h = rand_vec(static_cast<size_t>(c.n_tok) * c.nh * c.dk, seed++, 0.6f);
        auto k_raw = rand_vec(static_cast<size_t>(c.kv_cap) * c.nkv * c.dk, seed++, 0.6f);
        auto v_raw = rand_vec(static_cast<size_t>(c.kv_cap) * c.nkv * c.dv, seed++, 0.6f);

        std::vector<float> k_deq(k_raw.size()), v_deq(v_raw.size());
        id b_k = nil, b_v = nil, b_ksc = nil, b_vsc = nil;
        if (c.kv_bits == 16u) {
            std::vector<uint16_t> kh(k_raw.size()), vh(v_raw.size());
            for (size_t i = 0; i < k_raw.size(); ++i) { kh[i] = f32_to_f16(k_raw[i]); k_deq[i] = f16_to_f32(kh[i]); }
            for (size_t i = 0; i < v_raw.size(); ++i) { vh[i] = f32_to_f16(v_raw[i]); v_deq[i] = f16_to_f32(vh[i]); }
            b_k = ctx.alloc_shared_copy(kh.data(), kh.size() * 2u);
            b_v = ctx.alloc_shared_copy(vh.data(), vh.size() * 2u);
        } else {
            const uint32_t knb = c.dk / 32u, vnb = c.dv / 32u;
            std::vector<int8_t> kq(k_raw.size()), vq(v_raw.size());
            std::vector<uint16_t> ksc(static_cast<size_t>(c.kv_cap) * c.nkv * knb);
            std::vector<uint16_t> vsc(static_cast<size_t>(c.kv_cap) * c.nkv * vnb);
            auto q8_pack = [](const std::vector<float>& src, std::vector<int8_t>& dst,
                              std::vector<uint16_t>& sc, std::vector<float>& deq) {
                const size_t nblk = src.size() / 32u;
                for (size_t b = 0; b < nblk; ++b) {
                    float am = 0.0f;
                    for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(src[b * 32u + j]));
                    uint16_t dh = f32_to_f16(am / 127.0f);
                    float d = f16_to_f32(dh);
                    sc[b] = dh;
                    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        int q = std::clamp(static_cast<int>(std::lrintf(src[b * 32u + j] * inv)), -127, 127);
                        dst[b * 32u + j] = static_cast<int8_t>(q);
                        deq[b * 32u + j] = static_cast<float>(q) * d;
                    }
                }
            };
            q8_pack(k_raw, kq, ksc, k_deq);
            q8_pack(v_raw, vq, vsc, v_deq);
            b_k   = ctx.alloc_shared_copy(kq.data(),  kq.size());
            b_v   = ctx.alloc_shared_copy(vq.data(),  vq.size());
            b_ksc = ctx.alloc_shared_copy(ksc.data(), ksc.size() * 2u);
            b_vsc = ctx.alloc_shared_copy(vsc.data(), vsc.size() * 2u);
        }

        id b_q   = ctx.alloc_shared_copy(q_h.data(), q_h.size() * 4u);
        id b_out = ctx.alloc_shared(static_cast<size_t>(c.n_tok) * c.nh * c.dv * 4u);

        BlockAttnConfig ac{};
        ac.n_head = c.nh;
        ac.n_head_kv = c.nkv;
        ac.head_dim = c.dk;
        ac.v_head_dim = c.dv;
        ac.kv_cap = c.kv_cap;
        ac.swa_win = c.swa_win;
        ac.kv_bits = c.kv_bits;
        ac.scale = 1.0f / std::sqrt(static_cast<float>(c.dk));
        ac.softcap = c.softcap;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            // Exercise concurrent encoder for Split-K decode path as well!
            id<MTLComputeCommandEncoder> enc = (c.n_tok <= 8u)
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
            blk.encode_attn_causal(enc, b_q, b_k, b_v, b_ksc, b_vsc, b_out, c.n_tok, c.pos0, ac);
            [enc endEncoding];
            ctx.commit_and_wait(cb, "t_blk_fa");
        }

        // Exact FP64 CPU reference
        const float* gpu = static_cast<const float*>([(id<MTLBuffer>)b_out contents]);
        double max_err = 0.0, max_mag = 1e-6;
        for (uint32_t t = 0; t < c.n_tok; ++t) {
            const uint32_t pos_t = c.pos0 + t;
            const uint32_t p_start = (c.swa_win > 0u && pos_t + 1u > c.swa_win) ? (pos_t + 1u - c.swa_win) : 0u;
            for (uint32_t h = 0; h < c.nh; ++h) {
                const uint32_t kvh = h / gqa;
                const float* qp = q_h.data() + (static_cast<size_t>(t) * c.nh + h) * c.dk;
                std::vector<double> sc(pos_t - p_start + 1u);
                double mx = -1e30;
                for (uint32_t p = p_start; p <= pos_t; ++p) {
                    const uint32_t slot = p % c.kv_cap;
                    const float* kp = k_deq.data() + (static_cast<size_t>(slot) * c.nkv + kvh) * c.dk;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < c.dk; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                    double s = dot * static_cast<double>(ac.scale);
                    if (c.softcap > 0.0f) s = static_cast<double>(c.softcap) * std::tanh(s / static_cast<double>(c.softcap));
                    sc[p - p_start] = s;
                    mx = std::max(mx, s);
                }
                double ls = 0.0;
                for (double& s : sc) { s = std::exp(s - mx); ls += s; }
                const float* gp = gpu + (static_cast<size_t>(t) * c.nh + h) * c.dv;
                for (uint32_t d = 0; d < c.dv; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = p_start; p <= pos_t; ++p) {
                        const uint32_t slot = p % c.kv_cap;
                        acc += (sc[p - p_start] / ls) *
                               static_cast<double>(v_deq[(static_cast<size_t>(slot) * c.nkv + kvh) * c.dv + d]);
                    }
                    max_err = std::max(max_err, std::fabs(static_cast<double>(gp[d]) - acc));
                    max_mag = std::max(max_mag, std::fabs(acc));
                }
            }
        }
        (void)total_kv;
        const double rel = max_err / max_mag;
        const double tol = (c.n_tok >= 16u) ? 4e-3 : 5e-4;
        require(rel < tol, std::string(c.label) + " rel=" + std::to_string(rel));
    }
    std::fprintf(stderr, "  [PASS] All 12 FlashAttention MMA (64/128/192x128/256, FP16+Q8_0, SWA, Softcap) & Split-K Decode cases vs CPU FP64!\n");

    // 2. Test 2-Stage Parallel Batched Argmax (vocab=16384, B=6, with exact lowest-index tie-breaking!)
    {
        const uint32_t V = 16384u, B = 6u;
        auto lg = rand_vec(static_cast<size_t>(B) * V, seed++, 2.0f);
        std::vector<int> exp_ids(B);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t win = 137u + b * 2731u;
            lg[static_cast<size_t>(b) * V + win] = 99.5f;
            if (win + 500u < V) lg[static_cast<size_t>(b) * V + win + 500u] = 99.5f; // exact tie -> lower index must win!
            exp_ids[b] = static_cast<int>(win);
        }
        id b_lg = ctx.alloc_shared_copy(lg.data(), lg.size() * 4u);
        id b_am = ctx.alloc_shared(B * 4u);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            blk.encode_argmax_batch(enc, b_lg, 0, b_am, V, B);
            [enc endEncoding];
            ctx.commit_and_wait(cb, "t_blk_am_batch");
        }
        const int32_t* got = static_cast<const int32_t*>([(id<MTLBuffer>)b_am contents]);
        for (uint32_t b = 0; b < B; ++b) {
            require(got[b] == exp_ids[b], "Batched argmax b=" + std::to_string(b) +
                    " got=" + std::to_string(got[b]) + " exp=" + std::to_string(exp_ids[b]));
        }
        std::fprintf(stderr, "  [PASS] 2-Stage Parallel Batched Argmax (V=16384, B=6, concurrent + exact tie-break)!\n");
    }

    // 3. Test Q4_K / Q5_K flat dequant + g4_sg_gemm (M=32) + MPP (M=128) + superblock-hoisted g4_m4_moe_gu/dn!
    {
        const uint32_t NE = 4u, TOPK = 2u, H = 512u, FF = 256u;
        const GgmlType ktypes[2] = {GgmlType::Q4_K, GgmlType::Q5_K};
        const uint32_t blkb[2]   = {144u, 176u};
        for (int ti = 0; ti < 2; ++ti) {
            const GgmlType gt = ktypes[ti];
            const uint32_t bb = blkb[ti];
            auto make_rand_k = [&](uint32_t rows, uint32_t cols, uint64_t sd, std::vector<float>& deq) -> LinearWeight {
                const uint32_t nsb_row = cols / 256u;
                std::vector<uint8_t> raw(static_cast<size_t>(rows) * nsb_row * bb);
                std::mt19937 rng(static_cast<uint32_t>(sd));
                std::uniform_int_distribution<int> byte_d(0, 255);
                std::uniform_real_distribution<float> sc_d(0.005f, 0.04f);
                for (size_t b = 0; b < static_cast<size_t>(rows) * nsb_row; ++b) {
                    uint8_t* p = raw.data() + b * bb;
                    uint16_t d = f32_to_f16(sc_d(rng)), dm = f32_to_f16(sc_d(rng) * 0.5f);
                    std::memcpy(p, &d, 2); std::memcpy(p + 2, &dm, 2);
                    for (uint32_t i = 4; i < bb; ++i) p[i] = static_cast<uint8_t>(byte_d(rng));
                }
                LinearWeight lw{};
                lw.buf       = ctx.alloc_shared_copy(raw.data(), raw.size());
                lw.bytes     = raw.size();
                lw.rows      = rows;
                lw.cols      = cols;
                lw.row_bytes = nsb_row * bb;
                lw.type      = static_cast<uint32_t>(gt);
                deq.resize(static_cast<size_t>(rows) * cols);
                for (uint32_t r = 0; r < rows; ++r) dequantize_linear_row(lw, r, deq.data() + static_cast<size_t>(r) * cols);
                return lw;
            };

            // 3a. Dense Q4_K/Q5_K across M={1, 4, 32 (g4_sg_gemm), 128 (flat dq + MPP)}!
            std::vector<float> wd_deq;
            LinearWeight lw = make_rand_k(FF, H, seed++, wd_deq);
            auto xh = rand_vec(128u * H, seed++, 0.3f);
            id bx = ctx.alloc_shared_copy(xh.data(), xh.size() * 4u);
            id by = ctx.alloc_shared(128u * FF * 4u);
            lin.ensure_scratch(static_cast<size_t>(FF) * H, 128u * H);
            for (uint32_t M : {1u, 4u, 32u, 128u}) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    lin.encode_linear(enc, lw, bx, 0, by, 0, M);
                    [enc endEncoding];
                    ctx.commit_and_wait(cb, "t_k_lin");
                }
                const float* yg = static_cast<const float*>([(id<MTLBuffer>)by contents]);
                double me = 0.0, mm = 1e-6;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t r = 0; r < FF; ++r) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < H; ++k) s += static_cast<double>(xh[m * H + k]) * wd_deq[r * H + k];
                        me = std::max(me, std::fabs(static_cast<double>(yg[m * FF + r]) - s));
                        mm = std::max(mm, std::fabs(s));
                    }
                }
                require(me / mm < 5e-3, std::string(ggml_type_name(lw.type)) + " M=" + std::to_string(M) +
                        " rel=" + std::to_string(me / mm));
            }

            // 3b. Grouped MoE superblock-hoisted g4_m4_moe_gu/dn (M=40, H=512, FF=256)!
            std::vector<float> eg_d, eu_d, ed_d;
            LinearWeight wg = make_rand_k(NE * FF, H, seed++, eg_d);
            LinearWeight wu = make_rand_k(NE * FF, H, seed++, eu_d);
            LinearWeight wd = make_rand_k(NE * H, FF, seed++, ed_d);
            wg.n_experts = NE; wg.rows = FF; wg.exp_stride = static_cast<uint64_t>(FF) * wg.row_bytes;
            wu.n_experts = NE; wu.rows = FF; wu.exp_stride = static_cast<uint64_t>(FF) * wu.row_bytes;
            wd.n_experts = NE; wd.rows = H;  wd.exp_stride = static_cast<uint64_t>(H)  * wd.row_bytes;

            const uint32_t M = 40u;
            auto mx = rand_vec(M * H, seed++, 0.25f);
            std::vector<int32_t> rids(M * TOPK);
            for (uint32_t t = 0; t < M; ++t) { rids[t * 2u] = int(t % NE); rids[t * 2u + 1u] = int((t + 1u) % NE); }
            id b_mx   = ctx.alloc_shared_copy(mx.data(), mx.size() * 4u);
            id b_mxh  = ctx.alloc_private(M * H * 2u);
            id b_rids = ctx.alloc_shared_copy(rids.data(), rids.size() * 4u);
            id b_plan = ctx.alloc_private(90120u * 4u);
            id b_mh   = ctx.alloc_private(M * TOPK * FF * 4u);
            id b_mye  = ctx.alloc_shared(M * TOPK * H * 4u);

            const bool m4 = lin.use_m4_moe(M, wg);
            const uint32_t tm = m4 ? 64u : 0u;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                blk.encode_moe_plan_build(enc, b_rids, b_plan, M, TOPK, NE,
                                          m4 ? ((FF + 31u) / 32u) : ((FF + 15u) / 16u),
                                          m4 ? ((H + 63u) / 64u)  : ((H + 31u) / 32u), tm);
                lin.encode_act_f16(enc, b_mx, 0, b_mxh, 0, M * H);
                lin.encode_moe_gu(enc, wg, wu, true, b_mx, 0, b_mxh, 0, b_mh, 0, b_plan, M, TOPK, NE, true, tm);
                lin.encode_moe_dn(enc, wd, b_mh, 0, b_mye, 0, b_plan, M, TOPK, NE, tm);
                [enc endEncoding];
                ctx.commit_and_wait(cb, "t_k_moe");
            }
            const float* ye = static_cast<const float*>([(id<MTLBuffer>)b_mye contents]);
            double me = 0.0, mm = 1e-6;
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t k = 0; k < TOPK; ++k) {
                    const uint32_t e = static_cast<uint32_t>(rids[t * TOPK + k]);
                    std::vector<double> hv(FF);
                    for (uint32_t r = 0; r < FF; ++r) {
                        double g = 0.0, u = 0.0;
                        const size_t ro = (static_cast<size_t>(e) * FF + r) * H;
                        for (uint32_t c = 0; c < H; ++c) {
                            g += static_cast<double>(mx[t * H + c]) * eg_d[ro + c];
                            u += static_cast<double>(mx[t * H + c]) * eu_d[ro + c];
                        }
                        hv[r] = (g / (1.0 + std::exp(-g))) * u;
                    }
                    for (uint32_t r = 0; r < H; ++r) {
                        double s = 0.0;
                        const size_t ro = (static_cast<size_t>(e) * H + r) * FF;
                        for (uint32_t c = 0; c < FF; ++c) s += hv[c] * ed_d[ro + c];
                        const float gv = ye[(t * TOPK + k) * H + r];
                        me = std::max(me, std::fabs(static_cast<double>(gv) - s));
                        mm = std::max(mm, std::fabs(s));
                    }
                }
            }
            require(me / mm < 5e-3, std::string("MoE ") + ggml_type_name(wg.type) + " rel=" + std::to_string(me / mm));
        }
        std::fprintf(stderr, "  [PASS] Q4_K & Q5_K flat dequant + g4_sg_gemm + MPP + superblock-hoisted g4_m4_moe_gu/dn vs CPU FP64!\n");
    }

    // 4. Test ALL 13 remaining GGML formats (Q4_1, Q5_0, Q5_1, Q2_0, Q2_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S)
    //    across BOTH Dense M={1,4,32,128} AND Grouped MoE M={1,4,40} (fnx_g4_moe_*1, fnx_g4_moe_*, g4_m4_moe_*) vs CPU FP64!
    {
        struct FmtSpec { GgmlType gt; uint32_t qk; uint32_t bb; int d_off; int dm_off; };
        const FmtSpec specs[] = {
            {GgmlType::Q4_1,    32u,  20u,  0,  2},
            {GgmlType::Q5_0,    32u,  22u,  0, -1},
            {GgmlType::Q5_1,    32u,  24u,  0,  2},
            {GgmlType::Q2_0,    64u,  18u,  0, -1},
            {GgmlType::Q2_K,   256u,  84u, 80, 82},
            {GgmlType::Q3_K,   256u, 110u,108, -1},
            {GgmlType::IQ4_NL,  32u,  18u,  0, -1},
            {GgmlType::IQ4_XS, 256u, 136u,  0, -1},
            {GgmlType::IQ3_S,  256u, 110u,  0, -1},
            {GgmlType::IQ3_XXS,256u,  98u,  0, -1},
            {GgmlType::IQ2_XXS,256u,  66u,  0, -1},
            {GgmlType::IQ2_XS, 256u,  74u,  0, -1},
            {GgmlType::IQ2_S,  256u,  82u,  0, -1},
        };
        const uint32_t NE = 4u, TOPK = 2u, H = 256u, FF = 256u;
        auto xh = rand_vec(128u * H, seed++, 0.25f);
        id bx = ctx.alloc_shared_copy(xh.data(), xh.size() * 4u);
        id by = ctx.alloc_shared(128u * FF * 4u);
        lin.ensure_scratch(static_cast<size_t>(FF) * H, 128u * H);

        for (const auto& sp : specs) {
            auto make_rand_ggml = [&](uint32_t rows, uint32_t cols, uint64_t sd, std::vector<float>& deq) -> LinearWeight {
                const uint32_t nb_row = cols / sp.qk;
                std::vector<uint8_t> raw(static_cast<size_t>(rows) * nb_row * sp.bb);
                std::mt19937 rng(static_cast<uint32_t>(sd));
                std::uniform_int_distribution<int> byte_d(0, 255);
                std::uniform_real_distribution<float> sc_d(0.005f, 0.03f);
                for (size_t b = 0; b < static_cast<size_t>(rows) * nb_row; ++b) {
                    uint8_t* p = raw.data() + b * sp.bb;
                    for (uint32_t i = 0; i < sp.bb; ++i) p[i] = static_cast<uint8_t>(byte_d(rng));
                    uint16_t d = f32_to_f16(sc_d(rng));
                    std::memcpy(p + sp.d_off, &d, 2);
                    if (sp.dm_off >= 0) {
                        uint16_t dm = f32_to_f16(sc_d(rng) * 0.5f);
                        std::memcpy(p + sp.dm_off, &dm, 2);
                    }
                }
                LinearWeight lw{};
                lw.buf       = ctx.alloc_shared_copy(raw.data(), raw.size());
                lw.bytes     = raw.size();
                lw.rows      = rows;
                lw.cols      = cols;
                lw.row_bytes = nb_row * sp.bb;
                lw.type      = static_cast<uint32_t>(sp.gt);
                deq.resize(static_cast<size_t>(rows) * cols);
                for (uint32_t r = 0; r < rows; ++r) dequantize_linear_row(lw, r, deq.data() + static_cast<size_t>(r) * cols);
                return lw;
            };

            // 4a. Dense M={1, 4, 32, 128}
            std::vector<float> wd_deq;
            LinearWeight lw = make_rand_ggml(FF, H, seed++, wd_deq);
            for (uint32_t M : {1u, 4u, 32u, 128u}) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    lin.encode_linear(enc, lw, bx, 0, by, 0, M);
                    [enc endEncoding];
                    ctx.commit_and_wait(cb, "t_all_ggml_lin");
                }
                const float* yg = static_cast<const float*>([(id<MTLBuffer>)by contents]);
                double me = 0.0, mm = 1e-6;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t r = 0; r < FF; ++r) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < H; ++k) s += static_cast<double>(xh[m * H + k]) * wd_deq[r * H + k];
                        me = std::max(me, std::fabs(static_cast<double>(yg[m * FF + r]) - s));
                        mm = std::max(mm, std::fabs(s));
                    }
                }
                require(me / mm < 6e-3, std::string("Dense ") + ggml_type_name(lw.type) +
                        " M=" + std::to_string(M) + " rel=" + std::to_string(me / mm));
            }

            // 4b. MoE M={1 (fnx_g4_moe_*1), 4 (fnx_g4_moe_*), 40 (g4_m4_moe_* / fnx_g4_moe_*)}!
            std::vector<float> eg_d, eu_d, ed_d;
            LinearWeight wg = make_rand_ggml(NE * FF, H, seed++, eg_d);
            LinearWeight wu = make_rand_ggml(NE * FF, H, seed++, eu_d);
            LinearWeight wd = make_rand_ggml(NE * H, FF, seed++, ed_d);
            wg.n_experts = NE; wg.rows = FF; wg.exp_stride = static_cast<uint64_t>(FF) * wg.row_bytes;
            wu.n_experts = NE; wu.rows = FF; wu.exp_stride = static_cast<uint64_t>(FF) * wu.row_bytes;
            wd.n_experts = NE; wd.rows = H;  wd.exp_stride = static_cast<uint64_t>(H)  * wd.row_bytes;

            for (uint32_t M : {1u, 4u, 40u}) {
                auto mx = rand_vec(M * H, seed++, 0.2f);
                std::vector<int32_t> rids(M * TOPK);
                for (uint32_t t = 0; t < M; ++t) { rids[t * 2u] = int(t % NE); rids[t * 2u + 1u] = int((t + 1u) % NE); }
                id b_mx   = ctx.alloc_shared_copy(mx.data(), mx.size() * 4u);
                id b_mxh  = ctx.alloc_private(M * H * 2u);
                id b_rids = ctx.alloc_shared_copy(rids.data(), rids.size() * 4u);
                id b_plan = ctx.alloc_shared(90120u * 4u);
                id b_mh   = ctx.alloc_private(M * TOPK * FF * 4u);
                id b_mye  = ctx.alloc_shared(M * TOPK * H * 4u);

                const bool m4 = lin.use_m4_moe(M, wg);
                const uint32_t tm = m4 ? 64u : 0u;
                const uint32_t gx_gu = m4 ? ((FF + 31u) / 32u) : ((FF + 15u) / 16u);
                const uint32_t gx_dn = m4 ? ((H + 63u) / 64u)  : ((H + 31u) / 32u);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    blk.encode_moe_plan_build(enc, b_rids, b_plan, M, TOPK, NE, gx_gu, gx_dn, tm);
                    if (m4) lin.encode_act_f16(enc, b_mx, 0, b_mxh, 0, M * H);
                    lin.encode_moe_gu(enc, wg, wu, true, b_mx, 0, m4 ? b_mxh : nil, 0, b_mh, 0, b_plan, M, TOPK, NE, true, tm);
                    lin.encode_moe_dn(enc, wd, b_mh, 0, b_mye, 0, b_plan, M, TOPK, NE, tm);
                    [enc endEncoding];
                    ctx.commit_and_wait(cb, "t_all_ggml_moe");
                }
                const float* ye = static_cast<const float*>([(id<MTLBuffer>)b_mye contents]);
                double me = 0.0, mm = 1e-6;
                for (uint32_t t = 0; t < M; ++t) {
                    for (uint32_t k = 0; k < TOPK; ++k) {
                        const uint32_t e = static_cast<uint32_t>(rids[t * TOPK + k]);
                        std::vector<double> hv(FF);
                        for (uint32_t r = 0; r < FF; ++r) {
                            double g = 0.0, u = 0.0;
                            const size_t ro = (static_cast<size_t>(e) * FF + r) * H;
                            for (uint32_t c = 0; c < H; ++c) {
                                g += static_cast<double>(mx[t * H + c]) * eg_d[ro + c];
                                u += static_cast<double>(mx[t * H + c]) * eu_d[ro + c];
                            }
                            hv[r] = (g / (1.0 + std::exp(-g))) * u;
                        }
                        for (uint32_t r = 0; r < H; ++r) {
                            double s = 0.0;
                            const size_t ro = (static_cast<size_t>(e) * H + r) * FF;
                            for (uint32_t c = 0; c < FF; ++c) s += hv[c] * ed_d[ro + c];
                            const float gv = ye[(t * TOPK + k) * H + r];
                            me = std::max(me, std::fabs(static_cast<double>(gv) - s));
                            mm = std::max(mm, std::fabs(s));
                        }
                    }
                }
                require(me / mm < 6e-3, std::string("MoE ") + ggml_type_name(wg.type) +
                        " M=" + std::to_string(M) + " rel=" + std::to_string(me / mm));
            }
        }
        std::fprintf(stderr, "  [PASS] ALL 13 GGML formats (Q4_1/Q5_0/Q5_1/Q2_0/Q2_K/Q3_K/IQ*) Dense M={1,4,32,128} + MoE M={1,4,40} vs CPU FP64!\n");
    }

    // 5. Verify 1-pass Fused MLX Q4/Q8 Metal 4 GEMM (M=24,32), M_pad alignment (M=70->128),
    //    blk_post_norm_add_rmsnorm (FP32 & out_f16), and blk_attn_decode_splitk_gqa2_d256 vs CPU FP64!
    {
        const uint32_t N = 512u, K = 256u;
        const uint32_t M_cap = 128u;
        auto x_f32 = rand_vec(M_cap * K, seed++, 0.25f);
        id bx_f32 = ctx.alloc_shared_copy(x_f32.data(), x_f32.size() * 4u);
        id bx_f16 = ctx.alloc_private(M_cap * K * 2u);
        id by_f32 = ctx.alloc_shared(M_cap * N * 4u);
        id by_f16 = ctx.alloc_shared(M_cap * N * 2u);
        lin.ensure_scratch(static_cast<size_t>(N) * K, M_cap * K);

        for (uint32_t bits : {4u, 8u}) {
            auto w_src = rand_vec(static_cast<size_t>(N) * K, seed++, 0.15f);
            MlxPacked pk = quantize_mlx(w_src, N, K, bits, 64u, /*sb_f16=*/(bits == 8u));
            LinearWeight w{};
            w.buf          = ctx.alloc_shared_copy(pk.w.data(), pk.w.size() * 4u);
            w.scales_buf   = ctx.alloc_shared_copy(pk.s.data(), pk.s.size() * 2u);
            w.biases_buf   = ctx.alloc_shared_copy(pk.b.data(), pk.b.size() * 2u);
            w.bytes        = pk.w.size() * 4u;
            w.rows         = N;
            w.cols         = K;
            w.row_bytes    = pk.w_u32 * 4u;
            w.type         = 0x100u | bits;
            w.mlx_bits     = bits;
            w.mlx_group    = 64u;
            w.mlx_sb_f16   = (bits == 8u) ? 1u : 0u;
            w.sb_row_bytes = pk.n_grp * 2u;

            for (uint32_t M : {24u, 32u, 70u}) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    lin.encode_act_f16(enc, bx_f32, 0, bx_f16, 0, M * K);
                    lin.encode_linear(enc, w, bx_f32, 0, by_f32, 0, M, bx_f16, 0);
                    if (M >= 32u && lin.has_metal4()) {
                        const bool ok = lin.encode_linear_f16(enc, w, bx_f16, 0, by_f16, 0, M);
                        require(ok, "encode_linear_f16 failed on MLX Q4/Q8");
                    }
                    [enc endEncoding];
                    ctx.commit_and_wait(cb, "t_mlx_m4_gemm");
                }
                const float* yf = static_cast<const float*>([(id<MTLBuffer>)by_f32 contents]);
                const uint16_t* yh = static_cast<const uint16_t*>([(id<MTLBuffer>)by_f16 contents]);
                double me_f = 0.0, me_h = 0.0, mm = 1e-6;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t r = 0; r < N; ++r) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < K; ++k) s += static_cast<double>(x_f32[m * K + k]) * pk.deq[r * K + k];
                        me_f = std::max(me_f, std::fabs(static_cast<double>(yf[m * N + r]) - s));
                        if (M >= 32u && lin.has_metal4()) {
                            me_h = std::max(me_h, std::fabs(static_cast<double>(f16_to_f32(yh[m * N + r])) - s));
                        }
                        mm = std::max(mm, std::fabs(s));
                    }
                }
                require(me_f / mm < 5e-3, "MLX M4 FP32 rel=" + std::to_string(me_f / mm));
                if (M >= 32u && lin.has_metal4()) {
                    require(me_h / mm < 6e-3, "MLX M4 FP16 rel=" + std::to_string(me_h / mm));
                }
            }
        }

        // 5b. Fused blk_post_norm_add_rmsnorm (FP32 and direct out_f16!)
        const uint32_t Hn = 256u, Tn = 8u;
        const float eps_n = 1e-6f;
        auto x0 = rand_vec(Tn * Hn, seed++, 0.5f);
        auto dy = rand_vec(Tn * Hn, seed++, 0.4f);
        auto wp = rand_vec(Hn, seed++, 0.3f);
        auto wn = rand_vec(Hn, seed++, 0.3f);
        for (float& v : wp) v += 1.0f;
        for (float& v : wn) v += 1.0f;
        id b_x1 = ctx.alloc_shared_copy(x0.data(), x0.size() * 4u);
        id b_x2 = ctx.alloc_shared_copy(x0.data(), x0.size() * 4u);
        id b_dy = ctx.alloc_shared_copy(dy.data(), dy.size() * 4u);
        id b_wp = ctx.alloc_shared_copy(wp.data(), wp.size() * 4u);
        id b_wn = ctx.alloc_shared_copy(wn.data(), wn.size() * 4u);
        id b_yf = ctx.alloc_shared(Tn * Hn * 4u);
        id b_yh = ctx.alloc_shared(Tn * Hn * 2u);
        NormVec nwp{b_wp, 0, Hn}, nwn{b_wn, 0, Hn};
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            blk.encode_post_norm_add_rmsnorm(enc, b_x1, 0, b_dy, 0, nwp, nwn, b_yf, 0, Hn, Tn, eps_n, false, false, 1.0f, false);
            blk.encode_post_norm_add_rmsnorm(enc, b_x2, 0, b_dy, 0, nwp, nwn, b_yh, 0, Hn, Tn, eps_n, false, false, 1.0f, true);
            [enc endEncoding];
            ctx.commit_and_wait(cb, "t_post_norm_add_rmsnorm");
        }
        const float* x_out = static_cast<const float*>([(id<MTLBuffer>)b_x1 contents]);
        const float* y_f32 = static_cast<const float*>([(id<MTLBuffer>)b_yf contents]);
        const uint16_t* y_h16 = static_cast<const uint16_t*>([(id<MTLBuffer>)b_yh contents]);
        double me_x = 0.0, me_yf = 0.0, me_yh = 0.0;
        for (uint32_t t = 0; t < Tn; ++t) {
            std::vector<double> xd(x0.begin() + t * Hn, x0.begin() + (t + 1) * Hn);
            std::vector<double> dyd(dy.begin() + t * Hn, dy.begin() + (t + 1) * Hn);
            std::vector<double> pnorm, nnorm;
            cpu_rmsnorm(dyd, &wp, eps_n, pnorm);
            for (uint32_t i = 0; i < Hn; ++i) xd[i] += pnorm[i];
            cpu_rmsnorm(xd, &wn, eps_n, nnorm);
            for (uint32_t i = 0; i < Hn; ++i) {
                me_x  = std::max(me_x,  std::fabs(static_cast<double>(x_out[t * Hn + i]) - xd[i]));
                me_yf = std::max(me_yf, std::fabs(static_cast<double>(y_f32[t * Hn + i]) - nnorm[i]));
                me_yh = std::max(me_yh, std::fabs(static_cast<double>(f16_to_f32(y_h16[t * Hn + i])) - nnorm[i]));
            }
        }
        require(me_x < 1e-4 && me_yf < 1e-4 && me_yh < 5e-3,
                "post_norm_add_rmsnorm err x=" + std::to_string(me_x) + " yf=" + std::to_string(me_yf) + " yh=" + std::to_string(me_yh));

        // 5c. blk_attn_decode_splitk_gqa2_d256 (NH=4, NKV=2, D=256, seq=320, FP16 KV)
        const uint32_t NHg = 4u, NKVg = 2u, Dg = 256u, SEQg = 320u;
        auto qg = rand_vec(NHg * Dg, seed++, 0.3f);
        auto kg_f = rand_vec(SEQg * NKVg * Dg, seed++, 0.25f);
        auto vg_f = rand_vec(SEQg * NKVg * Dg, seed++, 0.25f);
        std::vector<uint16_t> kg_h(kg_f.size()), vg_h(vg_f.size());
        for (size_t i = 0; i < kg_f.size(); ++i) {
            kg_h[i] = f32_to_f16(kg_f[i]); kg_f[i] = f16_to_f32(kg_h[i]);
            vg_h[i] = f32_to_f16(vg_f[i]); vg_f[i] = f16_to_f32(vg_h[i]);
        }
        id b_qg = ctx.alloc_shared_copy(qg.data(), qg.size() * 4u);
        id b_kg = ctx.alloc_shared_copy(kg_h.data(), kg_h.size() * 2u);
        id b_vg = ctx.alloc_shared_copy(vg_h.data(), vg_h.size() * 2u);
        id b_og = ctx.alloc_shared(NHg * Dg * 4u);
        BlockAttnConfig acg{};
        acg.n_head = NHg; acg.n_head_kv = NKVg; acg.head_dim = Dg; acg.v_head_dim = Dg;
        acg.kv_cap = SEQg; acg.swa_win = 0u; acg.kv_bits = 16u;
        acg.scale = 1.0f / std::sqrt(static_cast<float>(Dg));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            blk.encode_attn_causal(enc, b_qg, b_kg, b_vg, nil, nil, b_og, 1u, SEQg - 1u, acg);
            [enc endEncoding];
            ctx.commit_and_wait(cb, "t_splitk_gqa2_d256");
        }
        const float* og = static_cast<const float*>([(id<MTLBuffer>)b_og contents]);
        double me_a = 0.0, mm_a = 1e-6;
        for (uint32_t h = 0; h < NHg; ++h) {
            const uint32_t kvh = h / 2u;
            std::vector<double> sc(SEQg);
            double mx = -1e30;
            for (uint32_t p = 0; p < SEQg; ++p) {
                double s = 0.0;
                for (uint32_t d = 0; d < Dg; ++d) s += static_cast<double>(qg[h * Dg + d]) * kg_f[(p * NKVg + kvh) * Dg + d];
                sc[p] = s * acg.scale;
                mx = std::max(mx, sc[p]);
            }
            double l = 0.0;
            for (uint32_t p = 0; p < SEQg; ++p) { sc[p] = std::exp(sc[p] - mx); l += sc[p]; }
            for (uint32_t d = 0; d < Dg; ++d) {
                double o = 0.0;
                for (uint32_t p = 0; p < SEQg; ++p) o += (sc[p] / l) * vg_f[(p * NKVg + kvh) * Dg + d];
                me_a = std::max(me_a, std::fabs(static_cast<double>(og[h * Dg + d]) - o));
                mm_a = std::max(mm_a, std::fabs(o));
            }
        }
        require(me_a / mm_a < 2e-3, "splitk_gqa2_d256 rel=" + std::to_string(me_a / mm_a));

        // 5d. FP16-output decode attention (both blk_attn_causal seq<256 and blk_attn_decode_merge seq>=256)
        //     + M=1 FP16-X Q4_AFFINE_G64 QMV & fused SwiGLU (aligned16 + unaligned byte-safe paths!)
        {
            id b_og_h = ctx.alloc_shared(NHg * Dg * 2u);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                const bool ret_sk = blk.encode_attn_causal(enc, b_qg, b_kg, b_vg, nil, nil, b_og_h, 1u, SEQg - 1u, acg, /*out_f16=*/true);
                require(ret_sk, "encode_attn_causal(splitk, out_f16=true) must return true");
                [enc endEncoding];
                ctx.commit_and_wait(cb, "t_splitk_f16_out");
            }
            const uint16_t* ogh = static_cast<const uint16_t*>([(id<MTLBuffer>)b_og_h contents]);
            double me_skh = 0.0;
            for (uint32_t i = 0; i < NHg * Dg; ++i) {
                me_skh = std::max(me_skh, std::fabs(static_cast<double>(f16_to_f32(ogh[i])) - static_cast<double>(og[i])));
            }
            require(me_skh < 3e-3, "blk_attn_decode_merge out_f16 err=" + std::to_string(me_skh));

            // Short seq=32 (< 256) hits blk_attn_causal single-stage kernel with out_f16=true
            id b_oc_f = ctx.alloc_shared(NHg * Dg * 4u);
            id b_oc_h = ctx.alloc_shared(NHg * Dg * 2u);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                blk.encode_attn_causal(enc, b_qg, b_kg, b_vg, nil, nil, b_oc_f, 1u, 31u, acg, /*out_f16=*/false);
                const bool ret_c = blk.encode_attn_causal(enc, b_qg, b_kg, b_vg, nil, nil, b_oc_h, 1u, 31u, acg, /*out_f16=*/true);
                require(ret_c, "encode_attn_causal(causal, out_f16=true) must return true");
                [enc endEncoding];
                ctx.commit_and_wait(cb, "t_causal_f16_out");
            }
            const float* ocf = static_cast<const float*>([(id<MTLBuffer>)b_oc_f contents]);
            const uint16_t* och = static_cast<const uint16_t*>([(id<MTLBuffer>)b_oc_h contents]);
            double me_ch = 0.0;
            for (uint32_t i = 0; i < NHg * Dg; ++i) {
                me_ch = std::max(me_ch, std::fabs(static_cast<double>(f16_to_f32(och[i])) - static_cast<double>(ocf[i])));
            }
            require(me_ch < 3e-3, "blk_attn_causal out_f16 err=" + std::to_string(me_ch));

            // M=1 FP16-X Q4_AFFINE_G64 QMV & SwiGLU parity vs FP32 g4_mlx_gemv1 / g4_mlx_ffn_gu1
            // Test both 16B-aligned (off=0) and unaligned (off=2) tensor offsets!
            const uint32_t Kq = 256u, Nq = 128u;
            auto qg_w = quantize_mlx(rand_vec(Nq * Kq, seed++, 0.12f), Nq, Kq, 4u, 64u, false);
            auto qu_w = quantize_mlx(rand_vec(Nq * Kq, seed++, 0.12f), Nq, Kq, 4u, 64u, false);
            auto mk_lin = [&](const MlxPacked& pq, uint64_t pad_bytes) {
                LinearWeight lw{};
                auto alloc_off = [&](const void* src, size_t nbytes) -> id {
                    std::vector<uint8_t> tmp(pad_bytes + nbytes, 0u);
                    std::memcpy(tmp.data() + pad_bytes, src, nbytes);
                    return ctx.alloc_shared_copy(tmp.data(), tmp.size());
                };
                lw.buf        = alloc_off(pq.w.data(), pq.w.size() * 4u);
                lw.scales_buf = alloc_off(pq.s.data(), pq.s.size() * 2u);
                lw.biases_buf = alloc_off(pq.b.data(), pq.b.size() * 2u);
                lw.offset     = pad_bytes;
                lw.scales_off = pad_bytes;
                lw.biases_off = pad_bytes;
                lw.rows = Nq; lw.cols = Kq;
                lw.row_bytes = (Kq / 8u) * 4u;
                lw.sb_row_bytes = (Kq / 64u) * 2u;
                lw.type = 0x100u | 4u;
                lw.mlx_bits = 4u; lw.mlx_group = 64u; lw.mlx_sb_f16 = 0u;
                return lw;
            };
            auto xv_f = rand_vec(Kq, seed++, 0.6f);
            std::vector<uint16_t> xv_h(Kq);
            for (uint32_t i = 0; i < Kq; ++i) {
                xv_h[i] = f32_to_f16(xv_f[i]);
                xv_f[i] = f16_to_f32(xv_h[i]);
            }
            id b_xf = ctx.alloc_shared_copy(xv_f.data(), Kq * 4u);
            id b_xh = ctx.alloc_shared_copy(xv_h.data(), Kq * 2u);
            LinearWeight lw_g_ref = mk_lin(qg_w, 0ull), lw_u_ref = mk_lin(qu_w, 0ull);
            id b_y_ref  = ctx.alloc_shared(Nq * 4u);
            id b_gu_ref = ctx.alloc_shared(Nq * 4u);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                lin.encode_linear(enc, lw_g_ref, b_xf, 0, b_y_ref, 0, 1u);
                lin.encode_fused_gu1(enc, lw_g_ref, lw_u_ref, b_xf, 0, b_gu_ref, 0, /*is_silu=*/true);
                [enc endEncoding];
                ctx.commit_and_wait(cb, "t_qmv_q4_ref");
            }
            const float* y_ref  = static_cast<const float*>([(id<MTLBuffer>)b_y_ref contents]);
            const float* gu_ref = static_cast<const float*>([(id<MTLBuffer>)b_gu_ref contents]);
            for (uint64_t pad : {0ull, 2ull}) {
                LinearWeight lw_g = mk_lin(qg_w, pad), lw_u = mk_lin(qu_w, pad);
                id b_y_qmv  = ctx.alloc_shared(Nq * 4u);
                id b_gu_f16 = ctx.alloc_shared(Nq * 2u);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    lin.encode_linear(enc, lw_g, b_xf, 0, b_y_qmv, 0, 1u, b_xh, 0);
                    const bool ok_gu = lin.encode_fused_gu1_f16x(enc, lw_g, lw_u, b_xh, 0, b_gu_f16, 0);
                    require(ok_gu, "encode_fused_gu1_f16x must dispatch for MLX Q4_G64 BF16");
                    [enc endEncoding];
                    ctx.commit_and_wait(cb, "t_qmv_q4_f16x");
                }
                const float* y_qmv = static_cast<const float*>([(id<MTLBuffer>)b_y_qmv contents]);
                const uint16_t* gu_f16 = static_cast<const uint16_t*>([(id<MTLBuffer>)b_gu_f16 contents]);
                double me_q = 0.0, me_gu = 0.0;
                for (uint32_t i = 0; i < Nq; ++i) {
                    me_q  = std::max(me_q,  std::fabs(static_cast<double>(y_qmv[i]) - static_cast<double>(y_ref[i])));
                    me_gu = std::max(me_gu, std::fabs(static_cast<double>(f16_to_f32(gu_f16[i])) - static_cast<double>(gu_ref[i])));
                }
                require(me_q < 2e-3 && me_gu < 5e-3,
                        "qmv_q4_f16x(pad=" + std::to_string(pad) + ") err y=" + std::to_string(me_q) + " gu=" + std::to_string(me_gu));
            }
        }
        std::fprintf(stderr, "  [PASS] 1-pass MLX M4 GEMM, M_pad, post_norm_add_rmsnorm, GQA2 D=256 Split-K, FP16 decode attn & FP16-X Q4 QMV verified!\n");
    }
}

// =================================================================================================
// Suite G: Gemma 3 (MLX 4-bit, add_one 4-norm, QK-norm, dual RoPE 10k/1M, 5:1 SWA, embed_scale,
//          GeGLU-tanh, query_pre_attn_scalar, attn_logit_softcapping, final_logit_softcapping)
// =================================================================================================
static void test_suite_g_gemma3(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_universal_llm] === Suite G: Gemma 3 (MLX 4-bit, 4-Norm add_one, 5:1 SWA, Dual RoPE, Softcap) ===\n");
    const std::string dir = tmp + "/gemma3_mlx4";
    std::filesystem::create_directories(dir);
    const int L = 6, H = 128, FF = 256, V = 128, NH = 4, NKV = 2, HD = 64, SWA = 6, PAT = 6;
    const double theta_global = 1000000.0, theta_local = 10000.0, rope_factor = 2.0, eps = 1e-6;
    const double qpas = 144.0, attn_cap = 50.0, final_cap = 30.0;

    {
        std::ofstream cf(dir + "/config.json");
        cf << "{\n"
           << "  \"model_type\": \"gemma3\",\n"
           << "  \"text_config\": {\n"
           << "    \"model_type\": \"gemma3_text\",\n"
           << "    \"hidden_size\": " << H << ", \"intermediate_size\": " << FF << ",\n"
           << "    \"num_hidden_layers\": " << L << ", \"vocab_size\": " << V << ",\n"
           << "    \"num_attention_heads\": " << NH << ", \"num_key_value_heads\": " << NKV << ", \"head_dim\": " << HD << ",\n"
           << "    \"rms_norm_eps\": 1e-6, \"hidden_activation\": \"gelu_pytorch_tanh\",\n"
           << "    \"sliding_window\": " << SWA << ", \"sliding_window_pattern\": " << PAT << ",\n"
           << "    \"rope_theta\": 1000000.0, \"rope_local_base_freq\": 10000.0,\n"
           << "    \"rope_scaling\": {\"rope_type\": \"linear\", \"factor\": 2.0},\n"
           << "    \"query_pre_attn_scalar\": " << qpas << ",\n"
           << "    \"attn_logit_softcapping\": " << attn_cap << ", \"final_logit_softcapping\": " << final_cap << ",\n"
           << "    \"tie_word_embeddings\": true, \"eos_token_id\": [1, 106]\n"
           << "  },\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64}\n"
           << "}\n";
    }

    StWriter st;
    uint64_t s = 0x7700ull;
    const std::string pfx = "language_model.model.";
    auto emb = st.add_mlx_2d(pfx + "embed_tokens", V, H, 4u, 64u, false, s++, 0.12f);
    auto out_nw_raw = rand_vec(H, s++, 0.1f);
    st.add_bf16(pfx + "norm.weight", {H}, out_nw_raw);
    std::vector<float> out_nw(H);
    for (int i = 0; i < H; ++i) out_nw[i] = bf16_to_f32(f32_to_bf16(out_nw_raw[i])) + 1.0f;

    struct G3Layer {
        std::vector<float> in_n, post_a, pre_f, post_f, qn, kn;
        std::vector<float> q, k, v, o, g, u, d;
    };
    std::vector<G3Layer> cl(L);
    auto add_g3_norm = [&](const std::string& key, int n, std::vector<float>& eff) {
        auto raw = rand_vec(static_cast<size_t>(n), s++, 0.1f);
        st.add_bf16(key, {n}, raw);
        eff.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) eff[i] = bf16_to_f32(f32_to_bf16(raw[i])) + 1.0f;
    };
    for (int l = 0; l < L; ++l) {
        std::string lp = pfx + "layers." + std::to_string(l) + ".";
        add_g3_norm(lp + "input_layernorm.weight",           H, cl[l].in_n);
        add_g3_norm(lp + "post_attention_layernorm.weight",  H, cl[l].post_a);
        add_g3_norm(lp + "pre_feedforward_layernorm.weight", H, cl[l].pre_f);
        add_g3_norm(lp + "post_feedforward_layernorm.weight",H, cl[l].post_f);
        add_g3_norm(lp + "self_attn.q_norm.weight",          HD, cl[l].qn);
        add_g3_norm(lp + "self_attn.k_norm.weight",          HD, cl[l].kn);
        cl[l].q = st.add_mlx_2d(lp + "self_attn.q_proj", NH * HD, H, 4u, 64u, false, s++, 0.05f);
        cl[l].k = st.add_mlx_2d(lp + "self_attn.k_proj", NKV * HD, H, 4u, 64u, false, s++, 0.05f);
        cl[l].v = st.add_mlx_2d(lp + "self_attn.v_proj", NKV * HD, H, 4u, 64u, false, s++, 0.05f);
        cl[l].o = st.add_mlx_2d(lp + "self_attn.o_proj", H, NH * HD, 4u, 64u, false, s++, 0.05f);
        cl[l].g = st.add_mlx_2d(lp + "mlp.gate_proj", FF, H, 4u, 64u, false, s++, 0.05f);
        cl[l].u = st.add_mlx_2d(lp + "mlp.up_proj",   FF, H, 4u, 64u, false, s++, 0.05f);
        cl[l].d = st.add_mlx_2d(lp + "mlp.down_proj", H, FF, 4u, 64u, false, s++, 0.05f);
    }
    st.write(dir + "/model.safetensors");

    // Independent CPU FP64 Gemma 3 reference over T=10 > SWA(6)
    const std::vector<int> toks = {3, 19, 44, 7, 81, 12, 63, 28, 95, 5};
    std::vector<double> inv_g(HD / 2), inv_l(HD / 2);
    for (int i = 0; i < HD / 2; ++i) {
        inv_g[i] = std::pow(theta_global, -2.0 * i / HD) / rope_factor;
        inv_l[i] = std::pow(theta_local,  -2.0 * i / HD);
    }
    const double esc = std::sqrt(static_cast<double>(H));
    const double attn_scale = 1.0 / std::sqrt(qpas);
    auto geglu = [](double x) {
        constexpr double kS = 0.7978845608028654;
        return 0.5 * x * (1.0 + std::tanh(kS * (x + 0.044715 * x * x * x)));
    };
    std::vector<std::vector<std::vector<double>>> kc(L), vc(L);
    std::vector<double> cpu_logits;

    for (size_t pos = 0; pos < toks.size(); ++pos) {
        std::vector<double> x(H);
        for (int i = 0; i < H; ++i) x[i] = emb[static_cast<size_t>(toks[pos]) * H + i] * esc;
        for (int l = 0; l < L; ++l) {
            const bool is_swa = (((l + 1) % PAT) != 0);
            const auto& inv = is_swa ? inv_l : inv_g;
            std::vector<double> h;
            cpu_rmsnorm(x, &cl[l].in_n, eps, h);
            auto q = cpu_matvec(cl[l].q, NH * HD, H, h);
            auto k = cpu_matvec(cl[l].k, NKV * HD, H, h);
            auto v = cpu_matvec(cl[l].v, NKV * HD, H, h);
            for (int hh = 0; hh < NH; ++hh) {
                std::vector<double> qh(q.begin() + hh * HD, q.begin() + (hh + 1) * HD), qhn;
                cpu_rmsnorm(qh, &cl[l].qn, eps, qhn);
                for (int j = 0; j < HD / 2; ++j) {
                    double ang = static_cast<double>(pos) * inv[j];
                    double a = qhn[j], b = qhn[j + HD / 2];
                    q[hh * HD + j]          = a * std::cos(ang) - b * std::sin(ang);
                    q[hh * HD + j + HD / 2] = b * std::cos(ang) + a * std::sin(ang);
                }
            }
            for (int hh = 0; hh < NKV; ++hh) {
                std::vector<double> kh(k.begin() + hh * HD, k.begin() + (hh + 1) * HD), khn;
                cpu_rmsnorm(kh, &cl[l].kn, eps, khn);
                for (int j = 0; j < HD / 2; ++j) {
                    double ang = static_cast<double>(pos) * inv[j];
                    double a = khn[j], b = khn[j + HD / 2];
                    k[hh * HD + j]          = a * std::cos(ang) - b * std::sin(ang);
                    k[hh * HD + j + HD / 2] = b * std::cos(ang) + a * std::sin(ang);
                }
            }
            kc[l].push_back(k); vc[l].push_back(v);
            std::vector<double> ao(NH * HD, 0.0);
            const size_t lo = (is_swa && pos + 1 > static_cast<size_t>(SWA)) ? (pos + 1 - SWA) : 0;
            for (int hh = 0; hh < NH; ++hh) {
                int kh_i = hh / (NH / NKV);
                std::vector<double> scs(pos + 1, 0.0);
                double mx = -1e30;
                for (size_t p = lo; p <= pos; ++p) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += q[hh * HD + d] * kc[l][p][kh_i * HD + d];
                    double sc = attn_cap * std::tanh((dot * attn_scale) / attn_cap);
                    scs[p] = sc;
                    mx = std::max(mx, sc);
                }
                double ls = 0.0;
                for (size_t p = lo; p <= pos; ++p) { scs[p] = std::exp(scs[p] - mx); ls += scs[p]; }
                for (size_t p = lo; p <= pos; ++p) {
                    double w = scs[p] / ls;
                    for (int d = 0; d < HD; ++d) ao[hh * HD + d] += w * vc[l][p][kh_i * HD + d];
                }
            }
            auto op = cpu_matvec(cl[l].o, H, NH * HD, ao);
            std::vector<double> op_n;
            cpu_rmsnorm(op, &cl[l].post_a, eps, op_n);
            for (int i = 0; i < H; ++i) x[i] += op_n[i];

            cpu_rmsnorm(x, &cl[l].pre_f, eps, h);
            auto fg = cpu_matvec(cl[l].g, FF, H, h);
            auto fu = cpu_matvec(cl[l].u, FF, H, h);
            std::vector<double> fm(FF);
            for (int i = 0; i < FF; ++i) fm[i] = geglu(fg[i]) * fu[i];
            auto fd = cpu_matvec(cl[l].d, H, FF, fm);
            std::vector<double> fd_n;
            cpu_rmsnorm(fd, &cl[l].post_f, eps, fd_n);
            for (int i = 0; i < H; ++i) x[i] += fd_n[i];
        }
        if (pos + 1 == toks.size()) {
            std::vector<double> hn;
            cpu_rmsnorm(x, &out_nw, eps, hn);
            cpu_logits = cpu_matvec(emb, V, H, hn);
            for (double& lv : cpu_logits) lv = final_cap * std::tanh(lv / final_cap);
        }
    }
    int cpu_am = static_cast<int>(std::max_element(cpu_logits.begin(), cpu_logits.end()) - cpu_logits.begin());

    UniversalLLM m_pf(ctx, dir, 512, true, 16);
    int am_pf = -1;
    const float* lg_pf = m_pf.forward(toks.data(), static_cast<int>(toks.size()), &am_pf);
    std::vector<float> v_pf(lg_pf, lg_pf + V);
    double err_cpu = rel_l_inf(v_pf, cpu_logits);
    require(am_pf == cpu_am && err_cpu < 3e-3, "Gemma 3 GPU vs CPU err=" + std::to_string(err_cpu));

    m_pf.reset();
    int am_m1 = -1;
    const float* lg_m1 = nullptr;
    for (int t : toks) lg_m1 = m_pf.forward(&t, 1, &am_m1);
    std::vector<float> v_m1(lg_m1, lg_m1 + V);
    double err_m1 = rel_l_inf_f(v_pf, v_m1);
    require(am_m1 == am_pf && err_m1 < 2e-3, "Gemma 3 PF vs M1 err=" + std::to_string(err_m1));
    std::fprintf(stderr, "  [PASS] Gemma 3 MLX 4-bit (4-norm add_one, 5:1 SWA, dual RoPE 10k/1M, GeGLU, softcap): CPU rel=%.5f, PF-vs-M1=%.5f\n",
                 err_cpu, err_m1);
}

// =================================================================================================
// Suite H: UniversalLLM Chat Templates & Tool-Call Formatting (gemma3, llama, mistral, deepseek_v3, glm4, qwen2)
// =================================================================================================
static void test_suite_h_chat_templates(const std::string& tmp) {
    std::fprintf(stderr, "[test_universal_llm] === Suite H: UniversalLLM Chat Templates & Tool-Calling ===\n");
    const std::string tdir = tmp + "/tok_dummy";
    std::filesystem::create_directories(tdir);
    {
        std::ofstream tf(tdir + "/tokenizer.json");
        tf << "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1},\"merges\":[]},\"added_tokens\":[]}\n";
    }
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object"}}})"
    };
    std::vector<ChatMessage> msgs;
    { ChatMessage m{}; m.role = "system"; m.content = "You are concise."; msgs.push_back(std::move(m)); }
    { ChatMessage m{}; m.role = "user";   m.content = "Weather in Tokyo?"; msgs.push_back(std::move(m)); }
    {
        ChatMessage am{};
        am.role = "assistant";
        am.tool_calls.push_back(ToolCall{"tc_1", "get_weather", R"({"city":"Tokyo"})"});
        msgs.push_back(std::move(am));
    }
    {
        ChatMessage tm{};
        tm.role = "tool";
        tm.content = R"({"temp_c":22})";
        tm.name = "get_weather";
        tm.tool_call_id = "tc_1";
        msgs.push_back(std::move(tm));
    }

    auto check_arch = [&](const std::string& arch, const std::string& must_a, const std::string& must_b, const std::string& forbid) {
        Tokenizer tok;
        tok.load(tdir, arch);
        std::string s = tok.apply_chat_template(msgs, true, "high", tools);
        require(s.find(must_a) != std::string::npos, arch + " template missing " + must_a);
        require(s.find(must_b) != std::string::npos, arch + " template missing " + must_b);
        require(s.find("<tool_call>") != std::string::npos, arch + " template missing <tool_call>");
        require(s.find("<tool_response>") != std::string::npos, arch + " template missing <tool_response>");
        if (!forbid.empty()) {
            require(s.find(forbid) == std::string::npos, arch + " template unexpectedly contains " + forbid);
        }
    };
    check_arch("gemma3",      "<start_of_turn>user\n",  "<start_of_turn>model\n", "<think>");
    check_arch("llama",       "<|begin_of_text|>",      "<|start_header_id|>assistant<|end_header_id|>", "<think>");
    check_arch("mistral",     "[INST]",                 "[/INST]", "<think>");
    check_arch("deepseek_v3", "begin",                  "Assistant", "<think>");
    check_arch("glm4",        "[gMASK]<sop>",           "<|assistant|>\n", "<think>");
    check_arch("qwen2",       "<|im_start|>system\n",   "<|im_start|>assistant\n", "<think>");
    std::fprintf(stderr, "  [PASS] Chat templates + <tool_call>/<tool_response> verified across gemma3/llama/mistral/deepseek_v3/glm4/qwen2!\n");
}

// =================================================================================================
// Suite I: Real-World Safetensors + Tokenizer + Gemma3 Robustness Regressions
//   1) Stale model.safetensors.index.json fallback + Gemma 3 omitted text_config dims
//   2) Misaligned data_base % 4 == 2 (U32 + BF16) drops unused mmap (no ~2x RAM duplication)
//   3) SentencePiece Metaspace auto-detection on Mistral tokenizer (no raw U+2581)
// =================================================================================================
static void test_suite_i_realworld_regressions(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_universal_llm] === Suite I: Safetensors Alignment/Stale-Index + Metaspace + Gemma3 Defaults ===\n");

    // 1) Stale index.json fallback + omitted Gemma 3 text_config dims
    {
        const std::string g3_src = tmp + "/gemma3_mlx4";
        const std::string g3_dst = tmp + "/gemma3_stale_idx";
        std::filesystem::create_directories(g3_dst);
        std::filesystem::copy_file(g3_src + "/model.safetensors", g3_dst + "/model.safetensors",
                                   std::filesystem::copy_options::overwrite_existing);
        // Write stale index pointing at non-existent shards (real mlx-community/gemma-3-4b-it-4bit quirk)
        {
            std::ofstream idxf(g3_dst + "/model.safetensors.index.json");
            idxf << R"({"metadata":{},"weight_map":{"language_model.model.embed_tokens.weight":"model-00001-of-00002.safetensors"}})" << "\n";
        }
        // Omit vocab_size, num_attention_heads, num_key_value_heads, head_dim from text_config
        {
            std::ofstream cf(g3_dst + "/config.json");
            cf << "{\n"
               << "  \"model_type\": \"gemma3\",\n"
               << "  \"quantization\": {\"group_size\": 64, \"bits\": 4},\n"
               << "  \"text_config\": {\n"
               << "    \"model_type\": \"gemma3_text\",\n"
               << "    \"hidden_size\": 128, \"intermediate_size\": 128,\n"
               << "    \"num_hidden_layers\": 2,\n"
               << "    \"query_pre_attn_scalar\": 64, \"sliding_window\": 4, \"sliding_window_pattern\": 2,\n"
               << "    \"rope_local_base_freq\": 10000.0, \"rope_theta\": 1000000.0,\n"
               << "    \"rms_norm_eps\": 1e-6, \"final_logit_softcapping\": 30.0\n"
               << "  }\n"
               << "}\n";
        }
        auto locs = inspect_safetensors_dir(g3_dst);
        require(!locs.empty(), "inspect_safetensors_dir failed to fall back from stale index.json");
        UniversalLLM m(ctx, g3_dst, 128, true, 16);
        int am = -1;
        const int tok = 3;
        const float* lg = m.forward(&tok, 1, &am);
        require(lg != nullptr && am >= 0 && am < 128, "Gemma3 stale-index/inferred-dims forward failed");
    }

    // 2) Misaligned data_base % 4 == 2 (large U32 + tiny BF16) must drop unused mmap instead of ~2x RAM
    {
        const std::string adir = tmp + "/misaligned_st";
        std::filesystem::create_directories(adir);
        const std::string spath = adir + "/model.safetensors";
        const size_t u32_bytes = 256u * 1024u; // 256 KiB U32 weight
        const size_t bf16_bytes = 4u * 1024u;  // 4 KiB BF16 scales
        const size_t skip_bytes = 64u * 1024u; // 64 KiB skipped vision tensor
        // Craft header so (8 + hdr.size()) % 4 == 2!
        auto make_hdr = [&](const std::string& pad) {
            return std::string("{\"__metadata__\":{\"p\":\"") + pad + "\"},"
                   "\"model.w.weight\":{\"dtype\":\"U32\",\"shape\":[65536],\"data_offsets\":[0," + std::to_string(u32_bytes) + "]},"
                   "\"model.w.scales\":{\"dtype\":\"BF16\",\"shape\":[2048],\"data_offsets\":[" + std::to_string(u32_bytes) + "," + std::to_string(u32_bytes + bf16_bytes) + "]},"
                   "\"vision_tower.x\":{\"dtype\":\"BF16\",\"shape\":[32768],\"data_offsets\":[" + std::to_string(u32_bytes + bf16_bytes) + "," + std::to_string(u32_bytes + bf16_bytes + skip_bytes) + "]}}";
        };
        std::string hdr = make_hdr("");
        for (size_t pad = 1; ((8u + hdr.size()) % 4u) != 2u && pad <= 4; ++pad) {
            hdr = make_hdr(std::string(pad, 'x'));
        }
        require(((8u + hdr.size()) % 4u) == 2u, "Failed to construct mod4==2 safetensors header");

        std::ofstream f(spath, std::ios::binary);
        uint64_t hlen = hdr.size();
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), hdr.size());
        std::vector<uint8_t> payload(u32_bytes + bf16_bytes + skip_bytes, 0x5Au);
        f.write(reinterpret_cast<const char*>(payload.data()), payload.size());
        f.close();
        const size_t fsz = std::filesystem::file_size(spath);

        // Whole-shard load (no skip_prefixes)
        {
            SafetensorsStore st;
            st.load_dir(ctx.device(), adir, {}, true, /*allow_unaligned_q4=*/false, /*allow_unaligned_bf16=*/true);
            const auto& tv = st.get("model.w.weight");
            require((tv.offset % 4u) == 0u, "Misaligned U32 weight not 4-byte aligned after packed copy");
            require(st.total_mapped_bytes() < fsz + 65536u,
                    "Whole-shard misaligned load retained ~2x RAM: mapped=" + std::to_string(st.total_mapped_bytes()) + " fsz=" + std::to_string(fsz));
        }
        // Sub-range load (with skip_prefixes)
        {
            SafetensorsStore st;
            st.load_dir(ctx.device(), adir, {"vision_tower."}, true, /*allow_unaligned_q4=*/false, /*allow_unaligned_bf16=*/true);
            const auto& tv = st.get("model.w.weight");
            require((tv.offset % 4u) == 0u, "Subrange misaligned U32 weight not 4-byte aligned");
            require(!st.has("vision_tower.x"), "Skipped vision tensor should not be loaded");
            require(st.total_mapped_bytes() < (u32_bytes + bf16_bytes) + 65536u,
                    "Subrange misaligned load retained ~2x RAM: mapped=" + std::to_string(st.total_mapped_bytes()));
        }
    }

    // 3) Metaspace SPM BPE auto-detection (Mistral v0.3 style)
    {
        const std::string mdir = tmp + "/tok_mistral_spm";
        std::filesystem::create_directories(mdir);
        {
            std::ofstream tf(mdir + "/tokenizer.json");
            tf << "{\n"
               << "  \"pre_tokenizer\": {\"type\": \"Metaspace\", \"replacement\": \"\xE2\x96\x81\", \"prepend_scheme\": \"first\", \"split\": false},\n"
               << "  \"decoder\": {\"type\": \"Sequence\", \"decoders\": [{\"type\": \"Replace\", \"pattern\": {\"String\": \"\xE2\x96\x81\"}, \"content\": \" \"}]},\n"
               << "  \"model\": {\"type\": \"BPE\", \"vocab\": {\"<s>\": 1, \"\xE2\x96\x81\": 2, \"\xE2\x96\x81hi\": 3, \"\xE2\x96\x81world\": 4, \"h\": 5, \"i\": 6, \"w\": 7, \"o\": 8, \"r\": 9, \"l\": 10, \"d\": 11, \"\xE2\x96\x81h\": 12, \"\xE2\x96\x81w\": 13, \"\xE2\x96\x81wo\": 14, \"\xE2\x96\x81wor\": 15, \"\xE2\x96\x81worl\": 16},\n"
               << "             \"merges\": [\"\xE2\x96\x81 h\", \"\xE2\x96\x81h i\", \"\xE2\x96\x81 w\", \"\xE2\x96\x81w o\", \"\xE2\x96\x81wo r\", \"\xE2\x96\x81wor l\", \"\xE2\x96\x81worl d\"]},\n"
               << "  \"added_tokens\": [{\"id\": 1, \"content\": \"<s>\", \"special\": true}]\n"
               << "}\n";
        }
        Tokenizer tok;
        tok.load(mdir, "mistral");
        auto ids = tok.encode("hi world");
        require(ids.size() == 2 && ids[0] == 3 && ids[1] == 4,
                "Mistral Metaspace encode mismatch (got " + std::to_string(ids.size()) + " tokens)");
        std::string dec = tok.decode(ids);
        require(dec.find("\xE2\x96\x81") == std::string::npos && dec.find("hi world") != std::string::npos,
                "Mistral Metaspace decode mismatch: '" + dec + "'");
    }

    // 4) DeepSeek-V2 YaRN mscale/mscale_all_dim + Multi-Split/Digits Sequence pre-tokenizer + V2/V3 chat template
    {
        LinearOps lin(ctx);
        lin.init(false);
        ModelBlocks blk(ctx, lin);
        blk.init();
        RopeSpec sp{};
        sp.rot_dim = 64u;
        sp.theta = 10000.0;
        sp.schedule = RopeSchedule::YARN;
        sp.factor = 40.0;
        sp.orig_max_pos = 4096.0;
        sp.beta_fast = 32.0;
        sp.beta_slow = 1.0;
        sp.mscale = 0.707f;
        sp.mscale_all_dim = 0.707f;
        float eff_ms = 0.0f;
        id inv_buf = blk.build_inv_freq_buffer(sp, &eff_ms);
        require(inv_buf != nil && std::fabs(eff_ms - 1.0f) < 1e-5f,
                "DeepSeek-V2 YaRN eff_mscale expected 1.0 when mscale==mscale_all_dim, got " + std::to_string(eff_ms));

        const std::string dsdir = tmp + "/tok_ds2_seq";
        std::filesystem::create_directories(dsdir);
        {
            std::ofstream tf(dsdir + "/tokenizer.json");
            tf << R"({
  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
    {"type": "Split", "pattern": {"Regex": "[\r\n]"}, "behavior": "Isolated", "invert": false},
    {"type": "Split", "pattern": {"Regex": "\\s?[A-Za-z]+"}, "behavior": "Isolated", "invert": false},
    {"type": "Digits", "individual_digits": true},
    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
  ]},
  "model": {"type": "BPE", "vocab": {"a": 1, "b": 2, "ab": 3, "1": 4, "2": 5, "12": 6, "\u0120": 7, "\u010a": 8}, "merges": ["a b", "1 2"]},
  "added_tokens": [{"id": 100000, "content": "<\uFF5Cbegin\u2581of\u2581sentence\uFF5C>", "special": true}]
})" << "\n";
        }
        Tokenizer tok;
        tok.load(dsdir, "deepseek_v2");
        // Individual digits must prevent "1" + "2" from merging into "12" (id 6)!
        auto ids = tok.encode("ab12");
        require(ids.size() == 3 && ids[0] == 3 && ids[1] == 4 && ids[2] == 5,
                "DeepSeek-V2 multi-split + individual_digits encode mismatch (got " + std::to_string(ids.size()) + ")");
        std::vector<ChatMessage> ms(1);
        ms[0].role = "user"; ms[0].content = "hi";
        std::string tpl = tok.apply_chat_template(ms, true);
        require(tpl.find("User: hi\n\nAssistant:") != std::string::npos,
                "DeepSeek-V2 chat template should use User:/Assistant: when special role tokens absent: " + tpl);
    }

    // 5) Native tiktoken.model + tokenizer_config.json loader (Qwen4-35B-A3B-oQ4e-mtp)
    {
        const std::string ttdir = tmp + "/tok_tiktoken";
        std::filesystem::create_directories(ttdir);
        auto b64_enc = [](const std::string& s) {
            static const char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            std::string out;
            int val = 0, valb = -6;
            for (unsigned char c : s) {
                val = (val << 8) + c;
                valb += 8;
                while (valb >= 0) {
                    out.push_back(kTab[(val >> valb) & 0x3F]);
                    valb -= 6;
                }
            }
            if (valb > -6) out.push_back(kTab[((val << 8) >> (valb + 8)) & 0x3F]);
            while (out.size() % 4u) out.push_back('=');
            return out;
        };
        {
            std::ofstream mf(ttdir + "/tiktoken.model");
            for (int b = 0; b < 256; ++b) {
                std::string one(1, static_cast<char>(b));
                mf << b64_enc(one) << " " << b << "\n";
            }
            // Rank order: "he" (256) < "ll" (257) < "lo" (258) < "hell" (259) < "hello" (260) < " world" (261)
            mf << b64_enc("he") << " 256\n";
            mf << b64_enc("ll") << " 257\n";
            mf << b64_enc("lo") << " 258\n";
            mf << b64_enc("hell") << " 259\n";
            mf << b64_enc("hello") << " 260\n";
            mf << b64_enc(" world") << " 261\n";
        }
        {
            std::ofstream cf(ttdir + "/tokenizer_config.json");
            cf << R"({
  "tokenizer_class": "Qwen4Tokenizer",
  "eos_token": "<|im_end|>",
  "added_tokens_decoder": {
    "262": {"content": "<|endoftext|>", "special": true},
    "263": {"content": "<|im_start|>", "special": true},
    "264": {"content": "<|im_end|>", "special": true}
  }
})" << "\n";
        }
        Tokenizer tok;
        tok.load(ttdir, "qwen4exp");
        // Whole-piece match ("hello" -> 260, " world" -> 261) + special token (<|im_end|> -> 264)
        auto ids = tok.encode("hello world<|im_end|>", true);
        require(ids.size() == 3 && ids[0] == 260 && ids[1] == 261 && ids[2] == 264,
                "tiktoken.model whole-piece + special encode mismatch");
        require(tok.decode(ids, false) == "hello world<|im_end|>", "tiktoken.model decode mismatch");
        require(tok.decode(ids, true) == "hello world", "tiktoken.model skip_special decode mismatch");
        // Multi-step rank-priority merge ("hello!" -> "hello" (260) + "!" (33) via pretok, and "hellx" -> "hell" (259) + 'x' (120))
        auto ids2 = tok.encode("hellx", false);
        require(ids2.size() == 2 && ids2[0] == 259 && ids2[1] == static_cast<int>('x'),
                "tiktoken.model rank-priority BPE merge mismatch");
        // parse_special=false must NOT emit special ID 264
        auto ids3 = tok.encode("<|im_end|>", false);
        require(!ids3.empty() && std::find(ids3.begin(), ids3.end(), 264) == ids3.end(),
                "tiktoken.model parse_special=false leaked special token");
    }

    std::fprintf(stderr, "  [PASS] Stale-index fallback, Gemma3 inferred dims, mod4==2 RAM-dedup, Mistral Metaspace, DeepSeek-V2 YaRN/Sequence, and tiktoken.model verified!\n");
}

} // namespace

int main() {
    const std::string tmp = "/tmp/rawmetal_test_ullm_" + std::to_string(static_cast<long long>(::getpid()));
    struct Cleanup {
        std::string p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    } cleanup{tmp};

    try {
        @autoreleasepool {
            MetalContext ctx;
            test_suite_a_llama4(ctx, tmp);
            test_suite_b_qwen3_moe(ctx, tmp);
            test_suite_c_mixtral_gguf(ctx, tmp);
            test_suite_d_deepseek_v3_mla(ctx, tmp);
            test_suite_e_glm4_moe_ssd(ctx, tmp);
            test_suite_f_blocks_fa_splitk_and_q4k(ctx);
            test_suite_g_gemma3(ctx, tmp);
            test_suite_h_chat_templates(tmp);
            test_suite_i_realworld_regressions(ctx, tmp);
        }
        std::fprintf(stderr, "[test_universal_llm] ALL 9 SUITES PASSED!\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[test_universal_llm] FAILED: %s\n", ex.what());
        return 1;
    }
}
