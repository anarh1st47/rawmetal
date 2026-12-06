// tests/test_flashnext_e2e.mm - Synthetic End-to-End FlashNextModel (qwen4exp) + DF2P DFlash2 Parity Test.
//
// Generates a self-contained 4-layer 2-shard qwen4exp GGUF (3 GDN + 1 QSA + PLE shard 2 + 256-expert top-10 MoE
// with real IQ3_XXS / Q2_0 / IQ4_NL / IQ4_XS / Q4_K / Q5_K / Q8_0 / BF16 tensors) and a matching Q4_0 DF2P drafter
// in a temporary directory (deleted on exit), and verifies on Apple Metal GPU:
//   1. Resident zero-copy mmap vs Wired 12-thread NVMe streaming arena (64 MiB forced-eviction cache):
//      identical tokens + logits (< 1e-4 max diff) across batched prefill (M=8+1) + 16 decode steps.
//   2. M=1 forward_greedy vs M=7 native DF2P DFlash2 speculative decoding (RAWMETAL_FNX_DF2_CONF=0 forcing full
//      T=7 verification every round, exercising deferred GDN prefix-fold, QSA tail snapshot/replay across
//      4-token block boundaries, PLE partial history commit, and DFlash2 context ring updates):
//      100% token-for-token exact agreement across 20 decode steps!
//   3. forward_mtp_sampled (lossless Leviathan rejection sampling) produces finite, in-range tokens.
//   4. reset() determinism: second run produces bit-identical logits & tokens.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane_builder.hpp"
#include "flashnext.hpp"
#include "gguf_loader.hpp"
#include "metal_ctx.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"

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
#include <string>
#include <unistd.h>
#include <vector>

using namespace mi;

namespace {

static uint16_t f32_to_f16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

// Deterministic, fast, valid GGML block generator (small magnitudes so 4-layer activations stay well-conditioned)
static void fill_ggml_tensor(uint32_t ggml_type, uint8_t* dst, size_t n_rows, size_t n_cols,
                             uint64_t seed, float scale = 0.02f) {
    std::mt19937 rng(static_cast<uint32_t>(seed ^ (seed >> 32)));
    const size_t rb = ggml_row_bytes(ggml_type, n_cols);
    const size_t total = n_rows * rb;

    if (ggml_type == static_cast<uint32_t>(GgmlType::F32)) {
        std::uniform_real_distribution<float> dist(-scale, scale);
        float* f = reinterpret_cast<float*>(dst);
        for (size_t i = 0; i < n_rows * n_cols; ++i) f[i] = dist(rng);
        return;
    }
    if (ggml_type == static_cast<uint32_t>(GgmlType::F16)) {
        std::uniform_real_distribution<float> dist(-scale, scale);
        uint16_t* h = reinterpret_cast<uint16_t*>(dst);
        for (size_t i = 0; i < n_rows * n_cols; ++i) h[i] = f32_to_f16(dist(rng));
        return;
    }
    if (ggml_type == static_cast<uint32_t>(GgmlType::BF16)) {
        std::uniform_real_distribution<float> dist(-scale, scale);
        uint16_t* b = reinterpret_cast<uint16_t*>(dst);
        for (size_t i = 0; i < n_rows * n_cols; ++i) b[i] = f32_to_bf16(dist(rng));
        return;
    }

    // Fill quant payload quickly with PRNG words, then stamp clean small finite scales
    uint32_t* w32 = reinterpret_cast<uint32_t*>(dst);
    for (size_t i = 0; i < total / 4; ++i) w32[i] = rng();
    for (size_t i = (total / 4) * 4; i < total; ++i) dst[i] = static_cast<uint8_t>(rng() & 0xffu);

    const uint16_t sc_small  = f32_to_f16(scale * 0.25f);
    const uint16_t sc_tiny   = f32_to_f16(scale * 0.08f);
    const uint16_t sc_k      = f32_to_f16(scale * 0.05f);
    const uint16_t sc_zero   = f32_to_f16(0.0f);

    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + r * rb;
        switch (static_cast<GgmlType>(ggml_type)) {
            case GgmlType::Q8_0:
                for (size_t b = 0; b < n_cols / 32; ++b) std::memcpy(row + b * 34, &sc_tiny, 2);
                break;
            case GgmlType::Q4_0:
                for (size_t b = 0; b < n_cols / 32; ++b) std::memcpy(row + b * 18, &sc_small, 2);
                break;
            case GgmlType::IQ4_NL:
                for (size_t b = 0; b < n_cols / 32; ++b) std::memcpy(row + b * 18, &sc_tiny, 2);
                break;
            case GgmlType::Q2_0:
                for (size_t b = 0; b < n_cols / 64; ++b) std::memcpy(row + b * 18, &sc_small, 2);
                break;
            case GgmlType::Q4_K:
                for (size_t b = 0; b < n_cols / 256; ++b) {
                    std::memcpy(row + b * 144 + 0, &sc_k, 2);
                    std::memcpy(row + b * 144 + 2, &sc_zero, 2);
                }
                break;
            case GgmlType::Q5_K:
                for (size_t b = 0; b < n_cols / 256; ++b) {
                    std::memcpy(row + b * 176 + 0, &sc_k, 2);
                    std::memcpy(row + b * 176 + 2, &sc_zero, 2);
                }
                break;
            case GgmlType::IQ4_XS:
                for (size_t b = 0; b < n_cols / 256; ++b) std::memcpy(row + b * 136, &sc_tiny, 2);
                break;
            case GgmlType::IQ3_XXS:
                for (size_t b = 0; b < n_cols / 256; ++b) std::memcpy(row + b * 98, &sc_tiny, 2);
                break;
            default:
                break;
        }
    }
}

// Minimal GGUF v3 binary writer
struct GgufWriter {
    struct KvEntry {
        std::string key;
        uint32_t type = 0;
        std::vector<uint8_t> payload;
    };
    struct TensorEntry {
        std::string name;
        std::vector<uint64_t> dims; // GGUF order: ne[0] = inner (cols), ne[1] = rows, ne[2] = experts
        uint32_t ggml_type = 0;
        std::vector<uint8_t> data;
        uint64_t offset = 0;
    };

    std::vector<KvEntry> kvs;
    std::vector<TensorEntry> tensors;

    template <typename T>
    static void push_pod(std::vector<uint8_t>& v, const T& x) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&x);
        v.insert(v.end(), p, p + sizeof(T));
    }
    static void push_str(std::vector<uint8_t>& v, const std::string& s) {
        uint64_t len = s.size();
        push_pod(v, len);
        v.insert(v.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& val) {
        KvEntry e{k, 8u, {}};
        push_str(e.payload, val);
        kvs.push_back(std::move(e));
    }
    void add_u32(const std::string& k, uint32_t val) {
        KvEntry e{k, 4u, {}};
        push_pod(e.payload, val);
        kvs.push_back(std::move(e));
    }
    void add_f32(const std::string& k, float val) {
        KvEntry e{k, 6u, {}};
        push_pod(e.payload, val);
        kvs.push_back(std::move(e));
    }
    void add_u64_array(const std::string& k, const std::vector<uint64_t>& vals) {
        KvEntry e{k, 9u, {}};
        uint32_t et = 10u; // UINT64
        uint64_t n = vals.size();
        push_pod(e.payload, et);
        push_pod(e.payload, n);
        for (uint64_t x : vals) push_pod(e.payload, x);
        kvs.push_back(std::move(e));
    }
    void add_i32_array(const std::string& k, const std::vector<int32_t>& vals) {
        KvEntry e{k, 9u, {}};
        uint32_t et = 5u; // INT32
        uint64_t n = vals.size();
        push_pod(e.payload, et);
        push_pod(e.payload, n);
        for (int32_t x : vals) push_pod(e.payload, x);
        kvs.push_back(std::move(e));
    }
    void add_str_array(const std::string& k, const std::vector<std::string>& vals) {
        KvEntry e{k, 9u, {}};
        uint32_t et = 8u; // STRING
        uint64_t n = vals.size();
        push_pod(e.payload, et);
        push_pod(e.payload, n);
        for (const auto& s : vals) push_str(e.payload, s);
        kvs.push_back(std::move(e));
    }

    TensorEntry& add_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t ggml_type) {
        uint64_t n_rows = 1;
        for (size_t i = 1; i < dims.size(); ++i) n_rows *= dims[i];
        const size_t nbytes = static_cast<size_t>(n_rows) * ggml_row_bytes(ggml_type, static_cast<size_t>(dims[0]));
        TensorEntry t;
        t.name = name;
        t.dims = std::move(dims);
        t.ggml_type = ggml_type;
        t.data.resize(nbytes, 0);
        tensors.push_back(std::move(t));
        return tensors.back();
    }

    void write(const std::string& path) {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        uint32_t ver = 3u;
        uint64_t nt = tensors.size();
        uint64_t nkv = kvs.size();
        push_pod(hdr, ver);
        push_pod(hdr, nt);
        push_pod(hdr, nkv);
        for (const auto& kv : kvs) {
            push_str(hdr, kv.key);
            push_pod(hdr, kv.type);
            hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t off = 0;
        for (auto& t : tensors) {
            t.offset = off;
            off = align_up(static_cast<size_t>(off + t.data.size()), 32u);
            push_str(hdr, t.name);
            uint32_t nd = static_cast<uint32_t>(t.dims.size());
            push_pod(hdr, nd);
            for (uint64_t d : t.dims) push_pod(hdr, d);
            push_pod(hdr, t.ggml_type);
            push_pod(hdr, t.offset);
        }
        const size_t data_start = align_up(hdr.size(), 32u);
        hdr.resize(data_start, 0);

        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("Cannot open GGUF for writing: " + path);
        os.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors) {
            os.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
            const size_t next_off = align_up(t.data.size(), 32u);
            if (next_off > t.data.size()) {
                os.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(next_off - t.data.size()));
            }
        }
        os.flush();
    }
};

// Minimal DF2P v1 writer (1-layer Q4_0 drafter matching our 4-layer synthetic Flash-Next model)
static void write_synthetic_df2p(const std::string& path, uint32_t H, uint32_t V) {
    struct Entry {
        std::string name;
        std::string dt;
        uint64_t rows, cols;
        std::vector<uint8_t> data;
        uint64_t off = 0;
    };
    std::vector<Entry> entries;
    uint64_t seed = 9001;

    auto add = [&](const std::string& name, const std::string& dt, uint64_t rows, uint64_t cols, float sc) {
        uint32_t gt = static_cast<uint32_t>(GgmlType::F32);
        if (dt == "q4_0") gt = static_cast<uint32_t>(GgmlType::Q4_0);
        else if (dt == "q8_0") gt = static_cast<uint32_t>(GgmlType::Q8_0);
        else if (dt == "bf16") gt = static_cast<uint32_t>(GgmlType::BF16);
        const size_t rb = ggml_row_bytes(gt, static_cast<size_t>(cols));
        Entry e{name, dt, rows, cols, std::vector<uint8_t>(static_cast<size_t>(rows) * rb), 0};
        fill_ggml_tensor(gt, e.data.data(), static_cast<size_t>(rows), static_cast<size_t>(cols), ++seed, sc);
        if (dt == "f32" && name.find("norm") != std::string::npos) {
            float* f = reinterpret_cast<float*>(e.data.data());
            for (size_t i = 0; i < static_cast<size_t>(rows * cols); ++i) f[i] = 1.0f;
        }
        entries.push_back(std::move(e));
    };

    const uint32_t I = 512, GRP = 16, RANK = 256;
    const uint32_t DYN_ROWS = 4 * (H / GRP); // 640
    // 4 taps (layers 0, 1, 2, 3) -> fc.weight [H, 4*H]
    add("fc.weight", "q4_0", H, 4 * H, 0.02f);
    add("hidden_norm.weight", "f32", 1, H, 1.0f);
    add("norm.weight", "f32", 1, H, 1.0f);

    const std::string p = "layers.0.";
    add(p + "input_layernorm.weight", "f32", 1, H, 1.0f);
    add(p + "post_attention_layernorm.weight", "f32", 1, H, 1.0f);
    add(p + "attention_conv.base_kernel", "f32", 4, H, 0.05f);
    add(p + "mlp_conv.base_kernel", "f32", 4, H, 0.05f);
    add(p + "attention_conv.kernel_projection.weight", "q4_0", DYN_ROWS, H, 0.02f);
    add(p + "mlp_conv.kernel_projection.weight", "q4_0", DYN_ROWS, H, 0.02f);
    add(p + "self_attn.q_proj.weight", "q4_0", 4096, H, 0.02f);
    add(p + "self_attn.k_proj.weight", "q4_0", 1024, H, 0.02f);
    add(p + "self_attn.v_proj.weight", "q4_0", 1024, H, 0.02f);
    add(p + "self_attn.o_proj.weight", "q4_0", H, 4096, 0.02f);
    add(p + "self_attn.q_norm.weight", "f32", 1, 128, 1.0f);
    add(p + "self_attn.k_norm.weight", "f32", 1, 128, 1.0f);
    add(p + "mlp.gate_proj.weight", "q4_0", I, H, 0.02f);
    add(p + "mlp.up_proj.weight", "q4_0", I, H, 0.02f);
    add(p + "mlp.down_proj.weight", "q4_0", H, I, 0.02f);

    add("candidate_selector.hidden_projection.weight", "q4_0", RANK, H, 0.02f);
    add("candidate_selector.predecessor_codebook", "q4_0", V, RANK, 0.02f);
    add("candidate_selector.successor_codebook", "q4_0", V, RANK, 0.02f);

    std::ostringstream idx;
    idx << "cfg layers 1\n"
        << "cfg hidden " << H << "\n"
        << "cfg heads 32\n"
        << "cfg kv_heads 8\n"
        << "cfg head_dim 128\n"
        << "cfg inter " << I << "\n"
        << "cfg window 256\n"
        << "cfg conv_group " << GRP << "\n"
        << "cfg rank " << RANK << "\n"
        << "cfg mask_token 1\n"
        << "cfg rope_theta 1000000\n"
        << "cfg eps 1e-6\n"
        << "cfg taps 0,1,2,3\n";

    uint64_t off = 0;
    for (auto& e : entries) {
        e.off = off;
        idx << "t " << e.name << " " << e.dt << " " << e.rows << " " << e.cols << " " << e.off << " " << e.data.size() << "\n";
        off = align_up(static_cast<size_t>(off + e.data.size()), 64u);
    }

    const std::string idx_str = idx.str();
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    if (!os) throw std::runtime_error("Cannot open DF2P for writing: " + path);
    os.write("DF2P", 4);
    uint32_t ver = 1u;
    uint32_t ilen = static_cast<uint32_t>(idx_str.size());
    os.write(reinterpret_cast<const char*>(&ver), 4);
    os.write(reinterpret_cast<const char*>(&ilen), 4);
    os.write(idx_str.data(), static_cast<std::streamsize>(idx_str.size()));
    std::vector<uint8_t> pad(64, 0);
    for (const auto& e : entries) {
        os.write(reinterpret_cast<const char*>(e.data.data()), static_cast<std::streamsize>(e.data.size()));
        const size_t next = align_up(e.data.size(), 64u);
        if (next > e.data.size()) {
            os.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(next - e.data.size()));
        }
    }
    os.flush();
}

static void generate_synthetic_qwen4exp(const std::string& dir, std::string& out_shard1, std::string& out_df2,
                                        float shexp_scale = 0.02f) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    out_shard1 = dir + "/synth-00001-of-00002.gguf";
    const std::string shard2 = dir + "/synth-00002-of-00002.gguf";
    out_df2 = dir + "/synth_df2.bin";

    const uint32_t L = 4, H = 2560, HC = 4, HCLR = 64, NFF = 64, NEXP = 256, TOPK = 10, V = 512;
    const uint32_t EOS = 250;
    const std::vector<uint64_t> ple_mult = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    const std::vector<uint64_t> ple_vocab = {17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79};
    std::vector<uint64_t> ple_off(16);
    uint64_t ple_rows = 0;
    for (int i = 0; i < 16; ++i) { ple_off[i] = ple_rows; ple_rows += ple_vocab[i]; }

    GgufWriter w1;
    w1.add_str("general.architecture", "qwen4exp");
    w1.add_str("general.name", "synth-flashnext-e2e");
    w1.add_u32("qwen4exp.block_count", L);
    w1.add_u32("qwen4exp.embedding_length", H);
    w1.add_u32("qwen4exp.context_length", 4096);
    w1.add_u32("qwen4exp.attention.head_count", 24);
    w1.add_u32("qwen4exp.attention.head_count_kv", 2);
    w1.add_u32("qwen4exp.attention.key_length", 256);
    w1.add_u32("qwen4exp.attention.value_length", 256);
    w1.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w1.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    w1.add_u32("qwen4exp.rope.dimension_count", 64);
    w1.add_u32("qwen4exp.full_attention_interval", 4);
    w1.add_u32("qwen4exp.ssm.conv_kernel", 4);
    w1.add_u32("qwen4exp.ssm.state_size", 128);
    w1.add_u32("qwen4exp.ssm.group_count", 16);
    w1.add_u32("qwen4exp.ssm.time_step_rank", 48);
    w1.add_u32("qwen4exp.ssm.inner_size", 6144);
    w1.add_u32("qwen4exp.expert_count", NEXP);
    w1.add_u32("qwen4exp.expert_used_count", TOPK);
    w1.add_u32("qwen4exp.expert_feed_forward_length", NFF);
    w1.add_u32("qwen4exp.expert_shared_feed_forward_length", NFF);
    w1.add_u32("qwen4exp.hyper_connection.count", HC);
    w1.add_u32("qwen4exp.hyper_connection.low_rank", HCLR);
    w1.add_u32("qwen4exp.embedding_length_per_layer_input", 160);
    w1.add_u32("qwen4exp.ple.eos_token_id", EOS);
    w1.add_u64_array("qwen4exp.ple.layer_multipliers", ple_mult);
    w1.add_u64_array("qwen4exp.ple.head_vocab_sizes", ple_vocab);
    w1.add_u64_array("qwen4exp.ple.head_offsets", ple_off);

    // Minimal valid vocab so GGUF metadata extraction succeeds cleanly
    std::vector<std::string> toks(V);
    std::vector<int32_t> ttypes(V, 1);
    for (uint32_t i = 0; i < V; ++i) toks[i] = "t" + std::to_string(i);
    toks[EOS] = "<|im_end|>";
    ttypes[EOS] = 3;
    w1.add_str("tokenizer.ggml.model", "gpt2");
    w1.add_str_array("tokenizer.ggml.tokens", toks);
    w1.add_i32_array("tokenizer.ggml.token_type", ttypes);
    w1.add_u32("tokenizer.ggml.eos_token_id", EOS);

    uint64_t seed = 1001;
    auto put = [&](const std::string& name, std::vector<uint64_t> dims, GgmlType gt, float sc, bool ones = false) {
        auto& t = w1.add_tensor(name, dims, static_cast<uint32_t>(gt));
        uint64_t nr = 1;
        for (size_t i = 1; i < dims.size(); ++i) nr *= dims[i];
        if (ones && gt == GgmlType::F32) {
            float* f = reinterpret_cast<float*>(t.data.data());
            for (size_t i = 0; i < static_cast<size_t>(nr * dims[0]); ++i) f[i] = sc;
        } else {
            fill_ggml_tensor(static_cast<uint32_t>(gt), t.data.data(), static_cast<size_t>(nr),
                             static_cast<size_t>(dims[0]), ++seed, sc);
        }
    };

    put("token_embd.weight",     {H, V},         GgmlType::Q4_K, 0.20f);
    // Give 6 distinct tokens elevated lm_head scale so target transitions among multiple distinct tokens
    // AND the shared-head synthetic DF2P gets genuine mixed partial accepts + rejects (0 < acc < drafted)!
    {
        auto& lm = w1.add_tensor("output.weight", {H, V}, static_cast<uint32_t>(GgmlType::Q5_K));
        fill_ggml_tensor(static_cast<uint32_t>(GgmlType::Q5_K), lm.data.data(), V, H, ++seed, 0.08f);
        const size_t rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), H);
        for (uint32_t hot : {11u, 22u, 33u, 44u, 55u, 66u}) {
            fill_ggml_tensor(static_cast<uint32_t>(GgmlType::Q5_K), lm.data.data() + hot * rb, 1, H, ++seed, 0.28f);
        }
    }
    put("output_hc_norm.weight", {H, HC},        GgmlType::F32,  1.0f, true);
    put("output_hc_down.weight", {HC * H, HCLR}, GgmlType::BF16, 0.015f);
    put("output_hc_up.weight",   {HCLR, HC * H}, GgmlType::BF16, 0.015f);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        put(p + "hc_attn_norm.weight",   {H, HC},        GgmlType::F32,  1.0f, true);
        put(p + "hc_attn_down.weight",   {HC * H, HCLR}, GgmlType::BF16, 0.015f);
        put(p + "hc_attn_up.weight",     {HCLR, HC * H}, GgmlType::BF16, 0.015f);
        put(p + "hc_attn_inject.weight", {HC * H, HC},   GgmlType::BF16, 0.015f);

        if (l < 3) {
            // GDN layer
            put(p + "attn_qkv.weight",   {H, 10240}, GgmlType::IQ4_XS, 0.02f);
            put(p + "attn_gate.weight",  {H, 6144},  GgmlType::IQ4_XS, 0.02f);
            put(p + "ssm_alpha.weight",  {H, 48},    GgmlType::BF16,   0.02f);
            put(p + "ssm_beta.weight",   {H, 48},    GgmlType::BF16,   0.02f);
            put(p + "ssm_conv1d.weight", {4, 10240}, GgmlType::F32,    0.05f);
            put(p + "ssm_dt.bias",       {48},       GgmlType::F32,    0.10f);
            put(p + "ssm_a",             {48},       GgmlType::F32,   -0.20f, true);
            put(p + "ssm_norm.weight",   {128},      GgmlType::F32,    1.0f, true);
            put(p + "ssm_out.weight",    {6144, H},  GgmlType::IQ4_NL, 0.02f);
        } else {
            // QSA layer (blk.3)
            put(p + "attn_q.weight",          {H, 12288}, GgmlType::Q4_K,   0.02f);
            put(p + "attn_k.weight",          {H, 512},   GgmlType::IQ4_NL, 0.02f);
            put(p + "attn_v.weight",          {H, 512},   GgmlType::IQ4_NL, 0.02f);
            put(p + "indexer.q_proj.weight",  {H, 512},   GgmlType::Q8_0,   0.02f);
            put(p + "indexer.k_proj.weight",  {H, 128},   GgmlType::Q8_0,   0.02f);
            put(p + "attn_q_norm.weight",     {256},      GgmlType::F32,    1.0f, true);
            put(p + "attn_k_norm.weight",     {256},      GgmlType::F32,    1.0f, true);
            put(p + "indexer.q_norm.weight",  {128},      GgmlType::F32,    1.0f, true);
            put(p + "indexer.k_norm.weight",  {128},      GgmlType::F32,    1.0f, true);
            put(p + "attn_output.weight",     {6144, H},  GgmlType::Q4_K,   0.02f);
        }

        if (l == 1) {
            // PLE tensors on blk.1
            put(p + "ple_key.weight",        {H, HC * H}, GgmlType::IQ4_XS, 0.02f);
            put(p + "ple_value.weight",      {H, H},      GgmlType::IQ4_XS, 0.02f);
            put(p + "ple_norm_key.weight",   {H, HC},     GgmlType::F32,    1.0f, true);
            put(p + "ple_norm_query.weight", {H, HC},     GgmlType::F32,    1.0f, true);
            put(p + "ple_norm_conv.weight",  {H, HC},     GgmlType::F32,    1.0f, true);
            put(p + "ple_conv1d.weight",     {4, HC * H}, GgmlType::F16,    0.05f);
        }

        put(p + "hc_ffn_norm.weight",   {H, HC},        GgmlType::F32,  1.0f, true);
        put(p + "hc_ffn_down.weight",   {HC * H, HCLR}, GgmlType::BF16, 0.015f);
        put(p + "hc_ffn_up.weight",     {HCLR, HC * H}, GgmlType::BF16, 0.015f);
        put(p + "hc_ffn_inject.weight", {HC * H, HC},   GgmlType::BF16, 0.015f);

        put(p + "ffn_gate_inp.weight",       {H, NEXP}, GgmlType::BF16,   0.05f);
        put(p + "ffn_gate_inp_shexp.weight", {H, 1},    GgmlType::F32,    0.02f);
        put(p + "ffn_gate_shexp.weight",     {H, NFF},  GgmlType::IQ4_XS, shexp_scale);
        put(p + "ffn_up_shexp.weight",       {H, NFF},  GgmlType::IQ4_XS, shexp_scale);
        put(p + "ffn_down_shexp.weight",     {NFF, H},  GgmlType::IQ4_NL, 0.02f);

        put(p + "ffn_gate_exps.weight", {H, NFF, NEXP}, GgmlType::IQ3_XXS, 0.02f);
        put(p + "ffn_up_exps.weight",   {H, NFF, NEXP}, GgmlType::IQ3_XXS, 0.02f);
        // Mix Q2_0 (layers 0, 2) and IQ4_NL (layers 1, 3) to exercise 2 streaming arena size classes!
        put(p + "ffn_down_exps.weight", {NFF, H, NEXP}, (l % 2 == 0) ? GgmlType::Q2_0 : GgmlType::IQ4_NL, 0.02f);
    }
    w1.write(out_shard1);

    // Shard 2: PLE n-gram table
    GgufWriter w2;
    w2.add_str("general.architecture", "qwen4exp");
    auto& ple_t = w2.add_tensor("per_layer_token_embd.weight", {160, ple_rows}, static_cast<uint32_t>(GgmlType::IQ4_NL));
    fill_ggml_tensor(static_cast<uint32_t>(GgmlType::IQ4_NL), ple_t.data.data(), static_cast<size_t>(ple_rows), 160, 7777, 0.15f);
    w2.write(shard2);

    // Synthetic Q4_0 DF2P DFlash2 pack
    write_synthetic_df2p(out_df2, H, V);
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const std::string tmp_dir = "/tmp/rawmetal_fnx_e2e_" + std::to_string(::getpid());
    int rc = 0;
    try {
        @autoreleasepool {
            std::string shard1, df2_path;
            generate_synthetic_qwen4exp(tmp_dir, shard1, df2_path);
            std::printf("[E2E] Generated 4-layer 2-shard qwen4exp + DF2P pack in %s\n", tmp_dir.c_str());

            // Force full T=7 DFlash2 verification every round (even on random drafter!) to stress fold/rollback paths
            ::setenv("RAWMETAL_FNX_DF2_CONF", "0.0", 1);
            ::setenv("RAWMETAL_FNX_DF2_SPEC", "6", 1);

            MetalContext ctx;
            const std::vector<int> prompt = {5, 17, 42, 103, 250, 7, 19, 88, 311}; // 9 tokens (M=8 + M=1, includes EOS cut!)

            // ---- 1. Resident Zero-Copy mmap baseline (M=1 greedy, no DFlash2) ----
            std::vector<int> base_tokens;
            std::vector<float> base_final_logits;
            {
                FlashNextModel m_res(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/"off", /*expert_cache_gb=*/0.0);
                int tok = 0;
                const float* lg0 = m_res.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                for (int i = 0; i < 512; ++i) {
                    if (!std::isfinite(lg0[i])) throw std::runtime_error("Non-finite prefill logit!");
                }
                base_tokens.push_back(tok);
                for (int s = 0; s < 19; ++s) {
                    tok = m_res.forward_greedy(tok);
                    base_tokens.push_back(tok);
                }
                const float* lgn = m_res.forward(&tok, 1, nullptr);
                base_final_logits.assign(lgn, lgn + 512);

                // Test reset() determinism
                m_res.reset();
                int rtok = 0;
                (void)m_res.forward(prompt.data(), static_cast<int>(prompt.size()), &rtok);
                if (rtok != base_tokens[0]) throw std::runtime_error("reset() prefill token mismatch!");
                for (int s = 0; s < 19; ++s) {
                    rtok = m_res.forward_greedy(rtok);
                    if (rtok != base_tokens[static_cast<size_t>(s + 1)]) {
                        throw std::runtime_error("reset() decode token mismatch at step " + std::to_string(s));
                    }
                }
                std::printf("[PASS] Resident zero-copy mmap (M=1) + reset() determinism (20 tokens)\n");
            }

            // ---- 2. Wired 12-thread NVMe Streaming Arena (64 MiB tiny cache -> constant LRU evictions!) ----
            {
                FlashNextModel m_str(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/"off", /*expert_cache_gb=*/0.0625);
                int tok = 0;
                (void)m_str.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                if (tok != base_tokens[0]) {
                    throw std::runtime_error("Streaming vs Resident prefill mismatch: " + std::to_string(tok) +
                                             " != " + std::to_string(base_tokens[0]));
                }
                for (int s = 0; s < 19; ++s) {
                    tok = m_str.forward_greedy(tok);
                    if (tok != base_tokens[static_cast<size_t>(s + 1)]) {
                        throw std::runtime_error("Streaming vs Resident mismatch at step " + std::to_string(s) +
                                                 ": " + std::to_string(tok) + " != " +
                                                 std::to_string(base_tokens[static_cast<size_t>(s + 1)]));
                    }
                }
                const float* lgn = m_str.forward(&tok, 1, nullptr);
                float max_diff = 0.0f;
                for (int i = 0; i < 512; ++i) max_diff = std::max(max_diff, std::fabs(lgn[i] - base_final_logits[i]));
                if (!std::isfinite(max_diff) || max_diff > 1e-4f) {
                    throw std::runtime_error("Streaming vs Resident final logit diff=" + std::to_string(max_diff));
                }
                std::printf("[PASS] Wired 12T NVMe streaming arena (64 MiB LRU) == Resident mmap (20/20 tokens, max_logit_diff=%.2e)\n",
                            max_diff);

                // ---- 2b. Profile-Warmed Streaming Arena (STRP v1 expert-profile.bin) + Overlapped shexp ----
                {
                    const std::string prof_path = tmp_dir + "/expert-profile.bin";
                    std::FILE* pf = std::fopen(prof_path.c_str(), "wb");
                    if (!pf) throw std::runtime_error("Cannot create synthetic expert-profile.bin");
                    const char magic[4] = {'S', 'T', 'R', 'P'};
                    const uint32_t hdr[5] = {1u, 4u, 256u, 1024u, 1024u};
                    std::fwrite(magic, 1, 4, pf);
                    std::fwrite(hdr, 4, 5, pf);
                    std::vector<uint16_t> pairs;
                    pairs.reserve(1024u * 2u);
                    for (uint16_t e = 0; e < 256; ++e) {
                        for (uint16_t l = 0; l < 4; ++l) {
                            pairs.push_back(l);
                            pairs.push_back(e);
                        }
                    }
                    std::fwrite(pairs.data(), 2, pairs.size(), pf);
                    std::fclose(pf);

                    ::setenv("RAWMETAL_FNX_EXPERT_PROFILE", prof_path.c_str(), 1);
                    FlashNextModel m_prof(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/"off", /*expert_cache_gb=*/0.0625);
                    ::unsetenv("RAWMETAL_FNX_EXPERT_PROFILE");

                    int ptok = 0;
                    (void)m_prof.forward(prompt.data(), static_cast<int>(prompt.size()), &ptok);
                    if (ptok != base_tokens[0]) throw std::runtime_error("Profile-warmed streaming prompt token mismatch");
                    for (int s = 0; s < 19; ++s) {
                        ptok = m_prof.forward_greedy(ptok);
                        if (ptok != base_tokens[static_cast<size_t>(s + 1)]) {
                            throw std::runtime_error("Profile-warmed streaming mismatch at step " + std::to_string(s));
                        }
                    }
                    const float* plgn = m_prof.forward(&ptok, 1, nullptr);
                    float pmax_diff = 0.0f;
                    for (int i = 0; i < 512; ++i) pmax_diff = std::max(pmax_diff, std::fabs(plgn[i] - base_final_logits[i]));
                    if (!std::isfinite(pmax_diff) || pmax_diff > 1e-4f || m_prof.stream_hits() == 0) {
                        throw std::runtime_error("Profile-warmed streaming failed: diff=" + std::to_string(pmax_diff) +
                                                 " hits=" + std::to_string(m_prof.stream_hits()));
                    }
                    std::printf("[PASS] Profile-warmed STRP v1 streaming + overlapped shexp == Resident (20/20, hits=%llu misses=%llu, diff=%.2e)\n",
                                static_cast<unsigned long long>(m_prof.stream_hits()),
                                static_cast<unsigned long long>(m_prof.stream_misses()), pmax_diff);
                }
            }

            // ---- 3. Native DF2P DFlash2 Speculative Verify (M=7) + Deferred GDN Fold + QSA Tail Rollback + PLE ----
            {
                FlashNextModel m_df2(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/df2_path, /*expert_cache_gb=*/0.0);
                if (!m_df2.has_dflash() || !m_df2.has_mtp() || !m_df2.supports_mtp_sampled()) {
                    throw std::runtime_error("DFlash2 DF2P pack failed to load in E2E test!");
                }
                int tok = 0;
                (void)m_df2.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                std::vector<int> spec_tokens;
                spec_tokens.push_back(tok);
                StepStats st{};
                while (spec_tokens.size() < base_tokens.size()) {
                    std::vector<int> batch;
                    m_df2.forward_mtp_greedy(spec_tokens.back(), batch, &st);
                    if (batch.empty()) throw std::runtime_error("forward_mtp_greedy returned 0 tokens!");
                    for (int t : batch) {
                        if (spec_tokens.size() < base_tokens.size()) spec_tokens.push_back(t);
                    }
                }
                for (size_t i = 0; i < base_tokens.size(); ++i) {
                    if (spec_tokens[i] != base_tokens[i]) {
                        std::fprintf(stderr, "FAIL DFlash2 M=7 vs M=1 mismatch at token %zu: got %d expected %d\n",
                                     i, spec_tokens[i], base_tokens[i]);
                        return 1;
                    }
                }
                std::printf("[PASS] DFlash2 M=7 verify + deferred GDN fold + QSA tail rollback + PLE == M=1 greedy (20/20 exact, drafted=%d acc=%d)\n",
                            st.mtp_drafted, st.mtp_accepted);
                if (st.mtp_accepted <= 0) {
                    throw std::runtime_error("Expected at least 1 multi-token DFlash2 acceptance to exercise n_keep >= 2 fold!");
                }

                // ---- 4. Lossless Sampled Speculative Decode (forward_mtp_sampled) ----
                m_df2.reset();
                SamplerConfig sc;
                sc.temperature = 0.7f;
                sc.top_p = 0.95f;
                sc.top_k = 40;
                sc.seed = 42;
                Sampler sampler(sc);
                const float* plg = m_df2.forward(prompt.data(), static_cast<int>(prompt.size()), nullptr);
                int cur = sampler.sample(plg, 512);
                sampler.observe(cur);
                int n_samp = 1;
                for (int r = 0; r < 6; ++r) {
                    std::vector<int> batch;
                    m_df2.forward_mtp_sampled(cur, sampler, batch);
                    if (batch.empty()) throw std::runtime_error("forward_mtp_sampled returned 0 tokens!");
                    for (int t : batch) {
                        if (t < 0 || t >= 512) throw std::runtime_error("forward_mtp_sampled out-of-range token!");
                    }
                    cur = batch.back();
                    n_samp += static_cast<int>(batch.size());
                }
                std::printf("[PASS] DFlash2 forward_mtp_sampled lossless rejection sampling (%d valid tokens)\n", n_samp);
            }

            // ---- 5. Combined Wired Streaming (64 MiB LRU) + DFlash2 M=7 Verify == M=1 Resident ----
            {
                FlashNextModel m_combo(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/df2_path, /*expert_cache_gb=*/0.0625);
                int tok = 0;
                (void)m_combo.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                std::vector<int> combo_tokens;
                combo_tokens.push_back(tok);
                StepStats st{};
                while (combo_tokens.size() < base_tokens.size()) {
                    std::vector<int> batch;
                    m_combo.forward_mtp_greedy(combo_tokens.back(), batch, &st);
                    for (int t : batch) {
                        if (combo_tokens.size() < base_tokens.size()) combo_tokens.push_back(t);
                    }
                }
                for (size_t i = 0; i < base_tokens.size(); ++i) {
                    if (combo_tokens[i] != base_tokens[i]) {
                        std::fprintf(stderr, "FAIL Streaming+DFlash2 mismatch at token %zu: got %d expected %d\n",
                                     i, combo_tokens[i], base_tokens[i]);
                        return 1;
                    }
                }
                std::printf("[PASS] Combined Wired Streaming (64 MiB LRU) + DFlash2 M=7 == M=1 Resident (20/20 exact, drafted=%d acc=%d)\n",
                            st.mtp_drafted, st.mtp_accepted);
            }

            // ---- 6. SuffixCache (Prompt-Lookup) standalone & combined with DFlash2 == M=1 Resident ----
            {
                // Seed corpus with prompt + exact base_tokens so SuffixCache fires multi-token drafts!
                std::vector<int> corpus = prompt;
                corpus.insert(corpus.end(), base_tokens.begin(), base_tokens.end());

                // 6a. Standalone PLD (--no-dflash, enable_pld=true)
                {
                    FlashNextModel m_pld(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/"off", /*expert_cache_gb=*/0.0, /*enable_pld=*/true);
                    if (m_pld.has_dflash() || !m_pld.has_mtp()) {
                        throw std::runtime_error("Standalone PLD should report has_mtp()==true and has_dflash()==false");
                    }
                    m_pld.add_suffix_corpus(corpus.data(), static_cast<int>(corpus.size()));
                    int tok = 0;
                    (void)m_pld.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                    std::vector<int> pld_tokens;
                    pld_tokens.push_back(tok);
                    StepStats st{};
                    while (pld_tokens.size() < base_tokens.size()) {
                        std::vector<int> batch;
                        m_pld.forward_mtp_greedy(pld_tokens.back(), batch, &st);
                        for (int t : batch) {
                            if (pld_tokens.size() < base_tokens.size()) pld_tokens.push_back(t);
                        }
                    }
                    for (size_t i = 0; i < base_tokens.size(); ++i) {
                        if (pld_tokens[i] != base_tokens[i]) {
                            std::fprintf(stderr, "FAIL Standalone PLD mismatch at token %zu: got %d expected %d\n",
                                         i, pld_tokens[i], base_tokens[i]);
                            return 1;
                        }
                    }
                    if (st.pld_hits <= 0) throw std::runtime_error("Expected standalone PLD hits > 0 on verbatim corpus!");
                    std::printf("[PASS] Standalone SuffixCache (PLD) == M=1 Resident (20/20 exact, pld_hits=%d/%d)\n",
                                st.pld_hits, st.mtp_drafted);
                }

                // 6b. Combined SuffixCache (PLD) + DFlash2 (tests seamless DF2 tap sync across PLD bypass rounds!)
                {
                    FlashNextModel m_both(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/df2_path, /*expert_cache_gb=*/0.0, /*enable_pld=*/true);
                    // Only seed the first 10 tokens so PLD fires first, then hands off smoothly to DFlash2!
                    std::vector<int> half_corpus = prompt;
                    half_corpus.insert(half_corpus.end(), base_tokens.begin(), base_tokens.begin() + 10);
                    m_both.add_suffix_corpus(half_corpus.data(), static_cast<int>(half_corpus.size()));
                    int tok = 0;
                    (void)m_both.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                    std::vector<int> both_tokens;
                    both_tokens.push_back(tok);
                    StepStats st{};
                    while (both_tokens.size() < base_tokens.size()) {
                        std::vector<int> batch;
                        m_both.forward_mtp_greedy(both_tokens.back(), batch, &st);
                        for (int t : batch) {
                            if (both_tokens.size() < base_tokens.size()) both_tokens.push_back(t);
                        }
                    }
                    for (size_t i = 0; i < base_tokens.size(); ++i) {
                        if (both_tokens[i] != base_tokens[i]) {
                            std::fprintf(stderr, "FAIL PLD+DFlash2 handoff mismatch at token %zu: got %d expected %d\n",
                                         i, both_tokens[i], base_tokens[i]);
                            return 1;
                        }
                    }
                    if (st.pld_hits <= 0) throw std::runtime_error("Expected PLD+DFlash2 pld_hits > 0!");
                    std::printf("[PASS] Combined SuffixCache + DFlash2 handoff == M=1 Resident (20/20 exact, pld_hits=%d, total_acc=%d)\n",
                                st.pld_hits, st.mtp_accepted);
                }
            }

            // ---- 7. Fast Chunked Prefill (PF=64 MMA GEMM + Grouped MoE) == M=1 Sequential Token-by-Token ----
            {
                std::vector<int> long_prompt(75);
                for (int i = 0; i < 75; ++i) long_prompt[static_cast<size_t>(i)] = 3 + ((i * 37 + 11) % 480);

                FlashNextModel m_pf(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/df2_path, /*expert_cache_gb=*/0.0);
                // 7a. Chunked prefill (64 + 11 -> exercises both full 64-tok chunk and partial 11-tok chunk + PLE + DFlash2!)
                int pf_tok = 0;
                const float* pf_lg_ptr = m_pf.forward(long_prompt.data(), static_cast<int>(long_prompt.size()), &pf_tok);
                std::vector<float> pf_lg(pf_lg_ptr, pf_lg_ptr + 512);
                std::vector<int> pf_gen = {pf_tok};
                for (int s = 0; s < 10; ++s) pf_gen.push_back(m_pf.forward_greedy(pf_gen.back()));

                // 7b. Exact M=1 sequential reference
                m_pf.reset();
                int seq_tok = 0;
                const float* seq_lg_ptr = nullptr;
                for (size_t i = 0; i < long_prompt.size(); ++i) {
                    seq_lg_ptr = m_pf.forward(&long_prompt[i], 1, &seq_tok);
                }
                float max_diff = 0.0f, max_mag = 1e-5f;
                for (int i = 0; i < 512; ++i) {
                    max_diff = std::max(max_diff, std::fabs(pf_lg[static_cast<size_t>(i)] - seq_lg_ptr[i]));
                    max_mag  = std::max(max_mag, std::fabs(seq_lg_ptr[i]));
                }
                std::vector<int> seq_gen = {seq_tok};
                for (int s = 0; s < 10; ++s) seq_gen.push_back(m_pf.forward_greedy(seq_gen.back()));

                if (!std::isfinite(max_diff) || max_diff / max_mag > 5e-3f) {
                    throw std::runtime_error("Chunked prefill PF=64 vs M=1 logit rel diff=" + std::to_string(max_diff / max_mag));
                }
                for (size_t i = 0; i < seq_gen.size(); ++i) {
                    if (pf_gen[i] != seq_gen[i]) {
                        std::fprintf(stderr, "FAIL Chunked prefill PF=64 vs M=1 token mismatch at %zu: got %d expected %d\n",
                                     i, pf_gen[i], seq_gen[i]);
                        return 1;
                    }
                }
                std::printf("[PASS] Fast Chunked Prefill (PF=64 MMA GEMM + Grouped MoE) == M=1 sequential (75p + 11/11 exact, rel_diff=%.2e)\n",
                            max_diff / max_mag);
            }

            // ---- 8. Prefix & Multi-Turn State Caching (RAM Snapshot Ring + MICACHE3 Disk + PrefixCacheManager + DFlash2) ----
            {
                std::vector<int> prefA(21), suffB(13); // 21 % 4 == 1 exercises QSA tail + pooled + dead + PLE + DF2 ring!
                for (int i = 0; i < 21; ++i) prefA[static_cast<size_t>(i)] = 5 + ((i * 29 + 7) % 480);
                for (int i = 0; i < 13; ++i) suffB[static_cast<size_t>(i)] = 9 + ((i * 41 + 19) % 480);
                std::vector<int> fullAB = prefA;
                fullAB.insert(fullAB.end(), suffB.begin(), suffB.end());

                FlashNextModel m_cache(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/df2_path, /*expert_cache_gb=*/0.0);

                // 8a. Fresh reference on A + B (matching split chunking A then B so chunk-FP16 order is identical)
                int ref_tok = 0;
                (void)m_cache.forward(prefA.data(), static_cast<int>(prefA.size()), nullptr);
                const float* ref_lg_ptr = m_cache.forward(suffB.data(), static_cast<int>(suffB.size()), &ref_tok);
                std::vector<float> ref_lg(ref_lg_ptr, ref_lg_ptr + 512);
                std::vector<int> ref_gen = {ref_tok};
                for (int s = 0; s < 15; ++s) ref_gen.push_back(m_cache.forward_greedy(ref_gen.back()));

                // 8b. Prefill A -> save RAM snapshot + save disk MICACHE3 via PrefixCacheManager -> dirty state
                m_cache.reset();
                (void)m_cache.forward(prefA.data(), static_cast<int>(prefA.size()), nullptr);
                if (!m_cache.save_ram_snapshot(prefA, {}, /*pin_priority=*/1)) {
                    throw std::runtime_error("save_ram_snapshot failed");
                }
                const std::string cdir = tmp_dir + "/micache_dir";
                PrefixCacheManager pcm(cdir);
                if (!pcm.save(m_cache, prefA)) {
                    throw std::runtime_error("PrefixCacheManager::save failed");
                }
                // Dirty live GPU state with unrelated tokens + speculative verify!
                int junk[5] = {42, 43, 44, 45, 46};
                int jtok = 0;
                (void)m_cache.forward(junk, 5, &jtok);
                std::vector<int> jbatch;
                m_cache.forward_mtp_greedy(jtok, jbatch);

                // 8c. Restore from RAM snapshot -> prefill B -> verify bit-exact logits & 16/16 DFlash2 tokens!
                std::vector<int> restored;
                int n_ram = m_cache.restore_best_ram_snapshot(fullAB, restored);
                if (n_ram != static_cast<int>(prefA.size()) || restored != prefA) {
                    throw std::runtime_error("restore_best_ram_snapshot returned " + std::to_string(n_ram));
                }
                int ram_tok = 0;
                const float* ram_lg = m_cache.forward(suffB.data(), static_cast<int>(suffB.size()), &ram_tok);
                float ram_diff = 0.0f;
                for (int i = 0; i < 512; ++i) ram_diff = std::max(ram_diff, std::fabs(ram_lg[i] - ref_lg[static_cast<size_t>(i)]));
                std::vector<int> ram_gen = {ram_tok};
                StepStats ram_st{};
                while (ram_gen.size() < ref_gen.size()) {
                    std::vector<int> b;
                    m_cache.forward_mtp_greedy(ram_gen.back(), b, &ram_st);
                    for (int t : b) if (ram_gen.size() < ref_gen.size()) ram_gen.push_back(t);
                }
                if (!std::isfinite(ram_diff) || ram_diff > 1e-5f || ram_gen != ref_gen) {
                    throw std::runtime_error("RAM snapshot restore mismatch: diff=" + std::to_string(ram_diff));
                }

                // 8d. Clear RAM snapshots, reset, restore from Disk MICACHE3 via PrefixCacheManager -> verify bit-exact!
                m_cache.clear_ram_snapshots();
                m_cache.reset();
                restored.clear();
                int n_disk = pcm.try_restore(m_cache, fullAB, restored);
                if (n_disk != static_cast<int>(prefA.size()) || restored != prefA) {
                    throw std::runtime_error("PrefixCacheManager::try_restore returned " + std::to_string(n_disk));
                }
                int disk_tok = 0;
                const float* disk_lg = m_cache.forward(suffB.data(), static_cast<int>(suffB.size()), &disk_tok);
                float disk_diff = 0.0f;
                for (int i = 0; i < 512; ++i) disk_diff = std::max(disk_diff, std::fabs(disk_lg[i] - ref_lg[static_cast<size_t>(i)]));
                std::vector<int> disk_gen = {disk_tok};
                StepStats disk_st{};
                while (disk_gen.size() < ref_gen.size()) {
                    std::vector<int> b;
                    m_cache.forward_mtp_greedy(disk_gen.back(), b, &disk_st);
                    for (int t : b) if (disk_gen.size() < ref_gen.size()) disk_gen.push_back(t);
                }
                if (!std::isfinite(disk_diff) || disk_diff > 1e-5f || disk_gen != ref_gen) {
                    throw std::runtime_error("Disk MICACHE3 restore mismatch: diff=" + std::to_string(disk_diff));
                }

                // 8e. Save snapshot AFTER speculative decode (tests flush_state_for_snapshot with deferred GDN fold + pending DF2 taps!)
                std::vector<int> post_toks = fullAB;
                post_toks.insert(post_toks.end(), disk_gen.begin(), disk_gen.end());
                // Model is currently at pos_ == fullAB.size() + disk_gen.size() - 1 (last generated token not yet fed)
                post_toks.resize(static_cast<size_t>(m_cache.position()));
                if (!m_cache.save_ram_snapshot(post_toks, {}, /*pin_priority=*/1)) {
                    throw std::runtime_error("Post-DFlash2 save_ram_snapshot failed");
                }
                std::printf("[PASS] Prefix & Multi-Turn Cache (RAM blit + MICACHE3 disk + DFlash2) == Fresh (16/16 exact, ram_diff=%.2e, disk_diff=%.2e)\n",
                            ram_diff, disk_diff);
            }

            // ---- 9. Tree Verification (Forced Non-Contiguous Branch 1 + Lossless Tree Sampling + Multi-Branch PLD + Adaptive BTV) ----
            {
                // 9a. Forced Non-Contiguous DFlash2 Tree (Branch 0 = 2 decoys, Branch 1 = real DFlash2 chain) == M=1 Resident
                ::setenv("RAWMETAL_FNX_TREE_FORCE", "1", 1);
                {
                    FlashNextModel m_tree(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/df2_path, /*expert_cache_gb=*/0.0);
                    int tok = 0;
                    (void)m_tree.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                    std::vector<int> tree_tokens = {tok};
                    StepStats st{};
                    while (tree_tokens.size() < base_tokens.size()) {
                        std::vector<int> batch;
                        m_tree.forward_mtp_greedy(tree_tokens.back(), batch, &st);
                        if (batch.empty()) throw std::runtime_error("Tree forward_mtp_greedy returned 0 tokens!");
                        for (int t : batch) tree_tokens.push_back(t);
                    }
                    for (size_t i = 0; i < base_tokens.size(); ++i) {
                        if (tree_tokens[i] != base_tokens[i]) {
                            std::fprintf(stderr, "FAIL Tree Verify (non-contig Branch 1) mismatch at token %zu: got %d expected %d\n",
                                         i, tree_tokens[i], base_tokens[i]);
                            return 1;
                        }
                    }
                    // Also check exact final logits after non-contiguous tree compaction at the EXACT matching pos!
                    const float* lgn = m_tree.forward(&tree_tokens.back(), 1, nullptr);
                    std::vector<float> tree_final_logits(lgn, lgn + 512);
                    FlashNextModel m_ref_pos(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/"off", /*expert_cache_gb=*/0.0);
                    int rtok = 0;
                    (void)m_ref_pos.forward(prompt.data(), static_cast<int>(prompt.size()), &rtok);
                    for (size_t s = 1; s < tree_tokens.size(); ++s) {
                        rtok = m_ref_pos.forward_greedy(rtok);
                        if (rtok != tree_tokens[s]) {
                            throw std::runtime_error("Tree extra token mismatch at step " + std::to_string(s));
                        }
                    }
                    const float* ref_lgn = m_ref_pos.forward(&rtok, 1, nullptr);
                    float max_diff = 0.0f, max_mag = 1e-5f;
                    for (int i = 0; i < 512; ++i) {
                        max_diff = std::max(max_diff, std::fabs(tree_final_logits[static_cast<size_t>(i)] - ref_lgn[i]));
                        max_mag  = std::max(max_mag, std::fabs(ref_lgn[i]));
                    }
                    const float rel_diff = max_diff / max_mag;
                    if (!std::isfinite(max_diff) || rel_diff > 5e-3f || st.mtp_accepted <= 0) {
                        throw std::runtime_error("Tree verify parity failed: max_diff=" + std::to_string(max_diff) +
                                                 " max_mag=" + std::to_string(max_mag) +
                                                 " rel=" + std::to_string(rel_diff) +
                                                 " acc=" + std::to_string(st.mtp_accepted));
                    }
                    std::printf("[PASS] Tree Verify (GDN fork/gather + QSA tree/compact + PLE tree + taps) == M=1 (%zu/%zu exact, acc=%d, max_diff=%.3f, max_mag=%.1f, rel=%.2e)\n",
                                tree_tokens.size(), tree_tokens.size(), st.mtp_accepted, max_diff, max_mag, rel_diff);

                    // 9b. Lossless Tree Sampling under forced branching
                    m_tree.reset();
                    SamplerConfig sc;
                    sc.temperature = 0.7f; sc.top_p = 0.95f; sc.top_k = 40; sc.seed = 123;
                    Sampler sampler(sc);
                    const float* plg = m_tree.forward(prompt.data(), static_cast<int>(prompt.size()), nullptr);
                    int cur = sampler.sample(plg, 512);
                    sampler.observe(cur);
                    int n_samp = 1;
                    for (int r = 0; r < 6; ++r) {
                        std::vector<int> batch;
                        m_tree.forward_mtp_sampled(cur, sampler, batch);
                        if (batch.empty()) throw std::runtime_error("Tree forward_mtp_sampled returned 0 tokens!");
                        for (int t : batch) {
                            if (t < 0 || t >= 512) throw std::runtime_error("Tree forward_mtp_sampled out-of-range token!");
                        }
                        cur = batch.back();
                        n_samp += static_cast<int>(batch.size());
                    }
                    std::printf("[PASS] Tree forward_mtp_sampled lossless branching (%d valid tokens)\n", n_samp);
                }
                ::unsetenv("RAWMETAL_FNX_TREE_FORCE");

                // 9c. Multi-Branch SuffixCache (PLD) 2-Branch Tree == M=1 Resident
                {
                    // Build corpus with TWO competing continuations for the 4-token suffix of prompt:
                    // First (older): true base_tokens; Second (newer -> Branch 0!): decoy continuation!
                    // Thus Multi-Branch PLD forks Branch 0 (decoy) + Branch 1 (true) and wins on non-contiguous Branch 1!
                    std::vector<int> mb_corpus;
                    // True continuation after prompt tail
                    mb_corpus.insert(mb_corpus.end(), prompt.end() - 4, prompt.end());
                    mb_corpus.insert(mb_corpus.end(), base_tokens.begin(), base_tokens.end());
                    // Separator
                    mb_corpus.push_back(499); mb_corpus.push_back(498); mb_corpus.push_back(497);
                    // Decoy continuation after exact same 4-token suffix + base_tokens[0]
                    mb_corpus.insert(mb_corpus.end(), prompt.end() - 4, prompt.end());
                    mb_corpus.push_back(base_tokens[0]);
                    mb_corpus.push_back((base_tokens[1] + 7) % 512);
                    mb_corpus.push_back((base_tokens[2] + 13) % 512);
                    mb_corpus.push_back((base_tokens[3] + 19) % 512);
                    mb_corpus.push_back((base_tokens[4] + 23) % 512);

                    FlashNextModel m_mbpld(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/"off", /*expert_cache_gb=*/0.0, /*enable_pld=*/true);
                    m_mbpld.add_suffix_corpus(mb_corpus.data(), static_cast<int>(mb_corpus.size()));
                    int tok = 0;
                    (void)m_mbpld.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                    std::vector<int> mb_tokens = {tok};
                    StepStats st{};
                    while (mb_tokens.size() < base_tokens.size()) {
                        std::vector<int> batch;
                        m_mbpld.forward_mtp_greedy(mb_tokens.back(), batch, &st);
                        for (int t : batch) {
                            if (mb_tokens.size() < base_tokens.size()) mb_tokens.push_back(t);
                        }
                    }
                    for (size_t i = 0; i < base_tokens.size(); ++i) {
                        if (mb_tokens[i] != base_tokens[i]) {
                            std::fprintf(stderr, "FAIL Multi-Branch PLD mismatch at token %zu: got %d expected %d\n",
                                         i, mb_tokens[i], base_tokens[i]);
                            return 1;
                        }
                    }
                    if (st.pld_hits <= 0) throw std::runtime_error("Expected Multi-Branch PLD hits > 0!");
                    std::printf("[PASS] Multi-Branch PLD 2-branch tree == M=1 Resident (20/20 exact, pld_hits=%d/%d)\n",
                                st.pld_hits, st.mtp_drafted);
                }

                // 9d. Default Adaptive tok/ms + BTV Optimal Tree Planner (no legacy DF2_CONF override) == M=1 Resident
                ::unsetenv("RAWMETAL_FNX_DF2_CONF");
                ::unsetenv("RAWMETAL_FNX_DF2_SPEC");
                {
                    FlashNextModel m_adp(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/df2_path, /*expert_cache_gb=*/0.0);
                    int tok = 0;
                    (void)m_adp.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                    std::vector<int> adp_tokens = {tok};
                    StepStats st{};
                    while (adp_tokens.size() < base_tokens.size()) {
                        std::vector<int> batch;
                        m_adp.forward_mtp_greedy(adp_tokens.back(), batch, &st);
                        for (int t : batch) {
                            if (adp_tokens.size() < base_tokens.size()) adp_tokens.push_back(t);
                        }
                    }
                    for (size_t i = 0; i < base_tokens.size(); ++i) {
                        if (adp_tokens[i] != base_tokens[i]) {
                            std::fprintf(stderr, "FAIL Adaptive BTV planner mismatch at token %zu: got %d expected %d\n",
                                         i, adp_tokens[i], base_tokens[i]);
                            return 1;
                        }
                    }
                    std::printf("[PASS] Adaptive tok/ms + BTV Optimal Tree Planner == M=1 Resident (20/20 exact, drafted=%d acc=%d)\n",
                                st.mtp_drafted, st.mtp_accepted);
                }
            }

            // ---- 10. Native qwen4exp GGUF MTP Sidecar (--no-dflash --mtp <sidecar.gguf>) == M=1 Resident ----
            {
                const std::string mtp_path = tmp_dir + "/qwen4exp-mtp-sidecar.gguf";
                {
                    constexpr uint64_t H = 2560, HC = 4, HCLR = 320, NFF = 640, NEXP = 256;
                    GgufWriter wm;
                    wm.add_str("general.architecture", "qwen4exp");
                    uint64_t mseed = 90001;
                    auto mput = [&](const std::string& name, std::vector<uint64_t> dims, GgmlType t, float scale, bool ones = false) {
                        auto& te = wm.add_tensor(name, dims, static_cast<uint32_t>(t));
                        const uint64_t cols = dims[0];
                        uint64_t rows = 1;
                        for (size_t i = 1; i < dims.size(); ++i) rows *= dims[i];
                        if (ones && t == GgmlType::F32) {
                            float* pf = reinterpret_cast<float*>(te.data.data());
                            for (uint64_t i = 0; i < rows * cols; ++i) pf[i] = scale;
                        } else {
                            fill_ggml_tensor(static_cast<uint32_t>(t), te.data.data(), static_cast<size_t>(rows),
                                             static_cast<size_t>(cols), mseed++, scale);
                        }
                    };
                    const std::string p = "blk.4.";
                    // Add optional shared_head_head OR reuse target lm_head_ with same hot-token scale so
                    // synthetic MTP gets real multi-token accepts (exercising n_keep >= 2 mtp_catchup!)
                    mput(p + "nextn.eh_proj.weight",      {2 * H, H},     GgmlType::IQ4_XS, 0.05f);
                    mput(p + "nextn.enorm.weight",        {H},            GgmlType::F32,    1.0f, true);
                    mput(p + "nextn.hnorm.weight",        {H, HC},        GgmlType::F32,    1.0f, true);
                    mput(p + "nextn.hc_head_norm.weight", {H, HC},        GgmlType::F32,    1.0f, true);
                    mput(p + "nextn.hc_head_down.weight", {HC * H, HCLR}, GgmlType::BF16,   0.04f);
                    mput(p + "nextn.hc_head_up.weight",   {HCLR, HC * H}, GgmlType::BF16,   0.04f);

                    mput(p + "hc_attn_norm.weight",   {H, HC},        GgmlType::F32,  1.0f, true);
                    mput(p + "hc_attn_down.weight",   {HC * H, HCLR}, GgmlType::BF16, 0.015f);
                    mput(p + "hc_attn_up.weight",     {HCLR, HC * H}, GgmlType::BF16, 0.015f);
                    mput(p + "hc_attn_inject.weight", {HC * H, HC},   GgmlType::BF16, 0.015f);

                    mput(p + "attn_q.weight",          {H, 12288}, GgmlType::Q4_K,   0.02f);
                    mput(p + "attn_k.weight",          {H, 512},   GgmlType::IQ4_NL, 0.02f);
                    mput(p + "attn_v.weight",          {H, 512},   GgmlType::IQ4_NL, 0.02f);
                    mput(p + "indexer.q_proj.weight",  {H, 512},   GgmlType::Q8_0,   0.02f);
                    mput(p + "indexer.k_proj.weight",  {H, 128},   GgmlType::Q8_0,   0.02f);
                    mput(p + "attn_q_norm.weight",     {256},      GgmlType::F32,    1.0f, true);
                    mput(p + "attn_k_norm.weight",     {256},      GgmlType::F32,    1.0f, true);
                    mput(p + "indexer.q_norm.weight",  {128},      GgmlType::F32,    1.0f, true);
                    mput(p + "indexer.k_norm.weight",  {128},      GgmlType::F32,    1.0f, true);
                    mput(p + "attn_output.weight",     {6144, H},  GgmlType::Q4_K,   0.02f);

                    mput(p + "hc_ffn_norm.weight",   {H, HC},        GgmlType::F32,  1.0f, true);
                    mput(p + "hc_ffn_down.weight",   {HC * H, HCLR}, GgmlType::BF16, 0.015f);
                    mput(p + "hc_ffn_up.weight",     {HCLR, HC * H}, GgmlType::BF16, 0.015f);
                    mput(p + "hc_ffn_inject.weight", {HC * H, HC},   GgmlType::BF16, 0.015f);

                    mput(p + "ffn_gate_inp.weight",       {H, NEXP}, GgmlType::BF16,   0.05f);
                    mput(p + "ffn_gate_inp_shexp.weight", {H, 1},    GgmlType::F32,    0.02f);
                    mput(p + "ffn_gate_shexp.weight",     {H, NFF},  GgmlType::IQ4_XS, 0.02f);
                    mput(p + "ffn_up_shexp.weight",       {H, NFF},  GgmlType::IQ4_XS, 0.02f);
                    mput(p + "ffn_down_shexp.weight",     {NFF, H},  GgmlType::IQ4_NL, 0.02f);

                    mput(p + "ffn_gate_exps.weight", {H, NFF, NEXP}, GgmlType::IQ3_XXS, 0.02f);
                    mput(p + "ffn_up_exps.weight",   {H, NFF, NEXP}, GgmlType::IQ3_XXS, 0.02f);
                    mput(p + "ffn_down_exps.weight", {NFF, H, NEXP}, GgmlType::IQ4_NL,  0.02f);
                    wm.write(mtp_path);
                }

                ::setenv("RAWMETAL_FNX_MTP_CONF", "0.0", 1);
                FlashNextModel m_mtp(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/"off",
                                     /*expert_cache_gb=*/0.0, /*enable_pld=*/false,
                                     /*mtp_path=*/mtp_path, /*mtp_depth=*/4);
                ::unsetenv("RAWMETAL_FNX_MTP_CONF");
                if (!m_mtp.has_native_mtp() || m_mtp.has_dflash() || !m_mtp.has_mtp() || m_mtp.mtp_depth() != 4) {
                    throw std::runtime_error("Native GGUF MTP sidecar failed to load!");
                }

                // 10a. Greedy 20/20 parity vs M=1 Resident (with full 4-token chained MTP drafting every round!)
                int tok = 0;
                (void)m_mtp.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
                std::vector<int> mtp_tokens = {tok};
                StepStats st{};
                while (mtp_tokens.size() < base_tokens.size()) {
                    std::vector<int> batch;
                    m_mtp.forward_mtp_greedy(mtp_tokens.back(), batch, &st);
                    if (batch.empty()) throw std::runtime_error("MTP forward_mtp_greedy returned 0 tokens!");
                    for (int t : batch) {
                        if (mtp_tokens.size() < base_tokens.size()) mtp_tokens.push_back(t);
                    }
                }
                for (size_t i = 0; i < base_tokens.size(); ++i) {
                    if (mtp_tokens[i] != base_tokens[i]) {
                        std::fprintf(stderr, "FAIL Native GGUF MTP mismatch at token %zu: got %d expected %d\n",
                                     i, mtp_tokens[i], base_tokens[i]);
                        return 1;
                    }
                }
                if (st.mtp_drafted <= 0) throw std::runtime_error("Expected MTP drafted > 0!");

                // 10b. Chunked prefill (32 tokens -> run_prefill_chunk + MTP catch-up) + reset() + lossless sampled MTP
                m_mtp.reset();
                std::vector<int> med_prompt(32);
                for (int i = 0; i < 32; ++i) med_prompt[static_cast<size_t>(i)] = 10 + ((i * 17) % 450);
                SamplerConfig sc;
                sc.temperature = 0.7f; sc.top_p = 0.95f; sc.top_k = 40; sc.seed = 77;
                Sampler sampler(sc);
                const float* plg = m_mtp.forward(med_prompt.data(), static_cast<int>(med_prompt.size()), nullptr);
                int cur = sampler.sample(plg, 512);
                sampler.observe(cur);
                int n_samp = 1;
                for (int r = 0; r < 4; ++r) {
                    std::vector<int> batch;
                    m_mtp.forward_mtp_sampled(cur, sampler, batch);
                    if (batch.empty()) throw std::runtime_error("MTP forward_mtp_sampled returned 0 tokens!");
                    for (int t : batch) {
                        if (t < 0 || t >= 512) throw std::runtime_error("MTP forward_mtp_sampled out-of-range token!");
                    }
                    cur = batch.back();
                    n_samp += static_cast<int>(batch.size());
                }
                std::printf("[PASS] Native GGUF MTP sidecar (blk.4 QSA+MoE+eh_proj, depth=4) == M=1 (20/20 exact, drafted=%d acc=%d, sampled=%d)\n",
                            st.mtp_drafted, st.mtp_accepted, n_samp);

                // 10c. Combined PLD + Native GGUF MTP handoff (exercises multi-token n_keep >= 2 mtp_catchup!)
                {
                    ::setenv("RAWMETAL_FNX_MTP_CONF", "0.0", 1);
                    FlashNextModel m_pld_mtp(ctx, shard1, /*max_seq_len=*/256, /*dflash_path=*/"off",
                                             /*expert_cache_gb=*/0.0, /*enable_pld=*/true,
                                             /*mtp_path=*/mtp_path, /*mtp_depth=*/4);
                    ::unsetenv("RAWMETAL_FNX_MTP_CONF");
                    std::vector<int> half_c = prompt;
                    half_c.insert(half_c.end(), base_tokens.begin(), base_tokens.begin() + 10);
                    m_pld_mtp.add_suffix_corpus(half_c.data(), static_cast<int>(half_c.size()));
                    int htok = 0;
                    (void)m_pld_mtp.forward(prompt.data(), static_cast<int>(prompt.size()), &htok);
                    std::vector<int> h_tokens = {htok};
                    StepStats hst{};
                    while (h_tokens.size() < base_tokens.size()) {
                        std::vector<int> batch;
                        m_pld_mtp.forward_mtp_greedy(h_tokens.back(), batch, &hst);
                        for (int t : batch) if (h_tokens.size() < base_tokens.size()) h_tokens.push_back(t);
                    }
                    if (h_tokens != base_tokens || hst.pld_hits <= 0) {
                        throw std::runtime_error("PLD + Native GGUF MTP handoff mismatch!");
                    }
                    std::printf("[PASS] Combined PLD + Native GGUF MTP handoff == M=1 (20/20 exact, pld_hits=%d, drafted=%d)\n",
                                hst.pld_hits, hst.mtp_drafted);
                }
            }

            // ---- 11. Flash-Next Native ANE Shared-Expert Build + Zero-Copy Co-Exec Prefill (128 tok) ----
            {
                std::string ane_shard1, ane_df2_unused;
                generate_synthetic_qwen4exp(tmp_dir + "/ane_model", ane_shard1, ane_df2_unused, /*shexp_scale=*/0.0015f);
                const std::string ane_dir = tmp_dir + "/synth_fnx_ane";
                AneBuildOptions bopt;
                bopt.model_dir = ane_shard1;
                bopt.out_dir = ane_dir;
                bopt.format = "nf4";
                bopt.rows = 256;
                bopt.conv4d = true;
                AneBuildResult bres = build_ane_mlps_native(bopt);
                if (!bres.ok || bres.built_layers != 4) {
                    throw std::runtime_error("Flash-Next build_ane_mlps_native failed: " + bres.error);
                }

                std::vector<int> ane_prompt(128);
                for (int i = 0; i < 128; ++i) ane_prompt[static_cast<size_t>(i)] = 3 + ((i * 31 + 5) % 480);

                FlashNextModel m_gpu(ctx, ane_shard1, /*max_seq_len=*/256, /*dflash_path=*/"off",
                                     /*expert_cache_gb=*/0.0, /*enable_pld=*/false,
                                     /*mtp_path=*/"off", /*mtp_depth=*/0, /*ane_models_dir=*/"off");
                FlashNextModel m_ane(ctx, ane_shard1, /*max_seq_len=*/256, /*dflash_path=*/"off",
                                     /*expert_cache_gb=*/0.0, /*enable_pld=*/false,
                                     /*mtp_path=*/"off", /*mtp_depth=*/0, /*ane_models_dir=*/ane_dir);
                if (!m_ane.has_ane()) {
                    throw std::runtime_error("FlashNextModel failed to load synthetic ANE pack at " + ane_dir);
                }

                int gpu_tok = 0, ane_tok = 0;
                const float* gpu_lg = m_gpu.forward(ane_prompt.data(), static_cast<int>(ane_prompt.size()), &gpu_tok);
                const float* ane_lg = m_ane.forward(ane_prompt.data(), static_cast<int>(ane_prompt.size()), &ane_tok);
                float max_diff = 0.0f, max_mag = 1e-5f;
                for (int i = 0; i < 512; ++i) {
                    if (!std::isfinite(ane_lg[i])) throw std::runtime_error("Non-finite ANE prefill logit!");
                    max_diff = std::max(max_diff, std::fabs(ane_lg[i] - gpu_lg[i]));
                    max_mag  = std::max(max_mag, std::fabs(gpu_lg[i]));
                }
                const float rel_diff = max_diff / max_mag;
                if (rel_diff > 5e-2f || ane_tok != gpu_tok) {
                    throw std::runtime_error("ANE shexp prefill parity failed: tok=" + std::to_string(ane_tok) +
                                             " expected=" + std::to_string(gpu_tok) +
                                             " rel_diff=" + std::to_string(rel_diff));
                }
                std::printf("[PASS] Flash-Next Native ANE shexp build (%.2fs, 4L NF4 r256-c4d) + 128-tok GPU||ANE prefill == GPU (tok=%d, rel_diff=%.2e)\n",
                            bres.elapsed_sec, ane_tok, rel_diff);
            }

            // ---- 12. Native MLX oQ4e-mtp Schema (zero-centered RMSNorm, separate block_inject_weight,
            //          sharded PLE shards.0..3 + weight_scale, split mtp.fc_embedding + mtp.fc_hidden) ----
            {
                const std::string mlx_dir = tmp_dir + "/synth_qwen4_oq4e_mtp";
                fs::create_directories(mlx_dir);
                constexpr int H = 2048, HC = 4, HCLR = 256, NFF = 512, NEXP = 16, VOC = 512;
                constexpr int NL = 4; // 3 GDN + 1 QSA (layer 3)
                constexpr int PLE_HD = H / 16; // 128

                // Write config.json matching mlx-community/Qwen4-35B-A3B-oQ4e-mtp
                {
                    std::ofstream cf(mlx_dir + "/config.json");
                    cf << R"({
  "model_type": "qwen4_moe",
  "eos_token_id": [2, 1],
  "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
  "text_config": {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "hc_count": 4,
    "hc_lowrank": 256,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "rms_norm_eps": 1e-6,
    "vocab_size": 512,
    "eos_token_id": 1,
    "mtp_num_hidden_layers": 1,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25 }
  }
})";
                }

                // Minimal Safetensors writer for Q4_G64 / BF16 / F32 / I64
                struct StEnt { std::string name, dtype; std::vector<int64_t> shape; std::vector<uint8_t> data; };
                std::vector<StEnt> ents;
                uint64_t sseed = 424242ull;
                auto next_f = [&](float sc) -> float {
                    sseed = sseed * 6364136223846793005ull + 1442695040888963407ull;
                    const float u = static_cast<float>((sseed >> 40) & 0xFFFFFFu) / static_cast<float>(1u << 24);
                    return (u * 2.0f - 1.0f) * sc;
                };
                auto f32_to_bf16 = [](float v) -> uint16_t {
                    uint32_t u = 0; std::memcpy(&u, &v, 4);
                    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                };
                auto add_f32_const = [&](const std::string& name, std::vector<int64_t> sh, float val) {
                    size_t n = 1; for (int64_t d : sh) n *= static_cast<size_t>(d);
                    StEnt e{name, "BF16", std::move(sh), std::vector<uint8_t>(n * 2u)};
                    uint16_t bv = f32_to_bf16(val);
                    uint16_t* p = reinterpret_cast<uint16_t*>(e.data.data());
                    for (size_t i = 0; i < n; ++i) p[i] = bv;
                    ents.push_back(std::move(e));
                };
                auto add_i64_vec = [&](const std::string& name, const std::vector<int64_t>& vals) {
                    StEnt e{name, "I64", {static_cast<int64_t>(vals.size())}, std::vector<uint8_t>(vals.size() * 8u)};
                    std::memcpy(e.data.data(), vals.data(), vals.size() * 8u);
                    ents.push_back(std::move(e));
                };
                auto add_mlx_q4 = [&](const std::string& base, std::vector<int64_t> logical_shape, float sc, int gs = 64) {
                    const int64_t cols = logical_shape.back();
                    size_t nrows = 1;
                    for (size_t i = 0; i + 1 < logical_shape.size(); ++i) nrows *= static_cast<size_t>(logical_shape[i]);
                    const size_t w_u32 = static_cast<size_t>(cols) / 8u;
                    const size_t n_grp = static_cast<size_t>(cols) / static_cast<size_t>(gs);
                    std::vector<int64_t> wsh = logical_shape; wsh.back() = static_cast<int64_t>(w_u32);
                    std::vector<int64_t> ssh = logical_shape; ssh.back() = static_cast<int64_t>(n_grp);
                    StEnt ew{base + ".weight", "U32", wsh, std::vector<uint8_t>(nrows * w_u32 * 4u)};
                    StEnt es{base + ".scales", "BF16", ssh, std::vector<uint8_t>(nrows * n_grp * 2u)};
                    StEnt eb{base + ".biases", "BF16", ssh, std::vector<uint8_t>(nrows * n_grp * 2u)};
                    uint32_t* wp = reinterpret_cast<uint32_t*>(ew.data.data());
                    uint16_t* sp = reinterpret_cast<uint16_t*>(es.data.data());
                    uint16_t* bp = reinterpret_cast<uint16_t*>(eb.data.data());
                    const uint16_t sc_b = f32_to_bf16(sc / 7.5f);
                    const uint16_t bi_b = f32_to_bf16(-sc);
                    for (size_t i = 0; i < nrows * n_grp; ++i) { sp[i] = sc_b; bp[i] = bi_b; }
                    for (size_t i = 0; i < nrows * w_u32; ++i) {
                        sseed = sseed * 6364136223846793005ull + 1442695040888963407ull;
                        wp[i] = static_cast<uint32_t>(sseed >> 32);
                    }
                    ents.push_back(std::move(ew));
                    ents.push_back(std::move(es));
                    ents.push_back(std::move(eb));
                };

                const std::string pfx = "language_model.model.";
                add_mlx_q4(pfx + "embed_tokens", {VOC, H}, 0.05f);
                add_mlx_q4("language_model.lm_head", {VOC, H}, 0.05f);
                // Zero-centered Qwen4ExpRMSNorm: stored around 0.0 (loader must auto-detect & add +1.0!)
                add_f32_const(pfx + "hyper_connection_mixer.hc_norm.weight", {HC * H}, 0.0f);
                add_mlx_q4(pfx + "hyper_connection_mixer.input_mix_weight_down", {HCLR, HC * H}, 0.02f);
                add_mlx_q4(pfx + "hyper_connection_mixer.input_mix_weight_up",   {HC * H, HCLR}, 0.02f);

                for (int l = 0; l < NL; ++l) {
                    const std::string lp = pfx + "layers." + std::to_string(l) + ".";
                    add_f32_const(lp + "attn_hyper_connection.hc_norm.weight", {HC * H}, 0.0f);
                    add_mlx_q4(lp + "attn_hyper_connection.input_mix_weight_down", {HCLR, HC * H}, 0.015f);
                    add_mlx_q4(lp + "attn_hyper_connection.block_inject_weight",   {HC,   HC * H}, 0.015f);
                    add_mlx_q4(lp + "attn_hyper_connection.input_mix_weight_up",   {HC * H, HCLR}, 0.015f);
                    if (l < 3) {
                        const int CONV = (2 * 16 + 32) * 128; // 8192
                        const int ZV   = 32 * 128;            // 4096
                        add_mlx_q4(lp + "linear_attn.in_proj_qkv", {CONV, H}, 0.015f);
                        add_mlx_q4(lp + "linear_attn.in_proj_z",   {ZV,   H}, 0.015f);
                        add_mlx_q4(lp + "linear_attn.in_proj_a",   {32,   H}, 0.015f);
                        add_mlx_q4(lp + "linear_attn.in_proj_b",   {32,   H}, 0.015f);
                        add_mlx_q4(lp + "linear_attn.out_proj",    {H,   ZV}, 0.015f);
                        add_f32_const(lp + "linear_attn.conv1d.weight", {CONV, 4}, 0.1f);
                        add_f32_const(lp + "linear_attn.dt_bias",       {32},      -1.0f);
                        add_f32_const(lp + "linear_attn.A_log",         {32},      -1.5f);
                        // linear_attn.norm is ALWAYS ones-centered!
                        add_f32_const(lp + "linear_attn.norm.weight",   {128},     1.0f);
                    } else {
                        add_mlx_q4(lp + "self_attn.q_proj", {16 * 2 * 256, H}, 0.015f);
                        add_mlx_q4(lp + "self_attn.k_proj", {2 * 256,      H}, 0.015f);
                        add_mlx_q4(lp + "self_attn.v_proj", {2 * 256,      H}, 0.015f);
                        add_mlx_q4(lp + "self_attn.o_proj", {H,      16 * 256}, 0.015f);
                        add_mlx_q4(lp + "self_attn.indexer.index_qk_proj", {640, H}, 0.015f);
                        add_f32_const(lp + "self_attn.q_norm.weight", {256}, 0.0f);
                        add_f32_const(lp + "self_attn.k_norm.weight", {256}, 0.0f);
                        add_f32_const(lp + "self_attn.indexer.q_layernorm.weight", {128}, 0.0f);
                        add_f32_const(lp + "self_attn.indexer.k_layernorm.weight", {128}, 0.0f);
                    }
                    add_f32_const(lp + "mlp_hyper_connection.hc_norm.weight", {HC * H}, 0.0f);
                    add_mlx_q4(lp + "mlp_hyper_connection.input_mix_weight_down", {HCLR, HC * H}, 0.015f);
                    add_mlx_q4(lp + "mlp_hyper_connection.block_inject_weight",   {HC,   HC * H}, 0.015f);
                    add_mlx_q4(lp + "mlp_hyper_connection.input_mix_weight_up",   {HC * H, HCLR}, 0.015f);
                    add_mlx_q4(lp + "mlp.gate",                     {NEXP, H},  0.03f);
                    add_mlx_q4(lp + "mlp.shared_expert_gate",       {1,    H},  0.02f);
                    add_mlx_q4(lp + "mlp.shared_expert.gate_proj",  {NFF,  H},  0.015f);
                    add_mlx_q4(lp + "mlp.shared_expert.up_proj",    {NFF,  H},  0.015f);
                    add_mlx_q4(lp + "mlp.shared_expert.down_proj",  {H,   NFF}, 0.015f);
                    add_mlx_q4(lp + "mlp.switch_mlp.gate_proj", {NEXP, NFF, H},   0.015f);
                    add_mlx_q4(lp + "mlp.switch_mlp.up_proj",   {NEXP, NFF, H},   0.015f);
                    add_mlx_q4(lp + "mlp.switch_mlp.down_proj", {NEXP, H,   NFF}, 0.015f);
                }

                // Sharded PLE (4 shards x 64 rows = 256 global rows, 16 heads x 16 rows each, group_size=32, weight_scale=0.5)
                {
                    const std::string pp = pfx + "layers.1.ple.";
                    add_mlx_q4(pp + "key_proj",   {HC * H, H}, 0.015f);
                    add_mlx_q4(pp + "value_proj", {H,      H}, 0.015f);
                    add_f32_const(pp + "norm_key.weight",   {HC * H}, 0.0f);
                    add_f32_const(pp + "norm_query.weight", {HC * H}, 0.0f);
                    add_f32_const(pp + "norm_conv.weight",  {HC * H}, 0.0f);
                    add_f32_const(pp + "conv1d.weight",     {HC * H, 4}, 0.05f);
                    add_i64_vec(pp + "ple_embedding.layer_multipliers", {23703573157769ll, 20109073645365ll, 8052911324071ll});
                    std::vector<int64_t> offs(16), vocs(16, 16);
                    for (int h = 0; h < 16; ++h) offs[h] = h * 16;
                    add_i64_vec(pp + "ple_embedding.ngram_heads_offsets", offs);
                    add_i64_vec(pp + "ple_embedding.ngram_heads_vocab_sizes", vocs);
                    add_f32_const(pp + "ple_embedding.ngram_embedding.weight_scale", {1}, 0.5f);
                    for (int s = 0; s < 4; ++s) {
                        add_mlx_q4(pp + "ple_embedding.ngram_embedding.shards." + std::to_string(s),
                                   {64, PLE_HD}, 0.04f, /*gs=*/32);
                    }
                }

                // Bundled split-FC MTP (mtp.fc_embedding + mtp.fc_hidden + mtp.layers.0 with separate block_inject_weight)
                {
                    add_f32_const("mtp.pre_fc_norm_embedding.weight", {H},      0.0f);
                    add_f32_const("mtp.pre_fc_norm_hidden.weight",    {HC * H}, 0.0f);
                    add_mlx_q4("mtp.fc_embedding", {H, H}, 0.02f);
                    add_mlx_q4("mtp.fc_hidden",    {H, H}, 0.02f);
                    add_f32_const("mtp.hyper_connection_mixer.hc_norm.weight", {HC * H}, 0.0f);
                    add_mlx_q4("mtp.hyper_connection_mixer.input_mix_weight_down", {HCLR, HC * H}, 0.02f);
                    add_mlx_q4("mtp.hyper_connection_mixer.input_mix_weight_up",   {HC * H, HCLR}, 0.02f);
                    const std::string mp = "mtp.layers.0.";
                    add_f32_const(mp + "attn_hyper_connection.hc_norm.weight", {HC * H}, 0.0f);
                    add_mlx_q4(mp + "attn_hyper_connection.input_mix_weight_down", {HCLR, HC * H}, 0.015f);
                    add_mlx_q4(mp + "attn_hyper_connection.block_inject_weight",   {HC,   HC * H}, 0.015f);
                    add_mlx_q4(mp + "attn_hyper_connection.input_mix_weight_up",   {HC * H, HCLR}, 0.015f);
                    add_mlx_q4(mp + "self_attn.q_proj", {16 * 2 * 256, H}, 0.015f);
                    add_mlx_q4(mp + "self_attn.k_proj", {2 * 256,      H}, 0.015f);
                    add_mlx_q4(mp + "self_attn.v_proj", {2 * 256,      H}, 0.015f);
                    add_mlx_q4(mp + "self_attn.o_proj", {H,      16 * 256}, 0.015f);
                    add_mlx_q4(mp + "self_attn.indexer.index_qk_proj", {640, H}, 0.015f);
                    add_f32_const(mp + "self_attn.q_norm.weight", {256}, 0.0f);
                    add_f32_const(mp + "self_attn.k_norm.weight", {256}, 0.0f);
                    add_f32_const(mp + "self_attn.indexer.q_layernorm.weight", {128}, 0.0f);
                    add_f32_const(mp + "self_attn.indexer.k_layernorm.weight", {128}, 0.0f);
                    add_f32_const(mp + "mlp_hyper_connection.hc_norm.weight", {HC * H}, 0.0f);
                    add_mlx_q4(mp + "mlp_hyper_connection.input_mix_weight_down", {HCLR, HC * H}, 0.015f);
                    add_mlx_q4(mp + "mlp_hyper_connection.block_inject_weight",   {HC,   HC * H}, 0.015f);
                    add_mlx_q4(mp + "mlp_hyper_connection.input_mix_weight_up",   {HC * H, HCLR}, 0.015f);
                    add_mlx_q4(mp + "mlp.gate",                     {NEXP, H},  0.03f);
                    add_mlx_q4(mp + "mlp.shared_expert_gate",       {1,    H},  0.02f);
                    add_mlx_q4(mp + "mlp.shared_expert.gate_proj",  {NFF,  H},  0.015f);
                    add_mlx_q4(mp + "mlp.shared_expert.up_proj",    {NFF,  H},  0.015f);
                    add_mlx_q4(mp + "mlp.shared_expert.down_proj",  {H,   NFF}, 0.015f);
                    add_mlx_q4(mp + "mlp.switch_mlp.gate_proj", {NEXP, NFF, H},   0.015f);
                    add_mlx_q4(mp + "mlp.switch_mlp.up_proj",   {NEXP, NFF, H},   0.015f);
                    add_mlx_q4(mp + "mlp.switch_mlp.down_proj", {NEXP, H,   NFF}, 0.015f);
                }
                (void)next_f;

                // Serialize single model.safetensors with 64-byte aligned tensor offsets
                {
                    uint64_t off = 0;
                    std::string hdr = "{";
                    for (size_t i = 0; i < ents.size(); ++i) {
                        off = (off + 63ull) & ~63ull;
                        const uint64_t end = off + ents[i].data.size();
                        if (i > 0) hdr += ",";
                        hdr += "\"" + ents[i].name + "\":{\"dtype\":\"" + ents[i].dtype + "\",\"shape\":[";
                        for (size_t d = 0; d < ents[i].shape.size(); ++d) {
                            if (d > 0) hdr += ",";
                            hdr += std::to_string(ents[i].shape[d]);
                        }
                        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
                        off = end;
                    }
                    hdr += "}";
                    while (((8u + hdr.size()) & 63u) != 0u) hdr.push_back(' ');
                    std::ofstream sf(mlx_dir + "/model.safetensors", std::ios::binary);
                    const uint64_t hl = static_cast<uint64_t>(hdr.size());
                    sf.write(reinterpret_cast<const char*>(&hl), 8);
                    sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
                    uint64_t cur = 0;
                    std::vector<char> pad(64, 0);
                    for (const auto& e : ents) {
                        const uint64_t aligned = (cur + 63ull) & ~63ull;
                        if (aligned > cur) sf.write(pad.data(), static_cast<std::streamsize>(aligned - cur));
                        sf.write(reinterpret_cast<const char*>(e.data.data()), static_cast<std::streamsize>(e.data.size()));
                        cur = aligned + e.data.size();
                    }
                }

                std::vector<int> mp_prompt(32);
                for (int i = 0; i < 32; ++i) mp_prompt[static_cast<size_t>(i)] = 5 + ((i * 23 + 7) % 480);

                // Baseline M=1 (NO_PF + no MTP)
                ::setenv("RAWMETAL_FNX_NO_PF", "1", 1);
                FlashNextModel m_ref(ctx, mlx_dir, /*max_seq_len=*/256, "off", 0.0, false, "off", 0);
                int rtok = 0;
                const float* rlg = m_ref.forward(mp_prompt.data(), static_cast<int>(mp_prompt.size()), &rtok);
                std::vector<float> ref_lg(rlg, rlg + VOC);
                std::vector<int> ref_seq = {rtok};
                for (int s = 1; s < 16; ++s) ref_seq.push_back(m_ref.forward_greedy(ref_seq.back()));
                ::unsetenv("RAWMETAL_FNX_NO_PF");

                // Prefill + Split-FC MTP (depth=3, conf=0.0)
                ::setenv("RAWMETAL_FNX_MTP_CONF", "0.0", 1);
                FlashNextModel m_oq4(ctx, mlx_dir, /*max_seq_len=*/256, "off", 0.0, false, "auto", 3);
                ::unsetenv("RAWMETAL_FNX_MTP_CONF");
                if (!m_oq4.has_native_mtp() || m_oq4.mtp_depth() != 3) {
                    throw std::runtime_error("oQ4e-mtp split-FC MTP failed to load!");
                }
                int otok = 0;
                const float* olg = m_oq4.forward(mp_prompt.data(), static_cast<int>(mp_prompt.size()), &otok);
                float md = 0.0f, mm = 1e-5f;
                for (int i = 0; i < VOC; ++i) {
                    if (!std::isfinite(olg[i])) throw std::runtime_error("oQ4e-mtp non-finite logit!");
                    md = std::max(md, std::fabs(olg[i] - ref_lg[static_cast<size_t>(i)]));
                    mm = std::max(mm, std::fabs(ref_lg[static_cast<size_t>(i)]));
                }
                if (md / mm > 2e-2f || otok != rtok) {
                    throw std::runtime_error("oQ4e-mtp PF vs NO_PF mismatch: rel=" + std::to_string(md / mm));
                }
                std::vector<int> oq4_seq = {otok};
                StepStats ost{};
                while (oq4_seq.size() < ref_seq.size()) {
                    std::vector<int> batch;
                    m_oq4.forward_mtp_greedy(oq4_seq.back(), batch, &ost);
                    if (batch.empty()) throw std::runtime_error("oQ4e-mtp forward_mtp_greedy returned 0 tokens!");
                    for (int t : batch) if (oq4_seq.size() < ref_seq.size()) oq4_seq.push_back(t);
                }
                if (oq4_seq != ref_seq || ost.mtp_drafted <= 0) {
                    throw std::runtime_error("oQ4e-mtp split-FC MTP decode parity mismatch!");
                }
                std::printf("[PASS] MLX oQ4e-mtp schema (zero+1 RMSNorm, separate block_inject, 4-shard PLE+scale, split fc_emb+fc_hid MTP) == M=1 (16/16 exact, rel=%.2e, drafted=%d)\n",
                            md / mm, ost.mtp_drafted);
            }

            std::printf("ALL FLASHNEXT E2E TESTS PASSED!\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL E2E: %s\n", e.what());
        rc = 1;
    }

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    return rc;
}
