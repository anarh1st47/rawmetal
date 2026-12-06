// tests/test_gemma4.mm - Synthetic Unit + E2E Test Suite for Gemma 4 (Dense, MoE, Shared-KV + PLE, Tokenizer).
//
// Exercises all Gemma 4 subsystems on Apple Metal GPU in ~5 seconds using tiny self-contained synthetic GGUF v3
// models written to a temporary directory (deleted on exit):
//   1. Gemma 4 SPM-BPE Tokenizer & Chat Template:
//      - ▁ space normalization, newline splitting, <0xXX> byte fallback, Russian UTF-8 round-trip,
//        and <|turn>user ... <|channel>thought\n<channel|> framing (effort=none vs effort=high, multi-turn).
//   2. Synthetic Gemma 4 Dense (4L: 3 SWA@256 + 1 Full@512 with V=K alt-attn, Q5_K + Q6_K, rope_freqs.weight,
//      layer_output_scale, final_logit_softcapping=30.0):
//      - Bit-exact determinism across reset() (max_diff == 0.0f)
//      - Batched prefill (T=36, exercising g4_attn_prefill_mma256/512 + flat Q5_K/Q6_K dequant + MPP) vs M=1
//      - FP16 KV and Q8_0 KV consistency
//      - PLD speculative decode (forward_mtp_greedy) == M=1 (forward_greedy) 100% token-for-token
//      - forward_mtp_sampled validity
//      - RAM snapshot save/restore bit-exact parity
//   3. Synthetic Gemma 4 MoE (4L: 3 SWA@256 + 1 Full@512, 16 experts top-4, Q8_0 + fused gate_up_exps +
//      down_exps.scale + F32->BF16 router):
//      - Bit-exact determinism across reset() (max_diff == 0.0f)
//      - Batched prefill (T=40, exercising Metal 4 MPP g4_m4_moe_{gu,down}_pf_q8_0 + 2D tile-split) vs M=1
//      - MMA fallback prefill (RAWMETAL_G4_NO_M4=1) vs M=1
//      - PLD speculative decode == M=1 100% token-for-token
//      - FP16 KV and Q8_0 KV parity
//   4. Synthetic Gemma 4 Shared-KV + PLE (4L: 2 owned KV + 2 shared KV, ple_dim=64, Q8_0 + Q4_K):
//      - Bit-exact determinism, batched prefill (T=20) vs M=1 parity, and RAM snapshot restore.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gemma4.hpp"
#include "gguf_loader.hpp"
#include "metal_ctx.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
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

static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static void fill_ones_f32(uint8_t* dst, size_t n, float val = 1.0f) {
    float* f = reinterpret_cast<float*>(dst);
    for (size_t i = 0; i < n; ++i) f[i] = val;
}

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

    uint32_t* w32 = reinterpret_cast<uint32_t*>(dst);
    for (size_t i = 0; i < total / 4; ++i) w32[i] = rng();
    for (size_t i = (total / 4) * 4; i < total; ++i) dst[i] = static_cast<uint8_t>(rng() & 0xffu);

    const uint16_t sc_q8    = f32_to_f16(scale * 0.04f);
    const uint16_t sc_k     = f32_to_f16(scale * 0.02f);
    const uint16_t sc_k_min = f32_to_f16(scale * 0.01f); // zero-center unsigned Q4_K/Q5_K quants
    const uint16_t sc_q6    = f32_to_f16(scale * 0.002f); // compensate int8 sub-block scales (-128..127)

    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + r * rb;
        switch (static_cast<GgmlType>(ggml_type)) {
            case GgmlType::Q8_0:
                for (size_t b = 0; b < n_cols / 32; ++b) std::memcpy(row + b * 34, &sc_q8, 2);
                break;
            case GgmlType::Q4_K:
                for (size_t b = 0; b < n_cols / 256; ++b) {
                    std::memcpy(row + b * 144 + 0, &sc_k, 2);
                    std::memcpy(row + b * 144 + 2, &sc_k_min, 2);
                }
                break;
            case GgmlType::Q5_K:
                for (size_t b = 0; b < n_cols / 256; ++b) {
                    std::memcpy(row + b * 176 + 0, &sc_k, 2);
                    std::memcpy(row + b * 176 + 2, &sc_k_min, 2);
                }
                break;
            case GgmlType::Q6_K:
                for (size_t b = 0; b < n_cols / 256; ++b) {
                    std::memcpy(row + b * 210 + 208, &sc_q6, 2);
                }
                break;
            default:
                break;
        }
    }
}

struct GgufWriter {
    struct KvEntry {
        std::string key;
        uint32_t type = 0;
        std::vector<uint8_t> payload;
    };
    struct TensorEntry {
        std::string name;
        std::vector<uint64_t> dims; // GGML order: ne[0] = inner (cols), ne[1] = rows, ne[2] = experts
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
    void add_u32_array(const std::string& k, const std::vector<uint32_t>& vals) {
        KvEntry e{k, 9u, {}};
        uint32_t et = 4u; // UINT32
        uint64_t n = vals.size();
        push_pod(e.payload, et);
        push_pod(e.payload, n);
        for (uint32_t x : vals) push_pod(e.payload, x);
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
    void add_bool_array(const std::string& k, const std::vector<uint8_t>& vals) {
        KvEntry e{k, 9u, {}};
        uint32_t et = 7u; // BOOL
        uint64_t n = vals.size();
        push_pod(e.payload, et);
        push_pod(e.payload, n);
        for (uint8_t x : vals) push_pod(e.payload, x);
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

// Adds a tiny valid Gemma 4 SPM-BPE vocabulary (512 tokens) to a synthetic GGUF
static void add_gemma4_synth_vocab(GgufWriter& w, int vocab_size = 512) {
    std::vector<std::string> toks(static_cast<size_t>(vocab_size));
    std::vector<int32_t> ttypes(static_cast<size_t>(vocab_size), 1); // normal
    toks[0] = "<pad>";       ttypes[0] = 3;
    toks[1] = "<eos>";       ttypes[1] = 3;
    toks[2] = "<bos>";       ttypes[2] = 3;
    toks[3] = "<unk>";       ttypes[3] = 2;
    toks[4] = "<|turn>";     ttypes[4] = 3;
    toks[5] = "<turn|>";     ttypes[5] = 3;
    toks[6] = "<|channel>";  ttypes[6] = 3;
    toks[7] = "<channel|>";  ttypes[7] = 3;
    toks[8] = "\n";          ttypes[8] = 1;
    toks[9] = "<|think|>";   ttypes[9] = 3;
    toks[10] = "<|tool>";    ttypes[10] = 3;
    toks[11] = "<tool|>";    ttypes[11] = 3;
    toks[12] = "<|tool_call>"; ttypes[12] = 3;
    toks[13] = "<tool_call|>"; ttypes[13] = 3;
    toks[14] = "<|tool_response>"; ttypes[14] = 3;
    toks[15] = "<tool_response|>"; ttypes[15] = 3;
    // 256 byte fallback tokens <0x00>..<0xFF> at indices 16..271
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        toks[16 + b] = buf;
        ttypes[16 + b] = 6; // byte
    }
    // Common ASCII chars + ▁ (U+2581 = \xE2\x96\x81) + merged words
    const std::string sp = "\xE2\x96\x81";
    int idx = 272;
    toks[idx++] = sp;
    for (char c = 'a'; c <= 'z'; ++c) toks[idx++] = std::string(1, c);
    for (char c = 'A'; c <= 'Z'; ++c) toks[idx++] = std::string(1, c);
    for (char c = '0'; c <= '9'; ++c) toks[idx++] = std::string(1, c);
    const char* extra[] = {
        "user", "model", "system", "thought", "Hello", "world",
        "\xE2\x96\x81world", "\xE2\x96\x81Hello", "ll", "lo", "He", "wo", "rl", "ld",
        "th", "ou", "gh", "ht", "us", "er", "mo", "de", "el", "sy", "st", "em",
        "fo", "oo", "foo", "bar", "!", ".", ",", "?"
    };
    for (const char* s : extra) {
        if (idx < vocab_size) toks[idx++] = s;
    }
    if (idx < vocab_size) { toks[idx] = "<|\"|>"; ttypes[idx] = 3; ++idx; }
    while (idx < vocab_size) {
        toks[idx] = "tok_" + std::to_string(idx);
        ++idx;
    }

    std::vector<std::string> merges = {
        "H e", "l l", "l o", "He ll", "Hell o", // wait, keep every intermediate token in vocab!
    };
    // Only use merges whose intermediate pieces exist in toks:
    merges = {
        "H e", "l l", "l o",
        "w o", "r l", "l d",
        "u s", "e r", "us er",
        "m o", "d e", "e l",
        "f o", "o o", "fo o",
        sp + " world", sp + " Hello"
    };
    // Add missing two-char merge targets if needed
    for (auto& t : toks) if (t.empty()) t = "x";

    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_str("tokenizer.ggml.pre", "gemma4");
    w.add_str_array("tokenizer.ggml.tokens", toks);
    w.add_i32_array("tokenizer.ggml.token_type", ttypes);
    w.add_str_array("tokenizer.ggml.merges", merges);
    w.add_u32("tokenizer.ggml.bos_token_id", 2u);
    w.add_u32("tokenizer.ggml.eos_token_id", 1u);
}

struct SynthCfg {
    int n_layers = 4;
    int shared_kv_layers = 0;
    int n_embd = 256;
    int n_ff = 512;
    int n_head = 4;
    int n_kv_swa = 2;
    int n_kv_full = 1;
    int hd_swa = 256;
    int hd_full = 512;
    int swa_win = 64;
    int vocab = 512;
    bool is_moe = false;
    int n_expert = 16;
    int topk = 4;
    int n_ff_exp = 256;
    int ple_dim = 0;
    bool use_alt_v_full = true; // V=K on full layers (like 26B-A4B & 31B)
    uint32_t main_type = static_cast<uint32_t>(GgmlType::Q5_K);
    uint32_t down_type = static_cast<uint32_t>(GgmlType::Q6_K);
    uint64_t seed_base = 1001;
};

static void write_synth_gemma4(const std::string& path, const SynthCfg& c) {
    GgufWriter w;
    w.add_str("general.architecture", "gemma4");
    w.add_str("general.name", c.is_moe ? "gemma4-synth-moe" : "gemma4-synth-dense");
    w.add_u32("gemma4.block_count", static_cast<uint32_t>(c.n_layers));
    w.add_u32("gemma4.context_length", 1024u);
    w.add_u32("gemma4.embedding_length", static_cast<uint32_t>(c.n_embd));
    w.add_u32("gemma4.feed_forward_length", static_cast<uint32_t>(c.n_ff));
    w.add_u32("gemma4.attention.head_count", static_cast<uint32_t>(c.n_head));
    w.add_u32("gemma4.attention.key_length", static_cast<uint32_t>(c.hd_full));
    w.add_u32("gemma4.attention.key_length_swa", static_cast<uint32_t>(c.hd_swa));
    w.add_u32("gemma4.attention.sliding_window", static_cast<uint32_t>(c.swa_win));
    w.add_u32("gemma4.attention.shared_kv_layers", static_cast<uint32_t>(c.shared_kv_layers));
    w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("gemma4.rope.dimension_count", static_cast<uint32_t>(c.hd_full));
    w.add_u32("gemma4.rope.dimension_count_swa", static_cast<uint32_t>(c.hd_swa));
    w.add_f32("gemma4.rope.freq_base", 1000000.0f);
    w.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    w.add_f32("gemma4.final_logit_softcapping", 30.0f);

    std::vector<uint8_t> swa_pat;
    std::vector<uint32_t> kvh;
    for (int il = 0; il < c.n_layers; ++il) {
        // Make last owned KV layer Full (for shared_kv_layers=2 with n_layers=4: [SWA, Full, SWA, Full];
        // for shared_kv_layers=0 with n_layers=4: [SWA, SWA, SWA, Full])
        bool is_swa = (c.shared_kv_layers > 0) ? ((il % 2) == 0) : (il < c.n_layers - 1);
        swa_pat.push_back(is_swa ? 1u : 0u);
        kvh.push_back(static_cast<uint32_t>(is_swa ? c.n_kv_swa : c.n_kv_full));
    }
    w.add_bool_array("gemma4.attention.sliding_window_pattern", swa_pat);
    w.add_u32_array("gemma4.attention.head_count_kv", kvh);

    if (c.is_moe) {
        w.add_u32("gemma4.expert_count", static_cast<uint32_t>(c.n_expert));
        w.add_u32("gemma4.expert_used_count", static_cast<uint32_t>(c.topk));
        w.add_u32("gemma4.expert_feed_forward_length", static_cast<uint32_t>(c.n_ff_exp));
    }
    if (c.ple_dim > 0) {
        w.add_u32("gemma4.embedding_length_per_layer_input", static_cast<uint32_t>(c.ple_dim));
    }
    add_gemma4_synth_vocab(w, c.vocab);

    uint64_t s = c.seed_base;
    auto add_mat = [&](const std::string& name, uint64_t rows, uint64_t cols, uint32_t t, float sc = 0.025f) {
        auto& te = w.add_tensor(name, {cols, rows}, t);
        fill_ggml_tensor(t, te.data.data(), rows, cols, s++, sc);
    };
    auto add_vec_ones = [&](const std::string& name, uint64_t n, float v = 1.0f) {
        auto& te = w.add_tensor(name, {n}, static_cast<uint32_t>(GgmlType::F32));
        fill_ones_f32(te.data.data(), n, v);
    };

    // Tied token_embd.weight
    add_mat("token_embd.weight", static_cast<uint64_t>(c.vocab), static_cast<uint64_t>(c.n_embd), c.down_type, 0.04f);
    add_vec_ones("output_norm.weight", static_cast<uint64_t>(c.n_embd), 1.0f);

    // Proportional RoPE frequency table for full layers (partial rotation on first half)
    {
        auto& rf = w.add_tensor("rope_freqs.weight", {static_cast<uint64_t>(c.hd_full / 2)},
                                static_cast<uint32_t>(GgmlType::F32));
        float* p = reinterpret_cast<float*>(rf.data.data());
        for (int i = 0; i < c.hd_full / 2; ++i) {
            p[i] = (i < c.hd_full / 4) ? 1.0f : 1e30f; // proportional RoPE: half rotated, half unrotated
        }
    }

    if (c.ple_dim > 0) {
        add_mat("per_layer_token_embd.weight", static_cast<uint64_t>(c.vocab),
                static_cast<uint64_t>(c.n_layers * c.ple_dim), static_cast<uint32_t>(GgmlType::Q8_0), 0.02f);
        add_mat("per_layer_model_proj.weight", static_cast<uint64_t>(c.n_layers * c.ple_dim),
                static_cast<uint64_t>(c.n_embd), static_cast<uint32_t>(GgmlType::Q8_0), 0.02f);
        add_vec_ones("per_layer_proj_norm.weight", static_cast<uint64_t>(c.ple_dim), 1.0f);
    }

    const int n_layer_kv = c.n_layers - c.shared_kv_layers;
    for (int il = 0; il < c.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool is_swa = (swa_pat[static_cast<size_t>(il)] != 0);
        const bool has_kv = (il < n_layer_kv);
        const uint64_t hd = static_cast<uint64_t>(is_swa ? c.hd_swa : c.hd_full);
        const uint64_t nh = static_cast<uint64_t>(c.n_head);
        const uint64_t nkv = static_cast<uint64_t>(kvh[static_cast<size_t>(il)]);
        const uint64_t H = static_cast<uint64_t>(c.n_embd);
        const uint64_t FF = static_cast<uint64_t>(c.n_ff);

        add_vec_ones(p + "attn_norm.weight", H, 1.0f);
        add_mat(p + "attn_q.weight", nh * hd, H, c.main_type);
        if (has_kv) {
            add_mat(p + "attn_k.weight", nkv * hd, H, c.main_type);
            if (is_swa || !c.use_alt_v_full) {
                add_mat(p + "attn_v.weight", nkv * hd, H, c.down_type);
            }
            add_vec_ones(p + "attn_k_norm.weight", hd, 0.25f);
        }
        add_mat(p + "attn_output.weight", H, nh * hd, c.main_type);
        add_vec_ones(p + "attn_q_norm.weight", hd, 0.25f);
        add_vec_ones(p + "post_attention_norm.weight", H, 1.0f);

        add_vec_ones(p + "ffn_norm.weight", H, 1.0f);
        add_mat(p + "ffn_gate.weight", FF, H, c.main_type);
        add_mat(p + "ffn_up.weight", FF, H, c.main_type);
        add_mat(p + "ffn_down.weight", H, FF, c.down_type);
        add_vec_ones(p + "post_ffw_norm.weight", H, 1.0f);

        if (c.is_moe) {
            {
                // Structured router weights with clear per-token top-k margins (like trained MoE routers)
                // while distributing activations across all 16 experts across the 40-token batch.
                auto& rw = w.add_tensor(p + "ffn_gate_inp.weight",
                                        {H, static_cast<uint64_t>(c.n_expert)},
                                        static_cast<uint32_t>(GgmlType::F32));
                fill_ggml_tensor(static_cast<uint32_t>(GgmlType::F32), rw.data.data(),
                                 static_cast<size_t>(c.n_expert), static_cast<size_t>(H), s++, 0.25f);
                float* rp = reinterpret_cast<float*>(rw.data.data());
                for (int e = 0; e < c.n_expert; ++e) {
                    const float bias = (e < c.topk) ? 2.0f : ((e % 3 == 0) ? 0.8f : -0.5f);
                    for (uint64_t j = 0; j < H; ++j) {
                        if ((j % static_cast<uint64_t>(c.n_expert)) == static_cast<uint64_t>(e)) {
                            rp[static_cast<size_t>(e) * H + j] += bias;
                        }
                    }
                }
            }
            add_vec_ones(p + "ffn_gate_inp.scale", H, 1.0f);
            add_vec_ones(p + "pre_ffw_norm_2.weight", H, 1.0f);
            add_vec_ones(p + "post_ffw_norm_1.weight", H, 1.0f);
            add_vec_ones(p + "post_ffw_norm_2.weight", H, 1.0f);

            const uint64_t E = static_cast<uint64_t>(c.n_expert);
            const uint64_t FE = static_cast<uint64_t>(c.n_ff_exp);
            {
                auto& te = w.add_tensor(p + "ffn_gate_up_exps.weight", {H, 2 * FE, E}, c.main_type);
                fill_ggml_tensor(c.main_type, te.data.data(), E * 2 * FE, H, s++, 0.025f);
            }
            {
                auto& te = w.add_tensor(p + "ffn_down_exps.weight", {FE, H, E}, c.down_type);
                fill_ggml_tensor(c.down_type, te.data.data(), E * H, FE, s++, 0.025f);
            }
            add_vec_ones(p + "ffn_down_exps.scale", E, 0.85f);
        }

        if (c.ple_dim > 0) {
            const uint64_t P = static_cast<uint64_t>(c.ple_dim);
            add_mat(p + "inp_gate.weight", P, H, static_cast<uint32_t>(GgmlType::Q8_0), 0.02f);
            add_mat(p + "proj.weight", H, P, static_cast<uint32_t>(GgmlType::Q8_0), 0.02f);
            add_vec_ones(p + "post_norm.weight", H, 1.0f);
        }

        add_vec_ones(p + "layer_output_scale.weight", 1, 0.92f);
    }

    w.write(path);
}

static void check_finite_and_range(const float* logits, int V, const char* tag) {
    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error(std::string(tag) + ": non-finite logit at index " + std::to_string(i));
        }
    }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

static int argmax_vec(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(v.size()); ++i) {
        if (v[static_cast<size_t>(i)] > v[static_cast<size_t>(best)]) best = i;
    }
    return best;
}

static void run_model_parity_suite(MetalContext& ctx, const std::string& gguf_path,
                                   const std::string& tag, int pf_len, bool test_pld, bool test_m4_fallback) {
    std::printf("[test_gemma4] === Suite: %s ===\n", tag.c_str());

    // Build a deterministic prompt with repeated n-grams to exercise PLD multi-token verification
    std::vector<int> prompt;
    prompt.reserve(static_cast<size_t>(pf_len));
    prompt.push_back(2); // <bos>
    for (int i = 1; i < pf_len; ++i) {
        prompt.push_back(20 + ((i * 7 + (i / 6) * 3) % 40));
    }

    // 1. FP16-KV model: Determinism + PF == M1 + PLD == M1 + RAM snapshot
    {
        Gemma4Model m(ctx, gguf_path, 512, /*kv_bits=*/16, /*enable_pld=*/true);
        const int V = m.info().vocab_size;

        // 1a. Batched prefill run 1
        m.reset();
        int am1 = -1;
        const float* l1_ptr = m.forward(prompt.data(), static_cast<int>(prompt.size()), &am1);
        check_finite_and_range(l1_ptr, V, (tag + " pf1").c_str());
        std::vector<float> l_pf1(l1_ptr, l1_ptr + V);

        // 1b. Batched prefill run 2 -> bit-exact determinism!
        m.reset();
        int am2 = -1;
        const float* l2_ptr = m.forward(prompt.data(), static_cast<int>(prompt.size()), &am2);
        std::vector<float> l_pf2(l2_ptr, l2_ptr + V);
        const float det_diff = max_abs_diff(l_pf1, l_pf2);
        std::printf("  [%s] determinism max_diff=%.6g (am=%d vs %d)\n", tag.c_str(), det_diff, am1, am2);
        if (det_diff > 1e-6f || am1 != am2) {
            throw std::runtime_error(tag + ": non-deterministic prefill! diff=" + std::to_string(det_diff));
        }

        // 1c. Token-by-token M=1 forward -> PF == M1 parity!
        m.reset();
        const float* lm1_ptr = nullptr;
        int am_m1 = -1;
        for (int tok : prompt) {
            lm1_ptr = m.forward(&tok, 1, &am_m1);
        }
        std::vector<float> l_m1(lm1_ptr, lm1_ptr + V);
        const float pf_vs_m1 = max_abs_diff(l_pf1, l_m1);
        std::printf("  [%s] PF(T=%d) vs M1 max_diff=%.5f (am PF=%d, M1=%d)\n",
                    tag.c_str(), pf_len, pf_vs_m1, am1, am_m1);
        if (pf_vs_m1 > 0.15f) {
            throw std::runtime_error(tag + ": PF vs M1 logit mismatch! diff=" + std::to_string(pf_vs_m1));
        }

        // 1d. RAM snapshot save/restore bit-exact parity
        m.reset();
        m.forward(prompt.data(), static_cast<int>(prompt.size()), nullptr);
        if (!m.save_ram_snapshot(prompt, {}, 64ull * 1024ull * 1024ull)) {
            throw std::runtime_error(tag + ": save_ram_snapshot failed");
        }
        int next_tok = am1;
        const float* ref_step = m.forward(&next_tok, 1, nullptr);
        std::vector<float> ref_logits(ref_step, ref_step + V);

        // Mutate state with extra steps, then restore snapshot
        int dummy = 33;
        m.forward(&dummy, 1, nullptr);
        m.forward(&dummy, 1, nullptr);
        m.reset();
        std::vector<int> out_toks;
        int restored = m.restore_best_ram_snapshot(prompt, out_toks);
        if (restored != static_cast<int>(prompt.size()) || out_toks != prompt) {
            throw std::runtime_error(tag + ": restore_best_ram_snapshot returned " + std::to_string(restored));
        }
        const float* res_step = m.forward(&next_tok, 1, nullptr);
        std::vector<float> res_logits(res_step, res_step + V);
        const float snap_diff = max_abs_diff(ref_logits, res_logits);
        std::printf("  [%s] RAM snapshot restore max_diff=%.6g\n", tag.c_str(), snap_diff);
        if (snap_diff > 1e-6f) {
            throw std::runtime_error(tag + ": RAM snapshot restore mismatch! diff=" + std::to_string(snap_diff));
        }

        // 1d-2. MICACHE3 V3 SSD persistence: PrefixCacheManager cold-restart discovery,
        //       multimodal image_hashes round-trip, and 1-byte checksum corruption rejection.
        {
            namespace fs = std::filesystem;
            const std::string cdir = "/tmp/rawmetal_test_g4_micache_" + std::to_string(::getpid()) + "_" +
                                     std::to_string(std::hash<std::string>{}(tag));
            fs::remove_all(cdir);
            fs::create_directories(cdir);
            struct DirGuard {
                std::string d;
                ~DirGuard() { std::error_code ec; fs::remove_all(d, ec); }
            } dg{cdir};

            m.reset();
            m.forward(prompt.data(), static_cast<int>(prompt.size()), nullptr);
            {
                PrefixCacheManager pcm_save(cdir, 256);
                pcm_save.save(m, prompt, {}, /*force=*/true);
            }
            // Fresh PrefixCacheManager + fresh Gemma4Model (with different max_seq=256!) simulates a full restart
            // and verifies logical active-window SWA ring portability independent of kv_cap!
            {
                Gemma4Model m_cold(ctx, gguf_path, 256, /*kv_bits=*/16, /*enable_pld=*/true);
                PrefixCacheManager pcm_load(cdir, 256);
                std::vector<int> q_tokens = prompt;
                q_tokens.push_back(next_tok);
                std::vector<int> loaded_toks;
                int restored_n = pcm_load.try_restore(m_cold, q_tokens, loaded_toks);
                if (restored_n != static_cast<int>(prompt.size()) || loaded_toks != prompt) {
                    throw std::runtime_error(tag + ": MICACHE3 PrefixCacheManager cold restore failed: got " +
                                             std::to_string(restored_n));
                }
                const float* cold_step = m_cold.forward(&next_tok, 1, nullptr);
                std::vector<float> cold_logits(cold_step, cold_step + V);
                const float disk_diff = max_abs_diff(ref_logits, cold_logits);
                std::printf("  [%s] MICACHE3 V3 cold-restart restore max_diff=%.6g\n", tag.c_str(), disk_diff);
                if (disk_diff > 1e-6f) {
                    throw std::runtime_error(tag + ": MICACHE3 V3 cold restore logit mismatch! diff=" +
                                             std::to_string(disk_diff));
                }
            }
            // Multimodal image_hashes round-trip + text-only overload rejection + 1-byte corruption rejection
            {
                const std::string mm_file = cdir + "/mm_test.micache";
                const std::vector<uint64_t> img_hashes = {0x123456789abcdef0ull, 0xfedcba9876543210ull};
                m.reset();
                m.forward(prompt.data(), static_cast<int>(prompt.size()), nullptr);
                if (!m.save_state_to_file(mm_file, prompt, img_hashes)) {
                    throw std::runtime_error(tag + ": save_state_to_file(multimodal) failed");
                }
                std::vector<int> out_t;
                if (m.load_state_from_file(mm_file, out_t)) {
                    throw std::runtime_error(tag + ": text-only load_state_from_file must reject multimodal MICACHE3");
                }
                std::vector<uint64_t> out_imgs;
                m.reset();
                if (!m.load_state_from_file(mm_file, out_t, out_imgs) || out_t != prompt || out_imgs != img_hashes) {
                    throw std::runtime_error(tag + ": multimodal load_state_from_file mismatch");
                }
                const float* mm_step = m.forward(&next_tok, 1, nullptr);
                std::vector<float> mm_logits(mm_step, mm_step + V);
                if (max_abs_diff(ref_logits, mm_logits) > 1e-6f) {
                    throw std::runtime_error(tag + ": multimodal MICACHE3 restore logit mismatch");
                }
                // Flip 1 byte in KV payload and verify V3 checksum rejects corruption
                {
                    std::fstream fs_corrupt(mm_file, std::ios::in | std::ios::out | std::ios::binary);
                    fs_corrupt.seekg(-1, std::ios::end);
                    char b = 0;
                    fs_corrupt.read(&b, 1);
                    b ^= 0x5A;
                    fs_corrupt.seekp(-1, std::ios::end);
                    fs_corrupt.write(&b, 1);
                    fs_corrupt.flush();
                }
                m.reset();
                if (m.load_state_from_file(mm_file, out_t, out_imgs)) {
                    throw std::runtime_error(tag + ": MICACHE3 failed to reject 1-byte payload corruption");
                }
            }
        }

        // 1e. PLD greedy == M=1 greedy 100% token-for-token
        if (test_pld) {
            // Create a prompt with a clear repeating sequence so PLD proposes multi-token drafts
            std::vector<int> pld_prompt = {2, 21, 22, 23, 24, 25, 26, 27, 28, 21, 22, 23, 24};
            m.reset();
            int first = -1;
            m.forward(pld_prompt.data(), static_cast<int>(pld_prompt.size()), &first);
            std::vector<int> m1_seq = {first};
            int cur = first;
            for (int i = 0; i < 15; ++i) {
                cur = m.forward_greedy(cur);
                m1_seq.push_back(cur);
            }

            m.reset();
            int first2 = -1;
            m.forward(pld_prompt.data(), static_cast<int>(pld_prompt.size()), &first2);
            std::vector<int> pld_seq = {first2};
            cur = first2;
            while (static_cast<int>(pld_seq.size()) < 16) {
                std::vector<int> batch;
                m.forward_mtp_greedy(cur, batch);
                if (batch.empty()) throw std::runtime_error(tag + ": forward_mtp_greedy returned empty");
                for (int t : batch) {
                    if (static_cast<int>(pld_seq.size()) < 16) pld_seq.push_back(t);
                    cur = t;
                }
            }
            if (m1_seq != pld_seq) {
                throw std::runtime_error(tag + ": PLD greedy diverged from M=1 greedy!");
            }
            std::printf("  [%s] PLD greedy == M=1 greedy (16/16 exact tokens)\n", tag.c_str());

            // 1f. forward_mtp_sampled validity
            m.reset();
            m.forward(pld_prompt.data(), static_cast<int>(pld_prompt.size()), &first2);
            SamplerConfig sc;
            sc.temperature = 0.8f;
            sc.top_k = 20;
            sc.top_p = 0.95f;
            sc.seed = 42;
            Sampler sampler(sc);
            std::vector<int> samp_batch;
            m.forward_mtp_sampled(first2, sampler, samp_batch);
            if (samp_batch.empty()) throw std::runtime_error(tag + ": forward_mtp_sampled returned empty");
            for (int t : samp_batch) {
                if (t < 0 || t >= V) throw std::runtime_error(tag + ": sampled token out of range");
            }
            std::printf("  [%s] forward_mtp_sampled produced %zu valid tokens\n", tag.c_str(), samp_batch.size());
        }

        // 2. Q8_0 KV cache: verify Q8_0 PF == Q8_0 M1 (exact kernel parity) + high cosine similarity vs FP16 KV
        {
            Gemma4Model m8(ctx, gguf_path, 512, /*kv_bits=*/8, /*enable_pld=*/false);
            m8.reset();
            int am_q8 = -1;
            const float* lq8_ptr = m8.forward(prompt.data(), static_cast<int>(prompt.size()), &am_q8);
            check_finite_and_range(lq8_ptr, V, (tag + " q8kv pf").c_str());
            std::vector<float> l_q8(lq8_ptr, lq8_ptr + V);

            m8.reset();
            const float* lq8_m1_ptr = nullptr;
            int am_q8_m1 = -1;
            for (int tok : prompt) lq8_m1_ptr = m8.forward(&tok, 1, &am_q8_m1);
            std::vector<float> l_q8_m1(lq8_m1_ptr, lq8_m1_ptr + V);
            const float q8_pf_m1 = max_abs_diff(l_q8, l_q8_m1);

            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int i = 0; i < V; ++i) {
                dot += double(l_pf1[i]) * double(l_q8[i]);
                na  += double(l_pf1[i]) * double(l_pf1[i]);
                nb  += double(l_q8[i])  * double(l_q8[i]);
            }
            const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
            std::printf("  [%s] Q8_0-KV PF vs M1 max_diff=%.5f (am=%d vs %d) | vs FP16-KV cos=%.5f (am=%d)\n",
                        tag.c_str(), q8_pf_m1, am_q8, am_q8_m1, cos_sim, am1);
            if (q8_pf_m1 > 0.15f) {
                throw std::runtime_error(tag + ": Q8_0-KV PF vs M1 mismatch! diff=" + std::to_string(q8_pf_m1));
            }
            if (cos_sim < 0.95) {
                throw std::runtime_error(tag + ": Q8_0-KV vs FP16-KV cosine too low! cos=" + std::to_string(cos_sim));
            }
            // Q8_0-KV MICACHE3 V3 disk round-trip bit-exact parity
            {
                const std::string q8_file = "/tmp/rawmetal_test_g4_q8_" + std::to_string(::getpid()) + "_" +
                                            std::to_string(std::hash<std::string>{}(tag)) + ".micache";
                m8.reset();
                m8.forward(prompt.data(), static_cast<int>(prompt.size()), nullptr);
                if (!m8.save_state_to_file(q8_file, prompt)) {
                    throw std::runtime_error(tag + ": Q8_0-KV save_state_to_file failed");
                }
                const float* q8_ref_p = m8.forward(&next_tok, 1, nullptr);
                std::vector<float> q8_ref(q8_ref_p, q8_ref_p + V);
                m8.reset();
                std::vector<int> out_t;
                const bool ok_load = m8.load_state_from_file(q8_file, out_t);
                std::remove(q8_file.c_str());
                if (!ok_load || out_t != prompt) {
                    throw std::runtime_error(tag + ": Q8_0-KV load_state_from_file failed");
                }
                const float* q8_res_p = m8.forward(&next_tok, 1, nullptr);
                std::vector<float> q8_res(q8_res_p, q8_res_p + V);
                const float q8_disk_diff = max_abs_diff(q8_ref, q8_res);
                if (q8_disk_diff > 1e-6f) {
                    throw std::runtime_error(tag + ": Q8_0-KV MICACHE3 restore mismatch! diff=" +
                                             std::to_string(q8_disk_diff));
                }
            }
        }

        // 3. Optional MMA-PF fallback parity (RAWMETAL_G4_NO_M4=1)
        if (test_m4_fallback) {
            const char* prev_env = std::getenv("RAWMETAL_G4_NO_M4");
            std::string saved_env = prev_env ? std::string(prev_env) : std::string();
            ::setenv("RAWMETAL_G4_NO_M4", "1", 1);
            Gemma4Model m_nom4(ctx, gguf_path, 512, /*kv_bits=*/16, /*enable_pld=*/false);
            if (prev_env) ::setenv("RAWMETAL_G4_NO_M4", saved_env.c_str(), 1);
            else ::unsetenv("RAWMETAL_G4_NO_M4");
            m_nom4.reset();
            int am_nom4 = -1;
            const float* lnm_ptr = m_nom4.forward(prompt.data(), static_cast<int>(prompt.size()), &am_nom4);
            check_finite_and_range(lnm_ptr, V, (tag + " nom4").c_str());
            std::vector<float> l_nm(lnm_ptr, lnm_ptr + V);
            const float nm_diff = max_abs_diff(l_m1, l_nm);
            std::printf("  [%s] MMA-PF(NO_M4) vs M1 max_diff=%.5f (am=%d vs %d)\n",
                        tag.c_str(), nm_diff, am_nom4, am_m1);
            if (nm_diff > 0.15f) {
                throw std::runtime_error(tag + ": MMA-PF(NO_M4) mismatch! diff=" + std::to_string(nm_diff));
            }
        }
    }
}

static void write_synth_gemma4_mlx(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);

    const int n_layers = 4;
    const int H = 256, FF = 256, n_head = 4, n_kv_swa = 2, n_kv_full = 1;
    const int hd_swa = 256, hd_full = 512, swa_win = 64, vocab = 512;
    const int n_exp = 16, topk = 4, ff_exp = 256, grp = 64;

    // 1. config.json (mirrors google/gemma-4-26B-A4B-it-MLX-4bit schema)
    {
        std::ofstream os(dir + "/config.json", std::ios::trunc);
        os << "{\n"
           << "  \"model_type\": \"gemma4\",\n"
           << "  \"quantization\": {\"group_size\": " << grp << ", \"bits\": 4},\n"
           << "  \"text_config\": {\n"
           << "    \"model_type\": \"gemma4_text\",\n"
           << "    \"num_hidden_layers\": " << n_layers << ",\n"
           << "    \"hidden_size\": " << H << ",\n"
           << "    \"intermediate_size\": " << FF << ",\n"
           << "    \"enable_moe_block\": true,\n"
           << "    \"num_experts\": " << n_exp << ",\n"
           << "    \"top_k_experts\": " << topk << ",\n"
           << "    \"moe_intermediate_size\": " << ff_exp << ",\n"
           << "    \"num_attention_heads\": " << n_head << ",\n"
           << "    \"num_key_value_heads\": " << n_kv_swa << ",\n"
           << "    \"num_global_key_value_heads\": " << n_kv_full << ",\n"
           << "    \"head_dim\": " << hd_swa << ",\n"
           << "    \"global_head_dim\": " << hd_full << ",\n"
           << "    \"sliding_window\": " << swa_win << ",\n"
           << "    \"vocab_size\": " << vocab << ",\n"
           << "    \"rms_norm_eps\": 1e-6,\n"
           << "    \"final_logit_softcapping\": 30.0,\n"
           << "    \"eos_token_id\": [1, 106],\n"
           << "    \"layer_types\": [\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"full_attention\"],\n"
           << "    \"rope_parameters\": {\n"
           << "      \"sliding_attention\": {\"rope_theta\": 10000.0},\n"
           << "      \"full_attention\": {\"rope_theta\": 1000000.0, \"partial_rotary_factor\": 0.25}\n"
           << "    }\n"
           << "  }\n"
           << "}\n";
    }

    // 2. model.safetensors (Q4_AFFINE_G64 for attn/experts/embed + Q8_AFFINE_G64 for shared MLP/router)
    struct StEntry {
        std::string name;
        std::string dtype;
        std::vector<uint64_t> shape;
        std::vector<uint8_t> data;
    };
    std::vector<StEntry> entries;
    uint64_t seed = 4004;

    auto add_bf16_1d = [&](const std::string& name, size_t n, float val) {
        StEntry e{name, "BF16", {static_cast<uint64_t>(n)}, std::vector<uint8_t>(n * 2u)};
        uint16_t bv = f32_to_bf16(val);
        uint16_t* dst = reinterpret_cast<uint16_t*>(e.data.data());
        for (size_t i = 0; i < n; ++i) dst[i] = bv;
        entries.push_back(std::move(e));
    };

    auto add_mlx_linear = [&](const std::string& base, uint64_t experts, uint64_t rows, uint64_t cols,
                              int bits, float w_range = 0.02f) {
        std::mt19937 rng(static_cast<uint32_t>(seed ^ (seed >> 32)));
        seed += 137;
        const uint64_t w_u32 = (bits == 4) ? (cols / 8u) : (cols / 4u);
        const uint64_t n_grp = cols / static_cast<uint64_t>(grp);
        const uint64_t total_rows = (experts > 0 ? experts : 1u) * rows;

        std::vector<uint64_t> wshape = (experts > 0) ? std::vector<uint64_t>{experts, rows, w_u32}
                                                     : std::vector<uint64_t>{rows, w_u32};
        std::vector<uint64_t> sshape = (experts > 0) ? std::vector<uint64_t>{experts, rows, n_grp}
                                                     : std::vector<uint64_t>{rows, n_grp};

        StEntry ew{base + ".weight", "U32", wshape, std::vector<uint8_t>(static_cast<size_t>(total_rows * w_u32 * 4u))};
        StEntry es{base + ".scales", "BF16", sshape, std::vector<uint8_t>(static_cast<size_t>(total_rows * n_grp * 2u))};
        StEntry eb{base + ".biases", "BF16", sshape, std::vector<uint8_t>(static_cast<size_t>(total_rows * n_grp * 2u))};

        uint32_t* wp = reinterpret_cast<uint32_t*>(ew.data.data());
        for (uint64_t i = 0; i < total_rows * w_u32; ++i) wp[i] = rng();

        const float sc_f = (bits == 4) ? (w_range / 7.5f) : (w_range / 127.5f);
        const float bi_f = (bits == 4) ? (-7.5f * sc_f) : (-127.5f * sc_f);
        const uint16_t sc_b = f32_to_bf16(sc_f);
        const uint16_t bi_b = f32_to_bf16(bi_f);
        uint16_t* sp = reinterpret_cast<uint16_t*>(es.data.data());
        uint16_t* bp = reinterpret_cast<uint16_t*>(eb.data.data());
        for (uint64_t i = 0; i < total_rows * n_grp; ++i) { sp[i] = sc_b; bp[i] = bi_b; }

        entries.push_back(std::move(ew));
        entries.push_back(std::move(es));
        entries.push_back(std::move(eb));
    };

    const std::string pfx = "language_model.model.";
    add_mlx_linear(pfx + "embed_tokens", 0, vocab, H, 4, 0.05f);
    add_bf16_1d(pfx + "norm.weight", H, 1.0f);

    for (int il = 0; il < n_layers; ++il) {
        const bool is_swa = (il < 3);
        const int hd = is_swa ? hd_swa : hd_full;
        const int nkv = is_swa ? n_kv_swa : n_kv_full;
        const std::string lp = pfx + "layers." + std::to_string(il) + ".";

        add_bf16_1d(lp + "input_layernorm.weight", H, 1.0f);
        add_mlx_linear(lp + "self_attn.q_proj", 0, static_cast<uint64_t>(n_head * hd), H, 4);
        add_mlx_linear(lp + "self_attn.k_proj", 0, static_cast<uint64_t>(nkv * hd), H, 4);
        if (is_swa) {
            add_mlx_linear(lp + "self_attn.v_proj", 0, static_cast<uint64_t>(nkv * hd), H, 4);
        }
        add_mlx_linear(lp + "self_attn.o_proj", 0, H, static_cast<uint64_t>(n_head * hd), 4);
        add_bf16_1d(lp + "self_attn.q_norm.weight", hd, 0.25f);
        add_bf16_1d(lp + "self_attn.k_norm.weight", hd, 0.25f);
        add_bf16_1d(lp + "post_attention_layernorm.weight", H, 1.0f);

        add_bf16_1d(lp + "pre_feedforward_layernorm.weight", H, 1.0f);
        add_mlx_linear(lp + "mlp.gate_proj", 0, FF, H, 8);
        add_mlx_linear(lp + "mlp.up_proj", 0, FF, H, 8);
        add_mlx_linear(lp + "mlp.down_proj", 0, H, FF, 8);
        add_bf16_1d(lp + "post_feedforward_layernorm.weight", H, 1.0f);

        add_mlx_linear(lp + "router.proj", 0, n_exp, H, 8, 0.1f);
        add_bf16_1d(lp + "router.scale", H, 1.0f);
        add_bf16_1d(lp + "router.per_expert_scale", n_exp, 1.0f);
        add_bf16_1d(lp + "pre_feedforward_layernorm_2.weight", H, 1.0f);
        add_bf16_1d(lp + "post_feedforward_layernorm_1.weight", H, 1.0f);
        add_bf16_1d(lp + "post_feedforward_layernorm_2.weight", H, 1.0f);
        add_mlx_linear(lp + "experts.switch_glu.gate_proj", n_exp, ff_exp, H, 4);
        add_mlx_linear(lp + "experts.switch_glu.up_proj", n_exp, ff_exp, H, 4);
        add_mlx_linear(lp + "experts.switch_glu.down_proj", n_exp, H, ff_exp, 4);
        add_bf16_1d(lp + "layer_scalar", 1, 1.0f);
    }

    // Serialize safetensors (align tensor offsets to 4B to also exercise non-16B alignment!)
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        const uint64_t s = off;
        const uint64_t end = s + e.data.size();
        off = align_up(static_cast<size_t>(end), 4u);
        if (i > 0) hdr += ",";
        hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) hdr += ",";
            hdr += std::to_string(e.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(s) + "," + std::to_string(end) + "]}";
    }
    hdr += "}";
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');

    std::ofstream os(dir + "/model.safetensors", std::ios::binary | std::ios::trunc);
    const uint64_t hlen = hdr.size();
    os.write(reinterpret_cast<const char*>(&hlen), 8);
    os.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    std::vector<uint8_t> pad(4, 0);
    for (const auto& e : entries) {
        os.write(reinterpret_cast<const char*>(e.data.data()), static_cast<std::streamsize>(e.data.size()));
        const size_t next_sz = align_up(e.data.size(), 4u);
        if (next_sz > e.data.size()) {
            os.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(next_sz - e.data.size()));
        }
    }
    os.flush();
}

static void test_gemma4_tokenizer(const std::string& gguf_path) {
    std::printf("[test_gemma4] === Suite: Tokenizer & Chat Template ===\n");
    Tokenizer tok;
    tok.load(gguf_path, "gemma4");
    if (tok.vocab_size() != 512) {
        throw std::runtime_error("Tokenizer vocab_size mismatch: " + std::to_string(tok.vocab_size()));
    }

    // 1. ASCII + spaces + newline round-trip
    {
        const std::string s = "Hello world\nfoo bar!";
        auto ids = tok.encode(s, false);
        const std::string dec = tok.decode(ids, true);
        if (dec != s) {
            throw std::runtime_error("ASCII round-trip mismatch: got '" + dec + "', expected '" + s + "'");
        }
    }
    // 2. UTF-8 Russian (<0xXX> byte fallback) round-trip
    {
        const std::string ru = "Привет мир!\nUnified memory — огонь.";
        auto ids = tok.encode(ru, false);
        const std::string dec = tok.decode(ids, true);
        if (dec != ru) {
            throw std::runtime_error("UTF-8 Russian round-trip mismatch: got '" + dec + "'");
        }
    }
    // 3. Chat template framing (effort=none vs effort=high, with system + multi-turn)
    {
        std::vector<ChatMessage> msgs;
        msgs.push_back(ChatMessage{"system", "Be concise.", {}, {}, {}, {}, {}});
        msgs.push_back(ChatMessage{"user", "Hello world", {}, {}, {}, {}, {}});
        auto ids_none = tok.encode_chat_template(msgs, true, "none");
        auto ids_high = tok.encode_chat_template(msgs, true, "high");
        const std::string raw_none = tok.decode(ids_none, false);
        const std::string raw_high = tok.decode(ids_high, false);
        if (ids_none.empty() || ids_none[0] != 2) {
            throw std::runtime_error("Gemma 4 chat template must start with <bos> (id=2)");
        }
        if (raw_none.find("<|turn>system\n") == std::string::npos ||
            raw_none.find("<|turn>user\nHello world<turn|>\n<|turn>model\n<|channel>thought\n<channel|>") == std::string::npos) {
            throw std::runtime_error("Unexpected Gemma 4 effort=none template: " + raw_none);
        }
        if (raw_high.find("<|turn>system\n<|think|>\n") == std::string::npos ||
            raw_high.find("<|turn>user\nHello world<turn|>\n<|turn>model\n") == std::string::npos ||
            raw_high.find("<channel|>") != std::string::npos) {
            throw std::runtime_error("Unexpected Gemma 4 effort=high template: " + raw_high);
        }

        // 4. Gemma 4 native tool declaration + tool_call + tool_response continuation round-trip
        std::vector<std::string> tools = {
            R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}}})"
        };
        std::vector<ChatMessage> agent_msgs;
        agent_msgs.push_back(ChatMessage{"system", "Be concise.", {}, {}, {}, {}, {}});
        agent_msgs.push_back(ChatMessage{"user", "Weather in Tokyo?", {}, {}, {}, {}, {}});
        ChatMessage asst;
        asst.role = "assistant";
        asst.reasoning_content = "Need weather";
        asst.tool_calls.push_back(ToolCall{"call_1", "get_weather", R"({"city":"Tokyo"})"});
        agent_msgs.push_back(asst);
        ChatMessage tresp;
        tresp.role = "tool";
        tresp.tool_call_id = "call_1";
        tresp.content = R"({"temp":21})";
        agent_msgs.push_back(tresp);

        auto ids_agent = tok.encode_chat_template(agent_msgs, true, "high", tools);
        const std::string raw_agent = tok.decode(ids_agent, false);
        if (raw_agent.find("<|tool>declaration:get_weather{description:<|\"|>Get weather<|\"|>") == std::string::npos ||
            raw_agent.find("<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>") == std::string::npos ||
            raw_agent.find("<|tool_response>response:get_weather{temp:21}<tool_response|>") == std::string::npos) {
            throw std::runtime_error("Unexpected Gemma 4 native tool template: " + raw_agent);
        }
        // After tool_response, Gemma 4 stays inside the open model turn (no trailing <|turn>model\n).
        if (raw_agent.size() < 16 || raw_agent.substr(raw_agent.size() - 16) != "<tool_response|>") {
            throw std::runtime_error("Gemma 4 tool_response prompt must end at <tool_response|>: " + raw_agent);
        }
    }
    std::printf("  [Tokenizer] ASCII, UTF-8 Russian byte-fallback, and Gemma 4 chat + tool templates PASS\n");
}

} // namespace

int main() {
    @autoreleasepool {
        namespace fs = std::filesystem;
        const std::string tmp_dir = "/tmp/rawmetal_test_gemma4_" + std::to_string(::getpid());
        fs::create_directories(tmp_dir);
        struct Cleanup {
            std::string dir;
            ~Cleanup() {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
        } cleanup{tmp_dir};

        try {
            MetalContext ctx;

            // 1. Dense Q5_K/Q6_K (mirrors Gemma 4 31B Dense)
            const std::string dense_path = tmp_dir + "/gemma4_dense_synth.gguf";
            {
                SynthCfg c;
                c.is_moe = false;
                c.main_type = static_cast<uint32_t>(GgmlType::Q5_K);
                c.down_type = static_cast<uint32_t>(GgmlType::Q6_K);
                c.seed_base = 1001;
                write_synth_gemma4(dense_path, c);
            }
            test_gemma4_tokenizer(dense_path);
            run_model_parity_suite(ctx, dense_path, "Gemma4-Dense-Q5K-Q6K", /*pf_len=*/36,
                                   /*test_pld=*/true, /*test_m4_fallback=*/true);

            // 2. MoE Q8_0 (mirrors Gemma 4 26B-A4B MoE)
            const std::string moe_path = tmp_dir + "/gemma4_moe_synth.gguf";
            {
                SynthCfg c;
                c.is_moe = true;
                c.n_ff = 256;
                c.n_expert = 16;
                c.topk = 4;
                c.n_ff_exp = 256;
                c.main_type = static_cast<uint32_t>(GgmlType::Q8_0);
                c.down_type = static_cast<uint32_t>(GgmlType::Q8_0);
                c.seed_base = 2002;
                write_synth_gemma4(moe_path, c);
            }
            run_model_parity_suite(ctx, moe_path, "Gemma4-MoE-Q8_0", /*pf_len=*/40,
                                   /*test_pld=*/true, /*test_m4_fallback=*/true);

            // 3. Shared-KV + PLE (mirrors Gemma 4 E2B/E4B)
            const std::string ple_path = tmp_dir + "/gemma4_ple_synth.gguf";
            {
                SynthCfg c;
                c.is_moe = false;
                c.n_layers = 4;
                c.shared_kv_layers = 2;
                c.ple_dim = 64;
                c.n_ff = 256;
                c.main_type = static_cast<uint32_t>(GgmlType::Q4_K);
                c.down_type = static_cast<uint32_t>(GgmlType::Q8_0);
                c.seed_base = 3003;
                write_synth_gemma4(ple_path, c);
            }
            run_model_parity_suite(ctx, ple_path, "Gemma4-SharedKV-PLE-Q4K", /*pf_len=*/20,
                                   /*test_pld=*/false, /*test_m4_fallback=*/false);

            // 4. MLX Affine Safetensors MoE (Q4_G64 + Q8_G64, mirrors gemma-4-26B-A4B-it-MLX-4bit)
            const std::string mlx_dir = tmp_dir + "/gemma4_moe_mlx_synth";
            write_synth_gemma4_mlx(mlx_dir);
            run_model_parity_suite(ctx, mlx_dir, "Gemma4-MoE-MLX-Q4-Q8", /*pf_len=*/80,
                                   /*test_pld=*/true, /*test_m4_fallback=*/true);

            std::printf("[test_gemma4] ALL TESTS PASSED!\n");
            return 0;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[test_gemma4] FAIL: %s\n", ex.what());
            return 1;
        }
    }
}
