// End-to-End Synthetic Qwen3.8 Engine Regression Suite
// Generates a tiny (~3 MB) deterministic Qwen3.8 + bundled MTP safetensors checkpoint
// and exercises the REAL production engine (SafetensorsStore -> MetalContext -> Qwen38Model
// -> RadixKvPool -> PrefixCacheManager -> Sampler -> Tokenizer) across KV16/KV8/KV4,
// RAM snapshots, MICACHE3 disk checkpoints, MTP speculative decoding, Quest sparse KV,
// and mid-prefill cancellation.

#include "metal_ctx.hpp"
#include "ane_builder.hpp"
#include "qwen38.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "tokenizer.hpp"
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, ...) do {                                                   \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
        std::fprintf(stderr, __VA_ARGS__);                                      \
        std::fprintf(stderr, "\n");                                             \
        return false;                                                           \
    }                                                                           \
} while (0)

// ============================================================================
// Deterministic Tiny Synthetic Qwen3.8 Checkpoint Builder
// ============================================================================

struct TinyCfg {
    static constexpr int H        = 256;
    static constexpr int INTER    = 512;
    static constexpr int LAYERS   = 4;    // 3 GDN (0,1,2) + 1 Full-Attn (3)
    static constexpr int FA_INT   = 4;
    static constexpr int HQ       = 6;    // GQA-6, head_dim=256 -> hits bq48, m1_reg, p1_2d, Quest!
    static constexpr int HKV      = 1;
    static constexpr int D        = 256;
    static constexpr int LIN_HK   = 2;
    static constexpr int LIN_HV   = 4;
    static constexpr int LIN_DK   = 128;
    static constexpr int LIN_DV   = 128;
    static constexpr int LIN_CONV = 2 * LIN_HK * LIN_DK + LIN_HV * LIN_DV; // 1024
    static constexpr int VOCAB    = 2048; // >= 2048 so BitScreen & bundled MTP run cleanly
    static constexpr int IMG_TOK  = 2040;
};

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

static uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

class SyntheticSafetensorsWriter {
public:
    void add_bf16(const std::string& name, const std::vector<int64_t>& shape,
                  const std::vector<uint16_t>& data) {
        append_tensor(name, "BF16", shape, data.data(), data.size() * sizeof(uint16_t));
    }

    void add_q4_linear(const std::string& prefix, int out_dim, int in_dim, uint64_t& rng, float scale_mag = 0.015f) {
        const size_t n_words = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 8);
        const size_t n_grps  = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim / 64);

        std::vector<uint32_t> w(n_words);
        for (size_t i = 0; i < n_words; ++i) {
            w[i] = static_cast<uint32_t>(splitmix64(rng));
        }
        std::vector<uint16_t> s(n_grps);
        std::vector<uint16_t> b(n_grps);
        for (size_t i = 0; i < n_grps; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 65535.0f;
            const float sc = scale_mag * (0.5f + u);
            const float bi = -7.5f * sc; // centered around 0
            s[i] = f32_to_bf16(sc);
            b[i] = f32_to_bf16(bi);
        }

        append_tensor(prefix + ".weight", "U32",  {out_dim, in_dim / 8},  w.data(), w.size() * sizeof(uint32_t));
        append_tensor(prefix + ".scales", "BF16", {out_dim, in_dim / 64}, s.data(), s.size() * sizeof(uint16_t));
        append_tensor(prefix + ".biases", "BF16", {out_dim, in_dim / 64}, b.data(), b.size() * sizeof(uint16_t));
    }

    void write_to(const std::string& path) const {
        Json::Object hdr;
        for (const auto& t : entries_) {
            Json::Object to;
            to["dtype"] = t.dtype;
            Json::Array sh;
            for (int64_t d : t.shape) sh.push_back(Json(d));
            to["shape"] = Json(std::move(sh));
            Json::Array offs;
            offs.push_back(Json(static_cast<int64_t>(t.off_begin)));
            offs.push_back(Json(static_cast<int64_t>(t.off_end)));
            to["data_offsets"] = Json(std::move(offs));
            hdr[t.name] = Json(std::move(to));
        }
        std::string hdr_json = Json(std::move(hdr)).dump();
        // Pad header JSON with spaces so payload starts on a 64-byte boundary
        while (((8u + hdr_json.size()) & 63u) != 0u) hdr_json.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hdr_json.size());

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to create synthetic safetensors: " + path);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
        ofs.write(reinterpret_cast<const char*>(blob_.data()), static_cast<std::streamsize>(blob_.size()));
        ofs.flush();
        if (!ofs.good()) throw std::runtime_error("Failed writing synthetic safetensors: " + path);
    }

private:
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        size_t off_begin = 0;
        size_t off_end = 0;
    };
    std::vector<Entry> entries_;
    std::vector<uint8_t> blob_;

    void append_tensor(const std::string& name, const std::string& dtype,
                       const std::vector<int64_t>& shape, const void* ptr, size_t nbytes) {
        // 16-byte align every tensor inside payload (clean aligned16 path)
        while ((blob_.size() & 15u) != 0u) blob_.push_back(0);
        const size_t begin = blob_.size();
        blob_.resize(begin + nbytes);
        if (nbytes > 0) std::memcpy(blob_.data() + begin, ptr, nbytes);
        entries_.push_back(Entry{name, dtype, shape, begin, begin + nbytes});
    }
};

static std::string utf8_encode_cp(uint32_t cp) {
    std::string s;
    if (cp < 0x80u) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

static void write_synthetic_tokenizer(const std::string& dir) {
    // Build canonical GPT-2 byte-to-unicode table so Tokenizer::load() maps all 256 raw bytes cleanly
    std::vector<uint32_t> b2u(256, 0);
    std::vector<bool> direct(256, false);
    for (int b = 33; b <= 126; ++b) { b2u[b] = static_cast<uint32_t>(b); direct[b] = true; }
    for (int b = 161; b <= 172; ++b) { b2u[b] = static_cast<uint32_t>(b); direct[b] = true; }
    for (int b = 174; b <= 255; ++b) { b2u[b] = static_cast<uint32_t>(b); direct[b] = true; }
    uint32_t extra = 256u;
    for (int b = 0; b < 256; ++b) {
        if (!direct[b]) b2u[b] = extra++;
    }

    Json::Object vocab;
    for (int b = 0; b < 256; ++b) {
        vocab[utf8_encode_cp(b2u[b])] = Json(static_cast<int64_t>(b));
    }
    // Add a couple of simple BPE merged word tokens
    vocab["he"] = Json(static_cast<int64_t>(256));
    vocab["ll"] = Json(static_cast<int64_t>(257));
    vocab["hello"] = Json(static_cast<int64_t>(258));

    Json::Array merges;
    merges.push_back(Json(std::string("h e")));
    merges.push_back(Json(std::string("l l")));

    Json::Array added;
    auto push_added = [&](int id, const char* content, bool special) {
        Json::Object o;
        o["id"] = Json(static_cast<int64_t>(id));
        o["content"] = Json(std::string(content));
        o["special"] = Json(special);
        added.push_back(Json(std::move(o)));
    };
    push_added(2032, "<|endoftext|>", true);
    push_added(2033, "<|im_start|>", true);
    push_added(2034, "<|im_end|>", true);
    push_added(2035, "<think>", false);
    push_added(2036, "</think>", false);
    push_added(2037, "<tool_call>", false);
    push_added(2038, "</tool_call>", false);
    push_added(TinyCfg::IMG_TOK, "<|image_pad|>", true);

    Json::Object norm;
    norm["type"] = "NFC";

    Json::Object model;
    model["type"] = "BPE";
    model["vocab"] = Json(std::move(vocab));
    model["merges"] = Json(std::move(merges));

    Json::Object root;
    root["normalizer"] = Json(std::move(norm));
    root["added_tokens"] = Json(std::move(added));
    root["model"] = Json(std::move(model));

    {
        std::ofstream ofs(dir + "/tokenizer.json", std::ios::binary | std::ios::trunc);
        ofs << Json(std::move(root)).dump();
    }
    {
        Json::Object tc;
        tc["eos_token"] = "<|im_end|>";
        std::ofstream ofs(dir + "/tokenizer_config.json", std::ios::binary | std::ios::trunc);
        ofs << Json(std::move(tc)).dump();
    }
}

static void build_synthetic_qwen38_dir(const std::string& dir) {
    // 1. config.json
    Json::Object rp;
    rp["partial_rotary_factor"] = 0.25;
    rp["rope_theta"] = 10000000.0;

    Json::Object cfg;
    cfg["model_type"] = "qwen3_5";
    cfg["hidden_size"] = TinyCfg::H;
    cfg["intermediate_size"] = TinyCfg::INTER;
    cfg["num_hidden_layers"] = TinyCfg::LAYERS;
    cfg["full_attention_interval"] = TinyCfg::FA_INT;
    cfg["num_attention_heads"] = TinyCfg::HQ;
    cfg["num_key_value_heads"] = TinyCfg::HKV;
    cfg["head_dim"] = TinyCfg::D;
    cfg["rms_norm_eps"] = 1e-6;
    cfg["linear_num_key_heads"] = TinyCfg::LIN_HK;
    cfg["linear_num_value_heads"] = TinyCfg::LIN_HV;
    cfg["linear_key_head_dim"] = TinyCfg::LIN_DK;
    cfg["linear_value_head_dim"] = TinyCfg::LIN_DV;
    cfg["vocab_size"] = TinyCfg::VOCAB;
    cfg["tie_word_embeddings"] = false;
    cfg["image_token_id"] = TinyCfg::IMG_TOK;
    cfg["rope_parameters"] = Json(std::move(rp));
    {
        std::ofstream ofs(dir + "/config.json", std::ios::binary | std::ios::trunc);
        ofs << Json(std::move(cfg)).dump();
    }

    // 2. model.safetensors
    uint64_t rng = 0x123456789ABCDEF0ull;
    SyntheticSafetensorsWriter sw;

    auto make_norm = [&](int n, float base_val = 0.05f) {
        std::vector<uint16_t> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            float u = static_cast<float>(splitmix64(rng) & 0xFFFFu) / 65535.0f;
            v[static_cast<size_t>(i)] = f32_to_bf16(base_val + 0.05f * (u - 0.5f));
        }
        return v;
    };

    sw.add_q4_linear("model.embed_tokens", TinyCfg::VOCAB, TinyCfg::H, rng, 0.04f);
    sw.add_q4_linear("lm_head", TinyCfg::VOCAB, TinyCfg::H, rng, 0.02f);
    sw.add_bf16("model.norm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));

    for (int i = 0; i < TinyCfg::LAYERS; ++i) {
        const std::string lp = "model.layers." + std::to_string(i) + ".";
        const bool is_linear = ((i + 1) % TinyCfg::FA_INT) != 0;
        sw.add_bf16(lp + "input_layernorm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
        sw.add_bf16(lp + "post_attention_layernorm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));

        if (is_linear) {
            sw.add_q4_linear(lp + "linear_attn.in_proj_qkv", TinyCfg::LIN_CONV, TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "linear_attn.in_proj_z",   TinyCfg::LIN_HV * TinyCfg::LIN_DV, TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "linear_attn.in_proj_b",   TinyCfg::LIN_HV, TinyCfg::H, rng, 0.02f);
            sw.add_q4_linear(lp + "linear_attn.in_proj_a",   TinyCfg::LIN_HV, TinyCfg::H, rng, 0.02f);
            sw.add_q4_linear(lp + "linear_attn.out_proj",    TinyCfg::H, TinyCfg::LIN_HV * TinyCfg::LIN_DV, rng, 0.015f);
            sw.add_bf16(lp + "linear_attn.conv1d.weight", {TinyCfg::LIN_CONV, 4}, make_norm(TinyCfg::LIN_CONV * 4, 0.1f));
            sw.add_bf16(lp + "linear_attn.A_log",         {TinyCfg::LIN_HV}, make_norm(TinyCfg::LIN_HV, -1.5f));
            sw.add_bf16(lp + "linear_attn.dt_bias",       {TinyCfg::LIN_HV}, make_norm(TinyCfg::LIN_HV, -1.0f));
            sw.add_bf16(lp + "linear_attn.norm.weight",   {TinyCfg::LIN_DV}, make_norm(TinyCfg::LIN_DV, 0.9f));
        } else {
            sw.add_q4_linear(lp + "self_attn.q_proj", 2 * TinyCfg::HQ * TinyCfg::D, TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "self_attn.k_proj", TinyCfg::HKV * TinyCfg::D,    TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "self_attn.v_proj", TinyCfg::HKV * TinyCfg::D,    TinyCfg::H, rng, 0.015f);
            sw.add_q4_linear(lp + "self_attn.o_proj", TinyCfg::H, TinyCfg::HQ * TinyCfg::D,     rng, 0.015f);
            sw.add_bf16(lp + "self_attn.q_norm.weight", {TinyCfg::D}, make_norm(TinyCfg::D, 0.05f));
            sw.add_bf16(lp + "self_attn.k_norm.weight", {TinyCfg::D}, make_norm(TinyCfg::D, 0.05f));
        }

        sw.add_q4_linear(lp + "mlp.gate_proj", TinyCfg::INTER, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.up_proj",   TinyCfg::INTER, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.down_proj", TinyCfg::H, TinyCfg::INTER, rng, 0.015f);
    }

    // 3. Bundled 1-layer MTP drafter (mtp.*)
    sw.add_q4_linear("mtp.fc", TinyCfg::H, 2 * TinyCfg::H, rng, 0.015f);
    sw.add_bf16("mtp.pre_fc_norm_embedding.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
    sw.add_bf16("mtp.pre_fc_norm_hidden.weight",    {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
    sw.add_bf16("mtp.norm.weight",                  {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
    {
        const std::string lp = "mtp.layers.0.";
        sw.add_bf16(lp + "input_layernorm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
        sw.add_bf16(lp + "post_attention_layernorm.weight", {TinyCfg::H}, make_norm(TinyCfg::H, 0.05f));
        sw.add_q4_linear(lp + "self_attn.q_proj", 2 * TinyCfg::HQ * TinyCfg::D, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "self_attn.k_proj", TinyCfg::HKV * TinyCfg::D,    TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "self_attn.v_proj", TinyCfg::HKV * TinyCfg::D,    TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "self_attn.o_proj", TinyCfg::H, TinyCfg::HQ * TinyCfg::D,     rng, 0.015f);
        sw.add_bf16(lp + "self_attn.q_norm.weight", {TinyCfg::D}, make_norm(TinyCfg::D, 0.05f));
        sw.add_bf16(lp + "self_attn.k_norm.weight", {TinyCfg::D}, make_norm(TinyCfg::D, 0.05f));
        sw.add_q4_linear(lp + "mlp.gate_proj", TinyCfg::INTER, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.up_proj",   TinyCfg::INTER, TinyCfg::H, rng, 0.015f);
        sw.add_q4_linear(lp + "mlp.down_proj", TinyCfg::H, TinyCfg::INTER, rng, 0.015f);
    }

    sw.write_to(dir + "/model.safetensors");
    write_synthetic_tokenizer(dir);
}

static bool check_logits_finite_and_argmax(const float* logits, int V, int gpu_argmax, const char* label) {
    CHECK(logits != nullptr, "%s: null logits", label);
    float max_v = -INFINITY;
    int cpu_argmax = -1;
    for (int i = 0; i < V; ++i) {
        CHECK(std::isfinite(logits[i]), "%s: non-finite logit at %d (%f)", label, i, logits[i]);
        if (logits[i] > max_v) { max_v = logits[i]; cpu_argmax = i; }
    }
    CHECK(gpu_argmax == cpu_argmax, "%s: gpu_argmax=%d != cpu_argmax=%d (max=%.6f)",
          label, gpu_argmax, cpu_argmax, max_v);
    return true;
}

static float max_abs_diff(const std::vector<float>& a, const float* b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

struct TempDirGuard {
    std::string path;
    ~TempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

// ============================================================================
// Tests
// ============================================================================

static bool test_kv_prefill_vs_decode_parity(MetalContext& ctx, const std::string& model_dir) {
    std::vector<int> prompt(40);
    for (int i = 0; i < 40; ++i) prompt[static_cast<size_t>(i)] = 10 + (i * 37) % 1900;

    for (int kv_bits : {16, 8, 4}) {
        Qwen38Model m(ctx, model_dir, /*max_seq=*/512, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                      /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                      /*kv_bits=*/kv_bits, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                      /*dflash_dir=*/"off", /*ane_rows=*/64);

        // Bulk prefill [0..39]
        int am_bulk = -1;
        const float* lg_bulk = m.forward(prompt.data(), 40, &am_bulk);
        if (!check_logits_finite_and_argmax(lg_bulk, TinyCfg::VOCAB, am_bulk, "bulk_prefill")) return false;
        std::vector<float> ref(lg_bulk, lg_bulk + TinyCfg::VOCAB);

        // Reset -> prefill [0..31] + incremental M=1 decode [32..39] (crosses 32-token Radix KV slab boundary!)
        m.reset();
        CHECK(m.position() == 0, "kv%d: reset did not zero position", kv_bits);
        int am_inc = -1;
        const float* lg_inc = m.forward(prompt.data(), 32, &am_inc);
        if (!check_logits_finite_and_argmax(lg_inc, TinyCfg::VOCAB, am_inc, "prefix32")) return false;
        for (int t = 32; t < 40; ++t) {
            lg_inc = m.forward(&prompt[static_cast<size_t>(t)], 1, &am_inc);
        }
        if (!check_logits_finite_and_argmax(lg_inc, TinyCfg::VOCAB, am_inc, "inc_decode")) return false;
        const float diff = max_abs_diff(ref, lg_inc);
        std::printf("    KV%-2d: prefill vs M=1 incremental max_diff=%.5f, argmax=%d (ref=%d)\n",
                    kv_bits, diff, am_inc, am_bulk);
        CHECK(diff < 0.05f, "kv%d: prefill vs incremental decode diverged (max_diff=%.5f)", kv_bits, diff);
        CHECK(am_inc == am_bulk, "kv%d: argmax mismatch bulk=%d vs inc=%d", kv_bits, am_bulk, am_inc);
    }
    return true;
}

static bool test_ram_snapshot_and_disk_micache3(MetalContext& ctx, const std::string& model_dir,
                                                const std::string& cache_dir) {
    Qwen38Model m(ctx, model_dir, /*max_seq=*/512, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                  /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                  /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                  /*dflash_dir=*/"off", /*ane_rows=*/64);

    std::vector<int> shared(40);
    for (int i = 0; i < 40; ++i) shared[static_cast<size_t>(i)] = 20 + (i * 53) % 1900;
    std::vector<int> branch_a = shared;
    std::vector<int> branch_b = shared;
    for (int i = 0; i < 12; ++i) {
        branch_a.push_back(100 + i * 7);
        branch_b.push_back(500 + i * 11);
    }

    // 1. Cold reference on branch_b
    int am_ref = -1;
    const float* lg_ref = m.forward(branch_b.data(), static_cast<int>(branch_b.size()), &am_ref);
    if (!check_logits_finite_and_argmax(lg_ref, TinyCfg::VOCAB, am_ref, "cold_branch_b")) return false;
    std::vector<float> ref_b(lg_ref, lg_ref + TinyCfg::VOCAB);

    // 2. Prefill shared -> save RAM snapshot + disk MICACHE3 -> advance branch_a -> restore RAM -> eval branch_b
    m.reset();
    PrefixCacheManager pcm(cache_dir, /*max_bytes=*/64ull << 20);
    int am_sh = -1;
    (void)m.forward(shared.data(), static_cast<int>(shared.size()), &am_sh);
    CHECK(m.save_ram_snapshot(shared, {}, /*pin_priority=*/2), "save_ram_snapshot failed");
    CHECK(pcm.save(m, shared, {}, /*min_advance_tokens=*/16, /*skip_if_busy=*/false), "disk save failed");
    m.wait_pending_save();

    // Advance onto branch_a (mutates GDN & COW KV pages)
    (void)m.forward(branch_a.data() + 40, 12, &am_sh);
    CHECK(m.position() == 52, "branch_a position mismatch: %d", m.position());

    // Restore RAM snapshot for branch_b
    std::vector<int> restored_toks;
    std::vector<uint64_t> restored_imgs;
    int got_ram = m.restore_best_ram_snapshot(branch_b, restored_toks, {}, &restored_imgs);
    CHECK(got_ram == 40, "RAM snapshot expected 40, got %d", got_ram);
    int am_ram = -1;
    const float* lg_ram = m.forward(branch_b.data() + 40, 12, &am_ram);
    if (!check_logits_finite_and_argmax(lg_ram, TinyCfg::VOCAB, am_ram, "ram_restore_b")) return false;
    const float diff_ram = max_abs_diff(ref_b, lg_ram);
    CHECK(diff_ram < 0.05f, "RAM snapshot restore diverged: max_diff=%.5f", diff_ram);
    CHECK(am_ram == am_ref, "RAM snapshot argmax mismatch: %d vs %d", am_ram, am_ref);

    // 3. Reset + clear RAM snapshots -> restore from MICACHE3 disk file -> eval branch_b
    m.reset();
    m.clear_ram_snapshots();
    restored_toks.clear();
    restored_imgs.clear();
    int got_disk = pcm.try_restore(m, branch_b, restored_toks, {}, &restored_imgs);
    CHECK(got_disk == 40, "Disk MICACHE3 restore expected 40, got %d", got_disk);
    int am_disk = -1;
    const float* lg_disk = m.forward(branch_b.data() + 40, 12, &am_disk);
    if (!check_logits_finite_and_argmax(lg_disk, TinyCfg::VOCAB, am_disk, "disk_restore_b")) return false;
    const float diff_disk = max_abs_diff(ref_b, lg_disk);
    CHECK(diff_disk < 0.05f, "Disk MICACHE3 restore diverged: max_diff=%.5f", diff_disk);
    CHECK(am_disk == am_ref, "Disk MICACHE3 argmax mismatch: %d vs %d", am_disk, am_ref);

    std::printf("    RAM restore diff=%.5f, Disk MICACHE3 restore diff=%.5f (argmax=%d)\n",
                diff_ram, diff_disk, am_ref);
    return true;
}

static bool test_mtp_speculative_and_bitscreen(MetalContext& ctx, const std::string& model_dir) {
    Qwen38Model m(ctx, model_dir, /*max_seq=*/512, /*mtp_dir=*/"auto", /*mtp_depth=*/5,
                  /*enable_pld=*/true, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                  /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                  /*dflash_dir=*/"off", /*ane_rows=*/64);
    CHECK(m.has_mtp(), "Expected bundled MTP drafter to be active");
    CHECK(m.supports_mtp_sampled(), "Expected sampled MTP to be supported");

    std::vector<int> prompt(48);
    for (int i = 0; i < 48; ++i) prompt[static_cast<size_t>(i)] = 15 + (i * 29) % 1900;
    int tok = -1;
    const float* lg = m.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
    if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, tok, "mtp_prefill")) return false;

    // Greedy speculative rounds
    int cur = tok;
    int total_g = 0;
    for (int r = 0; r < 6; ++r) {
        int prev_pos = m.position();
        std::vector<int> out;
        m.forward_mtp_greedy(cur, out);
        CHECK(!out.empty(), "MTP greedy returned empty batch");
        for (int t : out) CHECK(t >= 0 && t < TinyCfg::VOCAB, "MTP greedy OOB token %d", t);
        CHECK(m.position() == prev_pos + static_cast<int>(out.size()),
              "MTP greedy pos mismatch: %d vs %d+%zu", m.position(), prev_pos, out.size());
        cur = out.back();
        total_g += static_cast<int>(out.size());
    }

    // Sampled speculative rounds (T=0.7)
    m.reset();
    lg = m.forward(prompt.data(), static_cast<int>(prompt.size()), &tok);
    if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, tok, "mtp_sampled_prefill")) return false;
    SamplerConfig sc{};
    sc.temperature = 0.7f;
    sc.top_k = 20;
    sc.top_p = 0.95f;
    sc.seed = 42;
    Sampler sampler(sc);
    for (int id : prompt) sampler.observe(id);
    cur = sampler.sample(lg, TinyCfg::VOCAB);
    int total_s = 0;
    for (int r = 0; r < 6; ++r) {
        sampler.observe(cur);
        int prev_pos = m.position();
        std::vector<int> out;
        m.forward_mtp_sampled(cur, sampler, out);
        CHECK(!out.empty(), "MTP sampled returned empty batch");
        for (int t : out) CHECK(t >= 0 && t < TinyCfg::VOCAB, "MTP sampled OOB token %d", t);
        CHECK(m.position() == prev_pos + static_cast<int>(out.size()),
              "MTP sampled pos mismatch: %d vs %d+%zu", m.position(), prev_pos, out.size());
        cur = out.back();
        total_s += static_cast<int>(out.size());
    }
    std::printf("    MTP speculative OK: greedy=%d tok (6 rnd), sampled=%d tok (6 rnd)\n", total_g, total_s);
    return true;
}

static bool test_quest_sparse_and_prefill_cancel(MetalContext& ctx, const std::string& model_dir) {
    // 1. Quest sparse KV (budget=1152 -> 36 pages; prefill 3300 tok -> 104 pages > 36 + 64!)
    {
        Qwen38Model m(ctx, model_dir, /*max_seq=*/4096, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                      /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                      /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/1152,
                      /*dflash_dir=*/"off", /*ane_rows=*/64);
        std::vector<int> long_p(3300);
        for (int i = 0; i < 3300; ++i) long_p[static_cast<size_t>(i)] = 5 + (i * 131) % 1900;
        int am = -1;
        const float* lg = m.forward(long_p.data(), static_cast<int>(long_p.size()), &am);
        if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, am, "quest_prefill_3300")) return false;
        // Run 4 decode tokens under active Quest sparse attention
        for (int s = 0; s < 4; ++s) {
            lg = m.forward(&am, 1, &am);
            if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, am, "quest_decode")) return false;
        }
        std::printf("    Quest sparse KV (3300+4 tok, budget=1152): OK (pos=%d)\n", m.position());
    }

    // 2. Mid-prefill cancellation & clean follow-up
    {
        Qwen38Model m(ctx, model_dir, /*max_seq=*/2048, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                      /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                      /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                      /*dflash_dir=*/"off", /*ane_rows=*/64);
        std::vector<int> p(1100);
        for (int i = 0; i < 1100; ++i) p[static_cast<size_t>(i)] = 3 + (i * 41) % 1900;
        int checks = 0;
        m.set_prefill_cancel_check([&]() -> bool { return (++checks >= 2); });
        int am = -1;
        (void)m.forward(p.data(), static_cast<int>(p.size()), &am);
        CHECK(m.was_prefill_cancelled(), "Expected prefill to report cancelled");
        const int salvaged = m.position();
        CHECK(salvaged > 0 && salvaged < 1100, "Expected partial salvage in (0, 1100), got %d", salvaged);

        // Clear cancel check and finish remaining tail cleanly
        m.set_prefill_cancel_check({});
        const float* lg = m.forward(p.data() + salvaged, 1100 - salvaged, &am);
        CHECK(!m.was_prefill_cancelled(), "Follow-up prefill should not be cancelled");
        CHECK(m.position() == 1100, "Expected pos=1100 after follow-up, got %d", m.position());
        if (!check_logits_finite_and_argmax(lg, TinyCfg::VOCAB, am, "post_cancel_resume")) return false;
        std::printf("    Mid-prefill cancel + resume: salvaged=%d -> finished=%d OK\n", salvaged, m.position());
    }
    return true;
}

static bool test_tokenizer_e2e(const std::string& model_dir) {
    Tokenizer tok;
    tok.load(model_dir, "qwen38");

    const std::string s = "hello world! 123";
    auto ids = tok.encode(s, /*parse_special=*/false);
    CHECK(!ids.empty(), "Tokenizer produced empty ids");
    const std::string dec = tok.decode(ids, /*skip_special=*/true);
    CHECK(dec == s, "Tokenizer round-trip mismatch: '%s' vs '%s'", dec.c_str(), s.c_str());

    // NFC check: 'e' + U+0301 combining acute -> U+00E9 precomposed
    const std::string nfd = "cafe\xCC\x81";
    const std::string nfc = "caf\xC3\xA9";
    CHECK(tok.encode(nfd, false) == tok.encode(nfc, false), "NFC normalization mismatch");

    // Chat template encoding + cache breakpoint tracking
    std::vector<ChatMessage> msgs;
    ChatMessage sys; sys.role = "system"; sys.content = "You are concise."; sys.cache_breakpoint = true;
    ChatMessage usr; usr.role = "user"; usr.content = "hello";
    msgs.push_back(sys);
    msgs.push_back(usr);
    std::vector<size_t> bps;
    auto cids = tok.encode_chat_template(msgs, /*add_generation_prompt=*/true, "none", {}, nullptr, true, &bps);
    CHECK(!cids.empty(), "Chat template produced empty tokens");
    CHECK(!bps.empty() && bps[0] > 0 && bps[0] < cids.size(), "Expected valid cache breakpoint");

    // 1. split_assistant_thinking must NOT delete ordinary prose mentioning "</think>" without leading "<think>"
    {
        std::vector<ChatMessage> tmsgs;
        ChatMessage u1; u1.role = "user"; u1.content = "explain tags";
        ChatMessage a1; a1.role = "assistant"; a1.content = "Use </think> to close a block.";
        ChatMessage u2; u2.role = "user"; u2.content = "thanks";
        tmsgs.push_back(u1); tmsgs.push_back(a1); tmsgs.push_back(u2);
        std::string rendered = tok.apply_chat_template(tmsgs, /*add_generation_prompt=*/false, "none");
        CHECK(rendered.find("Use </think> to close a block.") != std::string::npos,
              "split_assistant_thinking deleted ordinary text before bare </think>:\n%s", rendered.c_str());
    }
    // 2. Qwen non-string tool-call arguments must render with spaced separators (", ", ": ") matching HF | tojson
    {
        std::vector<ChatMessage> tmsgs;
        ChatMessage u1; u1.role = "user"; u1.content = "call tool";
        ChatMessage a1; a1.role = "assistant";
        a1.tool_calls.push_back(ToolCall{"call_1", "calc", R"({"cfg":{"a":1,"b":[2,3]}})"});
        tmsgs.push_back(u1); tmsgs.push_back(a1);
        std::string rendered = tok.apply_chat_template(tmsgs, /*add_generation_prompt=*/false, "none");
        CHECK(rendered.find(R"({"a": 1, "b": [2, 3]})") != std::string::npos,
              "Qwen tool JSON did not use spaced separators:\n%s", rendered.c_str());
        auto tids = tok.encode_chat_template(tmsgs, /*add_generation_prompt=*/false, "none");
        std::string dec_t = tok.decode(tids, /*skip_special=*/false);
        CHECK(dec_t.find(R"({"a": 1, "b": [2, 3]})") != std::string::npos,
              "encode_chat_template Qwen tool JSON did not use spaced separators:\n%s", dec_t.c_str());
    }
    // 3. O(N log N) NFC combining-mark stress test (4,000 reverse-CCC combining marks must finish in <100ms)
    {
        std::string stress = "a";
        stress.reserve(1 + 4000 * 2);
        // U+0301 (CCC=230) followed by U+0323 (CCC=220) repeated -> worst-case O(N^2) for old insertion sort
        for (int k = 0; k < 2000; ++k) stress += "\xCC\x81";
        for (int k = 0; k < 2000; ++k) stress += "\xCC\xA3";
        auto t0 = std::chrono::steady_clock::now();
        auto sids = tok.encode(stress, false);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(!sids.empty() && ms < 200.0, "NFC combining stress too slow or empty (ms=%.1f)", ms);
    }
    std::printf("    Tokenizer E2E: round-trip + NFC (O(N log N)) + chat/thinking/spaced-tool-JSON (%zu tok, bp=%zu) OK\n",
                cids.size(), bps[0]);
    return true;
}

static bool test_cache_integrity_and_reset_determinism(MetalContext& ctx, const std::string& model_dir,
                                                       const std::string& tmp_root) {
    Qwen38Model m(ctx, model_dir, /*max_seq=*/512, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                  /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                  /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                  /*dflash_dir=*/"off", /*ane_rows=*/64);

    // 1. Bit-exact determinism across reset() (verifies gdn_sr_step_ & all state reset cleanly)
    std::vector<int> prompt(40);
    for (int i = 0; i < 40; ++i) prompt[static_cast<size_t>(i)] = 17 + (i * 43) % 1900;
    int am1 = -1;
    (void)m.forward(prompt.data(), 36, &am1);
    const float* lg1 = nullptr;
    for (int t = 36; t < 40; ++t) lg1 = m.forward(&prompt[static_cast<size_t>(t)], 1, &am1);
    std::vector<float> run1(lg1, lg1 + TinyCfg::VOCAB);

    m.reset();
    int am2 = -1;
    (void)m.forward(prompt.data(), 36, &am2);
    const float* lg2 = nullptr;
    for (int t = 36; t < 40; ++t) lg2 = m.forward(&prompt[static_cast<size_t>(t)], 1, &am2);
    const float det_diff = max_abs_diff(run1, lg2);
    CHECK(det_diff == 0.0f && am1 == am2,
          "reset() determinism broken: max_diff=%.8f, argmax %d vs %d", det_diff, am1, am2);

    // 2. Save valid MICACHE3 checkpoint and test all corruption/security rejections
    const std::string cdir = tmp_root + "/tamper";
    fs::create_directories(cdir);
    const std::string valid_path = cdir + "/valid.micache";
    CHECK(m.save_state_to_file(valid_path, prompt, {}), "save_state_to_file failed");
    m.wait_pending_save();

    std::vector<uint8_t> raw;
    {
        std::ifstream ifs(valid_path, std::ios::binary | std::ios::ate);
        CHECK(ifs.good(), "Failed to read valid.micache");
        const auto sz = static_cast<size_t>(ifs.tellg());
        raw.resize(sz);
        ifs.seekg(0);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(sz));
        CHECK(ifs.good(), "Failed to slurp valid.micache");
    }

    auto write_buf = [](const std::string& p, const std::vector<uint8_t>& buf) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    };

    const int pos_before = m.position();
    std::vector<int> dummy_toks;
    std::vector<uint64_t> dummy_imgs;

    // (a) 1-bit flip in PrefixCacheHeader::reserved
    {
        auto bad = raw;
        bad[offsetof(PrefixCacheHeader, reserved)] ^= 0x01u;
        const std::string p = cdir + "/bad_hdr.micache";
        write_buf(p, bad);
        CHECK(!m.load_state_from_file(p, dummy_toks, dummy_imgs),
              "Header reserved 1-bit flip was NOT rejected!");
    }
    // (b) Clearing MICACHE_V3_FLAG_HAS_CHECKSUM in MicacheV3Ext
    {
        auto bad = raw;
        const size_t v3_off = sizeof(PrefixCacheHeader) + prompt.size() * sizeof(int) + sizeof(MultimodalCacheMeta);
        MicacheV3Ext ext{};
        std::memcpy(&ext, bad.data() + v3_off, sizeof(ext));
        ext.flags &= ~MICACHE_V3_FLAG_HAS_CHECKSUM;
        std::memcpy(bad.data() + v3_off, &ext, sizeof(ext));
        const std::string p = cdir + "/bad_nochecksum.micache";
        write_buf(p, bad);
        CHECK(!m.load_state_from_file(p, dummy_toks, dummy_imgs),
              "MICACHE3 without HAS_CHECKSUM flag was NOT rejected!");
    }
    // (c) 1-bit flip in GPU state payload
    {
        auto bad = raw;
        bad.back() ^= 0x80u;
        const std::string p = cdir + "/bad_payload.micache";
        write_buf(p, bad);
        CHECK(!m.load_state_from_file(p, dummy_toks, dummy_imgs),
              "Payload 1-bit flip was NOT rejected!");
    }
    // (d) Trailing garbage byte
    {
        auto bad = raw;
        bad.push_back(0x42u);
        const std::string p = cdir + "/bad_trailing.micache";
        write_buf(p, bad);
        CHECK(!m.load_state_from_file(p, dummy_toks, dummy_imgs),
              "Trailing garbage byte was NOT rejected!");
    }
    // (e) Symlink rejection (O_NOFOLLOW)
    {
        const std::string sym = cdir + "/symlink.micache";
        fs::create_symlink(valid_path, sym);
        CHECK(!m.load_state_from_file(sym, dummy_toks, dummy_imgs),
              "Symlink .micache was NOT rejected!");
    }
    CHECK(m.position() == pos_before, "Failed loads mutated live model position (%d -> %d)", pos_before, m.position());

    // 3. Same-size weight shard byte-edit invalidates compute_model_hash
    {
        const std::string wdir = tmp_root + "/weight_fp_test";
        fs::create_directories(wdir);
        const std::string st_copy = wdir + "/model.safetensors";
        fs::copy_file(model_dir + "/model.safetensors", st_copy);
        ModelInfo mi_copy = m.info();
        mi_copy.model_dir = wdir;
        const uint64_t h_before = compute_model_hash(mi_copy);
        // Flip 1 byte in the middle of the shard without changing file size!
        const uint64_t fsz = fs::file_size(st_copy);
        {
            std::fstream fs_rw(st_copy, std::ios::in | std::ios::out | std::ios::binary);
            fs_rw.seekg(static_cast<std::streamoff>(fsz / 2));
            char b = 0;
            fs_rw.read(&b, 1);
            b ^= 0x5A;
            fs_rw.seekp(static_cast<std::streamoff>(fsz / 2));
            fs_rw.write(&b, 1);
        }
        CHECK(fs::file_size(st_copy) == fsz, "File size unexpectedly changed");
        const uint64_t h_after = compute_model_hash(mi_copy);
        CHECK(h_before != h_after, "Same-size weight byte edit failed to invalidate compute_model_hash!");
    }

    std::printf("    Determinism diff=%.6f, 5/5 MICACHE3 tamper rejections, weight-content hash invalidation OK\n",
                det_diff);
    return true;
}

static bool test_ane_builder_and_pack_verification(const std::string& model_dir, const std::string& tmp_root) {
    // Copy synthetic model to an isolated dir so we can safely test mtime/weight mutation
    const std::string mcopy = tmp_root + "/ane_model_copy";
    const std::string pack  = tmp_root + "/ane_pack_hf4";
    fs::create_directories(mcopy);
    fs::copy_file(model_dir + "/config.json", mcopy + "/config.json");
    fs::copy_file(model_dir + "/model.safetensors", mcopy + "/model.safetensors");

    // 1. Partial --layers 0-1 build must NOT write .ane_build_meta_hf4 and MUST fail verification
    AneBuildOptions bopt;
    bopt.model_dir = mcopy;
    bopt.out_dir = pack;
    bopt.format = "hf4";
    bopt.tag = "hf4";
    bopt.layers_spec = "0-1";
    bopt.rows = 256;
    bopt.conv4d = true;
    bopt.workers = 2;
    AneBuildResult r_part = build_ane_mlps_native(bopt);
    CHECK(r_part.ok && r_part.built_layers == 2, "Partial ANE build failed: %s", r_part.error.c_str());
    CHECK(!fs::exists(pack + "/.ane_build_meta_hf4"),
          "Partial --layers build erroneously certified .ane_build_meta_hf4!");
    std::string reason;
    CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 1, &reason),
          "Partial pack unexpectedly passed verify_ane_pack_matches_model (require_meta=true)");
    CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/false, 256, 1, &reason),
          "Partial pack unexpectedly passed verify_ane_pack_matches_model (require_meta=false)");

    // 2. Full build must certify .ane_build_meta_hf4 and pass verification (matching rows & conv4d)
    bopt.layers_spec = "all";
    AneBuildResult r_full = build_ane_mlps_native(bopt);
    CHECK(r_full.ok && r_full.built_layers == TinyCfg::LAYERS, "Full ANE build failed: %s", r_full.error.c_str());
    CHECK(fs::exists(pack + "/.ane_build_meta_hf4"), "Full build did not emit .ane_build_meta_hf4");
    CHECK(verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 1, &reason),
          "Valid full pack failed verification: %s", reason.c_str());
    // Wrong expected rows or conv4d must be rejected
    CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 64, 1, &reason),
          "Wrong expected_rows=64 was not rejected");
    CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 0, &reason),
          "Wrong expected_conv4d=0 was not rejected");

    // 3. Modifying model.safetensors (updating mtime / size) must invalidate the pack fingerprint
    {
        auto old_t = fs::last_write_time(mcopy + "/model.safetensors");
        fs::last_write_time(mcopy + "/model.safetensors", old_t + std::chrono::seconds(5));
        CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/false, 0, -1, &reason),
              "Stale ANE pack after model modification was NOT rejected!");
        // Restore mtime and check deleting L3 bundle is caught
        fs::last_write_time(mcopy + "/model.safetensors", old_t);
        CHECK(verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 1, &reason),
              "Restored mtime should pass again: %s", reason.c_str());
        fs::remove_all(pack + "/L3_mlp_p0_hf4.mlmodelc");
        CHECK(!verify_ane_pack_matches_model(mcopy, pack, "hf4", /*require_meta=*/true, 256, 1, &reason),
              "Pack missing L3 was NOT rejected!");
    }

    std::printf("    ANE builder (partial-cert guard, full build %.0fms, fingerprint & missing-layer rejection) OK\n",
                r_full.elapsed_sec * 1000.0);
    return true;
}

static bool test_http_server_protocol_and_sse(MetalContext& ctx, const std::string& model_dir) {
    Qwen38Model m(ctx, model_dir, /*max_seq=*/1024, /*mtp_dir=*/"off", /*mtp_depth=*/0,
                  /*enable_pld=*/false, /*ane_models_dir=*/"off", /*ane_tag=*/"auto",
                  /*kv_bits=*/8, /*ane_share_layers=*/0, /*sparse_kv_budget=*/0,
                  /*dflash_dir=*/"off", /*ane_rows=*/64);
    Tokenizer tok;
    tok.load(model_dir, "qwen38");

    ServerConfig scfg{};
    scfg.model_id = "tiny-qwen38";
    scfg.enable_keep_warm = false;

    auto send_http = [&](const std::string& raw_req) -> std::string {
        int fds[2] = {-1, -1};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
            throw std::runtime_error("socketpair failed");
        }
        std::thread srv_thr([&]() {
            serve_single_http_connection(m, tok, scfg, fds[0]);
        });
        size_t sent = 0;
        while (sent < raw_req.size()) {
            ssize_t w = ::send(fds[1], raw_req.data() + sent, raw_req.size() - sent, 0);
            if (w <= 0) break;
            sent += static_cast<size_t>(w);
        }
        std::string resp;
        char buf[4096];
        while (true) {
            ssize_t r = ::recv(fds[1], buf, sizeof(buf), 0);
            if (r <= 0) break;
            resp.append(buf, static_cast<size_t>(r));
        }
        ::close(fds[1]);
        srv_thr.join();
        return resp;
    };

    // 1. GET /health -> 200 OK
    {
        std::string r = send_http("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("HTTP/1.1 200 OK") == 0 && r.find("\"status\":\"ok\"") != std::string::npos,
              "GET /health failed: %s", r.c_str());
    }

    // 2. HTTP/1.0 + Transfer-Encoding: chunked MUST be rejected with 400 Bad Request
    {
        std::string r = send_http(
            "POST /v1/messages HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n");
        CHECK(r.find("HTTP/1.1 400 Bad Request") == 0,
              "HTTP/1.0 Transfer-Encoding was NOT rejected: %s", r.c_str());
    }

    // 3. Chunked TE with bare CR in extension & malformed trailer MUST be rejected with 400
    {
        std::string r1 = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            "2;ext=\rbad\r\n{}\r\n0\r\n\r\n");
        CHECK(r1.find("HTTP/1.1 400 Bad Request") == 0,
              "Chunked extension with bare CR was NOT rejected: %s", r1.c_str());
        std::string r2 = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            "2\r\n{}\r\n0\r\nBadTrailerNoColon\r\n\r\n");
        CHECK(r2.find("HTTP/1.1 400 Bad Request") == 0,
              "Malformed chunked trailer was NOT rejected: %s", r2.c_str());
    }

    // 4. Unknown message role & invalid JSON escape MUST be rejected with 400
    {
        std::string b_role = R"({"model":"tiny-qwen38","max_tokens":4,"messages":[{"role":"hacker","content":"hi"}]})";
        std::string r_role = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_role.size()) + "\r\n\r\n" + b_role);
        CHECK(r_role.find("HTTP/1.1 400 Bad Request") == 0,
              "Unknown role was NOT rejected: %s", r_role.c_str());

        std::string b_esc = "{\"model\":\"tiny-qwen38\",\"messages\":[{\"role\":\"user\",\"content\":\"\\x41\"}]}";
        std::string r_esc = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b_esc.size()) + "\r\n\r\n" + b_esc);
        CHECK(r_esc.find("HTTP/1.1 400 Bad Request") == 0,
              "Invalid JSON escape \\x was NOT rejected: %s", r_esc.c_str());
    }

    // 5. Anthropic /v1/messages WITHOUT cache_control (>260 tok prompt triggers auto N-1 snapshot):
    //    MUST report cache_creation_input_tokens == 0 and full input_tokens!
    {
        std::string long_user;
        for (int k = 0; k < 100; ++k) long_user += "hello ";
        Json::Object umsg; umsg["role"] = "user"; umsg["content"] = long_user;
        Json::Array msgs; msgs.push_back(Json(std::move(umsg)));
        Json::Object body_o;
        body_o["model"] = "tiny-qwen38";
        body_o["max_tokens"] = 4;
        body_o["temperature"] = 0.0;
        body_o["messages"] = std::move(msgs);
        std::string body_s = Json(std::move(body_o)).dump();
        std::string r = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(body_s.size()) + "\r\n\r\n" + body_s);
        CHECK(r.find("HTTP/1.1 200 OK") == 0, "Anthropic non-stream failed: %s", r.c_str());
        size_t sep = r.find("\r\n\r\n");
        CHECK(sep != std::string::npos, "Missing HTTP header/body separator");
        Json resp_j = parse_json(r.substr(sep + 4));
        const int64_t in_toks = resp_j["usage"]["input_tokens"].as_int(-1);
        const int64_t cc_toks = resp_j["usage"]["cache_creation_input_tokens"].as_int(-1);
        CHECK(in_toks > 100 && cc_toks == 0,
              "Anthropic usage without cache_control wrong: input_tokens=%lld, cache_creation_input_tokens=%lld",
              static_cast<long long>(in_toks), static_cast<long long>(cc_toks));
    }

    // 6. Anthropic SSE streaming via lock-decoupled AsyncSseWriter
    {
        std::string b = R"({"model":"tiny-qwen38","max_tokens":4,"temperature":0.0,"stream":true,"messages":[{"role":"user","content":"hello world"}]})";
        std::string r = send_http(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(b.size()) + "\r\n\r\n" + b);
        CHECK(r.find("HTTP/1.1 200 OK") == 0 &&
              r.find("event: message_start") != std::string::npos &&
              r.find("event: message_stop") != std::string::npos,
              "Anthropic SSE AsyncSseWriter stream failed: %s", r.c_str());
    }

    std::printf("    HTTP server (health, HTTP/1.0 TE & chunk smuggling, role/JSON reject, Anthropic usage, AsyncSseWriter SSE) OK\n");
    return true;
}

int main() {
    std::printf("=== End-to-End Synthetic Qwen3.8 Engine Suite ===\n");
    TempDirGuard tmp;
    char tmpl[] = "/tmp/rawmetal_e2e_XXXXXX";
    char* created = ::mkdtemp(tmpl);
    if (!created) {
        std::fprintf(stderr, "mkdtemp failed\n");
        return 1;
    }
    tmp.path = created;
    const std::string model_dir = tmp.path + "/tiny_qwen38";
    const std::string cache_dir = tmp.path + "/cache";
    fs::create_directories(model_dir);
    fs::create_directories(cache_dir);

    auto run_test = [&](const char* name, std::function<bool()> fn) {
        std::printf("[RUN ] %s\n", name);
        std::fflush(stdout);
        try {
            if (fn()) {
                std::printf("[PASS] %s\n", name);
                ++g_passed;
            } else {
                std::printf("[FAIL] %s\n", name);
                ++g_failed;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "  [FAIL] Exception in %s: %s\n", name, ex.what());
            ++g_failed;
        }
    };

    @autoreleasepool {
        build_synthetic_qwen38_dir(model_dir);
        MetalContext ctx;
        std::printf("Device: %s\n", ctx.device_name().c_str());

        run_test("1. KV16/KV8/KV4 prefill vs incremental M=1 decode parity", [&]() {
            return test_kv_prefill_vs_decode_parity(ctx, model_dir);
        });
        run_test("2. RAM snapshot & MICACHE3 disk save/restore fork parity", [&]() {
            return test_ram_snapshot_and_disk_micache3(ctx, model_dir, cache_dir);
        });
        run_test("3. Bundled 1-layer MTP greedy + sampled speculative + BitScreen", [&]() {
            return test_mtp_speculative_and_bitscreen(ctx, model_dir);
        });
        run_test("4. Quest sparse KV (3300 tok) + mid-prefill cancel/resume", [&]() {
            return test_quest_sparse_and_prefill_cancel(ctx, model_dir);
        });
        run_test("5. Native Tokenizer E2E (round-trip, NFC, chat template, breakpoints)", [&]() {
            return test_tokenizer_e2e(model_dir);
        });
        run_test("6. MICACHE3 tamper rejection, weight fingerprint, and reset() determinism", [&]() {
            return test_cache_integrity_and_reset_determinism(ctx, model_dir, tmp.path);
        });
        run_test("7. ANE builder partial-build guard & pack fingerprint verification", [&]() {
            return test_ane_builder_and_pack_verification(model_dir, tmp.path);
        });
        run_test("8. HTTP server protocol, chunked framing, Anthropic usage, and AsyncSseWriter SSE", [&]() {
            return test_http_server_protocol_and_sse(ctx, model_dir);
        });
    }

    std::printf("=== E2E Synthetic Summary: %d PASSED, %d FAILED ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
