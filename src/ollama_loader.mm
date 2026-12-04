#include "ollama_loader.hpp"
#include "gguf_loader.hpp"
#include "json.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace fs = std::filesystem;

namespace mi {

namespace {

uint64_t fnv1a_bytes(const void* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

std::string sanitize_id(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '.' || c == '_' || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('-');
        }
    }
    while (!out.empty() && out.front() == '-') out.erase(out.begin());
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out.empty() ? std::string("ollama-model") : out;
}

std::string default_ollama_models_root() {
    const char* env_dir = std::getenv("OLLAMA_MODELS");
    if (env_dir && env_dir[0] != '\0') {
        std::string s(env_dir);
        while (s.size() > 1 && s.back() == '/') s.pop_back();
        return s;
    }
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') {
        throw std::runtime_error("Cannot resolve Ollama models directory: HOME and OLLAMA_MODELS are unset");
    }
    return std::string(home) + "/.ollama/models";
}

bool starts_with_ollama_scheme(const std::string& spec) {
    return spec.rfind("ollama://", 0) == 0 || spec.rfind("ollama:", 0) == 0;
}

std::string digest_to_blob_filename(const std::string& digest) {
    if (digest.empty() || digest.find('/') != std::string::npos ||
        digest.find('\\') != std::string::npos || digest.find("..") != std::string::npos) {
        throw std::runtime_error("Invalid Ollama blob digest: " + digest);
    }
    std::string fn = digest;
    for (char& c : fn) {
        if (c == ':') c = '-';
    }
    return fn;
}

bool resolve_uri_to_manifest_and_blobs(const std::string& spec,
                                       std::string& out_manifest_path,
                                       std::string& out_blobs_dir,
                                       std::string& out_display_name) {
    if (starts_with_ollama_scheme(spec)) {
        std::string body = (spec.rfind("ollama://", 0) == 0) ? spec.substr(9) : spec.substr(7);
        while (!body.empty() && body.front() == '/') body.erase(body.begin());
        while (!body.empty() && body.back() == '/') body.pop_back();
        if (body.empty()) {
            throw std::runtime_error("Empty Ollama model URI: " + spec);
        }
        std::string name_part = body;
        std::string tag_part = "latest";
        const size_t colon = body.rfind(':');
        const size_t last_slash = body.rfind('/');
        if (colon != std::string::npos && (last_slash == std::string::npos || colon > last_slash)) {
            name_part = body.substr(0, colon);
            tag_part = body.substr(colon + 1);
            if (name_part.empty() || tag_part.empty()) {
                throw std::runtime_error("Malformed Ollama model URI: " + spec);
            }
        }
        if (name_part.find("..") != std::string::npos || tag_part.find("..") != std::string::npos ||
            name_part.find('\\') != std::string::npos || tag_part.find('\\') != std::string::npos) {
            throw std::runtime_error("Unsafe path segment in Ollama model URI: " + spec);
        }

        size_t slash_cnt = static_cast<size_t>(std::count(name_part.begin(), name_part.end(), '/'));
        std::string rel_manifest;
        if (slash_cnt == 0) {
            rel_manifest = "registry.ollama.ai/library/" + name_part + "/" + tag_part;
        } else if (slash_cnt == 1) {
            rel_manifest = "registry.ollama.ai/" + name_part + "/" + tag_part;
        } else {
            rel_manifest = name_part + "/" + tag_part;
        }
        std::string root = default_ollama_models_root();
        out_manifest_path = root + "/manifests/" + rel_manifest;
        out_blobs_dir = root + "/blobs";
        out_display_name = "ollama-" + sanitize_id(name_part + "-" + tag_part);
        return true;
    }

    // Check if `spec` is an existing regular file under an Ollama manifests directory
    std::error_code ec;
    if (!fs::is_regular_file(spec, ec) || ec) return false;
    fs::path p = fs::weakly_canonical(fs::path(spec), ec);
    if (ec) p = fs::path(spec).lexically_normal();

    // Walk up parent dirs looking for a sibling "blobs" directory
    fs::path cur = p.parent_path();
    std::string blobs_found;
    for (int depth = 0; depth < 8 && !cur.empty(); ++depth) {
        fs::path cand = cur / "blobs";
        std::error_code bec;
        if (fs::is_directory(cand, bec) && !bec) {
            blobs_found = cand.string();
            break;
        }
        fs::path next = cur.parent_path();
        if (next == cur) break;
        cur = next;
    }
    if (blobs_found.empty()) return false;

    out_manifest_path = p.string();
    out_blobs_dir = blobs_found;
    std::string model_nm = p.parent_path().filename().string();
    std::string tag_nm = p.filename().string();
    out_display_name = "ollama-" + sanitize_id(model_nm + "-" + tag_nm);
    return true;
}

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

} // namespace

bool is_ollama_model_spec(const std::string& spec) {
    if (spec.empty()) return false;
    if (starts_with_ollama_scheme(spec)) return true;
    std::string mp, bd, dn;
    if (!resolve_uri_to_manifest_and_blobs(spec, mp, bd, dn)) return false;
    // Verify the file looks like an Ollama JSON manifest (starts with '{' and mentions "layers")
    try {
        std::string raw = read_file_to_string(mp);
        if (raw.empty() || raw.find("\"layers\"") == std::string::npos) return false;
        Json j = parse_json(raw);
        return j.is_object() && j.contains("layers") && j["layers"].is_array();
    } catch (...) {
        return false;
    }
}

OllamaManifest parse_ollama_manifest(const std::string& spec) {
    static std::mutex cache_mtx;
    static std::unordered_map<std::string, OllamaManifest> cache;
    {
        std::lock_guard<std::mutex> lk(cache_mtx);
        auto it = cache.find(spec);
        if (it != cache.end()) return it->second;
    }

    std::string manifest_path, blobs_dir, display_name;
    if (!resolve_uri_to_manifest_and_blobs(spec, manifest_path, blobs_dir, display_name)) {
        throw std::runtime_error("Not a valid Ollama model spec or manifest file: " + spec);
    }

    std::error_code ec;
    if (!fs::is_regular_file(manifest_path, ec) || ec) {
        throw std::runtime_error("Ollama manifest not found: " + manifest_path +
                                 " (from spec '" + spec + "')");
    }
    if (!fs::is_directory(blobs_dir, ec) || ec) {
        throw std::runtime_error("Ollama blobs directory not found: " + blobs_dir);
    }

    std::string raw = read_file_to_string(manifest_path);
    Json root = parse_json(raw);
    if (!root.is_object() || !root.contains("layers") || !root["layers"].is_array()) {
        throw std::runtime_error("Malformed Ollama manifest (missing layers array): " + manifest_path);
    }

    OllamaManifest out;
    out.manifest_path = manifest_path;
    out.blobs_dir = blobs_dir;
    out.display_name = display_name;
    {
        uint64_t fp = fnv1a_bytes(raw.data(), raw.size());
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(fp));
        out.fingerprint = buf;
    }

    for (const auto& layer : root["layers"].as_array()) {
        if (!layer.is_object()) continue;
        if (!layer.contains("mediaType") || !layer["mediaType"].is_string()) continue;
        if (!layer.contains("digest") || !layer["digest"].is_string()) continue;
        const std::string& mt = layer["mediaType"].as_string();
        const std::string& dig = layer["digest"].as_string();

        if (mt == "application/vnd.ollama.image.json") {
            if (!layer.contains("name") || !layer["name"].is_string()) continue;
            std::string bpath = blobs_dir + "/" + digest_to_blob_filename(dig);
            out.json_blobs[layer["name"].as_string()] = std::move(bpath);
        } else if (mt == "application/vnd.ollama.image.tensor") {
            if (!layer.contains("name") || !layer["name"].is_string()) continue;
            std::string bpath = blobs_dir + "/" + digest_to_blob_filename(dig);
            out.tensor_blobs.emplace_back(layer["name"].as_string(), std::move(bpath));
            if (layer.contains("size") && layer["size"].is_int()) {
                int64_t sz = layer["size"].as_int(0);
                if (sz > 0) out.total_tensor_bytes += static_cast<uint64_t>(sz);
            }
        } else if (mt == "application/vnd.ollama.image.model") {
            out.is_gguf = true;
            out.gguf_blob_path = blobs_dir + "/" + digest_to_blob_filename(dig);
            if (layer.contains("size") && layer["size"].is_int()) {
                int64_t sz = layer["size"].as_int(0);
                if (sz > 0) out.total_tensor_bytes += static_cast<uint64_t>(sz);
            }
        } else if (mt == "application/vnd.ollama.image.projector") {
            out.projector_blob_path = blobs_dir + "/" + digest_to_blob_filename(dig);
        }
    }

    if (out.tensor_blobs.empty() && !out.is_gguf) {
        throw std::runtime_error(
            "Ollama manifest contains neither MLX tensor layers nor GGUF model blob: " +
            manifest_path);
    }

    {
        std::lock_guard<std::mutex> lk(cache_mtx);
        cache[spec] = out;
    }
    return out;
}

std::string resolve_model_file(const std::string& model_spec, const std::string& filename) {
    if (is_gguf_model_spec(model_spec)) {
        return gguf_resolve_model_file(model_spec, filename);
    }
    if (!is_ollama_model_spec(model_spec)) {
        return model_spec + "/" + filename;
    }
    OllamaManifest m = parse_ollama_manifest(model_spec);
    auto it = m.json_blobs.find(filename);
    if (it != m.json_blobs.end()) {
        return it->second;
    }
    return "";
}

std::string model_spec_display_name(const std::string& model_spec) {
    if (is_ollama_model_spec(model_spec)) {
        try {
            return parse_ollama_manifest(model_spec).display_name;
        } catch (...) {
            return sanitize_id(model_spec);
        }
    }
    if (is_gguf_model_spec(model_spec)) {
        return gguf_spec_display_name(model_spec);
    }
    std::string cleaned = model_spec;
    while (cleaned.size() > 1 && cleaned.back() == '/') cleaned.pop_back();
    fs::path p(cleaned);
    std::string base = p.filename().string();
    if (base.empty() || base == "." || base == "..") {
        std::error_code ec;
        fs::path canon = fs::weakly_canonical(p, ec);
        if (!ec) {
            std::string cbase = canon.filename().string();
            if (!cbase.empty()) base = cbase;
        }
    }
    return base.empty() ? cleaned : base;
}

const float* nvfp4_e4m3_lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int u = 0; u < 256; ++u) {
            const float sign = (u & 0x80) ? -1.0f : 1.0f;
            const int exp = (u >> 3) & 0x0F;
            const int man = u & 0x07;
            if (exp == 0) {
                t[static_cast<size_t>(u)] = sign * std::ldexp(static_cast<float>(man) / 8.0f, -6);
            } else if (exp == 15 && man == 7) {
                t[static_cast<size_t>(u)] = 0.0f; // NaN -> safe 0
            } else {
                t[static_cast<size_t>(u)] = sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
            }
        }
        return t;
    }();
    return lut.data();
}

const float* nvfp4_e2m1_lut() {
    static constexpr float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut;
}

void quantize_f32_group64_q4_affine(const float* src64, uint32_t* dst_w8, uint16_t* dst_s_bf16, uint16_t* dst_b_bf16) {
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vmin0 = vld1q_f32(src64 + 0);
    float32x4_t vmax0 = vmin0;
    float32x4_t vmin1 = vld1q_f32(src64 + 4);
    float32x4_t vmax1 = vmin1;
    for (int i = 8; i < 64; i += 8) {
        float32x4_t a = vld1q_f32(src64 + i);
        float32x4_t b = vld1q_f32(src64 + i + 4);
        vmin0 = vminq_f32(vmin0, a);
        vmax0 = vmaxq_f32(vmax0, a);
        vmin1 = vminq_f32(vmin1, b);
        vmax1 = vmaxq_f32(vmax1, b);
    }
    const float wmin = vminvq_f32(vminq_f32(vmin0, vmin1));
    const float wmax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    const float span = wmax - wmin;
    const float scale = (span > 1e-12f) ? (span / 15.0f) : 0.0f;
    // Snap scale & bias to exact stored BF16 values before quantizing nibbles for minimum rounding error!
    const uint16_t s_bf16 = f32_to_bf16_rne(scale);
    const uint16_t b_bf16 = f32_to_bf16_rne(wmin);
    *dst_s_bf16 = s_bf16;
    *dst_b_bf16 = b_bf16;

    uint32_t su = static_cast<uint32_t>(s_bf16) << 16;
    uint32_t bu = static_cast<uint32_t>(b_bf16) << 16;
    float s_q = 0.0f, b_q = 0.0f;
    std::memcpy(&s_q, &su, 4);
    std::memcpy(&b_q, &bu, 4);
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;

    const float32x4_t vb    = vdupq_n_f32(b_q);
    const float32x4_t vinv  = vdupq_n_f32(inv_s);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t v15   = vdupq_n_f32(15.0f);
    uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(dst_w8);

    for (int sub = 0; sub < 4; ++sub) {
        const float* sp = src64 + sub * 16;
        float32x4_t x0 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(vld1q_f32(sp +  0), vb), vinv)), vzero), v15);
        float32x4_t x1 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(vld1q_f32(sp +  4), vb), vinv)), vzero), v15);
        float32x4_t x2 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(vld1q_f32(sp +  8), vb), vinv)), vzero), v15);
        float32x4_t x3 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(vld1q_f32(sp + 12), vb), vinv)), vzero), v15);
        uint16x8_t p01 = vcombine_u16(vmovn_u32(vcvtq_u32_f32(x0)), vmovn_u32(vcvtq_u32_f32(x1)));
        uint16x8_t p23 = vcombine_u16(vmovn_u32(vcvtq_u32_f32(x2)), vmovn_u32(vcvtq_u32_f32(x3)));
        uint8x16_t nib = vcombine_u8(vmovn_u16(p01), vmovn_u16(p23));
        uint8x8_t evens = vuzp1_u8(vget_low_u8(nib), vget_high_u8(nib));
        uint8x8_t odds  = vuzp2_u8(vget_low_u8(nib), vget_high_u8(nib));
        vst1_u8(dst_u8 + sub * 8, vsli_n_u8(evens, odds, 4));
    }
#else
    float wmin = src64[0], wmax = src64[0];
    for (int i = 1; i < 64; ++i) {
        if (src64[i] < wmin) wmin = src64[i];
        if (src64[i] > wmax) wmax = src64[i];
    }
    const float span = wmax - wmin;
    const float scale = (span > 1e-12f) ? (span / 15.0f) : 0.0f;
    const uint16_t s_bf16 = f32_to_bf16_rne(scale);
    const uint16_t b_bf16 = f32_to_bf16_rne(wmin);
    *dst_s_bf16 = s_bf16;
    *dst_b_bf16 = b_bf16;
    uint32_t su = static_cast<uint32_t>(s_bf16) << 16;
    uint32_t bu = static_cast<uint32_t>(b_bf16) << 16;
    float s_q = 0.0f, b_q = 0.0f;
    std::memcpy(&s_q, &su, 4);
    std::memcpy(&b_q, &bu, 4);
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    for (int w = 0; w < 8; ++w) {
        uint32_t packed = 0;
        for (int j = 0; j < 8; ++j) {
            float qf = std::nearbyint((src64[w * 8 + j] - b_q) * inv_s);
            uint32_t qi = static_cast<uint32_t>(std::clamp(qf, 0.0f, 15.0f));
            packed |= (qi << (j * 4));
        }
        dst_w8[w] = packed;
    }
#endif
}

} // namespace mi
