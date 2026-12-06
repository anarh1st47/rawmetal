#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "gemma4_vision.hpp"
#include "gguf_loader.hpp"
#include "json.hpp"
#include "ollama_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mi {

namespace {

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ull) & ~(a - 1ull);
}

inline uint64_t fnv1a_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
}

void decode_tv_f32(const TensorView& tv, float* dst) {
    const size_t n = static_cast<size_t>(tv.numel());
    const uint8_t* p = static_cast<const uint8_t*>([(id<MTLBuffer>)tv.buffer contents]) + tv.offset;
    if (tv.dtype == DType::F32) {
        std::memcpy(dst, p, n * sizeof(float));
    } else if (tv.dtype == DType::BF16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(p);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(s[i]);
    } else if (tv.dtype == DType::F16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(p);
        for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(s[i]);
    } else {
        throw std::runtime_error("Gemma4VisionTower: unsupported F32/BF16/F16 tensor dtype");
    }
}

float read_scalar_tv(const TensorView& tv) {
    float v = 0.0f;
    decode_tv_f32(tv, &v);
    return v;
}

std::vector<uint8_t> decode_base64_str(const std::string& b64) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3u) / 4u);
    int val = 0, valb = -8;
    for (unsigned char c : b64) {
        int d = T[c];
        if (d < 0) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

std::vector<uint8_t> load_image_bytes_from_url(const std::string& url) {
    if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) throw std::runtime_error("Gemma4Vision: invalid data URI");
        return decode_base64_str(url.substr(comma + 1));
    }
    std::string path = url;
    if (path.rfind("file://", 0) == 0) path = path.substr(7);
    if (!path.empty() && (path[0] == '/' || path[0] == '.')) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Gemma4Vision: cannot open image file: " + path);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    }
    throw std::runtime_error("Gemma4Vision: unsupported image URL (use data:image/...;base64,... or local file path)");
}

bool probe_image_dimensions(const uint8_t* data, size_t len, int& out_w, int& out_h) {
    @autoreleasepool {
        NSData* nd = [NSData dataWithBytesNoCopy:const_cast<uint8_t*>(data) length:len freeWhenDone:NO];
        CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)nd, nullptr);
        if (!src) return false;
        CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
        bool ok = false;
        if (props) {
            CFNumberRef wn = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelWidth);
            CFNumberRef hn = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelHeight);
            if (wn && hn) {
                CFNumberGetValue(wn, kCFNumberIntType, &out_w);
                CFNumberGetValue(hn, kCFNumberIntType, &out_h);
                ok = (out_w > 0 && out_h > 0);
            }
            CFRelease(props);
        }
        CFRelease(src);
        return ok;
    }
}

std::vector<uint8_t> decode_and_resize_rgb(const uint8_t* data, size_t len, int tw, int th) {
    @autoreleasepool {
        NSData* nd = [NSData dataWithBytesNoCopy:const_cast<uint8_t*>(data) length:len freeWhenDone:NO];
        CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)nd, nullptr);
        if (!src) throw std::runtime_error("Gemma4Vision: CGImageSourceCreateWithData failed");
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) throw std::runtime_error("Gemma4Vision: CGImageSourceCreateImageAtIndex failed");

        std::vector<uint8_t> rgba(static_cast<size_t>(tw) * static_cast<size_t>(th) * 4u, 0u);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef gc = CGBitmapContextCreate(rgba.data(), static_cast<size_t>(tw), static_cast<size_t>(th),
                                                8, static_cast<size_t>(tw) * 4u, cs,
                                                static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
                                                static_cast<uint32_t>(kCGBitmapByteOrder32Big));
        CGColorSpaceRelease(cs);
        if (!gc) {
            CGImageRelease(img);
            throw std::runtime_error("Gemma4Vision: CGBitmapContextCreate failed");
        }
        CGContextSetInterpolationQuality(gc, kCGInterpolationHigh);
        CGContextDrawImage(gc, CGRectMake(0, 0, tw, th), img);
        CGContextRelease(gc);
        CGImageRelease(img);

        std::vector<uint8_t> rgb(static_cast<size_t>(tw) * static_cast<size_t>(th) * 3u);
        for (size_t i = 0, np = static_cast<size_t>(tw) * static_cast<size_t>(th); i < np; ++i) {
            rgb[3u * i + 0u] = rgba[4u * i + 0u];
            rgb[3u * i + 1u] = rgba[4u * i + 1u];
            rgb[3u * i + 2u] = rgba[4u * i + 2u];
        }
        return rgb;
    }
}

std::vector<uint8_t> resize_rgb_bilinear(const uint8_t* src, int sw, int sh, int tw, int th) {
    if (sw == tw && sh == th) {
        return std::vector<uint8_t>(src, src + static_cast<size_t>(sw) * static_cast<size_t>(sh) * 3u);
    }
    std::vector<uint8_t> dst(static_cast<size_t>(tw) * static_cast<size_t>(th) * 3u);
    const float sx = static_cast<float>(sw) / static_cast<float>(tw);
    const float sy = static_cast<float>(sh) / static_cast<float>(th);
    for (int y = 0; y < th; ++y) {
        float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, sh - 1);
        int y1 = std::min(y0 + 1, sh - 1);
        float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
        for (int x = 0; x < tw; ++x) {
            float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
            int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, sw - 1);
            int x1 = std::min(x0 + 1, sw - 1);
            float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
            for (int c = 0; c < 3; ++c) {
                float v00 = src[(static_cast<size_t>(y0) * sw + x0) * 3u + c];
                float v01 = src[(static_cast<size_t>(y0) * sw + x1) * 3u + c];
                float v10 = src[(static_cast<size_t>(y1) * sw + x0) * 3u + c];
                float v11 = src[(static_cast<size_t>(y1) * sw + x1) * 3u + c];
                float v = (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) +
                          (v10 * (1.0f - wx) + v11 * wx) * wy;
                dst[(static_cast<size_t>(y) * tw + x) * 3u + c] = static_cast<uint8_t>(std::clamp(std::lrint(v), 0l, 255l));
            }
        }
    }
    return dst;
}

// Lightweight standalone GGUF header parser for CLIP/mmproj GGUF files
struct MmprojTensor {
    std::string name;
    std::vector<uint64_t> dims; // C row-major (reversed from GGML ne[])
    uint32_t type = 0;
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
};

struct MmprojMeta {
    int depth = 27;
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_heads = 16;
    int projection_dim = 5376;
    int patch_size = 16;
    int pooling_kernel = 3;
    float eps = 1e-6f;
    std::string projector_type;
    std::unordered_map<std::string, MmprojTensor> tensors;
};

bool parse_mmproj_gguf(const std::string& path, MmprojMeta& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    auto rd_exact = [&](void* p, size_t n) -> bool {
        ifs.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n));
        return ifs.gcount() == static_cast<std::streamsize>(n);
    };
    auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; rd_exact(&v, 4); return v; };
    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; rd_exact(&v, 8); return v; };
    auto rd_str = [&]() -> std::string {
        uint64_t n = rd_u64();
        std::string s(static_cast<size_t>(n), '\0');
        if (n > 0) rd_exact(s.data(), static_cast<size_t>(n));
        return s;
    };
    auto scalar_sz = [](uint32_t t) -> size_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    std::function<void(uint32_t)> skip_v = [&](uint32_t t) {
        size_t s = scalar_sz(t);
        if (s > 0) { ifs.seekg(static_cast<std::streamoff>(s), std::ios::cur); return; }
        if (t == 8) { uint64_t n = rd_u64(); ifs.seekg(static_cast<std::streamoff>(n), std::ios::cur); return; }
        if (t == 9) {
            uint32_t et = rd_u32(); uint64_t cnt = rd_u64();
            size_t es = scalar_sz(et);
            if (es > 0) ifs.seekg(static_cast<std::streamoff>(cnt * es), std::ios::cur);
            else for (uint64_t i = 0; i < cnt; ++i) skip_v(et);
        }
    };
    auto rd_int = [&](uint32_t t) -> int64_t {
        if (t == 4) return rd_u32();
        if (t == 5) { int32_t v = 0; rd_exact(&v, 4); return v; }
        if (t == 10) return static_cast<int64_t>(rd_u64());
        if (t == 11) { int64_t v = 0; rd_exact(&v, 8); return v; }
        if (t == 0 || t == 7) { uint8_t v = 0; rd_exact(&v, 1); return v; }
        skip_v(t); return 0;
    };
    auto rd_dbl = [&](uint32_t t) -> double {
        if (t == 6) { float v = 0; rd_exact(&v, 4); return v; }
        if (t == 12) { double v = 0; rd_exact(&v, 8); return v; }
        return static_cast<double>(rd_int(t));
    };

    char magic[4] = {};
    if (!rd_exact(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return false;
    uint32_t ver = rd_u32();
    if (ver < 2 || ver > 3) return false;
    uint64_t n_tensors = rd_u64();
    uint64_t n_kv = rd_u64();
    uint64_t alignment = 32ull;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = rd_str();
        uint32_t vt = rd_u32();
        if (k == "general.alignment") alignment = static_cast<uint64_t>(std::max<int64_t>(1, rd_int(vt)));
        else if (k == "clip.vision.projector_type" && vt == 8) out.projector_type = rd_str();
        else if (k == "clip.vision.block_count") out.depth = static_cast<int>(rd_int(vt));
        else if (k == "clip.vision.embedding_length") out.hidden_size = static_cast<int>(rd_int(vt));
        else if (k == "clip.vision.feed_forward_length") out.intermediate_size = static_cast<int>(rd_int(vt));
        else if (k == "clip.vision.attention.head_count") out.num_heads = static_cast<int>(rd_int(vt));
        else if (k == "clip.vision.projection_dim") out.projection_dim = static_cast<int>(rd_int(vt));
        else if (k == "clip.vision.patch_size") out.patch_size = static_cast<int>(rd_int(vt));
        else if (k == "clip.vision.spatial_merge_size") out.pooling_kernel = static_cast<int>(rd_int(vt));
        else if (k == "clip.vision.attention.layer_norm_epsilon") out.eps = static_cast<float>(rd_dbl(vt));
        else skip_v(vt);
    }

    std::vector<MmprojTensor> list;
    list.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        MmprojTensor t;
        t.name = rd_str();
        uint32_t nd = rd_u32();
        std::vector<uint64_t> ne(nd);
        for (uint32_t d = 0; d < nd; ++d) ne[d] = rd_u64();
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.dims[d] = ne[nd - 1u - d];
        t.type = rd_u32();
        t.file_offset = rd_u64();
        const size_t inner_k = t.dims.empty() ? 1u : static_cast<size_t>(t.dims.back());
        size_t outer = 1u;
        for (size_t d = 0; d + 1 < t.dims.size(); ++d) outer *= static_cast<size_t>(t.dims[d]);
        t.nbytes = static_cast<uint64_t>(outer) * static_cast<uint64_t>(ggml_row_bytes(t.type, inner_k));
        list.push_back(std::move(t));
    }
    const uint64_t pos = static_cast<uint64_t>(ifs.tellg());
    const uint64_t data_base = align_up_u64(pos, alignment);
    for (auto& t : list) {
        t.file_offset += data_base;
        out.tensors.emplace(t.name, std::move(t));
    }
    return out.projector_type == "gemma4v" || out.tensors.count("v.patch_embd.weight") > 0;
}

std::string find_auto_mmproj(const std::string& model_spec) {
    namespace fs = std::filesystem;
    if (const char* env = std::getenv("RAWMETAL_MMPROJ"); env && *env) {
        std::error_code ec;
        if (fs::is_regular_file(env, ec)) return std::string(env);
    }
    if (is_ollama_model_spec(model_spec)) {
        try {
            OllamaManifest om = parse_ollama_manifest(model_spec);
            std::error_code ec;
            if (!om.projector_blob_path.empty() && fs::is_regular_file(om.projector_blob_path, ec)) {
                return om.projector_blob_path;
            }
        } catch (...) {}
    }
    std::error_code ec;
    fs::path p(model_spec);
    fs::path dir = fs::is_directory(p, ec) ? p : p.parent_path();
    if (dir.empty() || !fs::is_directory(dir, ec)) return "";
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        std::string fn = e.path().filename().string();
        std::string low = fn;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low.find("mmproj") != std::string::npos && e.path().extension() == ".gguf") {
            return e.path().string();
        }
    }
    return "";
}

struct G4vPosArgsCPU { uint32_t nx, ny, H, pos_size; };
struct G4vClampArgsCPU { uint32_t N; float lo, hi; uint32_t pad; };
struct G4vQkvArgsCPU { uint32_t nx, ny, n_head, head_dim; float eps, rope_theta; uint32_t p0, p1; };
struct G4vAttnArgsCPU { uint32_t N, n_head, head_dim, pad; };
struct G4vPoolArgsCPU { uint32_t nx, ny, k, H, standardize; float eps, root_H; uint32_t pad; };

} // namespace

Gemma4VisionTower::Gemma4VisionTower(MetalContext& ctx) : ctx_(ctx), lin_(ctx), blk_(ctx, lin_) {}

Gemma4VisionTower::~Gemma4VisionTower() {
    mmproj_buf_ = nil;
    if (mmproj_addr_ && mmproj_addr_ != MAP_FAILED) ::munmap(mmproj_addr_, mmproj_size_);
    if (mmproj_fd_ >= 0) ::close(mmproj_fd_);
}

std::unique_ptr<Gemma4VisionTower> Gemma4VisionTower::create_lazy(MetalContext& ctx,
                                                                  const std::string& model_spec,
                                                                  const std::string& explicit_mmproj) {
    auto v = std::make_unique<Gemma4VisionTower>(ctx);
    if (!v->init_lazy(model_spec, explicit_mmproj)) return nullptr;
    return v;
}

bool Gemma4VisionTower::init_lazy(const std::string& model_spec, const std::string& explicit_mmproj) {
    model_spec_ = model_spec;
    ready_ = false;

    if (!explicit_mmproj.empty()) {
        MmprojMeta m;
        if (!parse_mmproj_gguf(explicit_mmproj, m)) return false;
        is_gguf_mmproj_ = true;
        mmproj_path_ = explicit_mmproj;
        depth_ = m.depth;
        hidden_size_ = m.hidden_size;
        intermediate_size_ = m.intermediate_size;
        num_heads_ = m.num_heads;
        head_dim_ = hidden_size_ / std::max(1, num_heads_);
        out_hidden_size_ = m.projection_dim;
        patch_size_ = m.patch_size;
        pooling_kernel_ = m.pooling_kernel;
        eps_ = m.eps;
        standardize_ = (m.tensors.count("v.std_bias") > 0 && m.tensors.count("v.std_scale") > 0);
        patch_channel_first_ = true;
        ready_ = true;
        return true;
    }

    if (is_gguf_model_spec(model_spec)) {
        std::string mm = find_auto_mmproj(model_spec);
        if (mm.empty()) return false;
        return init_lazy(model_spec, mm);
    }

    // Safetensors MLX / HF checkpoint: inspect config.json + verify vision_tower.* exists
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string cfg_p = model_spec + "/config.json";
    if (!fs::is_regular_file(cfg_p, ec)) return false;
    try {
        Json cfg = parse_json(read_file_to_string(cfg_p));
        if (!cfg.contains("vision_config") || !cfg["vision_config"].is_object()) return false;
        const Json& vc = cfg["vision_config"];
        auto locs = inspect_safetensors_dir(model_spec);
        bool has_vt = false;
        for (const auto& kv : locs) {
            if (kv.first.find("vision_tower.") != std::string::npos) { has_vt = true; break; }
        }
        if (!has_vt) return false;

        is_gguf_mmproj_ = false;
        depth_ = static_cast<int>(vc["num_hidden_layers"].as_int(27));
        hidden_size_ = static_cast<int>(vc["hidden_size"].as_int(1152));
        intermediate_size_ = static_cast<int>(vc["intermediate_size"].as_int(4304));
        num_heads_ = static_cast<int>(vc["num_attention_heads"].as_int(16));
        head_dim_ = static_cast<int>(vc["head_dim"].as_int(hidden_size_ / std::max(1, num_heads_)));
        patch_size_ = static_cast<int>(vc["patch_size"].as_int(16));
        pooling_kernel_ = static_cast<int>(vc["pooling_kernel_size"].as_int(3));
        pos_embd_size_ = static_cast<int>(vc["position_embedding_size"].as_int(10240));
        default_output_length_ = static_cast<int>(vc["default_output_length"].as_int(280));
        eps_ = static_cast<float>(vc["rms_norm_eps"].as_double(1e-6));
        if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object()) {
            rope_theta_ = static_cast<float>(vc["rope_parameters"]["rope_theta"].as_double(100.0));
        }
        standardize_ = vc["standardize"].as_bool(false);
        const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;
        out_hidden_size_ = static_cast<int>(tc["hidden_size"].as_int(2816));
        image_token_id_ = static_cast<int>(cfg["image_token_id"].as_int(258880));
        boi_token_id_   = static_cast<int>(cfg["boi_token_id"].as_int(255999));
        eoi_token_id_   = static_cast<int>(cfg["eoi_token_id"].as_int(258882));
        patch_channel_first_ = false;
        ready_ = true;
        return true;
    } catch (...) {
        return false;
    }
}

void Gemma4VisionTower::compute_target_grid(int orig_w, int orig_h, int max_edge, int& out_w, int& out_h) const {
    const int align = std::max(1, patch_size_ * pooling_kernel_); // 48
    const int max_patches = std::max(9, default_output_length_ * pooling_kernel_ * pooling_kernel_); // 2520
    double w = static_cast<double>(std::max(1, orig_w));
    double h = static_cast<double>(std::max(1, orig_h));
    if (max_edge > 0 && std::max(w, h) > static_cast<double>(max_edge)) {
        double sc = static_cast<double>(max_edge) / std::max(w, h);
        w *= sc; h *= sc;
    }
    const double max_px = static_cast<double>(max_patches) * static_cast<double>(patch_size_ * patch_size_);
    if (w * h > max_px) {
        double sc = std::sqrt(max_px / (w * h));
        w *= sc; h *= sc;
    }
    int tw = std::max(align, (static_cast<int>(std::floor(w)) / align) * align);
    int th = std::max(align, (static_cast<int>(std::floor(h)) / align) * align);
    while ((tw / patch_size_) * (th / patch_size_) > max_patches) {
        if (tw >= th && tw > align) tw -= align;
        else if (th > align)        th -= align;
        else break;
    }
    out_w = tw;
    out_h = th;
}

int Gemma4VisionTower::count_image_tokens_bytes(const uint8_t* data, size_t len, int max_edge) const {
    int ow = 0, oh = 0;
    if (!probe_image_dimensions(data, len, ow, oh)) return default_output_length_;
    int tw = 0, th = 0;
    compute_target_grid(ow, oh, max_edge, tw, th);
    const int nx = tw / patch_size_;
    const int ny = th / patch_size_;
    return (nx / pooling_kernel_) * (ny / pooling_kernel_);
}

int Gemma4VisionTower::count_image_tokens_url(const std::string& url, int max_edge) const {
    auto bytes = load_image_bytes_from_url(url);
    return count_image_tokens_bytes(bytes.data(), bytes.size(), max_edge);
}

void Gemma4VisionTower::ensure_loaded() {
    if (loaded_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(load_mtx_);
    if (loaded_.load(std::memory_order_acquire)) return;

    lin_.init(/*allow_metal4=*/true);
    blk_.init();
    ctx_.load_shader_file("gemma4_vision", std::string(RAWMETAL_SHADER_DIR) + "/gemma4_vision.metal");
    pso_pos_     = ctx_.pipeline("gemma4_vision", "g4v_add_pos_embd");
    pso_clamp_   = ctx_.pipeline("gemma4_vision", "g4v_clamp");
    pso_qkv_     = ctx_.pipeline("gemma4_vision", "g4v_qkv_prep");
    pso_qkv_f16_ = ctx_.pipeline("gemma4_vision", "g4v_qkv_prep_f16");
    pso_attn_    = ctx_.pipeline("gemma4_vision", "g4v_attn_bidir");
    pso_pool_    = ctx_.pipeline("gemma4_vision", "g4v_pool_std_norm");

    if (is_gguf_mmproj_) load_from_gguf_mmproj();
    else                 load_from_safetensors();

    // Select specialized hardware simdgroup_half8x8 FlashAttention pipeline for head_dim <= 128
    if (head_dim_ <= 32)       { mma_d_pad_ = 32u;  pso_attn_mma_ = ctx_.pipeline("gemma4_vision", "g4v_attn_bidir_mma_d32");  }
    else if (head_dim_ <= 64)  { mma_d_pad_ = 64u;  pso_attn_mma_ = ctx_.pipeline("gemma4_vision", "g4v_attn_bidir_mma_d64");  }
    else if (head_dim_ <= 72)  { mma_d_pad_ = 72u;  pso_attn_mma_ = ctx_.pipeline("gemma4_vision", "g4v_attn_bidir_mma_d72");  }
    else if (head_dim_ <= 128) { mma_d_pad_ = 128u; pso_attn_mma_ = ctx_.pipeline("gemma4_vision", "g4v_attn_bidir_mma_d128"); }
    else                       { mma_d_pad_ = 0u;   pso_attn_mma_ = nil; }

    // Build 2D RoPE inv_freq [head_dim / 4] with theta = 100.0 on half_d = head_dim / 2
    const int half_d = head_dim_ / 2;
    const int qtr_d  = head_dim_ / 4;
    std::vector<float> inv_f(static_cast<size_t>(std::max(1, qtr_d)));
    for (int i = 0; i < qtr_d; ++i) {
        inv_f[static_cast<size_t>(i)] =
            static_cast<float>(std::pow(static_cast<double>(rope_theta_), -2.0 * static_cast<double>(i) / static_cast<double>(half_d)));
    }
    inv_freq_buf_ = ctx_.alloc_shared_copy(inv_f.data(), inv_f.size() * sizeof(float));

    loaded_.store(true, std::memory_order_release);
    std::fprintf(stderr,
                 "[gemma4-vision] Lazy-loaded %s (%dL ViT, H=%d, heads=%d x %d -> out=%d, pool=%dx%d, std=%s)\n",
                 is_gguf_mmproj_ ? mmproj_path_.c_str() : model_spec_.c_str(),
                 depth_, hidden_size_, num_heads_, head_dim_, out_hidden_size_,
                 pooling_kernel_, pooling_kernel_, standardize_ ? "FP32" : "off");
}

void Gemma4VisionTower::load_from_gguf_mmproj() {
    MmprojMeta m;
    if (!parse_mmproj_gguf(mmproj_path_, m)) {
        throw std::runtime_error("Gemma4VisionTower: invalid mmproj GGUF: " + mmproj_path_);
    }
    mmproj_fd_ = ::open(mmproj_path_.c_str(), O_RDONLY);
    if (mmproj_fd_ < 0) throw std::runtime_error("Gemma4VisionTower: cannot open mmproj: " + mmproj_path_);
    struct stat st{};
    ::fstat(mmproj_fd_, &st);
    mmproj_size_ = static_cast<size_t>(st.st_size);
    mmproj_addr_ = ::mmap(nullptr, mmproj_size_, PROT_READ, MAP_PRIVATE, mmproj_fd_, 0);
    if (mmproj_addr_ == MAP_FAILED) throw std::runtime_error("Gemma4VisionTower: mmap mmproj failed");
    const size_t ps = static_cast<size_t>(::getpagesize());
    const size_t aligned = (mmproj_size_ + ps - 1u) & ~(ps - 1u);
    mmproj_buf_ = [(id<MTLDevice>)ctx_.device()
        newBufferWithBytesNoCopy:mmproj_addr_ length:aligned
                         options:MTLResourceStorageModeShared deallocator:nil];

    auto bind_lin = [&](const std::string& name, uint32_t rows, uint32_t cols) -> LinearWeight {
        auto it = m.tensors.find(name);
        if (it == m.tensors.end()) throw std::runtime_error("Gemma4Vision mmproj: missing " + name);
        const auto& t = it->second;
        LinearWeight w{};
        w.buf = mmproj_buf_;
        w.offset = t.file_offset;
        w.rows = rows;
        w.cols = cols;
        w.type = t.type;
        w.row_bytes = static_cast<uint32_t>(ggml_row_bytes(t.type, cols));
        return w;
    };

    struct Pending {
        NormVec* dst;
        uint64_t* raw_off;
        const MmprojTensor* t;
        uint64_t off;
        uint32_t cnt;
    };
    std::vector<Pending> pf;
    uint64_t f32_tot = 0;
    auto defer_f32 = [&](NormVec* dst, uint64_t* raw_off, const std::string& name, bool req) {
        auto it = m.tensors.find(name);
        if (it == m.tensors.end()) {
            if (req) throw std::runtime_error("Gemma4Vision mmproj: missing " + name);
            return;
        }
        uint64_t n = 1;
        for (uint64_t d : it->second.dims) n *= d;
        f32_tot = align_up_u64(f32_tot, 16ull);
        if (dst) { dst->offset = f32_tot; dst->count = static_cast<uint32_t>(n); }
        if (raw_off) *raw_off = f32_tot;
        pf.push_back({dst, raw_off, &it->second, f32_tot, static_cast<uint32_t>(n)});
        f32_tot += n * 4ull;
    };

    const uint32_t H  = static_cast<uint32_t>(hidden_size_);
    const uint32_t FF = static_cast<uint32_t>(intermediate_size_);
    const uint32_t P  = static_cast<uint32_t>(3 * patch_size_ * patch_size_);

    patch_proj_ = bind_lin("v.patch_embd.weight", H, P);
    patch_channel_first_ = true;
    auto pit = m.tensors.find("v.position_embd.weight");
    if (pit == m.tensors.end() || pit->second.dims.size() != 3u) {
        throw std::runtime_error("Gemma4Vision mmproj: missing v.position_embd.weight");
    }
    pos_embd_size_ = static_cast<int>(pit->second.dims[1]);
    defer_f32(nullptr, &pos_table_off_, "v.position_embd.weight", true);
    defer_f32(&std_bias_,  nullptr, "v.std_bias",  false);
    defer_f32(&std_scale_, nullptr, "v.std_scale", false);
    standardize_ = std_bias_.count > 0 && std_scale_.count > 0;
    mm_proj_ = bind_lin("mm.input_projection.weight", static_cast<uint32_t>(out_hidden_size_), H);

    layers_.assign(static_cast<size_t>(depth_), ViTLayer{});
    for (int l = 0; l < depth_; ++l) {
        ViTLayer& lw = layers_[static_cast<size_t>(l)];
        const std::string bp = "v.blk." + std::to_string(l) + ".";
        defer_f32(&lw.ln1,            nullptr, bp + "ln1.weight", true);
        defer_f32(&lw.attn_post_norm, nullptr, bp + "attn_post_norm.weight", true);
        defer_f32(&lw.ln2,            nullptr, bp + "ln2.weight", true);
        defer_f32(&lw.ffn_post_norm,  nullptr, bp + "ffn_post_norm.weight", true);
        defer_f32(&lw.q_norm,         nullptr, bp + "attn_q_norm.weight", true);
        defer_f32(&lw.k_norm,         nullptr, bp + "attn_k_norm.weight", true);
        lw.q_proj.w    = bind_lin(bp + "attn_q.weight", H, H);
        lw.k_proj.w    = bind_lin(bp + "attn_k.weight", H, H);
        lw.v_proj.w    = bind_lin(bp + "attn_v.weight", H, H);
        lw.o_proj.w    = bind_lin(bp + "attn_out.weight", H, H);
        lw.gate_proj.w = bind_lin(bp + "ffn_gate.weight", FF, H);
        lw.up_proj.w   = bind_lin(bp + "ffn_up.weight",   FF, H);
        lw.down_proj.w = bind_lin(bp + "ffn_down.weight", H, FF);
    }

    f32_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(f32_tot));
    pos_table_buf_ = f32_buf_;
    uint8_t* dst_base = static_cast<uint8_t*>([(id<MTLBuffer>)f32_buf_ contents]);
    for (const auto& p : pf) {
        const uint8_t* src = static_cast<const uint8_t*>(mmproj_addr_) + p.t->file_offset;
        gguf_dequantize_row_to_f32(p.t->type, src, reinterpret_cast<float*>(dst_base + p.off), p.cnt);
        if (p.dst) p.dst->buf = f32_buf_;
    }
}

void Gemma4VisionTower::load_from_safetensors() {
    Json cfg = parse_json(read_file_to_string(model_spec_ + "/config.json"));
    const Json* qcfg = cfg.contains("quantization") ? &cfg["quantization"]
                     : (cfg.contains("quantization_config") ? &cfg["quantization_config"] : nullptr);
    const uint32_t default_group = (qcfg && qcfg->is_object() && qcfg->contains("group_size"))
                                       ? static_cast<uint32_t>((*qcfg)["group_size"].as_int(64))
                                       : 64u;

    st_store_ = std::make_unique<SafetensorsStore>();
    st_store_->load_dir_only(ctx_.device(), model_spec_,
                             {"vision_tower.", "model.vision_tower.", "embed_vision.", "model.embed_vision."},
                             /*prefetch_now=*/true, /*allow_unaligned_q4=*/false, /*allow_unaligned_bf16=*/true);

    const std::string vp = st_store_->has("model.vision_tower.patch_embedder.input_proj.weight")
                               ? "model.vision_tower."
                               : "vision_tower.";
    const std::string ep = st_store_->has("model.embed_vision.embedding_projection.weight")
                               ? "model.embed_vision."
                               : "embed_vision.";

    auto bind_clip = [&](const std::string& base) -> ClippableLinear {
        ClippableLinear cl{};
        const std::string lin_base = st_store_->has(base + ".linear.weight") ? (base + ".linear") : base;
        cl.w = bind_safetensors_linear(*st_store_, lin_base, qcfg, default_group, true);
        if (st_store_->has(base + ".input_min") && st_store_->has(base + ".input_max")) {
            cl.clamp.has_in = true;
            cl.clamp.in_min = read_scalar_tv(st_store_->get(base + ".input_min"));
            cl.clamp.in_max = read_scalar_tv(st_store_->get(base + ".input_max"));
        }
        if (st_store_->has(base + ".output_min") && st_store_->has(base + ".output_max")) {
            cl.clamp.has_out = true;
            cl.clamp.out_min = read_scalar_tv(st_store_->get(base + ".output_min"));
            cl.clamp.out_max = read_scalar_tv(st_store_->get(base + ".output_max"));
        }
        return cl;
    };

    struct Pending {
        NormVec* dst;
        uint64_t* raw_off;
        std::string key;
        uint64_t off;
    };
    std::vector<Pending> pf;
    uint64_t f32_tot = 0;
    auto defer_f32 = [&](NormVec* dst, uint64_t* raw_off, const std::string& key, bool req) {
        if (!st_store_->has(key)) {
            if (req) throw std::runtime_error("Gemma4Vision ST: missing " + key);
            return;
        }
        const TensorView& tv = st_store_->get(key);
        const uint32_t n = static_cast<uint32_t>(tv.numel());
        f32_tot = align_up_u64(f32_tot, 16ull);
        if (dst) { dst->offset = f32_tot; dst->count = n; }
        if (raw_off) *raw_off = f32_tot;
        pf.push_back({dst, raw_off, key, f32_tot});
        f32_tot += static_cast<uint64_t>(n) * 4ull;
    };

    patch_proj_ = bind_safetensors_linear(*st_store_, vp + "patch_embedder.input_proj", qcfg, default_group, true);
    patch_channel_first_ = false;
    const TensorView& pt_tv = st_store_->get(vp + "patch_embedder.position_embedding_table");
    if (pt_tv.shape.size() == 3u) pos_embd_size_ = static_cast<int>(pt_tv.shape[1]);
    defer_f32(nullptr, &pos_table_off_, vp + "patch_embedder.position_embedding_table", true);
    defer_f32(&std_bias_,  nullptr, vp + "std_bias",  false);
    defer_f32(&std_scale_, nullptr, vp + "std_scale", false);
    standardize_ = std_bias_.count > 0 && std_scale_.count > 0;
    mm_proj_ = bind_safetensors_linear(*st_store_, ep + "embedding_projection", qcfg, default_group, true);
    out_hidden_size_ = static_cast<int>(mm_proj_.rows);

    layers_.assign(static_cast<size_t>(depth_), ViTLayer{});
    for (int l = 0; l < depth_; ++l) {
        ViTLayer& lw = layers_[static_cast<size_t>(l)];
        const std::string lp = vp + "encoder.layers." + std::to_string(l) + ".";
        defer_f32(&lw.ln1,            nullptr, lp + "input_layernorm.weight", true);
        defer_f32(&lw.attn_post_norm, nullptr, lp + "post_attention_layernorm.weight", true);
        defer_f32(&lw.ln2,            nullptr, lp + "pre_feedforward_layernorm.weight", true);
        defer_f32(&lw.ffn_post_norm,  nullptr, lp + "post_feedforward_layernorm.weight", true);
        defer_f32(&lw.q_norm,         nullptr, lp + "self_attn.q_norm.weight", true);
        defer_f32(&lw.k_norm,         nullptr, lp + "self_attn.k_norm.weight", true);
        lw.q_proj    = bind_clip(lp + "self_attn.q_proj");
        lw.k_proj    = bind_clip(lp + "self_attn.k_proj");
        lw.v_proj    = bind_clip(lp + "self_attn.v_proj");
        lw.o_proj    = bind_clip(lp + "self_attn.o_proj");
        lw.gate_proj = bind_clip(lp + "mlp.gate_proj");
        lw.up_proj   = bind_clip(lp + "mlp.up_proj");
        lw.down_proj = bind_clip(lp + "mlp.down_proj");
    }

    f32_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(f32_tot));
    pos_table_buf_ = f32_buf_;
    uint8_t* dst_base = static_cast<uint8_t*>([(id<MTLBuffer>)f32_buf_ contents]);
    for (const auto& p : pf) {
        decode_tv_f32(st_store_->get(p.key), reinterpret_cast<float*>(dst_base + p.off));
        if (p.dst) p.dst->buf = f32_buf_;
    }
}

void Gemma4VisionTower::ensure_scratch(uint32_t N) {
    if (N <= scratch_cap_n_) return;
    scratch_cap_n_ = N;
    const size_t H  = static_cast<size_t>(hidden_size_);
    const size_t FF = static_cast<size_t>(intermediate_size_);
    const size_t P  = static_cast<size_t>(3 * patch_size_ * patch_size_);
    const size_t n_soft = std::max<size_t>(1u, static_cast<size_t>(N) / static_cast<size_t>(pooling_kernel_ * pooling_kernel_));

    buf_patches_ = ctx_.alloc_shared(static_cast<size_t>(N) * P * 4u);
    buf_x_       = ctx_.alloc_private(static_cast<size_t>(N) * H * 4u);
    buf_norm_    = ctx_.alloc_private(static_cast<size_t>(N) * H * 4u);
    buf_xf16_    = ctx_.alloc_private(static_cast<size_t>(N) * H * 2u);
    buf_clamp_   = ctx_.alloc_private(static_cast<size_t>(N) * std::max(H, FF) * 4u);
    buf_q_       = ctx_.alloc_private(static_cast<size_t>(N) * H * 4u);
    buf_k_       = ctx_.alloc_private(static_cast<size_t>(N) * H * 4u);
    buf_v_       = ctx_.alloc_private(static_cast<size_t>(N) * H * 4u);
    if (mma_d_pad_ > 0u) {
        const size_t n_pad = (static_cast<size_t>(N) + 31u) & ~31u;
        const size_t qkv_h_bytes = static_cast<size_t>(num_heads_) * n_pad * static_cast<size_t>(mma_d_pad_) * 2u;
        buf_qh_ = ctx_.alloc_private(qkv_h_bytes);
        buf_kh_ = ctx_.alloc_private(qkv_h_bytes);
        buf_vh_ = ctx_.alloc_private(qkv_h_bytes);
    }
    buf_attn_    = ctx_.alloc_private(static_cast<size_t>(N) * H * 4u);
    buf_proj_    = ctx_.alloc_private(static_cast<size_t>(N) * H * 4u);
    buf_ff_g_    = ctx_.alloc_private(static_cast<size_t>(N) * FF * 4u);
    buf_ff_u_    = ctx_.alloc_private(static_cast<size_t>(N) * FF * 4u);
    buf_pooled_  = ctx_.alloc_private(n_soft * H * 4u);
    buf_out_     = ctx_.alloc_shared(n_soft * static_cast<size_t>(out_hidden_size_) * 4u);

    const size_t max_w = std::max({H * FF, H * static_cast<size_t>(out_hidden_size_), H * P});
    lin_.ensure_scratch(max_w, static_cast<size_t>(N) * std::max(H, FF));
}

void Gemma4VisionTower::encode_clippable_linear(id enc_id, const ClippableLinear& cl, id x, id y, uint32_t N, id x_f16) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    id xin = x;
    id use_xf16 = x_f16;
    if (cl.clamp.has_in) {
        G4vClampArgsCPU ca{N * cl.w.cols, cl.clamp.in_min, cl.clamp.in_max, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_clamp_];
        [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_clamp_ offset:0 atIndex:1];
        [enc setBytes:&ca length:sizeof(ca) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((ca.N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        xin = buf_clamp_;
        use_xf16 = nil;
    }
    lin_.encode_linear(enc, cl.w, xin, 0, y, 0, N, use_xf16);
    if (cl.clamp.has_out) {
        G4vClampArgsCPU ca{N * cl.w.rows, cl.clamp.out_min, cl.clamp.out_max, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_clamp_];
        [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:1];
        [enc setBytes:&ca length:sizeof(ca) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((ca.N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

EncodedImage Gemma4VisionTower::encode_rgb(const uint8_t* rgb, int width, int height, int max_edge) {
    ensure_loaded();
    std::lock_guard<std::mutex> lk(run_mtx_);

    static const bool kProf = [] {
        const char* e = std::getenv("RAWMETAL_G4V_PROFILE");
        return e && std::atoi(e) != 0;
    }();
    auto ms_now = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const double t_cpu0 = kProf ? ms_now() : 0.0;

    int tw = 0, th = 0;
    compute_target_grid(width, height, max_edge, tw, th);
    auto resized = resize_rgb_bilinear(rgb, width, height, tw, th);

    const uint32_t nx = static_cast<uint32_t>(tw / patch_size_);
    const uint32_t ny = static_cast<uint32_t>(th / patch_size_);
    const uint32_t N  = nx * ny;
    const uint32_t H  = static_cast<uint32_t>(hidden_size_);
    const uint32_t FF = static_cast<uint32_t>(intermediate_size_);
    const uint32_t PS = static_cast<uint32_t>(patch_size_);
    const uint32_t P  = 3u * PS * PS;
    const uint32_t out_x = nx / static_cast<uint32_t>(pooling_kernel_);
    const uint32_t out_y = ny / static_cast<uint32_t>(pooling_kernel_);
    const uint32_t n_soft = out_x * out_y;

    ensure_scratch(N);

    // Pack patches scaled to [-1, 1]: 2 * (u8 / 255.0 - 0.5)
    float* pbuf = static_cast<float*>([(id<MTLBuffer>)buf_patches_ contents]);
    const float sc = 2.0f / 255.0f;
    for (uint32_t py = 0; py < ny; ++py) {
        for (uint32_t px = 0; px < nx; ++px) {
            float* dst = pbuf + static_cast<size_t>(py * nx + px) * P;
            if (patch_channel_first_) {
                // GGUF mmproj conv2d layout: [C=3, dy=PS, dx=PS]
                for (uint32_t c = 0; c < 3u; ++c) {
                    for (uint32_t dy = 0; dy < PS; ++dy) {
                        const uint32_t y = py * PS + dy;
                        for (uint32_t dx = 0; dx < PS; ++dx) {
                            const uint32_t x = px * PS + dx;
                            dst[(c * PS + dy) * PS + dx] = static_cast<float>(resized[(static_cast<size_t>(y) * tw + x) * 3u + c]) * sc - 1.0f;
                        }
                    }
                }
            } else {
                // HF / MLX linear layout: [dy=PS, dx=PS, C=3]
                for (uint32_t dy = 0; dy < PS; ++dy) {
                    const uint32_t y = py * PS + dy;
                    for (uint32_t dx = 0; dx < PS; ++dx) {
                        const uint32_t x = px * PS + dx;
                        const size_t si = (static_cast<size_t>(y) * tw + x) * 3u;
                        const size_t di = (static_cast<size_t>(dy) * PS + dx) * 3u;
                        dst[di + 0u] = static_cast<float>(resized[si + 0u]) * sc - 1.0f;
                        dst[di + 1u] = static_cast<float>(resized[si + 1u]) * sc - 1.0f;
                        dst[di + 2u] = static_cast<float>(resized[si + 2u]) * sc - 1.0f;
                    }
                }
            }
        }
    }

    const double t_cpu_ms = kProf ? (ms_now() - t_cpu0) : 0.0;
    double ms_patch = 0, ms_qkv_gemm = 0, ms_qkv_prep = 0, ms_attn = 0, ms_o = 0, ms_ffn = 0, ms_norm = 0, ms_proj = 0;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        auto flush = [&](double& acc) {
            if (!kProf) return;
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "g4v_prof");
            acc += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            cb = ctx_.new_command_buffer();
            enc = [cb computeCommandEncoder];
        };

        // 1. Patch projection + 2D learned position embeddings
        lin_.encode_linear(enc, patch_proj_, buf_patches_, 0, buf_x_, 0, N);
        {
            G4vPosArgsCPU pa{nx, ny, H, static_cast<uint32_t>(pos_embd_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_pos_];
            [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pos_table_buf_ offset:pos_table_off_ atIndex:1];
            [enc setBytes:&pa length:sizeof(pa) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        flush(ms_patch);

        // 2. ViT Encoder Stack
        static const bool kNoMma = [] {
            const char* e = std::getenv("RAWMETAL_G4V_NO_MMA");
            return e && std::atoi(e) != 0;
        }();
        const bool use_mma = (!kNoMma && pso_attn_mma_ != nil && mma_d_pad_ > 0u && N >= 16u);
        const uint32_t n_pad = (N + 31u) & ~31u;
        G4vQkvArgsCPU qa{nx, ny, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(head_dim_), eps_, rope_theta_, n_pad, mma_d_pad_};
        G4vAttnArgsCPU aa{N, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(head_dim_), n_pad};
        const bool share_xf16 = (N >= 9u) && lin_.has_metal4();
        for (int l = 0; l < depth_; ++l) {
            const ViTLayer& lw = layers_[static_cast<size_t>(l)];
            blk_.encode_rmsnorm(enc, buf_x_, 0, lw.ln1, buf_norm_, 0, H, N, eps_);
            flush(ms_norm);
            id qkv_xf16 = nil;
            if (share_xf16 && (!lw.q_proj.clamp.has_in || !lw.k_proj.clamp.has_in || !lw.v_proj.clamp.has_in)) {
                lin_.encode_act_f16(enc, buf_norm_, 0, buf_xf16_, 0, N * H);
                qkv_xf16 = buf_xf16_;
            }
            encode_clippable_linear(enc, lw.q_proj, buf_norm_, buf_q_, N, qkv_xf16);
            encode_clippable_linear(enc, lw.k_proj, buf_norm_, buf_k_, N, qkv_xf16);
            encode_clippable_linear(enc, lw.v_proj, buf_norm_, buf_v_, N, qkv_xf16);
            flush(ms_qkv_gemm);

            if (use_mma) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qkv_f16_];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_v_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.q_norm.buf offset:lw.q_norm.offset atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.k_norm.buf offset:lw.k_norm.offset atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)inv_freq_buf_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_qh_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_kh_ offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)buf_vh_ offset:0 atIndex:8];
                [enc setBytes:&qa length:sizeof(qa) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_heads_), n_pad, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                flush(ms_qkv_prep);

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_attn_mma_];
                [enc setBuffer:(id<MTLBuffer>)buf_qh_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_kh_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_vh_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_ offset:0 atIndex:3];
                [enc setBytes:&aa length:sizeof(aa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, static_cast<uint32_t>(num_heads_), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                flush(ms_attn);
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qkv_];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_v_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.q_norm.buf offset:lw.q_norm.offset atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.k_norm.buf offset:lw.k_norm.offset atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)inv_freq_buf_ offset:0 atIndex:5];
                [enc setBytes:&qa length:sizeof(qa) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_heads_), N, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                flush(ms_qkv_prep);

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_attn_];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_v_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_ offset:0 atIndex:3];
                [enc setBytes:&aa length:sizeof(aa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_heads_), N, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                flush(ms_attn);
            }

            encode_clippable_linear(enc, lw.o_proj, buf_attn_, buf_proj_, N);
            flush(ms_o);
            blk_.encode_post_norm_add(enc, buf_x_, 0, buf_proj_, 0, lw.attn_post_norm, H, N, eps_);
            blk_.encode_rmsnorm(enc, buf_x_, 0, lw.ln2, buf_norm_, 0, H, N, eps_);
            flush(ms_norm);
            id ffn_xf16 = nil;
            if (share_xf16 && (!lw.gate_proj.clamp.has_in || !lw.up_proj.clamp.has_in)) {
                lin_.encode_act_f16(enc, buf_norm_, 0, buf_xf16_, 0, N * H);
                ffn_xf16 = buf_xf16_;
            }
            encode_clippable_linear(enc, lw.gate_proj, buf_norm_, buf_ff_g_, N, ffn_xf16);
            encode_clippable_linear(enc, lw.up_proj,   buf_norm_, buf_ff_u_, N, ffn_xf16);
            blk_.encode_ffn_act(enc, buf_ff_g_, 0, buf_ff_u_, 0, buf_ff_g_, 0, N * FF, /*GeGLU-tanh*/1u);
            encode_clippable_linear(enc, lw.down_proj, buf_ff_g_, buf_proj_, N);
            flush(ms_ffn);
            blk_.encode_post_norm_add(enc, buf_x_, 0, buf_proj_, 0, lw.ffn_post_norm, H, N, eps_);
            flush(ms_norm);
        }

        // 3. Fused 3x3 Pool * sqrt(H) + strict-FP32 (x - std_bias) * std_scale + weightless pre-proj RMSNorm
        {
            G4vPoolArgsCPU pa{nx, ny, static_cast<uint32_t>(pooling_kernel_), H,
                              standardize_ ? 1u : 0u, eps_, std::sqrt(static_cast<float>(H)), 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_pool_];
            [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)(std_bias_.valid() ? std_bias_.buf : blk_.dummy_buf())
                    offset:(std_bias_.valid() ? std_bias_.offset : 0) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)(std_scale_.valid() ? std_scale_.buf : blk_.dummy_buf())
                    offset:(std_scale_.valid() ? std_scale_.offset : 0) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_pooled_ offset:0 atIndex:3];
            [enc setBytes:&pa length:sizeof(pa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_soft, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 4. Multimodal Embedder projection -> [n_soft, text_hidden_size] FP32
        lin_.encode_linear(enc, mm_proj_, buf_pooled_, 0, buf_out_, 0, n_soft);
        flush(ms_proj);

        [enc endEncoding];
        ctx_.commit_and_wait(cb, "g4_vision_encode");
        if (kProf) {
            const double gpu_tot = ms_patch + ms_qkv_gemm + ms_qkv_prep + ms_attn + ms_o + ms_ffn + ms_norm + ms_proj;
            std::fprintf(stderr,
                         "[g4v_prof N=%u (%ux%u -> %u soft)] cpu=%.1f | patch=%.1f qkv=%.1f prep=%.1f attn=%.1f o=%.1f ffn=%.1f norm=%.1f proj=%.1f | gpu_sum=%.1f ms\n",
                         N, nx, ny, n_soft, t_cpu_ms, ms_patch, ms_qkv_gemm, ms_qkv_prep, ms_attn, ms_o, ms_ffn, ms_norm, ms_proj, gpu_tot);
        }
    }

    const float* out_ptr = static_cast<const float*>([(id<MTLBuffer>)buf_out_ contents]);
    auto vec = std::make_shared<std::vector<float>>(out_ptr, out_ptr + static_cast<size_t>(n_soft) * static_cast<size_t>(out_hidden_size_));

    EncodedImage res;
    res.content_hash = fnv1a_bytes(resized.data(), resized.size());
    res.grid_t = 1;
    res.grid_h = static_cast<int>(ny);
    res.grid_w = static_cast<int>(nx);
    res.merge_size = pooling_kernel_;
    res.embeddings_shared = std::move(vec);
    return res;
}

EncodedImage Gemma4VisionTower::encode_bytes(const uint8_t* data, size_t len, int max_edge) {
    const uint64_t key = fnv1a_bytes(data, len) ^ (static_cast<uint64_t>(max_edge) * 0x9E3779B97F4A7C15ull);
    {
        std::lock_guard<std::mutex> lk(run_mtx_);
        auto it = cache_map_.find(key);
        if (it != cache_map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return it->second->img;
        }
    }
    int ow = 0, oh = 0;
    if (!probe_image_dimensions(data, len, ow, oh)) {
        throw std::runtime_error("Gemma4Vision: failed to probe image dimensions");
    }
    int tw = 0, th = 0;
    compute_target_grid(ow, oh, max_edge, tw, th);
    auto rgb = decode_and_resize_rgb(data, len, tw, th);
    EncodedImage res = encode_rgb(rgb.data(), tw, th, max_edge);
    res.content_hash = key;
    {
        std::lock_guard<std::mutex> lk(run_mtx_);
        if (cache_map_.size() >= kMaxCache) {
            cache_map_.erase(lru_.back().key);
            lru_.pop_back();
        }
        lru_.push_front(CacheNode{key, res});
        cache_map_.emplace(key, lru_.begin());
    }
    return res;
}

EncodedImage Gemma4VisionTower::encode_url(const std::string& url, int max_edge) {
    auto bytes = load_image_bytes_from_url(url);
    return encode_bytes(bytes.data(), bytes.size(), max_edge);
}

} // namespace mi
