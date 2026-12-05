#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>

#include "vision.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace mi {

namespace {

struct VisGemmParams { uint32_t M, N, K, add_residual, has_bias; };
struct VisNormParams { uint32_t M, D; float eps; };
struct VisAttnParams { uint32_t N, H, Dh, seq_start, seq_len; float scale; };

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

constexpr size_t  kMaxImageBytes  = 64ull * 1024ull * 1024ull;
constexpr int     kMaxImageDim    = 32768;
constexpr int64_t kMaxImagePixels = 64ll * 1024ll * 1024ll; // 64M pixels (<=256 MiB 8-bit RGBA) blocks PNG/TIFF bombs
constexpr int64_t kMaxAspectRatio = 200;

template <typename T>
struct CFGuard {
    T ref = nullptr;
    explicit CFGuard(T r = nullptr) : ref(r) {}
    ~CFGuard() { if (ref) CFRelease(ref); }
    CFGuard(const CFGuard&) = delete;
    CFGuard& operator=(const CFGuard&) = delete;
    void reset(T r = nullptr) {
        if (ref) CFRelease(ref);
        ref = r;
    }
};

struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f = -1) : fd(f) {}
    ~FdGuard() { if (fd >= 0) ::close(fd); }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

inline bool is_ascii_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

inline int hex_digit_val(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool is_allowed_raster_uti(CFStringRef uti) {
    if (!uti) return false;
    static const CFStringRef kAllowed[] = {
        CFSTR("public.png"),
        CFSTR("public.jpeg"),
        CFSTR("org.webmproject.webp"),
        CFSTR("com.compuserve.gif"),
        CFSTR("public.heic"),
        CFSTR("public.heif"),
        CFSTR("public.avif"),
        CFSTR("com.microsoft.bmp"),
        CFSTR("public.tiff"),
    };
    for (CFStringRef ok : kAllowed) {
        if (CFStringCompare(uti, ok, kCFCompareCaseInsensitive) == kCFCompareEqualTo) {
            return true;
        }
    }
    return false;
}

bool parse_cf_int64(CFTypeRef val, int64_t& out) {
    if (!val || CFGetTypeID(val) != CFNumberGetTypeID()) return false;
    CFNumberRef num = static_cast<CFNumberRef>(val);
    if (CFNumberGetValue(num, kCFNumberSInt64Type, &out)) return true;
    double dv = 0.0;
    if (CFNumberGetValue(num, kCFNumberDoubleType, &dv) && std::isfinite(dv) &&
        dv >= 0.0 && dv <= static_cast<double>(std::numeric_limits<int64_t>::max() / 2)) {
        out = static_cast<int64_t>(std::llrint(dv));
        return true;
    }
    return false;
}

// Decode strict Base64 (standard + RFC 4648 URL-safe) with decoded-byte limit.
// Ignores ASCII whitespace only; validates '=' padding and rejects invalid characters.
std::vector<uint8_t> decode_base64(const char* data, size_t len, size_t max_out_bytes) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    constexpr size_t kMaxInitReserve = 4ull * 1024ull * 1024ull;
    out.reserve(std::min<size_t>((len / 4u) * 3u + 3u, std::min<size_t>(max_out_bytes, kMaxInitReserve)));
    uint32_t val = 0;
    int valb = -8;
    size_t digits = 0;
    int pad_count = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(data[i]);
        if (is_ascii_ws(c)) continue;
        if (c == '=') {
            ++pad_count;
            if (pad_count > 2) {
                throw std::runtime_error("Malformed base64 image data");
            }
            continue;
        }
        if (pad_count > 0) {
            throw std::runtime_error("Malformed base64 image data");
        }
        int8_t d = T[c];
        if (d < 0) {
            throw std::runtime_error("Malformed base64 image data");
        }
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        ++digits;
        if (valb >= 0) {
            if (out.size() >= max_out_bytes) {
                throw std::runtime_error("Base64 image exceeds 64 MiB decoded size limit");
            }
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    const size_t rem = digits % 4u;
    if (rem == 1u || (pad_count > 0 && ((digits + static_cast<size_t>(pad_count)) % 4u != 0u))) {
        throw std::runtime_error("Malformed base64 image data");
    }
    return out;
}

bool has_unsupported_uri_scheme(const std::string& s) {
    size_t colon = s.find(':');
    if (colon == std::string::npos || colon == 0) return false;
    unsigned char c0 = static_cast<unsigned char>(s[0]);
    if (!std::isalpha(c0)) return false;
    for (size_t i = 1; i < colon; ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (!std::isalnum(c) && c != '+' && c != '-' && c != '.') return false;
    }
    if (colon + 2 < s.size() && s[colon + 1] == '/' && s[colon + 2] == '/') {
        return true; // http://, https://, ftp://, s3://, etc.
    }
    static const char* kColonSchemes[] = { "javascript:", "blob:", "about:", "mailto:", "vbscript:" };
    for (const char* sch : kColonSchemes) {
        size_t n = std::strlen(sch);
        if (s.size() >= n && strncasecmp(s.c_str(), sch, n) == 0) return true;
    }
    return false;
}

std::string percent_decode_file_path(std::string_view encoded) {
    std::string out;
    out.reserve(encoded.size());
    for (size_t i = 0; i < encoded.size(); ++i) {
        char c = encoded[i];
        if (c == '%') {
            if (i + 2 >= encoded.size()) {
                throw std::runtime_error("Failed to load local image");
            }
            int hi = hex_digit_val(static_cast<unsigned char>(encoded[i + 1]));
            int lo = hex_digit_val(static_cast<unsigned char>(encoded[i + 2]));
            if (hi < 0 || lo < 0) {
                throw std::runtime_error("Failed to load local image");
            }
            unsigned char decoded = static_cast<unsigned char>((hi << 4) | lo);
            if (decoded == 0) {
                throw std::runtime_error("Failed to load local image");
            }
            out.push_back(static_cast<char>(decoded));
            i += 2;
        } else {
            if (c == '\0') {
                throw std::runtime_error("Failed to load local image");
            }
            out.push_back(c);
        }
    }
    return out;
}

std::vector<uint8_t> load_image_url_bytes(const std::string& url) {
    if (url.empty()) {
        throw std::runtime_error("Empty image URL");
    }
    if (url.find('\0') != std::string::npos) {
        throw std::runtime_error("Malformed image URL");
    }

    // 1. data: URI (case-insensitive scheme, strict ;base64 header check)
    if (url.size() >= 5 && strncasecmp(url.c_str(), "data:", 5) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) throw std::runtime_error("Malformed data: image URL");
        std::string_view hdr(url.data() + 5, comma - 5);
        constexpr std::string_view kB64Suffix = ";base64";
        if (hdr.size() < kB64Suffix.size() ||
            strncasecmp(hdr.data() + hdr.size() - kB64Suffix.size(), kB64Suffix.data(), kB64Suffix.size()) != 0) {
            throw std::runtime_error("Only base64-encoded data: image URLs are supported");
        }
        std::string_view mime_part = hdr.substr(0, hdr.size() - kB64Suffix.size());
        size_t semi = mime_part.find(';');
        if (semi != std::string_view::npos) mime_part = mime_part.substr(0, semi);
        if (!mime_part.empty()) {
            const bool is_img_mime = (mime_part.size() > 6 && strncasecmp(mime_part.data(), "image/", 6) == 0);
            const bool is_svg_mime = (mime_part.size() == 13 && strncasecmp(mime_part.data(), "image/svg+xml", 13) == 0);
            const bool is_oct_mime = (mime_part.size() == 24 && strncasecmp(mime_part.data(), "application/octet-stream", 24) == 0);
            if ((!is_img_mime && !is_oct_mime) || is_svg_mime) {
                throw std::runtime_error("Unsupported data: media type for image");
            }
        }
        const size_t b64_len = url.size() - (comma + 1);
        constexpr size_t kMaxBase64Chars = (kMaxImageBytes / 3u) * 4u + (1024ull * 1024ull);
        if (b64_len == 0) throw std::runtime_error("Empty base64 image data");
        if (b64_len > kMaxBase64Chars) {
            throw std::runtime_error("Base64 data: image URL exceeds 64 MiB limit");
        }
        std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, b64_len, kMaxImageBytes);
        if (raw.empty()) throw std::runtime_error("Empty base64 image data");
        return raw;
    }

    // 2. Reject unsupported URI schemes (http://, https://, ftp://, etc.) before touching the filesystem
    const bool is_file_uri = (url.size() >= 7 && strncasecmp(url.c_str(), "file://", 7) == 0);
    if (!is_file_uri && has_unsupported_uri_scheme(url)) {
        throw std::runtime_error("Unsupported image URL scheme (only data: URIs are supported)");
    }

    // 3. Opt-in local file paths (MI_ALLOW_LOCAL_IMAGE_PATHS=1, optional MI_LOCAL_IMAGE_ROOT confinement)
    const char* allow_local = std::getenv("MI_ALLOW_LOCAL_IMAGE_PATHS");
    if (!allow_local || std::strcmp(allow_local, "1") != 0) {
        throw std::runtime_error(
            "Local image file paths are disabled by default (use data: URLs or set MI_ALLOW_LOCAL_IMAGE_PATHS=1)");
    }

    std::string path;
    if (is_file_uri) {
        std::string_view rest(url.data() + 7, url.size() - 7);
        if (rest.empty()) {
            std::fprintf(stderr, "[vision] Rejected empty file:// URI\n");
            throw std::runtime_error("Failed to load local image");
        }
        if (rest.front() == '/') {
            path = percent_decode_file_path(rest);
        } else if (rest.size() >= 10 && strncasecmp(rest.data(), "localhost/", 10) == 0) {
            path = percent_decode_file_path(rest.substr(9));
        } else {
            std::fprintf(stderr, "[vision] Rejected non-local file:// host URI\n");
            throw std::runtime_error("Failed to load local image");
        }
    } else {
        path = url;
    }

    if (path.empty() || path.find('\0') != std::string::npos) {
        std::fprintf(stderr, "[vision] Rejected empty or NUL-containing local image path\n");
        throw std::runtime_error("Failed to load local image");
    }

    fs::path p(path);
    for (const auto& part : p) {
        if (part == "..") {
            std::fprintf(stderr, "[vision] Rejected path traversal ('..') in local image path\n");
            throw std::runtime_error("Failed to load local image");
        }
    }

    // Optional strict root directory confinement via MI_LOCAL_IMAGE_ROOT
    const char* root_env = std::getenv("MI_LOCAL_IMAGE_ROOT");
    if (root_env && root_env[0] != '\0') {
        std::error_code ec;
        fs::path root_canon = fs::canonical(fs::path(root_env), ec);
        if (ec || !fs::is_directory(root_canon, ec)) {
            std::fprintf(stderr, "[vision] Invalid MI_LOCAL_IMAGE_ROOT configuration\n");
            throw std::runtime_error("Failed to load local image");
        }
        fs::path parent = p.has_parent_path() ? p.parent_path() : fs::path(".");
        fs::path parent_canon = fs::canonical(parent, ec);
        if (ec) {
            std::fprintf(stderr, "[vision] Cannot canonicalize local image parent directory\n");
            throw std::runtime_error("Failed to load local image");
        }
        fs::path leaf = p.filename();
        if (leaf.empty() || leaf == "." || leaf == "..") {
            std::fprintf(stderr, "[vision] Invalid local image filename\n");
            throw std::runtime_error("Failed to load local image");
        }
        fs::path full_cand = (parent_canon / leaf).lexically_normal();
        fs::path rel = full_cand.lexically_relative(root_canon);
        if (rel.empty() || rel == "." || *rel.begin() == "..") {
            std::fprintf(stderr, "[vision] Rejected local image path outside MI_LOCAL_IMAGE_ROOT\n");
            throw std::runtime_error("Failed to load local image");
        }
        path = full_cand.string();
    }

    // Atomic open with O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC + fstat(fd) to kill TOCTOU & symlink/FIFO attacks
    FdGuard fd(::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    if (fd.fd < 0) {
        std::fprintf(stderr, "[vision] Failed to open local image (%s)\n", std::strerror(errno));
        throw std::runtime_error("Failed to load local image");
    }

    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        std::fprintf(stderr, "[vision] Rejected non-regular local image file\n");
        throw std::runtime_error("Failed to load local image");
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > kMaxImageBytes) {
        std::fprintf(stderr, "[vision] Local image empty or exceeds 64 MiB limit\n");
        throw std::runtime_error("Failed to load local image");
    }

    const size_t init_sz = static_cast<size_t>(st.st_size);
    std::vector<uint8_t> raw;
    raw.reserve(init_sz);
    uint8_t buf[65536];
    while (true) {
        ssize_t n = ::read(fd.fd, buf, sizeof(buf));
        if (n > 0) {
            if (static_cast<size_t>(n) > kMaxImageBytes - raw.size()) {
                std::fprintf(stderr, "[vision] Local image grew past 64 MiB limit during read\n");
                throw std::runtime_error("Failed to load local image");
            }
            raw.insert(raw.end(), buf, buf + n);
        } else if (n == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            std::fprintf(stderr, "[vision] Read error on local image (%s)\n", std::strerror(errno));
            throw std::runtime_error("Failed to load local image");
        }
    }
    if (raw.empty()) {
        std::fprintf(stderr, "[vision] Empty local image file\n");
        throw std::runtime_error("Failed to load local image");
    }
    return raw;
}

void validate_image_dims(int64_t width, int64_t height) {
    if (width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) {
        throw std::runtime_error(
            "Image dimensions out of bounds (" + std::to_string(width) + "x" + std::to_string(height) +
            "; allowed 1.." + std::to_string(kMaxImageDim) + ")");
    }
    if (width > kMaxImagePixels / height) {
        throw std::runtime_error(
            "Image pixel count exceeds " + std::to_string(kMaxImagePixels) + " limit (" +
            std::to_string(width) + "x" + std::to_string(height) + ")");
    }
    int64_t lo = std::min(width, height);
    int64_t hi = std::max(width, height);
    if (hi > kMaxAspectRatio * lo) {
        throw std::runtime_error(
            "Image aspect ratio exceeds " + std::to_string(kMaxAspectRatio) + ":1 limit (" +
            std::to_string(width) + "x" + std::to_string(height) + ")");
    }
}

// Exact Qwen3-VL smart_resize with long-edge cap, factor alignment, and hard max_pixels upper bound
std::pair<int, int> smart_resize_qwen(int height, int width, int factor, int min_pixels, int max_pixels, int max_edge) {
    validate_image_dims(width, height);
    if (factor <= 0 || max_pixels < static_cast<int64_t>(factor) * factor) {
        throw std::runtime_error("Invalid smart_resize_qwen configuration");
    }
    double h = static_cast<double>(height);
    double w = static_cast<double>(width);
    if (max_edge > 0 && std::max(h, w) > static_cast<double>(max_edge)) {
        double s = static_cast<double>(max_edge) / std::max(h, w);
        h *= s;
        w *= s;
    }
    int cap_dim_i = std::max(factor, (max_pixels / (factor * factor)) * factor);
    if (max_edge > 0) {
        int edge_cap = std::max(factor, (max_edge / factor) * factor);
        cap_dim_i = std::min(cap_dim_i, edge_cap);
    }

    int h_bar = std::clamp(static_cast<int>(std::llrint(h / factor)) * factor, factor, cap_dim_i);
    int w_bar = std::clamp(static_cast<int>(std::llrint(w / factor)) * factor, factor, cap_dim_i);
    if (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
        double beta = std::sqrt((h * w) / static_cast<double>(max_pixels));
        h_bar = std::clamp(static_cast<int>(std::floor(h / beta / factor)) * factor, factor, cap_dim_i);
        w_bar = std::clamp(static_cast<int>(std::floor(w / beta / factor)) * factor, factor, cap_dim_i);
    } else if (static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
        double beta = std::sqrt(static_cast<double>(min_pixels) / (h * w));
        double cap_dim = static_cast<double>(cap_dim_i);
        double hb_d = std::ceil(h * beta / factor) * factor;
        double wb_d = std::ceil(w * beta / factor) * factor;
        h_bar = std::max(factor, static_cast<int>(std::min(hb_d, cap_dim)));
        w_bar = std::max(factor, static_cast<int>(std::min(wb_d, cap_dim)));
    }
    // Enforce hard max_pixels cap even after upscale on high-aspect-ratio inputs
    if (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
        double beta = std::sqrt((static_cast<double>(h_bar) * static_cast<double>(w_bar)) /
                                static_cast<double>(max_pixels));
        h_bar = std::clamp(static_cast<int>(std::floor(static_cast<double>(h_bar) / beta / factor)) * factor, factor, cap_dim_i);
        w_bar = std::clamp(static_cast<int>(std::floor(static_cast<double>(w_bar) / beta / factor)) * factor, factor, cap_dim_i);
        while (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
            if (h_bar >= w_bar && h_bar > factor) h_bar -= factor;
            else if (w_bar > factor) w_bar -= factor;
            else break;
        }
    }
    return {h_bar, w_bar};
}

std::string probe_safetensors_header_prefix(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "";
    uint64_t hlen = 0;
    ifs.read(reinterpret_cast<char*>(&hlen), 8);
    if (!ifs || hlen == 0 || hlen > (64ull << 20)) return "";
    std::string hstr(static_cast<size_t>(hlen), '\0');
    ifs.read(hstr.data(), static_cast<std::streamsize>(hlen));
    if (!ifs) return "";
    try {
        Json hdr = parse_json(hstr);
        if (!hdr.is_object()) return "";
        const auto& obj = hdr.as_object();
        if (obj.count("vision_tower.patch_embed.proj.weight")) return "vision_tower.";
        if (obj.count("model.visual.patch_embed.proj.weight")) return "model.visual.";
        if (obj.count("visual.patch_embed.proj.weight"))       return "visual.";
    } catch (...) {
        return "";
    }
    return "";
}

// Fast JSON-only probe to detect whether model_dir contains vision weights (0 MB mmap, 0 ms shader compile!)
std::string probe_vision_prefix_on_disk(const std::string& model_dir) {
    std::error_code ec;
    std::string index_path = model_dir + "/model.safetensors.index.json";
    if (fs::is_regular_file(index_path, ec) && !ec) {
        try {
            Json idx = parse_json(read_file_to_string(index_path));
            if (!idx.is_object() || !idx.contains("weight_map") || !idx["weight_map"].is_object()) return "";
            const auto& wm = idx["weight_map"].as_object();
            if (wm.count("vision_tower.patch_embed.proj.weight")) return "vision_tower.";
            if (wm.count("model.visual.patch_embed.proj.weight")) return "model.visual.";
            if (wm.count("visual.patch_embed.proj.weight"))       return "visual.";
        } catch (...) {
            return "";
        }
        return "";
    }
    std::string single = model_dir + "/model.safetensors";
    if (fs::is_regular_file(single, ec) && !ec) {
        std::string pfx = probe_safetensors_header_prefix(single);
        if (!pfx.empty()) return pfx;
    }
    for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec) && !ec && entry.path().extension() == ".safetensors") {
            std::string fname = entry.path().filename().string();
            if (fname == "model.safetensors" || fname.find("mtp") != std::string::npos) continue;
            std::string pfx = probe_safetensors_header_prefix(entry.path().string());
            if (!pfx.empty()) return pfx;
        }
    }
    return "";
}

void check_bf16_1d(const TensorView& tv, int64_t expected_len, const std::string& name) {
    if (!tv.valid() || tv.dtype != DType::BF16 || tv.shape.size() != 1 ||
        tv.shape[0] != expected_len || tv.nbytes != static_cast<size_t>(expected_len) * 2u) {
        throw std::runtime_error(
            "Invalid vision 1D BF16 tensor '" + name + "' (expected BF16 [" + std::to_string(expected_len) + "])");
    }
}

void check_bf16_2d(const TensorView& tv, int64_t rows, int64_t cols, const std::string& name) {
    if (!tv.valid() || tv.dtype != DType::BF16 || tv.shape.size() != 2 ||
        tv.shape[0] != rows || tv.shape[1] != cols ||
        tv.nbytes != static_cast<size_t>(rows) * static_cast<size_t>(cols) * 2u) {
        throw std::runtime_error(
            "Invalid vision 2D BF16 tensor '" + name + "' (expected BF16 [" +
            std::to_string(rows) + ", " + std::to_string(cols) + "])");
    }
}

} // namespace

QwenVisionTower::~QwenVisionTower() {
    @autoreleasepool {
        clear_weight_views();
        b_patches_ = nil;
        b_pidx_    = nil;
        b_pwt_     = nil;
        b_freqs_   = nil;
        b_hid_     = nil;
        b_norm_    = nil;
        b_qkv_     = nil;
        b_q_       = nil;
        b_k_       = nil;
        b_v_       = nil;
        b_aout_    = nil;
        b_out_     = nil;
        pso_gemm_             = nil;
        pso_gemm_gelu_tanh_   = nil;
        pso_gemm_gelu_exact_  = nil;
        pso_pos_add_norm_f16_ = nil;
        pso_norm_f16_         = nil;
        pso_qkv_rope_         = nil;
        pso_flash_attn_       = nil;
        own_store_.reset();
    }
}

void QwenVisionTower::clear_weight_views() {
    @autoreleasepool {
        patch_w_ = TensorView{};
        patch_b_ = TensorView{};
        pos_embed_w_ = TensorView{};
        blocks_.clear();
        merger_norm_w_ = TensorView{};
        merger_norm_b_ = TensorView{};
        merger_fc1_w_  = TensorView{};
        merger_fc1_b_  = TensorView{};
        merger_fc2_w_  = TensorView{};
        merger_fc2_b_  = TensorView{};
    }
}

void QwenVisionTower::parse_vision_config(const std::string& model_dir) {
    Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    if (cfg.contains("vision_config") && cfg["vision_config"].is_object()) {
        const Json& vc = cfg["vision_config"];
        depth_               = static_cast<int>(vc["depth"].as_int(27));
        hidden_size_         = static_cast<int>(vc["hidden_size"].as_int(1152));
        intermediate_size_   = static_cast<int>(vc["intermediate_size"].as_int(4304));
        num_heads_           = static_cast<int>(vc["num_heads"].as_int(16));
        head_dim_            = (num_heads_ > 0) ? (hidden_size_ / num_heads_) : 0;
        out_hidden_size_     = static_cast<int>(vc["out_hidden_size"].as_int(5120));
        patch_size_          = static_cast<int>(vc["patch_size"].as_int(16));
        temporal_patch_size_ = static_cast<int>(vc["temporal_patch_size"].as_int(2));
        spatial_merge_size_  = static_cast<int>(vc["spatial_merge_size"].as_int(2));
        in_channels_         = static_cast<int>(vc["in_channels"].as_int(3));
        num_pos_embed_       = static_cast<int>(vc["num_position_embeddings"].as_int(2304));
        if (vc.contains("deepstack_visual_indexes") && vc["deepstack_visual_indexes"].is_array() &&
            !vc["deepstack_visual_indexes"].as_array().empty()) {
            std::fprintf(stderr, "[vision] Warning: checkpoint declares %zu deepstack_visual_indexes (not fused in native ViT)\n",
                         vc["deepstack_visual_indexes"].as_array().size());
        }
        if (num_pos_embed_ <= 0) {
            throw std::runtime_error("Invalid vision_config.num_position_embeddings: " + std::to_string(num_pos_embed_));
        }
        int s = static_cast<int>(std::sqrt(static_cast<double>(num_pos_embed_)));
        while (static_cast<int64_t>(s + 1) * (s + 1) <= num_pos_embed_) ++s;
        while (static_cast<int64_t>(s) * s > num_pos_embed_) --s;
        num_grid_per_side_   = s;
    }
}

void QwenVisionTower::validate_vision_config() const {
    if (depth_ <= 0 || num_heads_ <= 0 || head_dim_ != 72 || hidden_size_ != num_heads_ * head_dim_ ||
        intermediate_size_ <= 0 || out_hidden_size_ <= 0 ||
        (hidden_size_ % 2) != 0 || (intermediate_size_ % 2) != 0 || (out_hidden_size_ % 2) != 0 ||
        patch_size_ <= 0 || patch_size_ > 256 || in_channels_ != 3 ||
        spatial_merge_size_ != 2 || temporal_patch_size_ != 2 ||
        num_pos_embed_ <= 0 || num_grid_per_side_ <= 0 ||
        static_cast<int64_t>(num_grid_per_side_) * num_grid_per_side_ > num_pos_embed_) {
        throw std::runtime_error(
            "Unsupported vision tower config (depth=" + std::to_string(depth_) +
            ", hidden_size=" + std::to_string(hidden_size_) +
            ", intermediate_size=" + std::to_string(intermediate_size_) +
            ", out_hidden_size=" + std::to_string(out_hidden_size_) +
            ", num_heads=" + std::to_string(num_heads_) +
            ", head_dim=" + std::to_string(head_dim_) +
            ", patch_size=" + std::to_string(patch_size_) +
            ", in_channels=" + std::to_string(in_channels_) +
            ", temporal_patch_size=" + std::to_string(temporal_patch_size_) +
            ", spatial_merge_size=" + std::to_string(spatial_merge_size_) +
            "; expected head_dim=72, in_channels=3, temporal_patch_size=2, spatial_merge_size=2, and even dims)");
    }
}

void QwenVisionTower::init_pipelines_and_weights(const SafetensorsStore& store, const std::string& pfx) {
    validate_vision_config();

    std::string shader_dir = RAWMETAL_SHADER_DIR;
    ctx_.load_shader_file("vision", shader_dir + "/vision.metal");
    pso_gemm_             = ctx_.pipeline_u32_constants("vision", "vis_bf16_gemm_f16x", "act0", {{0u, 0u}});
    pso_gemm_gelu_tanh_   = ctx_.pipeline_u32_constants("vision", "vis_bf16_gemm_f16x", "act1", {{0u, 1u}});
    pso_gemm_gelu_exact_  = ctx_.pipeline_u32_constants("vision", "vis_bf16_gemm_f16x", "act2", {{0u, 2u}});
    pso_pos_add_norm_f16_ = ctx_.pipeline_u32_constants("vision", "vis_layernorm_f16_unified", "pos", {}, {{1u, true}});
    pso_norm_f16_         = ctx_.pipeline_u32_constants("vision", "vis_layernorm_f16_unified", "plain", {}, {{1u, false}});
    pso_qkv_rope_         = ctx_.pipeline("vision", "vis_qkv_rope_split");
    pso_flash_attn_       = ctx_.pipeline("vision", "vis_flash_attn_f16");

    // Precompute exact u8 -> BF16 LUT (round-to-nearest-even) for native M4 bfloat8x8 PatchEmbed!
    for (int i = 0; i < 256; ++i) {
        float fv = static_cast<float>(i) * (1.0f / 127.5f) - 1.0f;
        uint32_t bits = 0;
        std::memcpy(&bits, &fv, 4);
        lut_u8_to_f16_[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }

    const int64_t patch_dim = static_cast<int64_t>(temporal_patch_size_) * patch_size_ * patch_size_ * in_channels_;
    const std::string pw_name = pfx + "patch_embed.proj.weight";
    patch_w_ = store.get(pw_name);
    if (!patch_w_.valid() || patch_w_.dtype != DType::BF16 ||
        patch_w_.nbytes != static_cast<size_t>(hidden_size_) * static_cast<size_t>(patch_dim) * 2u) {
        throw std::runtime_error("Invalid vision patch_embed.proj.weight dtype or byte size");
    }
    if (patch_w_.shape.size() == 5 &&
        patch_w_.shape[0] == hidden_size_ &&
        patch_w_.shape[1] == temporal_patch_size_ &&
        patch_w_.shape[2] == patch_size_ &&
        patch_w_.shape[3] == patch_size_ &&
        patch_w_.shape[4] == in_channels_) {
        patch_w_channel_first_ = false; // MLX [O, T, H, W, C]
    } else if (patch_w_.shape.size() == 5 &&
               patch_w_.shape[0] == hidden_size_ &&
               patch_w_.shape[1] == in_channels_ &&
               patch_w_.shape[2] == temporal_patch_size_ &&
               patch_w_.shape[3] == patch_size_ &&
               patch_w_.shape[4] == patch_size_) {
        patch_w_channel_first_ = true;  // PyTorch nn.Conv3d [O, C, T, H, W]
    } else {
        throw std::runtime_error(
            "Unsupported vision patch_embed.proj.weight Conv3d shape (expected [O,T,H,W,C] or [O,C,T,H,W])");
    }

    patch_b_ = store.get(pfx + "patch_embed.proj.bias");
    check_bf16_1d(patch_b_, hidden_size_, pfx + "patch_embed.proj.bias");

    pos_embed_w_ = store.get(pfx + "pos_embed.weight");
    if (!pos_embed_w_.valid() || pos_embed_w_.dtype != DType::BF16 ||
        pos_embed_w_.shape.size() != 2 ||
        pos_embed_w_.shape[0] < static_cast<int64_t>(num_grid_per_side_) * num_grid_per_side_ ||
        pos_embed_w_.shape[1] != hidden_size_ ||
        pos_embed_w_.nbytes != static_cast<size_t>(pos_embed_w_.shape[0]) * static_cast<size_t>(hidden_size_) * 2u) {
        throw std::runtime_error("Vision pos_embed.weight dtype/shape incompatible with num_grid_per_side");
    }

    blocks_.resize(static_cast<size_t>(depth_));
    for (int i = 0; i < depth_; ++i) {
        std::string bp = pfx + "blocks." + std::to_string(i) + ".";
        BlockWeights& bw = blocks_[i];
        bw.norm1_w = store.get(bp + "norm1.weight");
        bw.norm1_b = store.get(bp + "norm1.bias");
        bw.norm2_w = store.get(bp + "norm2.weight");
        bw.norm2_b = store.get(bp + "norm2.bias");
        bw.qkv_w   = store.get(bp + "attn.qkv.weight");
        bw.qkv_b   = store.get(bp + "attn.qkv.bias");
        bw.proj_w  = store.get(bp + "attn.proj.weight");
        bw.proj_b  = store.get(bp + "attn.proj.bias");
        bw.fc1_w   = store.get(bp + "mlp.linear_fc1.weight");
        bw.fc1_b   = store.get(bp + "mlp.linear_fc1.bias");
        bw.fc2_w   = store.get(bp + "mlp.linear_fc2.weight");
        bw.fc2_b   = store.get(bp + "mlp.linear_fc2.bias");

        check_bf16_1d(bw.norm1_w, hidden_size_, bp + "norm1.weight");
        check_bf16_1d(bw.norm1_b, hidden_size_, bp + "norm1.bias");
        check_bf16_1d(bw.norm2_w, hidden_size_, bp + "norm2.weight");
        check_bf16_1d(bw.norm2_b, hidden_size_, bp + "norm2.bias");
        check_bf16_2d(bw.qkv_w,   3 * hidden_size_, hidden_size_, bp + "attn.qkv.weight");
        check_bf16_1d(bw.qkv_b,   3 * hidden_size_, bp + "attn.qkv.bias");
        check_bf16_2d(bw.proj_w,  hidden_size_, hidden_size_, bp + "attn.proj.weight");
        check_bf16_1d(bw.proj_b,  hidden_size_, bp + "attn.proj.bias");
        check_bf16_2d(bw.fc1_w,   intermediate_size_, hidden_size_, bp + "mlp.linear_fc1.weight");
        check_bf16_1d(bw.fc1_b,   intermediate_size_, bp + "mlp.linear_fc1.bias");
        check_bf16_2d(bw.fc2_w,   hidden_size_, intermediate_size_, bp + "mlp.linear_fc2.weight");
        check_bf16_1d(bw.fc2_b,   hidden_size_, bp + "mlp.linear_fc2.bias");
    }

    const int64_t m_dim = static_cast<int64_t>(hidden_size_) * spatial_merge_size_ * spatial_merge_size_;
    merger_norm_w_ = store.get(pfx + "merger.norm.weight");
    merger_norm_b_ = store.get(pfx + "merger.norm.bias");
    merger_fc1_w_  = store.get(pfx + "merger.linear_fc1.weight");
    merger_fc1_b_  = store.get(pfx + "merger.linear_fc1.bias");
    merger_fc2_w_  = store.get(pfx + "merger.linear_fc2.weight");
    merger_fc2_b_  = store.get(pfx + "merger.linear_fc2.bias");

    check_bf16_1d(merger_norm_w_, hidden_size_, pfx + "merger.norm.weight");
    check_bf16_1d(merger_norm_b_, hidden_size_, pfx + "merger.norm.bias");
    check_bf16_2d(merger_fc1_w_,  m_dim, m_dim, pfx + "merger.linear_fc1.weight");
    check_bf16_1d(merger_fc1_b_,  m_dim, pfx + "merger.linear_fc1.bias");
    check_bf16_2d(merger_fc2_w_,  out_hidden_size_, m_dim, pfx + "merger.linear_fc2.weight");
    check_bf16_1d(merger_fc2_b_,  out_hidden_size_, pfx + "merger.linear_fc2.bias");
}

QwenVisionTower::QwenVisionTower(MetalContext& ctx, const SafetensorsStore& store, const std::string& model_dir)
    : ctx_(ctx), model_dir_(model_dir) {
    if (store.has("vision_tower.patch_embed.proj.weight")) pfx_ = "vision_tower.";
    else if (store.has("model.visual.patch_embed.proj.weight")) pfx_ = "model.visual.";
    else if (store.has("visual.patch_embed.proj.weight")) pfx_ = "visual.";
    else return; // Text-only checkpoint (no vision weights)

    parse_vision_config(model_dir);
    init_pipelines_and_weights(store, pfx_);
    ready_ = true;
    loaded_.store(true, std::memory_order_release);
}

QwenVisionTower::QwenVisionTower(MetalContext& ctx) : ctx_(ctx) {}

bool QwenVisionTower::init_lazy(const std::string& model_dir) {
    std::string pfx = probe_vision_prefix_on_disk(model_dir);
    if (pfx.empty()) {
        ready_ = false;
        loaded_.store(false, std::memory_order_release);
        return false;
    }
    model_dir_ = model_dir;
    pfx_ = std::move(pfx);
    try {
        parse_vision_config(model_dir);
        validate_vision_config();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[vision] Disabling unsupported vision tower: %s\n", ex.what());
        ready_ = false;
        loaded_.store(false, std::memory_order_release);
        return false;
    }
    ready_ = true;
    loaded_.store(false, std::memory_order_release);
    return true;
}

std::unique_ptr<QwenVisionTower> QwenVisionTower::create_lazy(MetalContext& ctx, const std::string& model_dir) {
    auto v = std::make_unique<QwenVisionTower>(ctx);
    v->init_lazy(model_dir);
    return v;
}

void QwenVisionTower::ensure_loaded() {
    if (loaded_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(load_mtx_);
    if (loaded_.load(std::memory_order_acquire)) return;
    if (!ready_ || model_dir_.empty() || pfx_.empty()) {
        throw std::runtime_error("Vision tower not available for this model");
    }
    auto t0 = std::chrono::steady_clock::now();
    // Load into a temporary SafetensorsStore so any failure cleans up mmaps/MTLBuffers cleanly (0 MiB leak on retry!)
    auto tmp_store = std::make_unique<SafetensorsStore>();
    // Zero-copy MAP_SHARED BF16 mapping (shaders handle arbitrary byte alignment -> 0 MiB dirty aligned_copies!)
    tmp_store->load_dir_only(ctx_.device(), model_dir_, {pfx_}, true, false, true);
    try {
        init_pipelines_and_weights(*tmp_store, pfx_);
    } catch (...) {
        // Release any partially copied TensorView MTLBuffers BEFORE tmp_store munmaps backing shards!
        clear_weight_views();
        @autoreleasepool {
            tmp_store.reset();
        }
        throw;
    }
    own_store_ = std::move(tmp_store);
    loaded_.store(true, std::memory_order_release);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[vision] Lazily loaded vision tower (%.1f MiB, %s Conv3d) in %.1f ms\n",
                 own_store_->total_mapped_bytes() / (1024.0 * 1024.0),
                 patch_w_channel_first_ ? "PyTorch NCTHW" : "MLX NTHWC", ms);
}

EncodedImage QwenVisionTower::encode_url(const std::string& url, int max_edge) {
    std::vector<uint8_t> raw = load_image_url_bytes(url);
    return encode_bytes(raw.data(), raw.size(), max_edge);
}

int QwenVisionTower::count_image_tokens_url(const std::string& url, int max_edge) const {
    std::vector<uint8_t> raw = load_image_url_bytes(url);
    return count_image_tokens_bytes(raw.data(), raw.size(), max_edge);
}

int QwenVisionTower::count_image_tokens_bytes(const uint8_t* data, size_t len, int max_edge) const {
    if (!ready_) throw std::runtime_error("Vision tower not loaded for this model");
    if (!data || len == 0) throw std::runtime_error("Empty image data");
    if (len > kMaxImageBytes) throw std::runtime_error("Encoded image exceeds 64 MiB limit");

    int orig_w = 0, orig_h = 0;
    @autoreleasepool {
        CFGuard<CFDataRef> cf_data(CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault, data, static_cast<CFIndex>(len), kCFAllocatorNull));
        if (!cf_data.ref) throw std::runtime_error("CFDataCreate failed for image");
        CFGuard<CGImageSourceRef> src(CGImageSourceCreateWithData(cf_data.ref, nullptr));
        cf_data.reset();
        if (!src.ref) throw std::runtime_error("CGImageSourceCreateWithData failed");
        if (!is_allowed_raster_uti(CGImageSourceGetType(src.ref)) || CGImageSourceGetCount(src.ref) == 0) {
            throw std::runtime_error("Unsupported or invalid raster image format");
        }
        int exif_orient = 1;
        int64_t raw_w64 = 0, raw_h64 = 0;
        bool has_w = false, has_h = false;
        {
            CFGuard<CFDictionaryRef> props(CGImageSourceCopyPropertiesAtIndex(src.ref, 0, nullptr));
            if (props.ref) {
                int64_t parsed_orient = 1;
                if (parse_cf_int64(CFDictionaryGetValue(props.ref, kCGImagePropertyOrientation), parsed_orient) &&
                    parsed_orient >= 1 && parsed_orient <= 8) {
                    exif_orient = static_cast<int>(parsed_orient);
                }
                has_w = parse_cf_int64(CFDictionaryGetValue(props.ref, kCGImagePropertyPixelWidth), raw_w64);
                has_h = parse_cf_int64(CFDictionaryGetValue(props.ref, kCGImagePropertyPixelHeight), raw_h64);
            }
        }
        if (!has_w || !has_h) {
            NSDictionary* opts = @{
                (id)kCGImageSourceShouldCache: @NO,
                (id)kCGImageSourceShouldCacheImmediately: @NO
            };
            CFGuard<CGImageRef> img(CGImageSourceCreateImageAtIndex(src.ref, 0, (__bridge CFDictionaryRef)opts));
            if (!img.ref) throw std::runtime_error("CGImageSourceCreateImageAtIndex failed");
            raw_w64 = static_cast<int64_t>(CGImageGetWidth(img.ref));
            raw_h64 = static_cast<int64_t>(CGImageGetHeight(img.ref));
        }
        validate_image_dims(raw_w64, raw_h64);
        const bool swap_wh = (exif_orient >= 5 && exif_orient <= 8);
        orig_w = static_cast<int>(swap_wh ? raw_h64 : raw_w64);
        orig_h = static_cast<int>(swap_wh ? raw_w64 : raw_h64);
    }
    const int factor = patch_size_ * spatial_merge_size_;
    auto [th, tw] = smart_resize_qwen(orig_h, orig_w, factor, 65536, 1280 * 1280, max_edge);
    return (th / factor) * (tw / factor);
}

EncodedImage QwenVisionTower::encode_bytes(const uint8_t* data, size_t len, int max_edge) {
    if (!ready_) throw std::runtime_error("Vision tower not loaded for this model");
    if (!data || len == 0) throw std::runtime_error("Empty image data");
    if (len > kMaxImageBytes) throw std::runtime_error("Encoded image exceeds 64 MiB limit");
    ensure_loaded();

    VisionCacheKey ckey{};
    CC_SHA256(data, static_cast<CC_LONG>(len), ckey.sha256.data());
    ckey.byte_len = len;
    ckey.max_edge = max_edge;

    uint64_t h0 = 0, h1 = 0;
    std::memcpy(&h0, ckey.sha256.data(), 8);
    std::memcpy(&h1, ckey.sha256.data() + 8, 8);
    uint64_t h = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
    h = fnv1a_64(&len, sizeof(len), h);
    h = fnv1a_64(&max_edge, sizeof(max_edge), h);
    if (h == 0ull) h = 1ull;
    {
        std::lock_guard<std::mutex> lk(run_mtx_);
        auto cit = cache_.find(ckey);
        if (cit != cache_.end()) {
            lru_order_.erase(cit->second.second);
            lru_order_.push_front(ckey);
            cit->second.second = lru_order_.begin();
            return *cit->second.first; // shallow copy of shared_ptr<const vector<float>> (16 B, 0 memcpy!)
        }
    }

    // Decode compressed raster image (PNG / JPEG / WebP / HEIC / GIF / BMP / TIFF) via macOS ImageIO + CoreGraphics
    int res_h = 0, res_w = 0;
    std::vector<uint8_t> rgba;
    @autoreleasepool {
        CFGuard<CFDataRef> cf_data(CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault, data, static_cast<CFIndex>(len), kCFAllocatorNull));
        if (!cf_data.ref) throw std::runtime_error("CFDataCreate failed for image");
        CFGuard<CGImageSourceRef> src(CGImageSourceCreateWithData(cf_data.ref, nullptr));
        cf_data.reset();
        if (!src.ref) throw std::runtime_error("CGImageSourceCreateWithData failed");
        if (!is_allowed_raster_uti(CGImageSourceGetType(src.ref)) || CGImageSourceGetCount(src.ref) == 0) {
            throw std::runtime_error("Unsupported or invalid raster image format");
        }
        int exif_orient = 1;
        {
            CFGuard<CFDictionaryRef> props(CGImageSourceCopyPropertiesAtIndex(src.ref, 0, nullptr));
            if (props.ref) {
                int64_t parsed_orient = 1;
                if (parse_cf_int64(CFDictionaryGetValue(props.ref, kCGImagePropertyOrientation), parsed_orient) &&
                    parsed_orient >= 1 && parsed_orient <= 8) {
                    exif_orient = static_cast<int>(parsed_orient);
                }
                // Check header dimensions & total pixel count BEFORE decoding pixels to block PNG/TIFF decompression bombs
                int64_t prop_w = 0, prop_h = 0;
                bool has_w = parse_cf_int64(CFDictionaryGetValue(props.ref, kCGImagePropertyPixelWidth), prop_w);
                bool has_h = parse_cf_int64(CFDictionaryGetValue(props.ref, kCGImagePropertyPixelHeight), prop_h);
                if (has_w && has_h) {
                    validate_image_dims(prop_w, prop_h);
                }
            }
        }
        NSDictionary* img_opts = @{
            (id)kCGImageSourceShouldCache: @NO,
            (id)kCGImageSourceShouldCacheImmediately: @NO
        };
        CFGuard<CGImageRef> img(CGImageSourceCreateImageAtIndex(src.ref, 0, (__bridge CFDictionaryRef)img_opts));
        src.reset();
        if (!img.ref) throw std::runtime_error("CGImageSourceCreateImageAtIndex failed");

        int64_t raw_w64 = static_cast<int64_t>(CGImageGetWidth(img.ref));
        int64_t raw_h64 = static_cast<int64_t>(CGImageGetHeight(img.ref));
        validate_image_dims(raw_w64, raw_h64);
        int raw_w = static_cast<int>(raw_w64);
        int raw_h = static_cast<int>(raw_h64);
        const bool swap_wh = (exif_orient >= 5 && exif_orient <= 8);
        int orig_w = swap_wh ? raw_h : raw_w;
        int orig_h = swap_wh ? raw_w : raw_h;
        int factor = patch_size_ * spatial_merge_size_; // 32
        auto [th, tw] = smart_resize_qwen(orig_h, orig_w, factor, 65536, 1280 * 1280, max_edge);
        res_h = th;
        res_w = tw;

        rgba.resize(static_cast<size_t>(res_h) * res_w * 4u);
        CFGuard<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
        if (!cs.ref) {
            throw std::runtime_error("CGColorSpaceCreateWithName failed");
        }
        CFGuard<CGContextRef> cg(CGBitmapContextCreate(
            rgba.data(), res_w, res_h, 8, static_cast<size_t>(res_w) * 4u, cs.ref,
            static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big)
        ));
        cs.reset();
        if (!cg.ref) {
            throw std::runtime_error("CGBitmapContextCreate failed");
        }
        // Fill white background for transparent PNGs, apply EXIF orientation CTM, then draw high-quality resized image
        CGContextSetRGBFillColor(cg.ref, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(cg.ref, CGRectMake(0, 0, res_w, res_h));
        CGContextSetInterpolationQuality(cg.ref, kCGInterpolationHigh);
        CGContextSaveGState(cg.ref);
        const CGFloat fw = static_cast<CGFloat>(res_w);
        const CGFloat fh = static_cast<CGFloat>(res_h);
        switch (exif_orient) {
            case 2: // Flip horizontal
                CGContextTranslateCTM(cg.ref, fw, 0.0);
                CGContextScaleCTM(cg.ref, -1.0, 1.0);
                break;
            case 3: // Rotate 180
                CGContextTranslateCTM(cg.ref, fw, fh);
                CGContextRotateCTM(cg.ref, M_PI);
                break;
            case 4: // Flip vertical
                CGContextTranslateCTM(cg.ref, 0.0, fh);
                CGContextScaleCTM(cg.ref, 1.0, -1.0);
                break;
            case 5: // Transpose (stored row 0 = Left, col 0 = Top)
                CGContextTranslateCTM(cg.ref, fw, fh);
                CGContextRotateCTM(cg.ref, -M_PI_2);
                CGContextScaleCTM(cg.ref, 1.0, -1.0);
                break;
            case 6: // Rotate 90 CW (stored row 0 = Right, col 0 = Top)
                CGContextTranslateCTM(cg.ref, 0.0, fh);
                CGContextRotateCTM(cg.ref, -M_PI_2);
                break;
            case 7: // Transverse (stored row 0 = Right, col 0 = Bottom)
                CGContextRotateCTM(cg.ref, M_PI_2);
                CGContextScaleCTM(cg.ref, 1.0, -1.0);
                break;
            case 8: // Rotate 90 CCW (stored row 0 = Left, col 0 = Bottom)
                CGContextTranslateCTM(cg.ref, fw, 0.0);
                CGContextRotateCTM(cg.ref, M_PI_2);
                break;
            default:
                break;
        }
        CGRect draw_rect = swap_wh ? CGRectMake(0, 0, fh, fw) : CGRectMake(0, 0, fw, fh);
        CGContextDrawImage(cg.ref, draw_rect, img.ref);
        CGContextRestoreGState(cg.ref);
    }

    // Patchify directly into BF16 matching either:
    //   - MLX Conv3d [O, T=2, H=ps, W=ps, C=3] (!patch_w_channel_first_)
    //   - PyTorch Conv3d [O, C=3, T=2, H=ps, W=ps] (patch_w_channel_first_)
    const int ps = patch_size_;
    const int ms = spatial_merge_size_;
    const int tps = temporal_patch_size_;
    const int gh = res_h / ps;
    const int gw = res_w / ps;
    const int mh_blocks = gh / ms;
    const int mw_blocks = gw / ms;
    const int n_patches = gh * gw;
    const int patch_dim = tps * ps * ps * 3; // 1536

    std::vector<uint16_t> patches_f16(static_cast<size_t>(n_patches) * patch_dim);
    const size_t plane_elems = static_cast<size_t>(ps) * ps;
    const size_t plane_bytes = plane_elems * sizeof(uint16_t);
    const size_t frame_elems = plane_elems * 3u;
    const size_t frame_bytes = frame_elems * sizeof(uint16_t);

    int p_idx = 0;
    for (int bh = 0; bh < mh_blocks; ++bh) {
        for (int bw = 0; bw < mw_blocks; ++bw) {
            for (int mh = 0; mh < ms; ++mh) {
                for (int mw = 0; mw < ms; ++mw) {
                    int y0 = (bh * ms + mh) * ps;
                    int x0 = (bw * ms + mw) * ps;
                    uint16_t* dst0 = patches_f16.data() + static_cast<size_t>(p_idx) * patch_dim;
                    if (!patch_w_channel_first_) {
                        uint16_t* dst1 = dst0 + frame_elems; // temporal duplicate (t=1 == t=0)
                        uint16_t* out_p = dst0;
                        for (int py = 0; py < ps; ++py) {
                            const uint8_t* row_p = rgba.data() + (static_cast<size_t>(y0 + py) * res_w + x0) * 4u;
                            for (int px = 0; px < ps; ++px) {
                                out_p[0] = lut_u8_to_f16_[row_p[0]];
                                out_p[1] = lut_u8_to_f16_[row_p[1]];
                                out_p[2] = lut_u8_to_f16_[row_p[2]];
                                out_p += 3;
                                row_p += 4;
                            }
                        }
                        std::memcpy(dst1, dst0, frame_bytes);
                    } else {
                        // PyTorch [C=3, T=2, H=ps, W=ps] planar layout: [R_t0, R_t1, G_t0, G_t1, B_t0, B_t1]
                        uint16_t* r0 = dst0;
                        uint16_t* g0 = dst0 + 2u * plane_elems;
                        uint16_t* b0 = dst0 + 4u * plane_elems;
                        size_t k = 0;
                        for (int py = 0; py < ps; ++py) {
                            const uint8_t* row_p = rgba.data() + (static_cast<size_t>(y0 + py) * res_w + x0) * 4u;
                            for (int px = 0; px < ps; ++px) {
                                r0[k] = lut_u8_to_f16_[row_p[0]];
                                g0[k] = lut_u8_to_f16_[row_p[1]];
                                b0[k] = lut_u8_to_f16_[row_p[2]];
                                ++k;
                                row_p += 4;
                            }
                        }
                        std::memcpy(r0 + plane_elems, r0, plane_bytes);
                        std::memcpy(g0 + plane_elems, g0, plane_bytes);
                        std::memcpy(b0 + plane_elems, b0, plane_bytes);
                    }
                    ++p_idx;
                }
            }
        }
    }

    std::lock_guard<std::mutex> lk(run_mtx_);
    auto cit2 = cache_.find(ckey);
    if (cit2 != cache_.end()) {
        lru_order_.erase(cit2->second.second);
        lru_order_.push_front(ckey);
        cit2->second.second = lru_order_.begin();
        return *cit2->second.first;
    }

    auto enc_ptr = std::make_shared<EncodedImage>(run_vit(patches_f16, gh, gw, h));

    // Insert into LRU cache (verifies full SHA-256 + byte_len + max_edge on hit; zero-copy shared_ptr!)
    if (cache_.size() >= MAX_CACHED_IMAGES) {
        VisionCacheKey evict_k = lru_order_.back();
        lru_order_.pop_back();
        cache_.erase(evict_k);
    }
    lru_order_.push_front(ckey);
    cache_.emplace(ckey, std::make_pair(enc_ptr, lru_order_.begin()));
    return *enc_ptr;
}

void QwenVisionTower::ensure_scratch(int N) {
    if (N <= scratch_cap_n_) return;
    int cap = std::max(N, 1024);
    const int ms = spatial_merge_size_;
    const int cap_merged = (cap + ms * ms - 1) / (ms * ms);
    const int patch_dim = temporal_patch_size_ * patch_size_ * patch_size_ * 3;
    const int half_d = head_dim_ / 2;

    size_t hid_bytes   = static_cast<size_t>(cap) * hidden_size_ * sizeof(float);
    size_t norm_bytes  = static_cast<size_t>(cap) * hidden_size_ * sizeof(uint16_t);
    size_t qkv_bytes   = static_cast<size_t>(cap) * 3 * hidden_size_ * sizeof(float);
    size_t q_bytes     = static_cast<size_t>(cap) * hidden_size_ * sizeof(uint16_t);
    size_t mlp16_bytes = static_cast<size_t>(cap) * intermediate_size_ * sizeof(uint16_t);
    size_t out_bytes   = static_cast<size_t>(cap_merged) * out_hidden_size_ * sizeof(float);

    b_patches_ = ctx_.alloc_shared_uninit(static_cast<size_t>(cap) * patch_dim * sizeof(uint16_t));
    b_pidx_    = ctx_.alloc_shared_uninit(static_cast<size_t>(cap) * 4u * sizeof(int32_t));
    b_pwt_     = ctx_.alloc_shared_uninit(static_cast<size_t>(cap) * 4u * sizeof(float));
    b_freqs_   = ctx_.alloc_shared_uninit(static_cast<size_t>(cap) * half_d * sizeof(float));
    b_hid_     = ctx_.alloc_private(hid_bytes);
    b_norm_    = ctx_.alloc_private(norm_bytes);
    b_qkv_     = ctx_.alloc_private(qkv_bytes);
    b_q_       = ctx_.alloc_private(q_bytes);
    b_k_       = ctx_.alloc_private(q_bytes);
    b_v_       = ctx_.alloc_private(q_bytes);
    b_aout_    = ctx_.alloc_private(std::max(q_bytes, mlp16_bytes));
    b_out_     = ctx_.alloc_shared_uninit(out_bytes);
    scratch_cap_n_ = cap;
}

EncodedImage QwenVisionTower::run_vit(const std::vector<uint16_t>& patches_f16, int gh, int gw, uint64_t hash) {
    const int N = gh * gw;
    const int ms = spatial_merge_size_;
    const int N_merged = N / (ms * ms);
    const int patch_dim = temporal_patch_size_ * patch_size_ * patch_size_ * 3; // 1536
    const int half_d = head_dim_ / 2; // 36
    const int quarter_d = half_d / 2; // 18

    // Precompute bilinear 2D pos_embed indices/weights + 2D Vision RoPE freqs in exact (bh, bw, mh, mw) order
    std::vector<int32_t> pos_idx(static_cast<size_t>(N) * 4);
    std::vector<float>   pos_wt(static_cast<size_t>(N) * 4);
    std::vector<float>   rot_freqs(static_cast<size_t>(N) * half_d);

    std::vector<float> inv_freq(quarter_d);
    for (int k = 0; k < quarter_d; ++k) {
        inv_freq[k] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * k) / static_cast<float>(half_d));
    }

    const int S = num_grid_per_side_; // 48
    if (S <= 0 || static_cast<int64_t>(S) * S > num_pos_embed_ ||
        pos_embed_w_.shape.size() < 2 || pos_embed_w_.shape[0] < static_cast<int64_t>(S) * S) {
        throw std::runtime_error("Invalid vision pos_embed grid dimensions");
    }
    int p_idx = 0;
    for (int bh = 0; bh < gh / ms; ++bh) {
        for (int bw = 0; bw < gw / ms; ++bw) {
            for (int mh = 0; mh < ms; ++mh) {
                for (int mw = 0; mw < ms; ++mw) {
                    int r = bh * ms + mh;
                    int c = bw * ms + mw;

                    float fh = (gh > 1) ? (static_cast<float>(r) * static_cast<float>(S - 1) / static_cast<float>(gh - 1)) : 0.0f;
                    float fw = (gw > 1) ? (static_cast<float>(c) * static_cast<float>(S - 1) / static_cast<float>(gw - 1)) : 0.0f;
                    int h0 = std::clamp(static_cast<int>(std::floor(fh)), 0, S - 1);
                    int w0 = std::clamp(static_cast<int>(std::floor(fw)), 0, S - 1);
                    int h1 = std::min(h0 + 1, S - 1);
                    int w1 = std::min(w0 + 1, S - 1);
                    float dh = fh - static_cast<float>(h0);
                    float dw = fw - static_cast<float>(w0);

                    pos_idx[p_idx * 4 + 0] = h0 * S + w0;
                    pos_idx[p_idx * 4 + 1] = h0 * S + w1;
                    pos_idx[p_idx * 4 + 2] = h1 * S + w0;
                    pos_idx[p_idx * 4 + 3] = h1 * S + w1;

                    pos_wt[p_idx * 4 + 0] = (1.0f - dh) * (1.0f - dw);
                    pos_wt[p_idx * 4 + 1] = (1.0f - dh) * dw;
                    pos_wt[p_idx * 4 + 2] = dh * (1.0f - dw);
                    pos_wt[p_idx * 4 + 3] = dh * dw;

                    float* rf = rot_freqs.data() + static_cast<size_t>(p_idx) * half_d;
                    for (int k = 0; k < quarter_d; ++k) {
                        rf[k]             = static_cast<float>(r) * inv_freq[k];
                        rf[quarter_d + k] = static_cast<float>(c) * inv_freq[k];
                    }
                    ++p_idx;
                }
            }
        }
    }

    EncodedImage result;
    result.content_hash = hash;
    result.grid_t = 1;
    result.grid_h = gh;
    result.grid_w = gw;
    auto emb_vec = std::make_shared<std::vector<float>>(static_cast<size_t>(N_merged) * out_hidden_size_);
    size_t out_bytes = emb_vec->size() * sizeof(float);

    @autoreleasepool {
        ensure_scratch(N);
        std::memcpy([(id<MTLBuffer>)b_patches_ contents], patches_f16.data(), patches_f16.size() * sizeof(uint16_t));
        std::memcpy([(id<MTLBuffer>)b_pidx_ contents], pos_idx.data(), pos_idx.size() * sizeof(int32_t));
        std::memcpy([(id<MTLBuffer>)b_pwt_ contents], pos_wt.data(), pos_wt.size() * sizeof(float));
        std::memcpy([(id<MTLBuffer>)b_freqs_ contents], rot_freqs.data(), rot_freqs.size() * sizeof(float));

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) throw std::runtime_error("Failed to create Metal compute encoder for Vision Tower");
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        auto gemm_pso = [&](id pso, const TensorView& w, const TensorView& b, id x_buf, id y_buf,
                            uint32_t M, uint32_t N_out, uint32_t K_in, bool add_res) {
            VisGemmParams gp{M, N_out, K_in, add_res ? 1u : 0u, b.valid() ? 1u : 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            [enc setBuffer:(id<MTLBuffer>)w.buffer offset:w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)(b.valid() ? b.buffer : w.buffer) offset:(b.valid() ? b.offset : 0) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)y_buf offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N_out, 64u), ceil_div(M, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        VisAttnParams ap{
            static_cast<uint32_t>(N), static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(head_dim_),
            0u, static_cast<uint32_t>(N), 1.0f / std::sqrt(static_cast<float>(head_dim_))
        };
        VisNormParams np{static_cast<uint32_t>(N), static_cast<uint32_t>(hidden_size_), eps_};

        // 1. PatchEmbed Conv3d (as 9.2 KB BK=32 BF16 GEMM [N, 1536] -> [N, 1152])
        gemm_pso(pso_gemm_, patch_w_, patch_b_, b_patches_, b_hid_, static_cast<uint32_t>(N),
                 static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(patch_dim), false);
        barrier();

        // Fuse 2D PosEmbed add + Block 0 norm1 into ONE single-pass register-cached kernel!
        {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_pos_add_norm_f16_];
            [enc setBuffer:(id<MTLBuffer>)b_hid_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)blocks_[0].norm1_w.buffer offset:blocks_[0].norm1_w.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)blocks_[0].norm1_b.buffer offset:blocks_[0].norm1_b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)b_norm_ offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)pos_embed_w_.buffer offset:pos_embed_w_.offset atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)b_pidx_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)b_pwt_ offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2. 27 ViT Blocks
        for (int i = 0; i < depth_; ++i) {
            const BlockWeights& bw = blocks_[i];

            if (i > 0) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_norm_f16_];
                [enc setBuffer:(id<MTLBuffer>)b_hid_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)bw.norm1_w.buffer offset:bw.norm1_w.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)bw.norm1_b.buffer offset:bw.norm1_b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)b_norm_ offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }

            gemm_pso(pso_gemm_, bw.qkv_w, bw.qkv_b, b_norm_, b_qkv_, static_cast<uint32_t>(N),
                     static_cast<uint32_t>(3 * hidden_size_), static_cast<uint32_t>(hidden_size_), false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qkv_rope_];
            [enc setBuffer:(id<MTLBuffer>)b_qkv_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)b_freqs_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)b_q_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)b_k_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)b_v_ offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_flash_attn_];
            [enc setBuffer:(id<MTLBuffer>)b_q_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)b_k_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)b_v_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)b_aout_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), num_heads_, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            gemm_pso(pso_gemm_, bw.proj_w, bw.proj_b, b_aout_, b_hid_, static_cast<uint32_t>(N),
                     static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(hidden_size_), true);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_norm_f16_];
            [enc setBuffer:(id<MTLBuffer>)b_hid_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)bw.norm2_w.buffer offset:bw.norm2_w.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)bw.norm2_b.buffer offset:bw.norm2_b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)b_norm_ offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            gemm_pso(pso_gemm_gelu_tanh_, bw.fc1_w, bw.fc1_b, b_norm_, b_aout_, static_cast<uint32_t>(N),
                     static_cast<uint32_t>(intermediate_size_), static_cast<uint32_t>(hidden_size_), false);
            barrier();

            gemm_pso(pso_gemm_, bw.fc2_w, bw.fc2_b, b_aout_, b_hid_, static_cast<uint32_t>(N),
                     static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), true);
            barrier();
        }

        // 3. PatchMerger: LayerNorm(1152) -> reshape [N/4, 4608] -> Fused fc1+GELU(exact) -> fc2 [N/4, 5120]
        {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_norm_f16_];
            [enc setBuffer:(id<MTLBuffer>)b_hid_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)merger_norm_w_.buffer offset:merger_norm_w_.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)merger_norm_b_.buffer offset:merger_norm_b_.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)b_norm_ offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            uint32_t m_dim = static_cast<uint32_t>(hidden_size_ * ms * ms); // 4608
            gemm_pso(pso_gemm_gelu_exact_, merger_fc1_w_, merger_fc1_b_, b_norm_, b_aout_,
                     static_cast<uint32_t>(N_merged), m_dim, m_dim, false);
            barrier();

            gemm_pso(pso_gemm_, merger_fc2_w_, merger_fc2_b_, b_aout_, b_out_, static_cast<uint32_t>(N_merged),
                     static_cast<uint32_t>(out_hidden_size_), m_dim, false);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "Vision Tower");
        std::memcpy(emb_vec->data(), [(id<MTLBuffer>)b_out_ contents], out_bytes);
    }
    result.embeddings_shared = std::move(emb_vec);

    return result;
}

} // namespace mi
