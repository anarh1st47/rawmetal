#include "ane_builder.hpp"
#include "ane_mlp.hpp"
#include "gguf_loader.hpp"
#include "json.hpp"
#include "ollama_loader.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace fs = std::filesystem;

namespace mi {

namespace {

// ---------------------------------------------------------------------------
// Minimal CoreML MIL BlobStorage v2 writer (weights/weight.bin), reusable across layers
// ---------------------------------------------------------------------------
class BlobWriter {
public:
    static constexpr uint32_t kDTypeFP16  = 1u;
    static constexpr uint32_t kDTypeInt4  = 8u;
    static constexpr uint32_t kDTypeUInt4 = 11u;

    BlobWriter() { reset(); }

    void reserve(size_t bytes) { buf_.reserve(bytes); }

    void reset() {
        buf_.resize(64u);
        std::memset(buf_.data(), 0, 64u);
        count_ = 0;
    }

    uint64_t add_blob(uint32_t mil_dtype, const void* data, size_t nbytes) {
        align64();
        uint64_t meta_off = buf_.size();
        uint64_t data_off = meta_off + 64u;
        buf_.resize(meta_off + 64u);
        std::memset(buf_.data() + meta_off, 0, 64u);

        uint32_t sentinel = 0xDEADBEEFu;
        uint64_t sz64 = static_cast<uint64_t>(nbytes);
        std::memcpy(buf_.data() + meta_off + 0,  &sentinel, 4);
        std::memcpy(buf_.data() + meta_off + 4,  &mil_dtype, 4);
        std::memcpy(buf_.data() + meta_off + 8,  &sz64, 8);
        std::memcpy(buf_.data() + meta_off + 16, &data_off, 8);

        if (nbytes > 0) {
            size_t old_sz = buf_.size();
            buf_.resize(old_sz + nbytes);
            std::memcpy(buf_.data() + old_sz, data, nbytes);
        }
        align64();
        ++count_;
        return meta_off;
    }

    bool write_to(const std::string& path) {
        uint32_t ver = 2u;
        std::memcpy(buf_.data() + 0, &count_, 4);
        std::memcpy(buf_.data() + 4, &ver, 4);
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        const uint8_t* p = buf_.data();
        size_t rem = buf_.size();
        while (rem > 0) {
            ssize_t n = ::write(fd, p, rem);
            if (n < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                return false;
            }
            if (n == 0) { ::close(fd); return false; }
            p += static_cast<size_t>(n);
            rem -= static_cast<size_t>(n);
        }
        if (::fsync(fd) != 0) {
            ::close(fd);
            return false;
        }
        return ::close(fd) == 0;
    }

private:
    void align64() {
        size_t rem = buf_.size() & 63u;
        if (rem != 0u) {
            size_t pad = 64u - rem;
            size_t old_sz = buf_.size();
            buf_.resize(old_sz + pad);
            std::memset(buf_.data() + old_sz, 0, pad);
        }
    }
    std::vector<uint8_t> buf_;
    uint32_t count_ = 0;
};

bool write_bytes_fd(const std::string& path, const void* data, size_t nbytes) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t n = ::write(fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) { ::close(fd); return false; }
        p += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        return false;
    }
    return ::close(fd) == 0;
}

struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    std::atomic<bool>& stop_flag;
    bool stop_val = true;
    bool active = true;
    void dismiss() noexcept { active = false; }
    ~ThreadJoinGuard() {
        if (active) {
            stop_flag.store(stop_val, std::memory_order_relaxed);
        }
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

struct AdvisoryFileLock {
    int fd = -1;
    bool acquire(const std::string& lock_path) {
        fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd < 0) return false;
        while (::flock(fd, LOCK_EX) != 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            fd = -1;
            return false;
        }
        return true;
    }
    ~AdvisoryFileLock() {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
};

uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

bool is_safe_tag(const std::string& tag) {
    if (tag.empty() || tag.size() > 64u || tag == "." || tag == ".." ||
        tag.find("..") != std::string::npos) {
        return false;
    }
    for (unsigned char c : tag) {
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) return false;
    }
    return true;
}

std::atomic<uint64_t> g_tmp_seq{0};

void cleanup_stale_tmp_entries(const std::string& out_dir) {
    std::error_code ec;
    for (auto it = fs::directory_iterator(out_dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
        std::string name = it->path().filename().string();
        size_t pos = name.find(".tmp.");
        if (pos == std::string::npos) pos = name.find(".bak.");
        if (pos == std::string::npos) continue;
        size_t p_start = pos + 5u;
        if (p_start >= name.size() || !std::isdigit(static_cast<unsigned char>(name[p_start]))) continue;
        long long pid_ll = 0;
        size_t i = p_start;
        while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) {
            pid_ll = pid_ll * 10 + (name[i] - '0');
            if (pid_ll > 100000000LL) break;
            ++i;
        }
        if (pid_ll <= 0 || pid_ll == static_cast<long long>(::getpid())) continue;
        if (::kill(static_cast<pid_t>(pid_ll), 0) == -1 && errno == ESRCH) {
            std::error_code ec_rm;
            fs::remove_all(it->path(), ec_rm);
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal CoreML coremldata.bin writer (iOS18 / spec v9 MILProgram archive)
// ---------------------------------------------------------------------------
void pb_varint(std::vector<uint8_t>& out, uint64_t v) {
    while (v >= 0x80u) {
        out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<uint8_t>(v));
}

void pb_bytes_field(std::vector<uint8_t>& out, uint32_t field_num, const void* data, size_t len) {
    pb_varint(out, (static_cast<uint64_t>(field_num) << 3) | 2u);
    pb_varint(out, static_cast<uint64_t>(len));
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + len);
}

std::vector<uint8_t> pb_feature_fp16_dims(const std::string& name, const std::vector<int64_t>& dims) {
    std::vector<uint8_t> shape_packed;
    for (int64_t d : dims) {
        pb_varint(shape_packed, static_cast<uint64_t>(d));
    }

    std::vector<uint8_t> arr;
    pb_bytes_field(arr, 1u, shape_packed.data(), shape_packed.size());
    pb_varint(arr, (2u << 3) | 0u);
    pb_varint(arr, 65552u); // ArrayDataType::FLOAT16

    std::vector<uint8_t> ftype;
    pb_bytes_field(ftype, 5u, arr.data(), arr.size());

    std::vector<uint8_t> fdesc;
    pb_bytes_field(fdesc, 1u, name.data(), name.size());
    pb_bytes_field(fdesc, 3u, ftype.data(), ftype.size());
    return fdesc;
}

std::vector<uint8_t> make_coremldata_bin(int rows, int pw, int hid, bool conv4d = false) {
    std::vector<uint8_t> proto;
    auto in_fd = conv4d
        ? pb_feature_fp16_dims("x", {1, pw, 1, rows})
        : pb_feature_fp16_dims("x", {rows, pw});
    auto out_fd = conv4d
        ? pb_feature_fp16_dims("down_proj", {1, hid, 1, rows})
        : pb_feature_fp16_dims("down_proj", {rows, hid});
    pb_bytes_field(proto, 1u, in_fd.data(), in_fd.size());
    pb_bytes_field(proto, 10u, out_fd.data(), out_fd.size());

    std::vector<uint8_t> buf;
    buf.reserve(83u + proto.size() + 16u);
    auto push_u32 = [&](uint32_t v) {
        uint8_t b[4]; std::memcpy(b, &v, 4); buf.insert(buf.end(), b, b + 4);
    };
    auto push_u64 = [&](uint64_t v) {
        uint8_t b[8]; std::memcpy(b, &v, 8); buf.insert(buf.end(), b, b + 8);
    };
    auto push_zeros = [&](size_t n) { buf.insert(buf.end(), n, 0u); };

    push_u32(502u);
    push_u32(9u);
    push_zeros(20u);
    push_u64(7u);
    const char* gen = "generic";
    buf.insert(buf.end(), gen, gen + 7);
    push_u32(9u);
    push_zeros(28u);
    push_u64(proto.size());
    buf.insert(buf.end(), proto.begin(), proto.end());
    push_u32(502u);
    push_zeros(12u);
    return buf;
}

bool write_npy_f16(const std::string& path, const std::vector<uint16_t>& vals) {
    std::string dict = "{'descr': '<f2', 'fortran_order': False, 'shape': (" +
                       std::to_string(vals.size()) + ",), }";
    size_t total_hdr = 10u + dict.size() + 1u;
    size_t pad = (64u - (total_hdr & 63u)) & 63u;
    dict.append(pad, ' ');
    dict.push_back('\n');

    std::vector<uint8_t> out;
    out.reserve(10u + dict.size() + vals.size() * 2u);
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00'};
    uint16_t hlen = static_cast<uint16_t>(dict.size());
    out.insert(out.end(), magic, magic + 8);
    out.push_back(static_cast<uint8_t>(hlen & 0xFFu));
    out.push_back(static_cast<uint8_t>((hlen >> 8) & 0xFFu));
    out.insert(out.end(), dict.begin(), dict.end());
    const uint8_t* vp = reinterpret_cast<const uint8_t*>(vals.data());
    out.insert(out.end(), vp, vp + vals.size() * 2u);
    return write_bytes_fd(path, out.data(), out.size());
}

// ---------------------------------------------------------------------------
// Shared read-only CPU-only mmap safetensors shard pool (zero Metal GPU wiring!)
// ---------------------------------------------------------------------------
struct RawTensorMeta {
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    size_t data_off = 0;
    size_t nbytes = 0;
    bool is_gguf = false;
    uint32_t ggml_type = 0;
};

static std::string map_qwen4exp_shexp_key(const std::string& gguf_name) {
    if (gguf_name.rfind("blk.", 0) != 0) return "";
    size_t dot = gguf_name.find('.', 4);
    if (dot == std::string::npos) return "";
    std::string lstr = gguf_name.substr(4, dot - 4);
    std::string suf = gguf_name.substr(dot + 1);
    if (suf == "ffn_gate_shexp.weight") return "model.layers." + lstr + ".mlp.gate_proj.weight";
    if (suf == "ffn_up_shexp.weight")   return "model.layers." + lstr + ".mlp.up_proj.weight";
    if (suf == "ffn_down_shexp.weight") return "model.layers." + lstr + ".mlp.down_proj.weight";
    return "";
}

struct RawShard {
    std::string path;
    void* ptr = nullptr;
    size_t size = 0;
    std::unordered_map<std::string, RawTensorMeta> metas;

    RawShard() = default;
    ~RawShard() { close(); }
    RawShard(const RawShard&) = delete;
    RawShard& operator=(const RawShard&) = delete;
    void close() {
        if (ptr && ptr != MAP_FAILED) {
            munmap(ptr, size);
            ptr = nullptr;
            size = 0;
        }
        metas.clear();
        path.clear();
    }
    bool open_file(const std::string& p) {
        if (path == p && ptr) return true;
        close();
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) { ::close(fd); return false; }
        size_t fsz = static_cast<size_t>(st.st_size);
        void* m = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        madvise(m, fsz, MADV_SEQUENTIAL);
        const uint8_t* base = reinterpret_cast<const uint8_t*>(m);
        uint64_t hlen = 0;
        std::memcpy(&hlen, base, 8);
        if (fsz < 8u || hlen > fsz - 8u) { munmap(m, fsz); return false; }
        std::unordered_map<std::string, RawTensorMeta> parsed_metas;
        try {
            std::string_view hsv(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen));
            Json hdr = parse_json(hsv);
            size_t data_base = 8u + static_cast<size_t>(hlen);
            for (const auto& kv : hdr.as_object()) {
                if (kv.first == "__metadata__") continue;
                const Json& obj = kv.second;
                RawTensorMeta tm;
                tm.dtype = parse_dtype(obj["dtype"].as_string());
                for (const auto& s : obj["shape"].as_array()) {
                    int64_t dim = s.as_int();
                    if (dim < 0) { munmap(m, fsz); return false; }
                    tm.shape.push_back(dim);
                }
                const auto& offs = obj["data_offsets"].as_array();
                if (offs.size() != 2) { munmap(m, fsz); return false; }
                int64_t b0_i = offs[0].as_int();
                int64_t b1_i = offs[1].as_int();
                if (b0_i < 0 || b1_i < b0_i) { munmap(m, fsz); return false; }
                size_t b0 = static_cast<size_t>(b0_i);
                size_t b1 = static_cast<size_t>(b1_i);
                if (b1 > fsz - data_base) { munmap(m, fsz); return false; }
                tm.data_off = data_base + b0;
                tm.nbytes = b1 - b0;
                parsed_metas.emplace(kv.first, std::move(tm));
            }
        } catch (...) {
            munmap(m, fsz);
            return false;
        }
        metas = std::move(parsed_metas);
        path = p;
        ptr = m;
        size = fsz;
        return true;
    }
    bool open_gguf_shard(const std::string& p, const GgufModelMeta& gm, uint32_t shard_idx) {
        if (path == p && ptr) return true;
        close();
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 24) { ::close(fd); return false; }
        size_t fsz = static_cast<size_t>(st.st_size);
        void* m = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        madvise(m, fsz, MADV_SEQUENTIAL);
        std::unordered_map<std::string, RawTensorMeta> parsed_metas;
        const bool is_qwen4exp = (gm.arch == "qwen4exp");
        for (const auto& te : gm.tensors) {
            if (te.shard_idx != shard_idx) continue;
            if (is_qwen4exp) {
                std::string mapped = map_qwen4exp_shexp_key(te.gguf_name);
                if (mapped.empty() || te.dims.size() != 2) continue;
                RawTensorMeta tm;
                tm.is_gguf = true;
                tm.ggml_type = te.ggml_type;
                tm.shape = {static_cast<int64_t>(te.dims[0]), static_cast<int64_t>(te.dims[1])};
                tm.data_off = static_cast<size_t>(te.file_offset);
                tm.nbytes = static_cast<size_t>(te.nbytes);
                parsed_metas.emplace(std::move(mapped), std::move(tm));
                continue;
            }
            if (!te.quantize_to_q4 || te.is_moe_3d || te.dims.size() != 2) continue;
            RawTensorMeta tm;
            tm.is_gguf = true;
            tm.ggml_type = te.ggml_type;
            tm.shape = {static_cast<int64_t>(te.dims[0]), static_cast<int64_t>(te.dims[1])};
            tm.data_off = static_cast<size_t>(te.file_offset);
            tm.nbytes = static_cast<size_t>(te.nbytes);
            parsed_metas.emplace(te.canonical_name + ".weight", std::move(tm));
        }
        metas = std::move(parsed_metas);
        path = p;
        ptr = m;
        size = fsz;
        return true;
    }
};

struct ShardPool {
    std::unordered_map<std::string, std::unique_ptr<RawShard>> shards;

    bool load_gguf(const GgufModelMeta& gm) {
        const uint32_t max_si = (gm.arch == "qwen4exp") ? 1u : static_cast<uint32_t>(gm.shard_paths.size());
        for (uint32_t si = 0; si < max_si && si < static_cast<uint32_t>(gm.shard_paths.size()); ++si) {
            auto sh = std::make_unique<RawShard>();
            if (!sh->open_gguf_shard(gm.shard_paths[si], gm, si)) return false;
            shards.emplace("gguf#" + std::to_string(si), std::move(sh));
        }
        return !shards.empty();
    }

    bool load_needed(const std::string& model_dir,
                     const std::unordered_map<std::string, std::string>& wmap,
                     const std::string& pfx,
                     const std::vector<int>& layers) {
        std::unordered_set<std::string> files_set;
        static const char* kProjs[3] = { "gate_proj", "up_proj", "down_proj" };
        static const char* kSufs[3]  = { ".weight", ".scales", ".biases" };
        for (int L : layers) {
            std::string pre = pfx + "layers." + std::to_string(L) + ".mlp.";
            for (const char* pr : kProjs) {
                for (const char* sf : kSufs) {
                    auto it = wmap.find(pre + pr + sf);
                    if (it != wmap.end()) files_set.insert(it->second);
                }
            }
        }
        std::vector<std::string> files(files_set.begin(), files_set.end());
        if (files.empty()) return false;

        std::error_code ec_base;
        fs::path base_canon = fs::weakly_canonical(fs::path(model_dir), ec_base);
        if (ec_base) return false;
        std::vector<std::string> safe_paths(files.size());
        for (size_t i = 0; i < files.size(); ++i) {
            const std::string& rel = files[i];
            if (rel.empty() || rel.front() == '/' || rel.back() == '/' ||
                rel.find('\\') != std::string::npos || rel.find('\0') != std::string::npos) {
                return false;
            }
            fs::path rel_p(rel);
            if (rel_p.is_absolute()) return false;
            for (const auto& part : rel_p) {
                if (part == "..") return false;
            }
            // Keep lexical confinement without dereferencing the leaf shard file so
            // HuggingFace Hub snapshot symlinks (snapshots/<rev>/*.safetensors -> ../../blobs/<sha>)
            // continue to load cleanly.
            fs::path cand = (base_canon / rel_p).lexically_normal();
            fs::path rel_chk = cand.lexically_relative(base_canon);
            if (rel_chk.empty() || rel_chk == "." || *rel_chk.begin() == ".." ||
                cand.filename().empty() || cand.filename() == ".") {
                return false;
            }
            safe_paths[i] = cand.string();
        }

        std::vector<std::unique_ptr<RawShard>> opened(files.size());
        std::atomic<size_t> next_i{0};
        std::atomic<bool> ok{true};
        int n_thr = std::min<int>(4, static_cast<int>(files.size()));
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(n_thr));
        {
            ThreadJoinGuard join_guard{ths, ok, false};
            for (int ti = 0; ti < n_thr; ++ti) {
                ths.emplace_back([&]() {
                    try {
                        while (ok.load(std::memory_order_relaxed)) {
                            size_t i = next_i.fetch_add(1);
                            if (i >= files.size()) break;
                            auto sh = std::make_unique<RawShard>();
                            if (!sh->open_file(safe_paths[i])) {
                                ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                            opened[i] = std::move(sh);
                        }
                    } catch (...) {
                        ok.store(false, std::memory_order_relaxed);
                    }
                });
            }
            for (auto& th : ths) th.join();
            ths.clear();
            join_guard.dismiss();
        }
        if (!ok.load()) return false;
        for (size_t i = 0; i < files.size(); ++i) {
            shards.emplace(files[i], std::move(opened[i]));
        }
        return true;
    }

    const RawShard* get(const std::string& fname) const {
        auto it = shards.find(fname);
        return (it == shards.end()) ? nullptr : it->second.get();
    }
};

inline float read_scalar(const uint8_t* p, DType dt, size_t idx) {
    if (dt == DType::F16) {
        __fp16 h;
        std::memcpy(&h, p + idx * 2u, 2);
        return static_cast<float>(h);
    } else if (dt == DType::BF16) {
        uint16_t raw = 0;
        std::memcpy(&raw, p + idx * 2u, 2);
        uint32_t u = static_cast<uint32_t>(raw) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    } else {
        float f = 0.0f;
        std::memcpy(&f, p + idx * 4u, 4);
        return f;
    }
}

inline uint16_t f32_to_f16_bits(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

inline float sanitize_scale_f32(float v) {
    if (std::isnan(v) || v < 1e-6f) return 1e-6f;
    if (v > 65504.0f) return 65504.0f;
    return v;
}

inline uint16_t scale_to_f16_bits(float v) {
    return f32_to_f16_bits(sanitize_scale_f32(v));
}

inline float f16_bits_to_scale(uint16_t bits) {
    return sanitize_scale_f32(f16_bits_to_f32(bits));
}

// Lightweight direct pointer descriptor to a safetensors weight matrix (ZERO FP32 matrix allocation!)
struct RawWeightRef {
    bool is_q4 = false;
    bool is_nvfp4 = false;
    bool is_gguf = false;
    uint32_t ggml_type = 0;
    float global_scale = 1.0f;
    DType w_dtype = DType::UNKNOWN;
    DType s_dtype = DType::UNKNOWN;
    DType b_dtype = DType::UNKNOWN;
    const uint8_t* w_ptr = nullptr;
    const uint8_t* s_ptr = nullptr;
    const uint8_t* b_ptr = nullptr;
    uint32_t O = 0;
    uint32_t K = 0;
    uint32_t groups_per_row = 0;
    uint32_t gsize = 0;
    uint32_t bytes_per_row = 0;
};

bool resolve_weight_ref(const ShardPool& pool,
                        const std::unordered_map<std::string, std::string>& wmap,
                        const std::string& key_prefix,
                        uint32_t exp_O, uint32_t exp_K,
                        RawWeightRef& out) {
    out = RawWeightRef{};
    auto wit = wmap.find(key_prefix + ".weight");
    if (wit == wmap.end()) return false;
    const RawShard* wsh = pool.get(wit->second);
    if (!wsh) return false;
    auto wmit = wsh->metas.find(key_prefix + ".weight");
    if (wmit == wsh->metas.end()) return false;
    const RawTensorMeta& wm = wmit->second;
    if (wm.shape.size() != 2 || wm.shape[0] != static_cast<int64_t>(exp_O)) return false;

    out.O = exp_O;
    out.K = exp_K;
    out.w_dtype = wm.dtype;
    out.w_ptr = reinterpret_cast<const uint8_t*>(wsh->ptr) + wm.data_off;

    if (wm.is_gguf) {
        if (wm.shape[1] != static_cast<int64_t>(exp_K)) return false;
        out.is_gguf = true;
        out.ggml_type = wm.ggml_type;
        out.bytes_per_row = static_cast<uint32_t>(ggml_row_bytes(wm.ggml_type, exp_K));
        return wm.nbytes >= static_cast<size_t>(exp_O) * out.bytes_per_row;
    }

    auto is_float_dtype = [](DType dt) {
        return dt == DType::F16 || dt == DType::BF16 || dt == DType::F32;
    };

    if (wm.dtype == DType::U32) {
        // Strictly validate 4-bit U32 packing (8 nibbles per uint32 => shape[1] == exp_K / 8)
        if ((exp_K % 8u) != 0u || wm.shape[1] != static_cast<int64_t>(exp_K / 8u)) return false;
        const size_t exp_w_bytes = static_cast<size_t>(exp_O) * (exp_K >> 1);
        if (wm.nbytes != exp_w_bytes) return false;

        auto sit = wmap.find(key_prefix + ".scales");
        auto bit = wmap.find(key_prefix + ".biases");
        if (sit != wmap.end() && bit != wmap.end()) {
            const RawShard* ssh = pool.get(sit->second);
            const RawShard* bsh = pool.get(bit->second);
            if (!ssh || !bsh) return false;
            auto smit = ssh->metas.find(key_prefix + ".scales");
            auto bmit = bsh->metas.find(key_prefix + ".biases");
            if (smit == ssh->metas.end() || bmit == bsh->metas.end()) return false;
            const RawTensorMeta& sm = smit->second;
            const RawTensorMeta& bm = bmit->second;
            if (sm.shape.size() != 2 || sm.shape[0] != static_cast<int64_t>(exp_O) ||
                sm.shape[1] <= 0 || sm.shape[1] > static_cast<int64_t>(exp_K)) return false;
            if (bm.shape != sm.shape) return false;
            if (!is_float_dtype(sm.dtype) || !is_float_dtype(bm.dtype)) return false;

            out.is_q4 = true;
            out.s_dtype = sm.dtype;
            out.b_dtype = bm.dtype;
            out.s_ptr = reinterpret_cast<const uint8_t*>(ssh->ptr) + sm.data_off;
            out.b_ptr = reinterpret_cast<const uint8_t*>(bsh->ptr) + bm.data_off;
            out.groups_per_row = static_cast<uint32_t>(sm.shape[1]);
            out.gsize = exp_K / out.groups_per_row;
            out.bytes_per_row = exp_K >> 1;
            const size_t n_groups = static_cast<size_t>(exp_O) * out.groups_per_row;
            if (sm.nbytes < n_groups * dtype_size(sm.dtype)) return false;
            if (bm.nbytes < n_groups * dtype_size(bm.dtype)) return false;
            return (out.gsize > 0 && (out.gsize & 1u) == 0u && out.groups_per_row * out.gsize == exp_K);
        }

        // Ollama NVFP4 format: <key>.weight (U32), <key>.weight.scale (U8/F8_E4M3, g=16), <key>.weight.global_scale (F32)
        auto nvs_it = wsh->metas.find(key_prefix + ".weight.scale");
        auto nvg_it = wsh->metas.find(key_prefix + ".weight.global_scale");
        if (nvs_it != wsh->metas.end() && nvg_it != wsh->metas.end()) {
            const RawTensorMeta& sm = nvs_it->second;
            const RawTensorMeta& gm = nvg_it->second;
            if ((sm.dtype != DType::U8 && sm.dtype != DType::F8_E4M3) ||
                gm.dtype != DType::F32 || gm.nbytes != 4u) return false;
            if ((exp_K % 16u) != 0u || sm.shape.size() != 2 ||
                sm.shape[0] != static_cast<int64_t>(exp_O) ||
                sm.shape[1] != static_cast<int64_t>(exp_K / 16u)) return false;
            const size_t n_groups = static_cast<size_t>(exp_O) * (exp_K / 16u);
            if (sm.nbytes < n_groups) return false;

            out.is_nvfp4 = true;
            out.s_dtype = sm.dtype;
            out.s_ptr = reinterpret_cast<const uint8_t*>(wsh->ptr) + sm.data_off;
            std::memcpy(&out.global_scale, reinterpret_cast<const uint8_t*>(wsh->ptr) + gm.data_off, sizeof(float));
            out.groups_per_row = exp_K / 16u;
            out.gsize = 16u;
            out.bytes_per_row = exp_K >> 1;
            return true;
        }
        return false;
    }
    if (!is_float_dtype(wm.dtype)) return false;
    if (wm.shape[1] != static_cast<int64_t>(exp_K)) return false;
    return wm.nbytes == static_cast<size_t>(exp_O) * exp_K * dtype_size(wm.dtype);
}

// Reusable tiny per-worker L1-resident scratch buffers (20 KB row_f32 + 10 KB row_f16 vs old 1.07 GB!)
struct WorkerScratch {
    std::vector<float> row_f32;
    std::vector<__fp16> row_f16;
    std::vector<float> aw1, s1, aw2, s2, tmp_med;
    std::vector<uint16_t> inv1_f16;
    std::vector<uint8_t> d_i4, o_i4;
    std::vector<uint16_t> s_f16;
    std::vector<uint16_t> z_sub, z_hid;
    std::vector<float> lm_samples;
    std::vector<double> lm_pref, lm_pref2;
    BlobWriter bw;
};

// Pass 1 (zero FP32 matrix writes!): stream 4-bit safetensors directly into L1-resident aw[K] via pure NEON 32-wt unpack!
void accumulate_col_amax(const RawWeightRef& w, float* aw) {
    if (w.is_gguf) {
        std::vector<float> tmp(w.K);
        for (uint32_t r = 0; r < w.O; ++r) {
            const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
            gguf_dequantize_row_to_f32(w.ggml_type, wr, tmp.data(), w.K);
            for (uint32_t k = 0; k < w.K; ++k) {
                const float a = std::fabs(tmp[k]);
                if (a > aw[k]) aw[k] = a;
            }
        }
        return;
    }
    if (w.is_nvfp4) {
        const float* e4m3 = nvfp4_e4m3_lut();
        const float* e2m1 = nvfp4_e2m1_lut();
        const float gs = w.global_scale;
        for (uint32_t r = 0; r < w.O; ++r) {
            const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
            const uint8_t* sr = w.s_ptr + static_cast<size_t>(r) * w.groups_per_row;
            for (uint32_t g = 0; g < w.groups_per_row; ++g) {
                const float sc = std::fabs(e4m3[sr[g]] * gs);
                const uint8_t* gb = wr + static_cast<size_t>(g) * 8u;
                float* ag = aw + static_cast<size_t>(g) * 16u;
                for (uint32_t bi = 0; bi < 8u; ++bi) {
                    const uint8_t b = gb[bi];
                    const float a0 = std::fabs(e2m1[b & 0x0Fu]) * sc;
                    const float a1 = std::fabs(e2m1[b >> 4]) * sc;
                    if (a0 > ag[bi * 2u + 0u]) ag[bi * 2u + 0u] = a0;
                    if (a1 > ag[bi * 2u + 1u]) ag[bi * 2u + 1u] = a1;
                }
            }
        }
        return;
    }
    if (w.is_q4 && (w.gsize & 31u) == 0u) {
#if defined(__aarch64__) || defined(__ARM_NEON)
        const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
        const uint32_t bytes_per_g = w.gsize >> 1;
        for (uint32_t r = 0; r < w.O; ++r) {
            const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
            const size_t s_row = static_cast<size_t>(r) * w.groups_per_row;
            for (uint32_t g = 0; g < w.groups_per_row; ++g) {
                float sc = read_scalar(w.s_ptr, w.s_dtype, s_row + g);
                float bi = read_scalar(w.b_ptr, w.b_dtype, s_row + g);
                float32x4_t vsc = vdupq_n_f32(sc);
                float32x4_t vbi = vdupq_n_f32(bi);
                const uint8_t* gb = wr + static_cast<size_t>(g) * bytes_per_g;
                float* ag = aw + static_cast<size_t>(g) * w.gsize;
                for (uint32_t off = 0; off < w.gsize; off += 32u) {
                    uint8x16_t raw = vld1q_u8(gb + (off >> 1));
                    uint8x16_t lo_n = vandq_u8(raw, v0f);
                    uint8x16_t hi_n = vshrq_n_u8(raw, 4);
                    uint8x16_t n0_15  = vzip1q_u8(lo_n, hi_n);
                    uint8x16_t n16_31 = vzip2q_u8(lo_n, hi_n);

                    uint16x8_t u0 = vmovl_u8(vget_low_u8(n0_15));
                    uint16x8_t u1 = vmovl_u8(vget_high_u8(n0_15));
                    uint16x8_t u2 = vmovl_u8(vget_low_u8(n16_31));
                    uint16x8_t u3 = vmovl_u8(vget_high_u8(n16_31));

                    float32x4_t f0 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u0))),  vsc);
                    float32x4_t f1 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u0))), vsc);
                    float32x4_t f2 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u1))),  vsc);
                    float32x4_t f3 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u1))), vsc);
                    float32x4_t f4 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u2))),  vsc);
                    float32x4_t f5 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u2))), vsc);
                    float32x4_t f6 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u3))),  vsc);
                    float32x4_t f7 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u3))), vsc);

                    float* a = ag + off;
                    vst1q_f32(a +  0u, vmaxq_f32(vld1q_f32(a +  0u), vabsq_f32(f0)));
                    vst1q_f32(a +  4u, vmaxq_f32(vld1q_f32(a +  4u), vabsq_f32(f1)));
                    vst1q_f32(a +  8u, vmaxq_f32(vld1q_f32(a +  8u), vabsq_f32(f2)));
                    vst1q_f32(a + 12u, vmaxq_f32(vld1q_f32(a + 12u), vabsq_f32(f3)));
                    vst1q_f32(a + 16u, vmaxq_f32(vld1q_f32(a + 16u), vabsq_f32(f4)));
                    vst1q_f32(a + 20u, vmaxq_f32(vld1q_f32(a + 20u), vabsq_f32(f5)));
                    vst1q_f32(a + 24u, vmaxq_f32(vld1q_f32(a + 24u), vabsq_f32(f6)));
                    vst1q_f32(a + 28u, vmaxq_f32(vld1q_f32(a + 28u), vabsq_f32(f7)));
                }
            }
        }
        return;
#endif
    }
    if (w.is_q4) {
        for (uint32_t r = 0; r < w.O; ++r) {
            const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
            const size_t s_row = static_cast<size_t>(r) * w.groups_per_row;
            for (uint32_t g = 0; g < w.groups_per_row; ++g) {
                float sc = read_scalar(w.s_ptr, w.s_dtype, s_row + g);
                float bi = read_scalar(w.b_ptr, w.b_dtype, s_row + g);
                uint32_t k0 = g * w.gsize;
                for (uint32_t j = 0; j < w.gsize; j += 2u) {
                    uint8_t b = wr[(k0 + j) >> 1];
                    float v0 = static_cast<float>(b & 0xFu) * sc + bi;
                    aw[k0 + j] = std::max(aw[k0 + j], std::fabs(v0));
                    if (j + 1u < w.gsize) {
                        float v1 = static_cast<float>(b >> 4) * sc + bi;
                        aw[k0 + j + 1u] = std::max(aw[k0 + j + 1u], std::fabs(v1));
                    }
                }
            }
        }
    } else {
        for (uint32_t r = 0; r < w.O; ++r) {
            size_t base = static_cast<size_t>(r) * w.K;
            for (uint32_t k = 0; k < w.K; ++k) {
                aw[k] = std::max(aw[k], std::fabs(read_scalar(w.w_ptr, w.w_dtype, base + k)));
            }
        }
    }
}

// Pass 2: dequantize row `r` slice `[col0 .. col0+K)` into L1-resident `dst[K]`, fused with SmoothQuant scaling + min/max/mean/rms!
inline void dequant_row_slice_scaled(const RawWeightRef& w, uint32_t r, uint32_t col0, uint32_t K,
                                     const float* col_scale, float row_scale,
                                     float* dst, float& out_min, float& out_max,
                                     float& out_mean, float& out_rms) {
    if (K == 0u) {
        out_min = out_max = out_mean = out_rms = 0.0f;
        return;
    }
    if (w.is_gguf) {
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
        thread_local std::vector<float> full_row;
        if (full_row.size() < w.K) full_row.resize(w.K);
        gguf_dequantize_row_to_f32(w.ggml_type, wr, full_row.data(), w.K);
        float mn = 1e38f, mx = -1e38f;
        double sum = 0.0, sum_sq = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t ck = col0 + k;
            float v = full_row[ck] * row_scale;
            if (col_scale) v *= col_scale[ck];
            dst[k] = v;
            sum += static_cast<double>(v);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        out_min = mn;
        out_max = mx;
        out_mean = static_cast<float>(sum / static_cast<double>(K));
        out_rms  = static_cast<float>(std::sqrt(std::max(0.0, sum_sq / static_cast<double>(K))));
        return;
    }
    if (w.is_nvfp4) {
        const float* e4m3 = nvfp4_e4m3_lut();
        const float* e2m1 = nvfp4_e2m1_lut();
        const float gs = w.global_scale * row_scale;
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
        const uint8_t* sr = w.s_ptr + static_cast<size_t>(r) * w.groups_per_row;
        float mn = 1e38f, mx = -1e38f;
        double sum = 0.0, sum_sq = 0.0;
        if ((col0 % 16u) == 0u && (K % 16u) == 0u) {
            const uint32_t g0 = col0 / 16u;
            const uint32_t ng = K / 16u;
            for (uint32_t gi = 0; gi < ng; ++gi) {
                const float sc = e4m3[sr[g0 + gi]] * gs;
                const uint8_t* gb = wr + static_cast<size_t>(g0 + gi) * 8u;
                float* dg = dst + static_cast<size_t>(gi) * 16u;
                const float* cg = col_scale ? (col_scale + col0 + static_cast<size_t>(gi) * 16u) : nullptr;
                for (uint32_t bi = 0; bi < 8u; ++bi) {
                    const uint8_t b = gb[bi];
                    float v0 = e2m1[b & 0x0Fu] * sc;
                    float v1 = e2m1[b >> 4] * sc;
                    if (cg) { v0 *= cg[bi * 2u + 0u]; v1 *= cg[bi * 2u + 1u]; }
                    dg[bi * 2u + 0u] = v0;
                    dg[bi * 2u + 1u] = v1;
                    sum += static_cast<double>(v0) + static_cast<double>(v1);
                    sum_sq += static_cast<double>(v0) * static_cast<double>(v0) +
                              static_cast<double>(v1) * static_cast<double>(v1);
                    if (v0 < mn) mn = v0; if (v0 > mx) mx = v0;
                    if (v1 < mn) mn = v1; if (v1 > mx) mx = v1;
                }
            }
        } else {
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t ck = col0 + k;
                float sc = e4m3[sr[ck >> 4]] * gs;
                uint8_t b = wr[ck >> 1];
                uint32_t q = (ck & 1u) ? (b >> 4) : (b & 0xFu);
                float v = e2m1[q] * sc;
                if (col_scale) v *= col_scale[ck];
                dst[k] = v;
                sum += static_cast<double>(v);
                sum_sq += static_cast<double>(v) * static_cast<double>(v);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        out_min = mn;
        out_max = mx;
        out_mean = static_cast<float>(sum / static_cast<double>(K));
        out_rms  = static_cast<float>(std::sqrt(std::max(0.0, sum_sq / static_cast<double>(K))));
        return;
    }
    if (w.is_q4 && (col0 % w.gsize) == 0u && (K % w.gsize) == 0u && (w.gsize & 31u) == 0u) {
#if defined(__aarch64__) || defined(__ARM_NEON)
        const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
        const uint32_t g0 = col0 / w.gsize;
        const uint32_t ng = K / w.gsize;
        const uint32_t bytes_per_g = w.gsize >> 1;
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row + static_cast<size_t>(g0) * bytes_per_g;
        const size_t s_base = static_cast<size_t>(r) * w.groups_per_row + g0;
        const float* cs_base = col_scale ? (col_scale + col0) : nullptr;

        float32x4_t vmn = vdupq_n_f32(1e38f);
        float32x4_t vmx = vdupq_n_f32(-1e38f);
        float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
        float32x4_t vsq0  = vdupq_n_f32(0.0f), vsq1  = vdupq_n_f32(0.0f);

        for (uint32_t gi = 0; gi < ng; ++gi) {
            float sc = read_scalar(w.s_ptr, w.s_dtype, s_base + gi) * row_scale;
            float bi = read_scalar(w.b_ptr, w.b_dtype, s_base + gi) * row_scale;
            float32x4_t vsc = vdupq_n_f32(sc);
            float32x4_t vbi = vdupq_n_f32(bi);
            const uint8_t* gb = wr + static_cast<size_t>(gi) * bytes_per_g;
            float* dg = dst + static_cast<size_t>(gi) * w.gsize;
            const float* cg = cs_base ? (cs_base + static_cast<size_t>(gi) * w.gsize) : nullptr;

            for (uint32_t off = 0; off < w.gsize; off += 32u) {
                uint8x16_t raw = vld1q_u8(gb + (off >> 1));
                uint8x16_t lo_n = vandq_u8(raw, v0f);
                uint8x16_t hi_n = vshrq_n_u8(raw, 4);
                uint8x16_t n0_15  = vzip1q_u8(lo_n, hi_n);
                uint8x16_t n16_31 = vzip2q_u8(lo_n, hi_n);

                uint16x8_t u0 = vmovl_u8(vget_low_u8(n0_15));
                uint16x8_t u1 = vmovl_u8(vget_high_u8(n0_15));
                uint16x8_t u2 = vmovl_u8(vget_low_u8(n16_31));
                uint16x8_t u3 = vmovl_u8(vget_high_u8(n16_31));

                float32x4_t f0 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u0))),  vsc);
                float32x4_t f1 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u0))), vsc);
                float32x4_t f2 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u1))),  vsc);
                float32x4_t f3 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u1))), vsc);
                float32x4_t f4 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u2))),  vsc);
                float32x4_t f5 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u2))), vsc);
                float32x4_t f6 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u3))),  vsc);
                float32x4_t f7 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u3))), vsc);

                if (cg) {
                    const float* c = cg + off;
                    f0 = vmulq_f32(f0, vld1q_f32(c +  0u));
                    f1 = vmulq_f32(f1, vld1q_f32(c +  4u));
                    f2 = vmulq_f32(f2, vld1q_f32(c +  8u));
                    f3 = vmulq_f32(f3, vld1q_f32(c + 12u));
                    f4 = vmulq_f32(f4, vld1q_f32(c + 16u));
                    f5 = vmulq_f32(f5, vld1q_f32(c + 20u));
                    f6 = vmulq_f32(f6, vld1q_f32(c + 24u));
                    f7 = vmulq_f32(f7, vld1q_f32(c + 28u));
                }

                float* d = dg + off;
                vst1q_f32(d +  0u, f0); vst1q_f32(d +  4u, f1);
                vst1q_f32(d +  8u, f2); vst1q_f32(d + 12u, f3);
                vst1q_f32(d + 16u, f4); vst1q_f32(d + 20u, f5);
                vst1q_f32(d + 24u, f6); vst1q_f32(d + 28u, f7);

                vsum0 = vaddq_f32(vsum0, vaddq_f32(vaddq_f32(f0, f1), vaddq_f32(f2, f3)));
                vsum1 = vaddq_f32(vsum1, vaddq_f32(vaddq_f32(f4, f5), vaddq_f32(f6, f7)));
                vsq0  = vfmaq_f32(vsq0, f0, f0); vsq1 = vfmaq_f32(vsq1, f1, f1);
                vsq0  = vfmaq_f32(vsq0, f2, f2); vsq1 = vfmaq_f32(vsq1, f3, f3);
                vsq0  = vfmaq_f32(vsq0, f4, f4); vsq1 = vfmaq_f32(vsq1, f5, f5);
                vsq0  = vfmaq_f32(vsq0, f6, f6); vsq1 = vfmaq_f32(vsq1, f7, f7);

                float32x4_t mn01 = vminq_f32(vminq_f32(f0, f1), vminq_f32(f2, f3));
                float32x4_t mn23 = vminq_f32(vminq_f32(f4, f5), vminq_f32(f6, f7));
                float32x4_t mx01 = vmaxq_f32(vmaxq_f32(f0, f1), vmaxq_f32(f2, f3));
                float32x4_t mx23 = vmaxq_f32(vmaxq_f32(f4, f5), vmaxq_f32(f6, f7));
                vmn = vminq_f32(vmn, vminq_f32(mn01, mn23));
                vmx = vmaxq_f32(vmx, vmaxq_f32(mx01, mx23));
            }
        }
        out_min  = vminvq_f32(vmn);
        out_max  = vmaxvq_f32(vmx);
        const float inv_k = 1.0f / static_cast<float>(K);
        out_mean = vaddvq_f32(vaddq_f32(vsum0, vsum1)) * inv_k;
        out_rms  = std::sqrt(std::max(0.0f, vaddvq_f32(vaddq_f32(vsq0, vsq1)) * inv_k));
        return;
#endif
    }

    float mn = 1e38f, mx = -1e38f;
    double sum = 0.0, sum_sq = 0.0;
    if (w.is_q4) {
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
        const size_t s_row = static_cast<size_t>(r) * w.groups_per_row;
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t ck = col0 + k;
            uint32_t g = ck / w.gsize;
            float sc = read_scalar(w.s_ptr, w.s_dtype, s_row + g);
            float bi = read_scalar(w.b_ptr, w.b_dtype, s_row + g);
            uint8_t b = wr[ck >> 1];
            uint32_t q = (ck & 1u) ? (b >> 4) : (b & 0xFu);
            float v = (static_cast<float>(q) * sc + bi) * row_scale;
            if (col_scale) v *= col_scale[ck];
            dst[k] = v;
            sum += static_cast<double>(v);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    } else {
        size_t base = static_cast<size_t>(r) * w.K + col0;
        for (uint32_t k = 0; k < K; ++k) {
            float v = read_scalar(w.w_ptr, w.w_dtype, base + k) * row_scale;
            if (col_scale) v *= col_scale[col0 + k];
            dst[k] = v;
            sum += static_cast<double>(v);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    out_min = mn;
    out_max = mx;
    out_mean = static_cast<float>(sum / static_cast<double>(K));
    out_rms  = static_cast<float>(std::sqrt(std::max(0.0, sum_sq / static_cast<double>(K))));
}

// ---------------------------------------------------------------------------
// Pre-normalize row FP32 -> L1-resident FP16 in [-1.0, +1.0] (10 KB for K=5120)
// ---------------------------------------------------------------------------
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
inline void build_norm_f16(const float* wr, uint32_t K, float inv_amax, __fp16* dst) {
    float32x4_t vinv = vdupq_n_f32(inv_amax);
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float32x4_t w0 = vmulq_f32(vld1q_f32(wr + k), vinv);
        float32x4_t w1 = vmulq_f32(vld1q_f32(wr + k + 4u), vinv);
        float16x8_t h = vcvt_high_f16_f32(vcvt_f16_f32(w0), w1);
        vst1q_f16(dst + k, h);
    }
    for (; k < K; ++k) {
        dst[k] = static_cast<__fp16>(wr[k] * inv_amax);
    }
}

// Ultra-fast 8-wide FP16 + FMLAL (FP32 accum) 2-candidate coarse evaluator for hf4/lut4!
inline void eval_hf4_err_2p_f16(const __fp16* rn, uint32_t K,
                                float sc0, float ratio0, float zp0,
                                float sc1, float ratio1, float zp1,
                                float& e0, float& e1) {
    float16x8_t vr0 = vdupq_n_f16(static_cast<float16_t>(ratio0));
    float16x8_t vr1 = vdupq_n_f16(static_cast<float16_t>(ratio1));
    float16x8_t vlo0 = vdupq_n_f16(static_cast<float16_t>(-8.0f - zp0));
    float16x8_t vhi0 = vdupq_n_f16(static_cast<float16_t>( 7.0f - zp0));
    float16x8_t vlo1 = vdupq_n_f16(static_cast<float16_t>(-8.0f - zp1));
    float16x8_t vhi1 = vdupq_n_f16(static_cast<float16_t>( 7.0f - zp1));
    float32x4_t a0l = vdupq_n_f32(0.0f), a0h = vdupq_n_f32(0.0f);
    float32x4_t a1l = vdupq_n_f32(0.0f), a1h = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float16x8_t x = vld1q_f16(rn + k);
        float16x8_t wn0 = vmulq_f16(x, vr0);
        float16x8_t wn1 = vmulq_f16(x, vr1);
        float16x8_t q0 = vminq_f16(vmaxq_f16(vrndnq_f16(wn0), vlo0), vhi0);
        float16x8_t q1 = vminq_f16(vmaxq_f16(vrndnq_f16(wn1), vlo1), vhi1);
        float16x8_t d0 = vsubq_f16(wn0, q0);
        float16x8_t d1 = vsubq_f16(wn1, q1);
        a0l = vfmlalq_low_f16(a0l, d0, d0);
        a0h = vfmlalq_high_f16(a0h, d0, d0);
        a1l = vfmlalq_low_f16(a1l, d1, d1);
        a1h = vfmlalq_high_f16(a1h, d1, d1);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0l, a0h));
    float s1 = vaddvq_f32(vaddq_f32(a1l, a1h));
    for (; k < K; ++k) {
        float x = static_cast<float>(rn[k]);
        float wn0 = x * ratio0, wn1 = x * ratio1;
        float d0 = wn0 - std::clamp(std::nearbyintf(wn0), -8.0f - zp0, 7.0f - zp0);
        float d1 = wn1 - std::clamp(std::nearbyintf(wn1), -8.0f - zp1, 7.0f - zp1);
        s0 += d0 * d0;
        s1 += d1 * d1;
    }
    e0 = s0 * (sc0 * sc0);
    e1 = s1 * (sc1 * sc1);
}

// Ultra-fast 8-wide FP16 + FMLAL single-pass 3-zero-point evaluator!
inline void eval_hf4_err_3zp_f16(const __fp16* rn, uint32_t K, float sc, float ratio,
                                 float z0, float z1, float z2, float& e0, float& e1, float& e2) {
    float16x8_t vr = vdupq_n_f16(static_cast<float16_t>(ratio));
    float16x8_t vlo0 = vdupq_n_f16(static_cast<float16_t>(-8.0f - z0));
    float16x8_t vhi0 = vdupq_n_f16(static_cast<float16_t>( 7.0f - z0));
    float16x8_t vlo1 = vdupq_n_f16(static_cast<float16_t>(-8.0f - z1));
    float16x8_t vhi1 = vdupq_n_f16(static_cast<float16_t>( 7.0f - z1));
    float16x8_t vlo2 = vdupq_n_f16(static_cast<float16_t>(-8.0f - z2));
    float16x8_t vhi2 = vdupq_n_f16(static_cast<float16_t>( 7.0f - z2));
    float32x4_t a0l = vdupq_n_f32(0.0f), a0h = vdupq_n_f32(0.0f);
    float32x4_t a1l = vdupq_n_f32(0.0f), a1h = vdupq_n_f32(0.0f);
    float32x4_t a2l = vdupq_n_f32(0.0f), a2h = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float16x8_t wn = vmulq_f16(vld1q_f16(rn + k), vr);
        float16x8_t r = vrndnq_f16(wn);
        float16x8_t d0 = vsubq_f16(wn, vminq_f16(vmaxq_f16(r, vlo0), vhi0));
        float16x8_t d1 = vsubq_f16(wn, vminq_f16(vmaxq_f16(r, vlo1), vhi1));
        float16x8_t d2 = vsubq_f16(wn, vminq_f16(vmaxq_f16(r, vlo2), vhi2));
        a0l = vfmlalq_low_f16(a0l, d0, d0); a0h = vfmlalq_high_f16(a0h, d0, d0);
        a1l = vfmlalq_low_f16(a1l, d1, d1); a1h = vfmlalq_high_f16(a1h, d1, d1);
        a2l = vfmlalq_low_f16(a2l, d2, d2); a2h = vfmlalq_high_f16(a2h, d2, d2);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0l, a0h));
    float s1 = vaddvq_f32(vaddq_f32(a1l, a1h));
    float s2 = vaddvq_f32(vaddq_f32(a2l, a2h));
    for (; k < K; ++k) {
        float wn = static_cast<float>(rn[k]) * ratio;
        float r = std::nearbyintf(wn);
        float d0 = wn - std::clamp(r, -8.0f - z0, 7.0f - z0);
        float d1 = wn - std::clamp(r, -8.0f - z1, 7.0f - z1);
        float d2 = wn - std::clamp(r, -8.0f - z2, 7.0f - z2);
        s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2;
    }
    float sc2 = sc * sc;
    e0 = s0 * sc2;
    e1 = s1 * sc2;
    e2 = s2 * sc2;
}
#endif

// Exact FP32 NEON fallback (simplified algebra: q - zp = clamp(round(w * inv_sc), -8 - zp, 7 - zp) + vfmsq_f32!)
inline float eval_hf4_err_1zp_f32(const float* wr, uint32_t K, float sc, float inv_sc, float zp) {
    float qlo = -8.0f - zp;
    float qhi =  7.0f - zp;
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vsc = vdupq_n_f32(sc);
    float32x4_t vinv = vdupq_n_f32(inv_sc);
    float32x4_t vqlo = vdupq_n_f32(qlo);
    float32x4_t vqhi = vdupq_n_f32(qhi);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float32x4_t w0 = vld1q_f32(wr + k);
        float32x4_t w1 = vld1q_f32(wr + k + 4u);
        float32x4_t q0 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(w0, vinv)), vqlo), vqhi);
        float32x4_t q1 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(w1, vinv)), vqlo), vqhi);
        float32x4_t d0 = vfmsq_f32(w0, q0, vsc);
        float32x4_t d1 = vfmsq_f32(w1, q1, vsc);
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }
    float err = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; k < K; ++k) {
        float q = std::clamp(std::nearbyintf(wr[k] * inv_sc), qlo, qhi);
        float d = wr[k] - q * sc;
        err += d * d;
    }
    return err;
#else
    float err = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        float q = std::clamp(std::nearbyintf(wr[k] * inv_sc), qlo, qhi);
        float d = wr[k] - q * sc;
        err += d * d;
    }
    return err;
#endif
}

inline void eval_hf4_err_3zp_f32(const float* wr, uint32_t K, float sc, float inv_sc,
                                 float z0, float z1, float z2, float& e0, float& e1, float& e2) {
    float lo0 = -8.0f - z0, hi0 = 7.0f - z0;
    float lo1 = -8.0f - z1, hi1 = 7.0f - z1;
    float lo2 = -8.0f - z2, hi2 = 7.0f - z2;
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vsc = vdupq_n_f32(sc);
    float32x4_t vinv = vdupq_n_f32(inv_sc);
    float32x4_t vlo0 = vdupq_n_f32(lo0), vhi0 = vdupq_n_f32(hi0);
    float32x4_t vlo1 = vdupq_n_f32(lo1), vhi1 = vdupq_n_f32(hi1);
    float32x4_t vlo2 = vdupq_n_f32(lo2), vhi2 = vdupq_n_f32(hi2);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 4u <= K; k += 4u) {
        float32x4_t w = vld1q_f32(wr + k);
        float32x4_t r = vrndnq_f32(vmulq_f32(w, vinv));
        float32x4_t d0 = vfmsq_f32(w, vminq_f32(vmaxq_f32(r, vlo0), vhi0), vsc);
        float32x4_t d1 = vfmsq_f32(w, vminq_f32(vmaxq_f32(r, vlo1), vhi1), vsc);
        float32x4_t d2 = vfmsq_f32(w, vminq_f32(vmaxq_f32(r, vlo2), vhi2), vsc);
        a0 = vfmaq_f32(a0, d0, d0);
        a1 = vfmaq_f32(a1, d1, d1);
        a2 = vfmaq_f32(a2, d2, d2);
    }
    e0 = vaddvq_f32(a0); e1 = vaddvq_f32(a1); e2 = vaddvq_f32(a2);
    for (; k < K; ++k) {
        float r = std::nearbyintf(wr[k] * inv_sc);
        float d0 = wr[k] - std::clamp(r, lo0, hi0) * sc;
        float d1 = wr[k] - std::clamp(r, lo1, hi1) * sc;
        float d2 = wr[k] - std::clamp(r, lo2, hi2) * sc;
        e0 += d0 * d0; e1 += d1 * d1; e2 += d2 * d2;
    }
#else
    e0 = e1 = e2 = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        float r = std::nearbyintf(wr[k] * inv_sc);
        float d0 = wr[k] - std::clamp(r, lo0, hi0) * sc;
        float d1 = wr[k] - std::clamp(r, lo1, hi1) * sc;
        float d2 = wr[k] - std::clamp(r, lo2, hi2) * sc;
        e0 += d0 * d0; e1 += d1 * d1; e2 += d2 * d2;
    }
#endif
}

// Pure-NEON 16-weight -> 8-byte nibble packer (zero stack spills!)
inline void pack_int4_row_neon(const float* wr, uint32_t K, float inv_sc, float fzp, uint8_t* dst) {
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vinv = vdupq_n_f32(inv_sc);
    float32x4_t vzp = vdupq_n_f32(fzp);
    float32x4_t vlo = vdupq_n_f32(-8.0f), vhi = vdupq_n_f32(7.0f);
    uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        int32x4_t q0 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(wr + k +  0u), vinv)), vzp), vlo), vhi));
        int32x4_t q1 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(wr + k +  4u), vinv)), vzp), vlo), vhi));
        int32x4_t q2 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(wr + k +  8u), vinv)), vzp), vlo), vhi));
        int32x4_t q3 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(wr + k + 12u), vinv)), vzp), vlo), vhi));
        int16x8_t s01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
        int16x8_t s23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
        uint8x16_t nib = vandq_u8(vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(s01), vmovn_s16(s23))), v0f);
        uint8x8_t even = vuzp1_u8(vget_low_u8(nib), vget_high_u8(nib));
        uint8x8_t odd  = vuzp2_u8(vget_low_u8(nib), vget_high_u8(nib));
        vst1_u8(dst + (k >> 1), vorr_u8(even, vshl_n_u8(odd, 4)));
    }
    for (; k < K; k += 2u) {
        int q0 = static_cast<int>(std::clamp(std::nearbyintf(wr[k] * inv_sc) + fzp, -8.0f, 7.0f));
        int q1 = (k + 1u < K) ? static_cast<int>(std::clamp(std::nearbyintf(wr[k + 1u] * inv_sc) + fzp, -8.0f, 7.0f)) : 0;
        dst[k >> 1] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
#else
    for (uint32_t k = 0; k < K; k += 2u) {
        int q0 = static_cast<int>(std::clamp(std::nearbyintf(wr[k] * inv_sc) + fzp, -8.0f, 7.0f));
        int q1 = (k + 1u < K) ? static_cast<int>(std::clamp(std::nearbyintf(wr[k + 1u] * inv_sc) + fzp, -8.0f, 7.0f)) : 0;
        dst[k >> 1] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
#endif
}

// Stream-quantize [O, K] -> hf4 asymmetric int4 directly from RawWeightRef (L1-resident row buffer!)
// Enforces the int4 zp in [-8,7] zero-inclusion invariant (0 in [(-8-zp)*sc, (7-zp)*sc]) and uses
// outlier-invariant sigma-anchored + range-anchored MSE search with strict FP16 ratio/range guards.
void quantize_slice_hf4_asym(const RawWeightRef& wref, uint32_t row0, uint32_t O,
                             uint32_t col0, uint32_t K,
                             const float* col_scale, const float* inv_row_scale,
                             bool mse_clip, WorkerScratch& ws) {
    ws.d_i4.resize(static_cast<size_t>(O) * (K / 2u));
    ws.o_i4.assign((O + 1u) / 2u, 0u);
    ws.s_f16.resize(O);
    ws.row_f32.resize(K);
    ws.row_f16.resize(K);

    float* wr = ws.row_f32.data();
    __fp16* rn = ws.row_f16.data();
    (void)rn;

    for (uint32_t r = 0; r < O; ++r) {
        uint32_t gr = row0 + r;
        float rsc = inv_row_scale ? inv_row_scale[gr] : 1.0f;
        float wmin0 = 0.0f, wmax0 = 0.0f, wmean0 = 0.0f, wrms0 = 0.0f;
        dequant_row_slice_scaled(wref, gr, col0, K, col_scale, rsc, wr, wmin0, wmax0, wmean0, wrms0);

        // Enforce 0 in [lo_z, hi_z] as required by int4 offset zp in [-8, 7] -> q-zp in [-8-zp, 7-zp].
        const float lo_z = std::min(wmin0, 0.0f);
        const float hi_z = std::max(wmax0, 0.0f);
        const float span_z = hi_z - lo_z;
        const float amax0 = std::max(std::fabs(wmin0), std::fabs(wmax0));

        uint16_t best_sc_h = scale_to_f16_bits(span_z / 15.0f);
        float best_sc = f16_bits_to_scale(best_sc_h);
        int best_zp = static_cast<int>(std::clamp(std::nearbyintf(-lo_z / best_sc) - 8.0f, -8.0f, 7.0f));

        if (mse_clip && span_z > 1e-7f && wrms0 > 1e-7f) {
            float best_err = 1e38f;
            bool built_rn = false;
            auto ensure_rn = [&]() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (!built_rn && amax0 > 1e-6f) {
                    build_norm_f16(wr, K, 1.0f / amax0, rn);
                    built_rn = true;
                }
#else
                (void)built_rn;
#endif
            };

            auto eval_cand_3zp = [&](uint16_t sc_h, float sc, int zp_center) {
                int z_mid = std::clamp(zp_center, -7, 6);
                int z_cands[3] = { z_mid - 1, z_mid, z_mid + 1 };
                float errs[3];
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                const float ratio = amax0 / sc;
                if (amax0 > 1e-6f && ratio < 64.0f) {
                    ensure_rn();
                    eval_hf4_err_3zp_f16(rn, K, sc, ratio,
                                         static_cast<float>(z_cands[0]),
                                         static_cast<float>(z_cands[1]),
                                         static_cast<float>(z_cands[2]),
                                         errs[0], errs[1], errs[2]);
                } else
#endif
                {
                    eval_hf4_err_3zp_f32(wr, K, sc, 1.0f / sc,
                                         static_cast<float>(z_cands[0]),
                                         static_cast<float>(z_cands[1]),
                                         static_cast<float>(z_cands[2]),
                                         errs[0], errs[1], errs[2]);
                }
                for (int zi = 0; zi < 3; ++zi) {
                    if (errs[zi] < best_err) {
                        best_err = errs[zi];
                        best_sc_h = sc_h;
                        best_sc = sc;
                        best_zp = z_cands[zi];
                    }
                }
            };

            auto pick_zp_center = [&](float sc) -> int {
                if (wmin0 >= 0.0f) return -8;
                if (wmax0 <= 0.0f) return 7;
                // Midpoint of [-8 - zp, 7 - zp] is (-0.5 - zp); align to row mean (outlier-robust!)
                return static_cast<int>(std::clamp(std::nearbyintf(-0.5f - wmean0 / sc), -8.0f, 7.0f));
            };

            const float coarse_scales[8] = {
                wrms0 * 0.28f, wrms0 * 0.33f, wrms0 * 0.38f,
                wrms0 * 0.44f, wrms0 * 0.52f, wrms0 * 0.62f,
                (span_z * 0.80f) / 15.0f, span_z / 15.0f
            };
            uint16_t seen_sch[12] = {};
            int n_seen = 0;
            auto is_new_sch = [&](uint16_t h) -> bool {
                for (int s = 0; s < n_seen; ++s) if (seen_sch[s] == h) return false;
                if (n_seen < 12) seen_sch[n_seen++] = h;
                return true;
            };

            // Stage 1: outlier-invariant sigma-anchored + zero-anchored full-span candidates
            for (int ci = 0; ci < 8; ++ci) {
                uint16_t sc_h = scale_to_f16_bits(coarse_scales[ci]);
                if (!is_new_sch(sc_h)) continue;
                float sc = f16_bits_to_scale(sc_h);
                eval_cand_3zp(sc_h, sc, pick_zp_center(sc));
            }

            // Stage 2: fine scale refinement around best_sc + zp neighborhood around best_zp
            const float fine_scales[2] = { best_sc * 0.92f, best_sc * 1.08f };
            const int fine_zp_c = best_zp;
            for (int fi = 0; fi < 2; ++fi) {
                uint16_t sc_h = scale_to_f16_bits(fine_scales[fi]);
                if (!is_new_sch(sc_h)) continue;
                float sc = f16_bits_to_scale(sc_h);
                eval_cand_3zp(sc_h, sc, fine_zp_c);
            }
            // If Stage 1/2 winning zp hit an edge of its 3-zp window, check its adjacent zp once more
            if (best_zp != pick_zp_center(best_sc) && best_zp > -8 && best_zp < 7) {
                eval_cand_3zp(best_sc_h, best_sc, best_zp);
            }
        }

        ws.s_f16[r] = best_sc_h;
        uint8_t zp_nib = static_cast<uint8_t>(best_zp & 0xF);
        if ((r & 1u) == 0u) ws.o_i4[r >> 1] = zp_nib;
        else                ws.o_i4[r >> 1] |= static_cast<uint8_t>(zp_nib << 4);

        uint8_t* dst = ws.d_i4.data() + static_cast<size_t>(r) * (K / 2u);
        pack_int4_row_neon(wr, K, 1.0f / best_sc, static_cast<float>(best_zp), dst);
    }
}

// Stream-quantize [O, K] -> universal M1-M5 lut4 (two's-complement uint4 indices + fp16 per-channel scales)
void quantize_slice_lut4_sym(const RawWeightRef& wref, uint32_t row0, uint32_t O,
                             uint32_t col0, uint32_t K,
                             const float* col_scale, const float* inv_row_scale,
                             bool mse_clip, WorkerScratch& ws) {
    ws.d_i4.resize(static_cast<size_t>(O) * (K / 2u));
    ws.s_f16.resize(O);
    ws.row_f32.resize(K);
    ws.row_f16.resize(K);

    float* wr = ws.row_f32.data();
    __fp16* rn = ws.row_f16.data();
    (void)rn;

    for (uint32_t r = 0; r < O; ++r) {
        uint32_t gr = row0 + r;
        float rsc = inv_row_scale ? inv_row_scale[gr] : 1.0f;
        float wmin0 = 0.0f, wmax0 = 0.0f, wmean0 = 0.0f, wrms0 = 0.0f;
        dequant_row_slice_scaled(wref, gr, col0, K, col_scale, rsc, wr, wmin0, wmax0, wmean0, wrms0);
        const float amax0 = std::max(std::fabs(wmin0), std::fabs(wmax0));
        // Exact unclipped scale for signed int4 in [-8, 7] (avoids 6.7% positive clipping under --no-mse-clip!)
        const float unclipped_sc = std::max(-wmin0 / 8.0f, wmax0 / 7.0f);

        uint16_t best_sc_h = scale_to_f16_bits(unclipped_sc);
        float best_sc = f16_bits_to_scale(best_sc_h);

        if (mse_clip && amax0 > 1e-6f && wrms0 > 1e-7f) {
            float best_err = 1e38f;
            bool built_rn = false;
            auto ensure_rn = [&]() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (!built_rn) {
                    build_norm_f16(wr, K, 1.0f / amax0, rn);
                    built_rn = true;
                }
#else
                (void)built_rn;
#endif
            };

            const float coarse_scales[8] = {
                wrms0 * 0.28f, wrms0 * 0.33f, wrms0 * 0.38f,
                wrms0 * 0.44f, wrms0 * 0.52f, wrms0 * 0.62f,
                unclipped_sc * 0.80f, unclipped_sc
            };

            uint16_t seen_sch[12] = {};
            int n_seen = 0;
            auto is_new_sch = [&](uint16_t h) -> bool {
                for (int s = 0; s < n_seen; ++s) if (seen_sch[s] == h) return false;
                if (n_seen < 12) seen_sch[n_seen++] = h;
                return true;
            };

            auto eval_batch = [&](const float* cands, int n_cands) {
                uint16_t f16_h[8];
                float    f16_s[8];
                int n_f16 = 0;
                for (int i = 0; i < n_cands; ++i) {
                    uint16_t h = scale_to_f16_bits(cands[i]);
                    if (!is_new_sch(h)) continue;
                    float sc = f16_bits_to_scale(h);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                    if ((amax0 / sc) < 64.0f) {
                        f16_h[n_f16] = h;
                        f16_s[n_f16] = sc;
                        ++n_f16;
                        continue;
                    }
#endif
                    float err = eval_hf4_err_1zp_f32(wr, K, sc, 1.0f / sc, 0.0f);
                    if (err < best_err) { best_err = err; best_sc_h = h; best_sc = sc; }
                }
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (n_f16 > 0) {
                    ensure_rn();
                    int i = 0;
                    for (; i + 1 < n_f16; i += 2) {
                        float e0 = 0.0f, e1 = 0.0f;
                        eval_hf4_err_2p_f16(rn, K, f16_s[i], amax0 / f16_s[i], 0.0f,
                                            f16_s[i + 1], amax0 / f16_s[i + 1], 0.0f, e0, e1);
                        if (e0 < best_err) { best_err = e0; best_sc_h = f16_h[i];     best_sc = f16_s[i]; }
                        if (e1 < best_err) { best_err = e1; best_sc_h = f16_h[i + 1]; best_sc = f16_s[i + 1]; }
                    }
                    if (i < n_f16) {
                        float e0 = eval_hf4_err_1zp_f32(wr, K, f16_s[i], 1.0f / f16_s[i], 0.0f);
                        if (e0 < best_err) { best_err = e0; best_sc_h = f16_h[i]; best_sc = f16_s[i]; }
                    }
                }
#else
                (void)f16_h; (void)f16_s; (void)n_f16;
#endif
            };

            eval_batch(coarse_scales, 8);
            const float fine_scales[2] = { best_sc * 0.92f, best_sc * 1.08f };
            eval_batch(fine_scales, 2);
        }

        ws.s_f16[r] = best_sc_h;
        uint8_t* dst = ws.d_i4.data() + static_cast<size_t>(r) * (K / 2u);
        pack_int4_row_neon(wr, K, 1.0f / best_sc, 0.0f, dst);
    }
}

// ---------------------------------------------------------------------------
// Hardware-verified non-uniform 16-entry FP16 LUT (NF4 + Per-Linear Lloyd-Max)
// + 8-wide ARM64 NEON branchless binary-tree + vqtbl quantizer!
// ---------------------------------------------------------------------------
static constexpr float kNf4Raw[16] = {
    -1.0f, -0.6961928f, -0.52507305f, -0.39491749f,
    -0.28444138f, -0.18477343f, -0.09105004f, 0.0f,
     0.0795803f,  0.1609302f,  0.2461123f,  0.33791524f,
     0.44070983f, 0.562617f,   0.72295684f, 1.0f
};

struct Lut16Tables {
    uint16_t lut_f16[16];
    float    lut_f32[16];
    float    mid_f32[15];
    __fp16   mid_h[15];
    uint16_t lv2_f16[8]; // [mid[1], mid[5], mid[9], mid[13], 0, 0, 0, 0]
    uint16_t lv3_f16[8]; // [mid[0], mid[2], mid[4], mid[6], mid[8], mid[10], mid[12], mid[14]]
    float    cmax = 2.86f; // nominal sc / row_rms ratio

    Lut16Tables() { init_from_raw(kNf4Raw, 2.86f); }

    void init_from_raw(const float raw[16], float nominal_cmax) {
        cmax = std::clamp(nominal_cmax, 0.5f, 16.0f);
        for (int i = 0; i < 16; ++i) {
            float v = std::isfinite(raw[i]) ? std::clamp(raw[i], -1.0f, 1.0f) : 0.0f;
            if (std::fabs(v) < 1e-7f) v = 0.0f;
            uint16_t bits = f32_to_f16_bits(v);
            if (bits == 0x8000u) bits = 0x0000u; // canonicalize -0.0h -> +0.0h for bit-exact ANECompiler memcmp
            lut_f16[i] = bits;
            lut_f32[i] = f16_bits_to_f32(bits);
        }
        uint16_t mid_bits[15];
        for (int i = 0; i < 15; ++i) {
            mid_f32[i] = 0.5f * (lut_f32[i] + lut_f32[i + 1]);
            uint16_t mb = f32_to_f16_bits(mid_f32[i]);
            if (mb == 0x8000u) mb = 0x0000u;
            mid_bits[i] = mb;
            mid_h[i] = static_cast<__fp16>(f16_bits_to_f32(mb));
        }
        lv2_f16[0] = mid_bits[1];  lv2_f16[1] = mid_bits[5];
        lv2_f16[2] = mid_bits[9];  lv2_f16[3] = mid_bits[13];
        lv2_f16[4] = 0u; lv2_f16[5] = 0u; lv2_f16[6] = 0u; lv2_f16[7] = 0u;
        for (int i = 0; i < 8; ++i) lv3_f16[i] = mid_bits[i * 2];
    }
};

const Lut16Tables& nf4_tables() {
    static const Lut16Tables tbl;
    return tbl;
}

// Fast O(N log N + I*16 log N) prefix-sum sorted 1D Lloyd-Max 16-entry FP16 LUT fitter per linear!
// Strictly monotonic vs Dettmers NF4 (always evaluates NF4 baseline alongside NF4/SymQ/AsymQ Lloyd-Max).
// Zero runtime overhead: ane_share.mm & common.metal already load a separate 16-entry FP16 LUT per linear!
void fit_lloyd_max_lut16(const RawWeightRef& wref, uint32_t row0, uint32_t O,
                         uint32_t col0, uint32_t K,
                         const float* col_scale, const float* inv_row_scale,
                         WorkerScratch& ws, Lut16Tables& out_tbl) {
    out_tbl = nf4_tables();
    if (O == 0u || K == 0u) return;

    ws.row_f32.resize(K);
    float* wr = ws.row_f32.data();

    const uint32_t max_rows = std::min<uint32_t>(O, 64u);
    const uint32_t row_step = std::max<uint32_t>(1u, O / max_rows);
    const uint32_t col_step = std::max<uint32_t>(1u, K / 1024u);

    auto& samples = ws.lm_samples;
    samples.clear();
    samples.reserve(static_cast<size_t>(max_rows) * ((K + col_step - 1u) / col_step));

    for (uint32_t r = 0; r < O && samples.size() < 65536u; r += row_step) {
        uint32_t gr = row0 + r;
        float rsc = inv_row_scale ? inv_row_scale[gr] : 1.0f;
        float mn = 0.0f, mx = 0.0f, mean = 0.0f, rms = 0.0f;
        dequant_row_slice_scaled(wref, gr, col0, K, col_scale, rsc, wr, mn, mx, mean, rms);
        if (!std::isfinite(rms) || rms < 1e-7f) continue;
        const float inv_rms = 1.0f / rms;
        for (uint32_t k = 0; k < K; k += col_step) {
            float v = wr[k] * inv_rms;
            if (std::isfinite(v)) {
                samples.push_back(std::clamp(v, -16.0f, 16.0f));
            }
        }
    }

    const size_t N = samples.size();
    if (N < 256u) return;

    std::sort(samples.begin(), samples.end());
    auto& pref  = ws.lm_pref;
    auto& pref2 = ws.lm_pref2;
    pref.resize(N + 1u);
    pref2.resize(N + 1u);
    pref[0] = 0.0;
    pref2[0] = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double v = static_cast<double>(samples[i]);
        pref[i + 1u]  = pref[i]  + v;
        pref2[i + 1u] = pref2[i] + v * v;
    }

    auto run_lloyd_max = [&](float c[16], int n_iters) {
        for (int it = 0; it < n_iters; ++it) {
            std::sort(c, c + 16);
            size_t b[17];
            b[0] = 0u;
            b[16] = N;
            for (int j = 0; j < 15; ++j) {
                float thr = 0.5f * (c[j] + c[j + 1]);
                b[j + 1] = static_cast<size_t>(
                    std::lower_bound(samples.begin() + static_cast<std::ptrdiff_t>(b[j]), samples.end(), thr)
                    - samples.begin());
            }
            bool changed = false;
            for (int j = 0; j < 16; ++j) {
                size_t cnt = b[j + 1] - b[j];
                if (cnt > 0u) {
                    float nc = static_cast<float>((pref[b[j + 1]] - pref[b[j]]) / static_cast<double>(cnt));
                    if (std::fabs(nc - c[j]) > 1e-5f) changed = true;
                    c[j] = nc;
                }
            }
            if (!changed) break;
        }
    };

    double best_sse = std::numeric_limits<double>::infinity();
    float  best_norm[16];
    float  best_cmax = 2.86f;
    std::memcpy(best_norm, kNf4Raw, sizeof(best_norm));

    auto eval_candidate = [&](const float c_in[16]) {
        float c[16];
        std::memcpy(c, c_in, sizeof(c));
        std::sort(c, c + 16);
        float cmax = std::max(std::fabs(c[0]), std::fabs(c[15]));
        if (!std::isfinite(cmax) || cmax < 1e-4f) return;

        float lut[16];
        for (int j = 0; j < 16; ++j) {
            float u = std::clamp(c[j] / cmax, -1.0f, 1.0f);
            if (std::fabs(u) < 1e-7f) u = 0.0f;
            uint16_t hb = f32_to_f16_bits(u);
            if (hb == 0x8000u) hb = 0x0000u;
            lut[j] = f16_bits_to_f32(hb);
        }
        // Require strictly increasing FP16 LUT entries with safe midpoint separation
        for (int j = 0; j < 15; ++j) {
            if (!(lut[j + 1] > lut[j] + 1e-3f)) return;
        }
        float mids[15];
        for (int j = 0; j < 15; ++j) mids[j] = 0.5f * (lut[j] + lut[j + 1]);

        float sc = cmax;
        size_t b[17];
        b[0] = 0u;
        b[16] = N;
        for (int pass = 0; pass < 3; ++pass) {
            for (int j = 0; j < 15; ++j) {
                float thr = mids[j] * sc;
                b[j + 1] = static_cast<size_t>(
                    std::lower_bound(samples.begin() + static_cast<std::ptrdiff_t>(b[j]), samples.end(), thr)
                    - samples.begin());
            }
            if (pass < 2) {
                double num = 0.0, den = 0.0;
                for (int j = 0; j < 16; ++j) {
                    size_t cnt = b[j + 1] - b[j];
                    if (cnt == 0u) continue;
                    double lj = static_cast<double>(lut[j]);
                    num += lj * (pref[b[j + 1]] - pref[b[j]]);
                    den += lj * lj * static_cast<double>(cnt);
                }
                if (den > 1e-12 && num > 1e-12) {
                    sc = std::clamp(static_cast<float>(num / den), 0.5f, 16.0f);
                }
            }
        }
        double sse = 0.0;
        for (int j = 0; j < 16; ++j) {
            size_t cnt = b[j + 1] - b[j];
            if (cnt == 0u) continue;
            double sj  = pref[b[j + 1]]  - pref[b[j]];
            double s2j = pref2[b[j + 1]] - pref2[b[j]];
            double qv  = static_cast<double>(lut[j]) * static_cast<double>(sc);
            sse += s2j - 2.0 * qv * sj + qv * qv * static_cast<double>(cnt);
        }
        if (std::isfinite(sse) && sse < best_sse) {
            best_sse = sse;
            best_cmax = sc;
            std::memcpy(best_norm, lut, sizeof(best_norm));
        }
    };

    // Candidate 0: Uniterated Dettmers NF4 baseline (guarantees we never regress vs NF4!)
    float c0[16];
    for (int j = 0; j < 16; ++j) c0[j] = kNf4Raw[j] * 2.86f;
    eval_candidate(c0);

    // Candidate 1: Lloyd-Max initialized from NF4
    float c1[16];
    std::memcpy(c1, c0, sizeof(c1));
    run_lloyd_max(c1, 32);
    eval_candidate(c1);

    // Candidate 2: Lloyd-Max initialized from symmetric zero-free empirical quantiles
    float c2[16];
    for (int j = 0; j < 8; ++j) {
        size_t i_hi = ((static_cast<size_t>(16 + 2 * j + 1) * N) / 32u);
        size_t i_lo = ((static_cast<size_t>(16 - 2 * j - 1) * N) / 32u);
        i_hi = std::min(i_hi, N - 1u);
        i_lo = std::min(i_lo, N - 1u);
        float mag = 0.5f * (std::fabs(samples[i_hi]) + std::fabs(samples[i_lo]));
        c2[8 + j] =  mag;
        c2[7 - j] = -mag;
    }
    run_lloyd_max(c2, 32);
    eval_candidate(c2);

    // Candidate 3: Lloyd-Max initialized from unconstrained asymmetric empirical quantiles
    float c3[16];
    for (int j = 0; j < 16; ++j) {
        size_t idx = std::min(((static_cast<size_t>(2 * j + 1) * N) / 32u), N - 1u);
        c3[j] = samples[idx];
    }
    run_lloyd_max(c3, 32);
    eval_candidate(c3);

    out_tbl.init_from_raw(best_norm, best_cmax);
}

inline uint32_t nf4_nearest_scalar(float wn, const float* m) {
    uint32_t lo = 0u, hi = 15u;
    while (lo < hi) {
        uint32_t md = (lo + hi) >> 1;
        if (wn >= m[md]) lo = md + 1u;
        else hi = md;
    }
    return lo;
}

inline float eval_nf4_err_scalar(const float* wr, uint32_t K, float sc, float inv_sc, const Lut16Tables& tbl) {
    float err = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        uint32_t ix = nf4_nearest_scalar(wr[k] * inv_sc, tbl.mid_f32);
        float d = wr[k] - tbl.lut_f32[ix] * sc;
        err += d * d;
    }
    return err;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
// Branchless 4-level binary search for 8 FP16 values simultaneously (100% NEON registers, zero spills!).
// Returns uint16x8_t where each 16-bit lane holds (2*idx) | ((2*idx) << 8) for idx in [0..15].
inline uint16x8_t nf4_classify8_f16(float16x8_t wn,
                                    float16x8_t vm7, float16x8_t vm3, float16x8_t vm11,
                                    uint8x16_t lv2_tbl, uint8x16_t lv3_tbl,
                                    uint16x8_t v0100, uint16x8_t v0202, uint16x8_t v0404) {
    uint16x8_t c0 = vcgeq_f16(wn, vm7);
    float16x8_t m1 = vbslq_f16(c0, vm11, vm3);
    uint16x8_t c1 = vcgeq_f16(wn, m1);

    uint16x8_t idx = vorrq_u16(vandq_u16(c0, v0404), vandq_u16(c1, v0202));
    float16x8_t m2 = vreinterpretq_f16_u8(vqtbl1q_u8(lv2_tbl, vreinterpretq_u8_u16(vorrq_u16(idx, v0100))));
    uint16x8_t c2 = vcgeq_f16(wn, m2);

    idx = vorrq_u16(vshlq_n_u16(idx, 1), vandq_u16(c2, v0202));
    float16x8_t m3 = vreinterpretq_f16_u8(vqtbl1q_u8(lv3_tbl, vreinterpretq_u8_u16(vorrq_u16(idx, v0100))));
    uint16x8_t c3 = vcgeq_f16(wn, m3);

    return vorrq_u16(vshlq_n_u16(idx, 1), vandq_u16(c3, v0202));
}

// 100% register-resident 2x-unrolled (16 weights/iter) FP16 + vqtbl2q_u8 + FMLAL LUT16 MSE evaluator!
inline float eval_nf4_err_f16(const __fp16* rn, uint32_t K, float sc, float ratio, const Lut16Tables& tbl) {
    float16x8_t vr = vdupq_n_f16(static_cast<float16_t>(ratio));
    float16x8_t vm7  = vdupq_n_f16(tbl.mid_h[7]);
    float16x8_t vm3  = vdupq_n_f16(tbl.mid_h[3]);
    float16x8_t vm11 = vdupq_n_f16(tbl.mid_h[11]);
    uint8x16_t lv2_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv2_f16));
    uint8x16_t lv3_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv3_f16));
    uint8x16x2_t lut_tbl2;
    lut_tbl2.val[0] = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lut_f16));
    lut_tbl2.val[1] = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lut_f16 + 8));
    uint16x8_t v0100 = vdupq_n_u16(0x0100u);
    uint16x8_t v0202 = vdupq_n_u16(0x0202u);
    uint16x8_t v0404 = vdupq_n_u16(0x0404u);

    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        float16x8_t wn0 = vmulq_f16(vld1q_f16(rn + k), vr);
        float16x8_t wn1 = vmulq_f16(vld1q_f16(rn + k + 8u), vr);
        uint16x8_t idx0 = nf4_classify8_f16(wn0, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        uint16x8_t idx1 = nf4_classify8_f16(wn1, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        float16x8_t q0 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx0, v0100))));
        float16x8_t q1 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx1, v0100))));
        float16x8_t d0 = vsubq_f16(wn0, q0);
        float16x8_t d1 = vsubq_f16(wn1, q1);
        acc0 = vfmlalq_low_f16(acc0, d0, d0);
        acc1 = vfmlalq_high_f16(acc1, d0, d0);
        acc2 = vfmlalq_low_f16(acc2, d1, d1);
        acc3 = vfmlalq_high_f16(acc3, d1, d1);
    }
    for (; k + 8u <= K; k += 8u) {
        float16x8_t wn0 = vmulq_f16(vld1q_f16(rn + k), vr);
        uint16x8_t idx0 = nf4_classify8_f16(wn0, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        float16x8_t q0 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx0, v0100))));
        float16x8_t d0 = vsubq_f16(wn0, q0);
        acc0 = vfmlalq_low_f16(acc0, d0, d0);
        acc1 = vfmlalq_high_f16(acc1, d0, d0);
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; k < K; ++k) {
        float wn = static_cast<float>(rn[k]) * ratio;
        uint32_t ix = nf4_nearest_scalar(wn, tbl.mid_f32);
        float d = wn - tbl.lut_f32[ix];
        s += d * d;
    }
    return s * (sc * sc);
}

// 100% register-resident pairwise 2-candidate FP16 + vqtbl2q_u8 + FMLAL LUT16 MSE evaluator!
// Halves L1 row loads and exposes 2x independent ILP with <=24 NEON regs (0 spills!).
inline void eval_nf4_err_2p_f16(const __fp16* rn, uint32_t K,
                                float sc0, float ratio0,
                                float sc1, float ratio1,
                                const Lut16Tables& tbl,
                                float& e0, float& e1) {
    float16x8_t vr0  = vdupq_n_f16(static_cast<float16_t>(ratio0));
    float16x8_t vr1  = vdupq_n_f16(static_cast<float16_t>(ratio1));
    float16x8_t vm7  = vdupq_n_f16(tbl.mid_h[7]);
    float16x8_t vm3  = vdupq_n_f16(tbl.mid_h[3]);
    float16x8_t vm11 = vdupq_n_f16(tbl.mid_h[11]);
    uint8x16_t lv2_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv2_f16));
    uint8x16_t lv3_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv3_f16));
    uint8x16x2_t lut_tbl2;
    lut_tbl2.val[0] = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lut_f16));
    lut_tbl2.val[1] = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lut_f16 + 8));
    uint16x8_t v0100 = vdupq_n_u16(0x0100u);
    uint16x8_t v0202 = vdupq_n_u16(0x0202u);
    uint16x8_t v0404 = vdupq_n_u16(0x0404u);

    float32x4_t a0l = vdupq_n_f32(0.0f), a0h = vdupq_n_f32(0.0f);
    float32x4_t a1l = vdupq_n_f32(0.0f), a1h = vdupq_n_f32(0.0f);

    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float16x8_t x = vld1q_f16(rn + k);
        float16x8_t wn0 = vmulq_f16(x, vr0);
        float16x8_t wn1 = vmulq_f16(x, vr1);
        uint16x8_t idx0 = nf4_classify8_f16(wn0, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        uint16x8_t idx1 = nf4_classify8_f16(wn1, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        float16x8_t q0 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx0, v0100))));
        float16x8_t q1 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx1, v0100))));
        float16x8_t d0 = vsubq_f16(wn0, q0);
        float16x8_t d1 = vsubq_f16(wn1, q1);
        a0l = vfmlalq_low_f16(a0l, d0, d0);
        a0h = vfmlalq_high_f16(a0h, d0, d0);
        a1l = vfmlalq_low_f16(a1l, d1, d1);
        a1h = vfmlalq_high_f16(a1h, d1, d1);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0l, a0h));
    float s1 = vaddvq_f32(vaddq_f32(a1l, a1h));
    for (; k < K; ++k) {
        float xv = static_cast<float>(rn[k]);
        float wn0 = xv * ratio0;
        float wn1 = xv * ratio1;
        float d0 = wn0 - tbl.lut_f32[nf4_nearest_scalar(wn0, tbl.mid_f32)];
        float d1 = wn1 - tbl.lut_f32[nf4_nearest_scalar(wn1, tbl.mid_f32)];
        s0 += d0 * d0;
        s1 += d1 * d1;
    }
    e0 = s0 * (sc0 * sc0);
    e1 = s1 * (sc1 * sc1);
}

// 100% register-resident 16-weight -> 8-byte LUT16 packer (zero stack spills!)
inline void pack_nf4_row_neon(const float* wr, uint32_t K, float inv_sc, const Lut16Tables& tbl, uint8_t* dst) {
    float32x4_t vinv = vdupq_n_f32(inv_sc);
    float16x8_t vm7  = vdupq_n_f16(tbl.mid_h[7]);
    float16x8_t vm3  = vdupq_n_f16(tbl.mid_h[3]);
    float16x8_t vm11 = vdupq_n_f16(tbl.mid_h[11]);
    uint8x16_t lv2_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv2_f16));
    uint8x16_t lv3_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv3_f16));
    uint16x8_t v0100 = vdupq_n_u16(0x0100u);
    uint16x8_t v0202 = vdupq_n_u16(0x0202u);
    uint16x8_t v0404 = vdupq_n_u16(0x0404u);

    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        float16x8_t wn0 = vcvt_high_f16_f32(
            vcvt_f16_f32(vmulq_f32(vld1q_f32(wr + k +  0u), vinv)),
            vmulq_f32(vld1q_f32(wr + k +  4u), vinv));
        float16x8_t wn1 = vcvt_high_f16_f32(
            vcvt_f16_f32(vmulq_f32(vld1q_f32(wr + k +  8u), vinv)),
            vmulq_f32(vld1q_f32(wr + k + 12u), vinv));
        uint16x8_t idx0 = nf4_classify8_f16(wn0, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        uint16x8_t idx1 = nf4_classify8_f16(wn1, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        // idx_bits low byte = 2*idx (even, bit 8 = 0) -> shrn #1 gives exact idx in [0..15]!
        uint8x8_t b0 = vshrn_n_u16(idx0, 1);
        uint8x8_t b1 = vshrn_n_u16(idx1, 1);
        uint8x8_t even = vuzp1_u8(b0, b1);
        uint8x8_t odd  = vuzp2_u8(b0, b1);
        vst1_u8(dst + (k >> 1), vorr_u8(even, vshl_n_u8(odd, 4)));
    }
    for (; k < K; k += 2u) {
        uint32_t q0 = nf4_nearest_scalar(wr[k] * inv_sc, tbl.mid_f32);
        uint32_t q1 = (k + 1u < K) ? nf4_nearest_scalar(wr[k + 1u] * inv_sc, tbl.mid_f32) : 0u;
        dst[k >> 1] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
    }
}
#endif

// Stream-quantize [O, K] -> hardware-verified non-uniform per-linear Lloyd-Max / NF4 lut4_a8!
void quantize_slice_nf4(const RawWeightRef& wref, uint32_t row0, uint32_t O,
                        uint32_t col0, uint32_t K,
                        const float* col_scale, const float* inv_row_scale,
                        bool mse_clip, WorkerScratch& ws,
                        uint16_t out_lut_f16[16]) {
    Lut16Tables tbl;
    if (mse_clip) {
        fit_lloyd_max_lut16(wref, row0, O, col0, K, col_scale, inv_row_scale, ws, tbl);
    } else {
        tbl = nf4_tables();
    }
    std::memcpy(out_lut_f16, tbl.lut_f16, 16u * sizeof(uint16_t));

    ws.d_i4.resize(static_cast<size_t>(O) * (K / 2u));
    ws.s_f16.resize(O);
    ws.row_f32.resize(K);
    ws.row_f16.resize(K);

    float* wr = ws.row_f32.data();
    __fp16* rn = ws.row_f16.data();
    (void)rn;

    for (uint32_t r = 0; r < O; ++r) {
        uint32_t gr = row0 + r;
        float rsc = inv_row_scale ? inv_row_scale[gr] : 1.0f;
        float wmin0 = 0.0f, wmax0 = 0.0f, wmean0 = 0.0f, wrms0 = 0.0f;
        dequant_row_slice_scaled(wref, gr, col0, K, col_scale, rsc, wr, wmin0, wmax0, wmean0, wrms0);
        const float amax0 = std::max(std::fabs(wmin0), std::fabs(wmax0));

        uint16_t best_sc_h = scale_to_f16_bits(amax0);
        float best_sc = f16_bits_to_scale(best_sc_h);

        if (mse_clip && amax0 > 1e-6f && wrms0 > 1e-7f) {
            float best_err = 1e38f;
            bool built_rn = false;
            auto ensure_rn = [&]() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (!built_rn) {
                    build_norm_f16(wr, K, 1.0f / amax0, rn);
                    built_rn = true;
                }
#else
                (void)built_rn;
#endif
            };

            const float sc_nom = wrms0 * tbl.cmax;
            const float coarse_scales[8] = {
                sc_nom * 0.65f, sc_nom * 0.78f, sc_nom * 0.90f,
                sc_nom * 1.00f, sc_nom * 1.12f, sc_nom * 1.28f,
                amax0 * 0.85f,  amax0
            };

            uint16_t seen_sch[12] = {};
            int n_seen = 0;
            auto is_new_sch = [&](uint16_t h) -> bool {
                for (int s = 0; s < n_seen; ++s) if (seen_sch[s] == h) return false;
                if (n_seen < 12) seen_sch[n_seen++] = h;
                return true;
            };

            auto eval_batch = [&](const float* cands, int n_cands) {
                uint16_t f16_h[8];
                float    f16_s[8];
                int n_f16 = 0;
                for (int i = 0; i < n_cands; ++i) {
                    uint16_t h = scale_to_f16_bits(cands[i]);
                    if (!is_new_sch(h)) continue;
                    float sc = f16_bits_to_scale(h);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                    if ((amax0 / sc) < 128.0f) {
                        f16_h[n_f16] = h;
                        f16_s[n_f16] = sc;
                        ++n_f16;
                        continue;
                    }
#endif
                    float err = eval_nf4_err_scalar(wr, K, sc, 1.0f / sc, tbl);
                    if (err < best_err) { best_err = err; best_sc_h = h; best_sc = sc; }
                }
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (n_f16 > 0) {
                    ensure_rn();
                    int i = 0;
                    for (; i + 1 < n_f16; i += 2) {
                        float e0 = 0.0f, e1 = 0.0f;
                        eval_nf4_err_2p_f16(rn, K, f16_s[i], amax0 / f16_s[i],
                                            f16_s[i + 1], amax0 / f16_s[i + 1], tbl, e0, e1);
                        if (e0 < best_err) { best_err = e0; best_sc_h = f16_h[i];     best_sc = f16_s[i]; }
                        if (e1 < best_err) { best_err = e1; best_sc_h = f16_h[i + 1]; best_sc = f16_s[i + 1]; }
                    }
                    if (i < n_f16) {
                        float e0 = eval_nf4_err_f16(rn, K, f16_s[i], amax0 / f16_s[i], tbl);
                        if (e0 < best_err) { best_err = e0; best_sc_h = f16_h[i]; best_sc = f16_s[i]; }
                    }
                }
#else
                (void)f16_h; (void)f16_s; (void)n_f16;
#endif
            };

            eval_batch(coarse_scales, 8);
            const float fine_scales[2] = { best_sc * 0.94f, best_sc * 1.06f };
            eval_batch(fine_scales, 2);
        }

        ws.s_f16[r] = best_sc_h;
        uint8_t* dst = ws.d_i4.data() + static_cast<size_t>(r) * (K / 2u);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
        pack_nf4_row_neon(wr, K, 1.0f / best_sc, tbl, dst);
#else
        float inv_sc = 1.0f / best_sc;
        for (uint32_t k = 0; k < K; k += 2u) {
            uint32_t q0 = nf4_nearest_scalar(wr[k] * inv_sc, tbl.mid_f32);
            uint32_t q1 = (k + 1u < K) ? nf4_nearest_scalar(wr[k + 1u] * inv_sc, tbl.mid_f32) : 0u;
            dst[k >> 1] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
#endif
    }
}

uint32_t choose_subblocks(uint32_t inter, int rows) {
    if (inter == 0u) return 0u;
    const uint32_t min_sub = (rows <= 64) ? 512u : 256u;
    for (uint32_t n : {4u, 3u, 2u, 1u}) {
        if ((inter % n) == 0u) {
            uint32_t sub = inter / n;
            if (sub >= min_sub && (sub % 256u) == 0u) return n;
        }
    }
    // Fallback for MoE shared experts whose inter is a multiple of 128 (e.g. Flash-Next inter=640 -> DK=320)
    for (uint32_t n : {2u, 1u}) {
        if ((inter % n) == 0u) {
            uint32_t sub = inter / n;
            if (sub >= min_sub && (sub % 128u) == 0u) return n;
        }
    }
    // Small synthetic shared experts (e.g. inter=64/128 in unit tests -> DK=32/64)
    if (inter >= 64u && (inter % 64u) == 0u) return 1u;
    return 0u;
}

std::vector<int> parse_layers_spec(const std::string& spec, int n_layers) {
    std::vector<int> out;
    if (n_layers <= 0) {
        throw std::runtime_error("Invalid num_hidden_layers=" + std::to_string(n_layers));
    }
    if (spec.empty() || spec == "all") {
        out.reserve(static_cast<size_t>(n_layers));
        for (int i = 0; i < n_layers; ++i) out.push_back(i);
        return out;
    }
    auto parse_nonneg = [&](const std::string& tok) -> int {
        if (tok.empty()) throw std::runtime_error("Invalid --layers spec: \"" + spec + "\"");
        int64_t val = 0;
        for (char c : tok) {
            if (c < '0' || c > '9') {
                throw std::runtime_error("Invalid --layers spec: \"" + spec + "\"");
            }
            val = val * 10 + (c - '0');
            if (val > 1000000) {
                throw std::runtime_error("Invalid --layers spec (out of range): \"" + spec + "\"");
            }
        }
        return static_cast<int>(val);
    };
    std::stringstream ss(spec);
    std::string part;
    while (std::getline(ss, part, ',')) {
        if (part.empty()) continue;
        size_t dash = part.find('-');
        if (dash != std::string::npos) {
            if (part.find('-', dash + 1) != std::string::npos) {
                throw std::runtime_error("Invalid --layers range: \"" + part + "\"");
            }
            int a = parse_nonneg(part.substr(0, dash));
            int b = parse_nonneg(part.substr(dash + 1));
            if (a > b) {
                throw std::runtime_error("Invalid --layers range (start > end): \"" + part + "\"");
            }
            if (a >= n_layers || b >= n_layers) {
                throw std::runtime_error("Out-of-range --layers range \"" + part +
                                         "\" (model has " + std::to_string(n_layers) + " layers: 0.." +
                                         std::to_string(n_layers - 1) + ")");
            }
            for (int i = a; i <= b; ++i) out.push_back(i);
        } else {
            int v = parse_nonneg(part);
            if (v >= n_layers) {
                throw std::runtime_error("Out-of-range --layers index " + std::to_string(v) +
                                         " (model has " + std::to_string(n_layers) + " layers: 0.." +
                                         std::to_string(n_layers - 1) + ")");
            }
            out.push_back(v);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.empty()) {
        throw std::runtime_error("Empty --layers spec: \"" + spec + "\"");
    }
    return out;
}

float vec_median(const std::vector<float>& v, std::vector<float>& tmp) {
    if (v.empty()) return 1e-5f;
    tmp = v;
    size_t mid = tmp.size() / 2u;
    std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(mid), tmp.end());
    return std::max(tmp[mid], 1e-5f);
}

// Emit complete, valid iOS18 MIL program + weight.bin + coremldata.bin for 1 MLP layer!
// Uses zero-copy 2-pass L1-resident row streaming (20 KB/worker vs old 1.07 GB/worker!)
bool build_one_layer(const ShardPool& pool,
                     const std::unordered_map<std::string, std::string>& wmap,
                     const std::string& pfx,
                     const std::vector<uint8_t>& coremldata_bytes,
                     WorkerScratch& ws,
                     const std::string& out_dir,
                     const std::string& fmt,
                     const std::string& tag,
                     int L,
                     uint32_t HID, uint32_t INTER, uint32_t n_sb,
                     int rows, bool conv4d, float alpha, float max_sq_scale, bool mse_clip) {
    const uint32_t PW  = ((HID + 64u) / 64u) * 64u;
    const uint32_t SUB = INTER / n_sb;
    const uint32_t DK  = SUB / 2u;

    std::string name = "L" + std::to_string(L) + "_mlp_p0_" + tag;
    std::string mlc_path = out_dir + "/" + name + ".mlmodelc";
    std::string inv1_path = out_dir + "/pieces_inv1_" + tag + "_L" + std::to_string(L) + ".npy";

    std::string pre = pfx + "layers." + std::to_string(L) + ".mlp.";
    RawWeightRef ref_g, ref_u, ref_d;
    if (!resolve_weight_ref(pool, wmap, pre + "gate_proj", INTER, HID, ref_g)) return false;
    if (!resolve_weight_ref(pool, wmap, pre + "up_proj",   INTER, HID, ref_u)) return false;
    if (!resolve_weight_ref(pool, wmap, pre + "down_proj", HID, INTER, ref_d)) return false;

    // Pass 1: Gentle clamped median-normalized weight-only SmoothQuant directly from 4-bit safetensors (0 DRAM writes!)
    const float exp_w = -(1.0f - alpha);
    const float s_hi = std::max(1.0f, max_sq_scale);
    const float s_lo = 1.0f / s_hi;
    const bool do_sq = (std::fabs(exp_w) > 1e-4f && s_hi > 1.001f);

    ws.inv1_f16.resize(HID);
    const float* s1_ptr = nullptr;
    const float* s2_ptr = nullptr;
    const float* inv_s2_ptr = nullptr;

    if (do_sq) {
        ws.aw1.assign(HID, 1e-5f);
        accumulate_col_amax(ref_g, ws.aw1.data());
        accumulate_col_amax(ref_u, ws.aw1.data());
        float med1 = vec_median(ws.aw1, ws.tmp_med);
        float inv_med1 = 1.0f / med1;
        ws.s1.resize(HID);
        for (uint32_t k = 0; k < HID; ++k) {
            float s1_raw = std::clamp(std::pow(ws.aw1[k] * inv_med1, exp_w), s_lo, s_hi);
            ws.inv1_f16[k] = f32_to_f16_bits(1.0f / s1_raw);
            // Snap s1[k] to exact reciprocal of stored FP16 inv1[k] so s1 * inv1 == 1.0 on ANE!
            float inv1_q = f16_bits_to_f32(ws.inv1_f16[k]);
            ws.s1[k] = (inv1_q > 1e-6f) ? (1.0f / inv1_q) : s1_raw;
        }

        ws.aw2.assign(INTER, 1e-5f);
        accumulate_col_amax(ref_d, ws.aw2.data());
        float med2 = vec_median(ws.aw2, ws.tmp_med);
        float inv_med2 = 1.0f / med2;
        ws.s2.resize(INTER);
        // Reuse ws.aw2 to store inv_s2[INTER] = 1.0f / s2[r] for up_proj row scaling!
        for (uint32_t k = 0; k < INTER; ++k) {
            float s2k = std::clamp(std::pow(ws.aw2[k] * inv_med2, exp_w), s_lo, s_hi);
            ws.s2[k] = s2k;
            ws.aw2[k] = 1.0f / s2k;
        }
        s1_ptr = ws.s1.data();
        s2_ptr = ws.s2.data();
        inv_s2_ptr = ws.aw2.data();
    } else {
        uint16_t one_h = f32_to_f16_bits(1.0f);
        std::fill(ws.inv1_f16.begin(), ws.inv1_f16.end(), one_h);
    }

    // Pass 2: Row-streaming quantization directly into BlobWriter!
    ws.bw.reset();
    std::ostringstream mil;
    const bool is_nf4  = (fmt == "nf4");
    const bool is_lut4 = (fmt == "lut4" || is_nf4);

    ws.z_sub.assign(SUB, 0u);
    ws.z_hid.assign(HID, 0u);
    uint64_t bias_sub_off = ws.bw.add_blob(BlobWriter::kDTypeFP16, ws.z_sub.data(), ws.z_sub.size() * 2u);
    uint64_t bias_hid_off = ws.bw.add_blob(BlobWriter::kDTypeFP16, ws.z_hid.data(), ws.z_hid.size() * 2u);

    uint16_t lut_i4[16];
    for (int i = 0; i < 16; ++i) lut_i4[i] = f32_to_f16_bits(static_cast<float>(i < 8 ? i : i - 16));

    auto act_shape = [&](uint32_t C) -> std::string {
        if (conv4d) return "[1, " + std::to_string(C) + ", 1, " + std::to_string(rows) + "]";
        return "[" + std::to_string(rows) + ", " + std::to_string(C) + "]";
    };

    mil << "program(1.3)\n"
        << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3600.16.1\"}, {\"coremlc-version\", \"3600.25.2\"}})]\n"
        << "{\n"
        << "    func main<ios18>(tensor<fp16, " << act_shape(PW) << "> x) {\n";
    if (conv4d) {
        mil << "            tensor<int32, [4]> slice_by_size_0_begin_0 = const()[name = string(\"slice_by_size_0_begin_0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
            << "            tensor<int32, [4]> slice_by_size_0_size_0 = const()[name = string(\"slice_by_size_0_size_0\"), val = tensor<int32, [4]>([1, " << HID << ", 1, " << rows << "])];\n"
            << "            tensor<fp16, " << act_shape(HID) << "> slice_by_size_0 = slice_by_size(begin = slice_by_size_0_begin_0, size = slice_by_size_0_size_0, x = x)[name = string(\"slice_by_size_0\")];\n"
            << "            tensor<int32, [4]> slice_by_size_1_begin_0 = const()[name = string(\"slice_by_size_1_begin_0\"), val = tensor<int32, [4]>([0, " << HID << ", 0, 0])];\n"
            << "            tensor<int32, [4]> slice_by_size_1_size_0 = const()[name = string(\"slice_by_size_1_size_0\"), val = tensor<int32, [4]>([1, 1, 1, " << rows << "])];\n"
            << "            tensor<fp16, " << act_shape(1u) << "> slice_by_size_1 = slice_by_size(begin = slice_by_size_1_begin_0, size = slice_by_size_1_size_0, x = x)[name = string(\"slice_by_size_1\")];\n"
            << "            tensor<int32, [2]> conv_strides = const()[name = string(\"conv_strides\"), val = tensor<int32, [2]>([1, 1])];\n"
            << "            tensor<int32, [2]> conv_dilations = const()[name = string(\"conv_dilations\"), val = tensor<int32, [2]>([1, 1])];\n"
            << "            tensor<int32, [4]> conv_pad = const()[name = string(\"conv_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
            << "            string conv_pad_type = const()[name = string(\"conv_pad_type\"), val = string(\"valid\")];\n"
            << "            int32 conv_groups = const()[name = string(\"conv_groups\"), val = int32(1)];\n"
            << "            tensor<int32, [1]> rmax_axes = const()[name = string(\"rmax_axes\"), val = tensor<int32, [1]>([1])];\n"
            << "            int32 split_axis = const()[name = string(\"split_axis\"), val = int32(1)];\n";
    } else {
        mil << "            tensor<int32, [2]> slice_by_size_0_begin_0 = const()[name = string(\"slice_by_size_0_begin_0\"), val = tensor<int32, [2]>([0, 0])];\n"
            << "            tensor<int32, [2]> slice_by_size_0_size_0 = const()[name = string(\"slice_by_size_0_size_0\"), val = tensor<int32, [2]>([" << rows << ", " << HID << "])];\n"
            << "            tensor<fp16, " << act_shape(HID) << "> slice_by_size_0 = slice_by_size(begin = slice_by_size_0_begin_0, size = slice_by_size_0_size_0, x = x)[name = string(\"slice_by_size_0\")];\n"
            << "            tensor<int32, [2]> slice_by_size_1_begin_0 = const()[name = string(\"slice_by_size_1_begin_0\"), val = tensor<int32, [2]>([0, " << HID << "])];\n"
            << "            tensor<int32, [2]> slice_by_size_1_size_0 = const()[name = string(\"slice_by_size_1_size_0\"), val = tensor<int32, [2]>([" << rows << ", 1])];\n"
            << "            tensor<fp16, " << act_shape(1u) << "> slice_by_size_1 = slice_by_size(begin = slice_by_size_1_begin_0, size = slice_by_size_1_size_0, x = x)[name = string(\"slice_by_size_1\")];\n"
            << "            tensor<int32, [1]> rmax_axes = const()[name = string(\"rmax_axes\"), val = tensor<int32, [1]>([-1])];\n"
            << "            int32 split_axis = const()[name = string(\"split_axis\"), val = int32(-1)];\n";
    }
    mil << "            fp16 q8_scale = const()[name = string(\"q8_scale\"), val = fp16(0x1.02p-7)];\n"
        << "            string q8_dtype = const()[name = string(\"q8_dtype\"), val = string(\"int8\")];\n"
        << "            fp16 eps_c = const()[name = string(\"eps_c\"), val = fp16(0x1.a38p-14)];\n"
        << "            bool rmax_kd = const()[name = string(\"rmax_kd\"), val = bool(true)];\n"
        << "            tensor<int32, [2]> split_sizes = const()[name = string(\"split_sizes\"), val = tensor<int32, [2]>([" << DK << ", " << DK << "])];\n"
        << "            tensor<fp16, [" << SUB << "]> bias_sub = const()[name = string(\"bias_sub\"), val = tensor<fp16, [" << SUB << "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << bias_sub_off << ")))];\n"
        << "            tensor<fp16, [" << HID << "]> bias_hid = const()[name = string(\"bias_hid\"), val = tensor<fp16, [" << HID << "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << bias_hid_off << ")))];\n"
        << "            tensor<int8, " << act_shape(HID) << "> x_q8 = quantize(input = slice_by_size_0, output_dtype = q8_dtype, scale = q8_scale)[name = string(\"x_q8\")];\n"
        << "            tensor<fp16, " << act_shape(HID) << "> x_dq = dequantize(input = x_q8, scale = q8_scale)[name = string(\"x_dq\")];\n";

    auto emit_linear = [&](uint32_t li, const RawWeightRef& wref, uint32_t r0, uint32_t O,
                           uint32_t c0, uint32_t K, const float* col_sc, const float* inv_row_sc,
                           const std::string& x_var, const std::string& r_var,
                           const std::string& bias_var, const std::string& out_var) {
        const std::string w_sh  = conv4d ? ("[" + std::to_string(O) + ", " + std::to_string(K) + ", 1, 1]")
                                         : ("[" + std::to_string(O) + ", " + std::to_string(K) + "]");
        const std::string p_sh  = conv4d ? ("[" + std::to_string(O) + ", 1, 1, 1]")
                                         : ("[" + std::to_string(O) + ", 1]");
        const std::string sc_sh = conv4d ? ("[1, " + std::to_string(O) + ", 1, 1]")
                                         : ("[1, " + std::to_string(O) + "]");
        const std::string y_sh  = act_shape(O);
        if (is_lut4) {
            uint16_t lin_lut_f16[16];
            if (is_nf4) {
                quantize_slice_nf4(wref, r0, O, c0, K, col_sc, inv_row_sc, mse_clip, ws, lin_lut_f16);
            } else {
                quantize_slice_lut4_sym(wref, r0, O, c0, K, col_sc, inv_row_sc, mse_clip, ws);
                std::memcpy(lin_lut_f16, lut_i4, sizeof(lin_lut_f16));
            }
            uint64_t ioff = ws.bw.add_blob(BlobWriter::kDTypeUInt4, ws.d_i4.data(), ws.d_i4.size());
            uint64_t loff = ws.bw.add_blob(BlobWriter::kDTypeFP16, lin_lut_f16, 32u);
            uint64_t soff = ws.bw.add_blob(BlobWriter::kDTypeFP16, ws.s_f16.data(), ws.s_f16.size() * 2u);
            const std::string lut_sh = conv4d ? "[1, 1, 1, 1, 16, 1]" : "[1, 1, 16, 1]";
            mil << "            tensor<fp16, " << w_sh << "> linear_" << li << "_weight_lut4 = constexpr_lut_to_dense("
                << "indices = tensor<uint4, " << w_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << ioff << "))), "
                << "lut = tensor<fp16, " << lut_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << loff << "))))"
                << "[name = string(\"linear_" << li << "_weight_lut4\")];\n";
            mil << "            tensor<fp16, " << sc_sh << "> linear_" << li << "_scale = const()"
                << "[name = string(\"linear_" << li << "_scale\"), val = tensor<fp16, " << sc_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << soff << ")))];\n";
            if (conv4d) {
                mil << "            tensor<fp16, " << y_sh << "> linear_" << li
                    << " = conv(bias = " << bias_var << ", dilations = conv_dilations, groups = conv_groups, pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = linear_" << li << "_weight_lut4, x = " << x_var << ")[name = string(\"linear_" << li << "\")];\n";
            } else {
                mil << "            tensor<fp16, " << y_sh << "> linear_" << li
                    << " = linear(bias = " << bias_var << ", weight = linear_" << li << "_weight_lut4, x = " << x_var << ")[name = string(\"linear_" << li << "\")];\n";
            }
            // Combine scale * r_var FIRST so small dot products never underflow into FP16 subnormals!
            mil << "            tensor<fp16, " << y_sh << "> linear_" << li << "_sr = mul(x = linear_" << li << "_scale, y = " << r_var << ")[name = string(\"linear_" << li << "_sr\")];\n";
            mil << "            tensor<fp16, " << y_sh << "> " << out_var << " = mul(x = linear_" << li << ", y = linear_" << li << "_sr)[name = string(\"" << out_var << "\")];\n";
        } else {
            quantize_slice_hf4_asym(wref, r0, O, c0, K, col_sc, inv_row_sc, mse_clip, ws);
            uint64_t doff = ws.bw.add_blob(BlobWriter::kDTypeInt4, ws.d_i4.data(), ws.d_i4.size());
            uint64_t soff = ws.bw.add_blob(BlobWriter::kDTypeFP16, ws.s_f16.data(), ws.s_f16.size() * 2u);
            uint64_t ooff = ws.bw.add_blob(BlobWriter::kDTypeInt4, ws.o_i4.data(), ws.o_i4.size());
            mil << "            tensor<fp16, " << w_sh << "> linear_" << li << "_weight_0_quantized = constexpr_blockwise_shift_scale("
                << "data = tensor<int4, " << w_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << doff << "))), "
                << "offset = tensor<int4, " << p_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << ooff << "))), "
                << "scale = tensor<fp16, " << p_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << soff << "))))"
                << "[name = string(\"linear_" << li << "_weight_0_quantized\")];\n";
            if (conv4d) {
                mil << "            tensor<fp16, " << y_sh << "> linear_" << li
                    << " = conv(bias = " << bias_var << ", dilations = conv_dilations, groups = conv_groups, pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = linear_" << li << "_weight_0_quantized, x = " << x_var << ")[name = string(\"linear_" << li << "\")];\n";
            } else {
                mil << "            tensor<fp16, " << y_sh << "> linear_" << li
                    << " = linear(bias = " << bias_var << ", weight = linear_" << li << "_weight_0_quantized, x = " << x_var << ")[name = string(\"linear_" << li << "\")];\n";
            }
            mil << "            tensor<fp16, " << y_sh << "> " << out_var << " = mul(x = linear_" << li << ", y = " << r_var << ")[name = string(\"" << out_var << "\")];\n";
        }
    };

    std::string acc_var;
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        uint32_t o = sb * SUB;
        std::string sbs = std::to_string(sb);
        std::string g_var = "g_" + sbs;
        std::string u_var = "u_" + sbs;
        emit_linear(sb * 4u + 0u, ref_g, o, SUB, 0u, HID, s1_ptr, nullptr,    "x_dq", "slice_by_size_1", "bias_sub", g_var);
        emit_linear(sb * 4u + 1u, ref_u, o, SUB, 0u, HID, s1_ptr, inv_s2_ptr, "x_dq", "slice_by_size_1", "bias_sub", u_var);

        mil << "            tensor<fp16, " << act_shape(SUB) << "> silu_" << sbs << " = silu(x = " << g_var << ")[name = string(\"silu_" << sbs << "\")];\n"
            << "            tensor<fp16, " << act_shape(SUB) << "> act_" << sbs << " = mul(x = silu_" << sbs << ", y = " << u_var << ")[name = string(\"act_" << sbs << "\")];\n"
            << "            tensor<fp16, " << act_shape(DK) << "> sp_" << sbs << "_0, tensor<fp16, " << act_shape(DK) << "> sp_" << sbs << "_1 = split(axis = split_axis, split_sizes = split_sizes, x = act_" << sbs << ")[name = string(\"split_" << sbs << "\")];\n";

        std::string y_part[2];
        for (uint32_t k = 0; k < 2u; ++k) {
            std::string sk = sbs + "_" + std::to_string(k);
            std::string sp = "sp_" + sk;
            mil << "            tensor<fp16, " << act_shape(DK) << "> abs_" << sk << " = abs(x = " << sp << ")[name = string(\"abs_" << sk << "\")];\n"
                << "            tensor<fp16, " << act_shape(1u) << "> rmax_" << sk << " = reduce_max(axes = rmax_axes, keep_dims = rmax_kd, x = abs_" << sk << ")[name = string(\"rmax_" << sk << "\")];\n"
                << "            tensor<fp16, " << act_shape(1u) << "> r_" << sk << " = add(x = rmax_" << sk << ", y = eps_c)[name = string(\"r_" << sk << "\")];\n"
                << "            tensor<fp16, " << act_shape(DK) << "> n_" << sk << " = real_div(x = " << sp << ", y = r_" << sk << ")[name = string(\"n_" << sk << "\")];\n"
                << "            tensor<int8, " << act_shape(DK) << "> pq_" << sk << " = quantize(input = n_" << sk << ", output_dtype = q8_dtype, scale = q8_scale)[name = string(\"pq_" << sk << "\")];\n"
                << "            tensor<fp16, " << act_shape(DK) << "> pdq_" << sk << " = dequantize(input = pq_" << sk << ", scale = q8_scale)[name = string(\"pdq_" << sk << "\")];\n";
            y_part[k] = "yk_" + sk;
            emit_linear(sb * 4u + 2u + k, ref_d, 0u, HID, o + k * DK, DK, s2_ptr, nullptr, "pdq_" + sk, "r_" + sk, "bias_hid", y_part[k]);
        }
        std::string sb_sum = "sbsum_" + sbs;
        mil << "            tensor<fp16, " << act_shape(HID) << "> " << sb_sum << " = add(x = " << y_part[0] << ", y = " << y_part[1] << ")[name = string(\"" << sb_sum << "\")];\n";
        if (acc_var.empty()) {
            acc_var = sb_sum;
        } else {
            std::string next_acc = "acc_" + sbs;
            mil << "            tensor<fp16, " << act_shape(HID) << "> " << next_acc << " = add(x = " << acc_var << ", y = " << sb_sum << ")[name = string(\"" << next_acc << "\")];\n";
            acc_var = next_acc;
        }
    }

    mil << "            tensor<fp16, " << act_shape(HID) << "> down_proj = identity(x = " << acc_var << ")[name = string(\"down_proj\")];\n"
        << "        } -> (down_proj);\n"
        << "}\n";

    // Crash-safe atomic pair staging: unique temp suffix, fsync all files, park any old mlc_path
    // BEFORE installing inv1_path, then install mlc_path so mlc_path NEVER exists without its matching inv1!
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string uniq = std::to_string(static_cast<long long>(::getpid())) + "." + std::to_string(seq);
    std::string tmp_mlc  = mlc_path  + ".tmp." + uniq;
    std::string bak_mlc  = mlc_path  + ".bak." + uniq;
    std::string tmp_inv1 = inv1_path + ".tmp." + uniq;

    std::error_code ec;
    fs::remove_all(tmp_mlc, ec);
    fs::remove_all(bak_mlc, ec);
    fs::remove(tmp_inv1, ec);
    fs::create_directories(tmp_mlc + "/weights", ec);
    if (ec) return false;

    std::string mstr = mil.str();
    bool ok = true;
    ok = ok && write_bytes_fd(tmp_mlc + "/coremldata.bin", coremldata_bytes.data(), coremldata_bytes.size());
    ok = ok && write_bytes_fd(tmp_mlc + "/model.mil", mstr.data(), mstr.size());
    ok = ok && ws.bw.write_to(tmp_mlc + "/weights/weight.bin");
    ok = ok && write_npy_f16(tmp_inv1, ws.inv1_f16);

    if (!ok) {
        std::error_code ec_rm;
        fs::remove_all(tmp_mlc, ec_rm);
        fs::remove(tmp_inv1, ec_rm);
        return false;
    }

    // Step 1: Move aside existing mlc_path (if any) so mlc_path never pairs with mismatched inv1
    bool had_old_mlc = false;
    {
        std::error_code ec_ex;
        if (fs::exists(mlc_path, ec_ex) && !ec_ex) {
            fs::rename(mlc_path, bak_mlc, ec);
            if (ec) {
                std::error_code ec_rm;
                fs::remove_all(tmp_mlc, ec_rm);
                fs::remove(tmp_inv1, ec_rm);
                return false;
            }
            had_old_mlc = true;
        }
    }

    // Step 2: Atomically replace inv1_path FIRST
    fs::rename(tmp_inv1, inv1_path, ec);
    if (ec) {
        std::error_code ec_rb;
        if (had_old_mlc) fs::rename(bak_mlc, mlc_path, ec_rb);
        fs::remove_all(tmp_mlc, ec_rb);
        fs::remove(tmp_inv1, ec_rb);
        return false;
    }

    // Step 3: Atomically publish mlc_path (now guaranteed paired with fresh inv1_path)
    fs::rename(tmp_mlc, mlc_path, ec);
    if (ec) {
        std::error_code ec_rm;
        fs::remove_all(tmp_mlc, ec_rm);
        if (had_old_mlc) fs::remove_all(bak_mlc, ec_rm);
        fs::remove(inv1_path, ec_rm);
        return false;
    }

    // Step 4: Clean up backup of replaced mlc_path
    if (had_old_mlc) {
        std::error_code ec_rm;
        fs::remove_all(bak_mlc, ec_rm);
    }
    return true;
}

std::string compute_model_fingerprint_shards(const std::string& model_dir,
                                             const std::vector<std::string>& sorted_shards) {
    uint64_t h = 14695981039346656037ull;
    auto hash_file_stat = [&](const std::string& rel, const fs::path& p) {
        h = fnv1a_update(h, rel.data(), rel.size());
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0) {
            uint64_t sz = static_cast<uint64_t>(st.st_size);
            uint64_t sec = static_cast<uint64_t>(st.st_mtimespec.tv_sec);
            uint64_t nsec = static_cast<uint64_t>(st.st_mtimespec.tv_nsec);
            h = fnv1a_update(h, &sz, sizeof(sz));
            h = fnv1a_update(h, &sec, sizeof(sec));
            h = fnv1a_update(h, &nsec, sizeof(nsec));
        }
    };
    fs::path base(model_dir);
    hash_file_stat("config.json", base / "config.json");
    if (fs::is_regular_file(base / "model.safetensors.index.json")) {
        hash_file_stat("model.safetensors.index.json", base / "model.safetensors.index.json");
    }
    for (const auto& rel : sorted_shards) {
        hash_file_stat(rel, base / rel);
    }
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

std::string compute_model_fingerprint(const std::string& model_dir,
                                      const std::unordered_map<std::string, std::string>& wmap) {
    std::unordered_set<std::string> shard_set;
    for (const auto& kv : wmap) shard_set.insert(kv.second);
    std::vector<std::string> shards(shard_set.begin(), shard_set.end());
    std::sort(shards.begin(), shards.end());
    return compute_model_fingerprint_shards(model_dir, shards);
}

std::string make_build_meta_string(const std::string& canon_model_dir,
                                   const std::string& model_fp,
                                   const std::string& fmt,
                                   const std::string& tag,
                                   int rows, bool conv4d,
                                   uint32_t HID, uint32_t INTER, uint32_t n_sb,
                                   float alpha, float max_sq_scale, bool mse_clip) {
    char num_buf[128];
    std::snprintf(num_buf, sizeof(num_buf), "%.6g|%.6g",
                  static_cast<double>(alpha), static_cast<double>(max_sq_scale));
    std::ostringstream oss;
    oss << "v=2|model=" << canon_model_dir
        << "|fp=" << model_fp
        << "|fmt=" << fmt
        << "|tag=" << tag
        << "|rows=" << rows
        << "|conv4d=" << (conv4d ? 1 : 0)
        << "|hid=" << HID
        << "|inter=" << INTER
        << "|nsb=" << n_sb
        << "|sq=" << num_buf
        << "|mse=" << (mse_clip ? 1 : 0)
        << "|lm_lut=1\n";
    return oss.str();
}

bool layer_cache_valid(const std::string& out_dir, const std::string& tag, int L,
                       size_t exp_coremldata_bytes, size_t min_weight_bytes, size_t min_inv1_bytes) {
    std::string mlc = out_dir + "/L" + std::to_string(L) + "_mlp_p0_" + tag + ".mlmodelc";
    std::string inv = out_dir + "/pieces_inv1_" + tag + "_L" + std::to_string(L) + ".npy";
    std::error_code ec;
    if (!fs::is_directory(mlc, ec) || ec) return false;
    auto check_file = [&](const std::string& p, size_t min_sz, bool exact) -> bool {
        std::error_code ec_f;
        if (!fs::is_regular_file(p, ec_f) || ec_f) return false;
        auto sz = fs::file_size(p, ec_f);
        if (ec_f) return false;
        return exact ? (static_cast<size_t>(sz) == min_sz) : (static_cast<size_t>(sz) >= min_sz);
    };
    return check_file(mlc + "/model.mil", 256u, false) &&
           check_file(mlc + "/coremldata.bin", exp_coremldata_bytes, true) &&
           check_file(mlc + "/weights/weight.bin", min_weight_bytes, false) &&
           check_file(inv, min_inv1_bytes, false);
}

} // namespace

std::string resolve_ane_build_format(const std::string& format) {
    if (format == "hf4" || format == "lut4" || format == "nf4") return format;
    std::string arch = AneMlpEngine::detect_ane_arch();
    if (!arch.empty() &&
        (arch.rfind("h13", 0) == 0 || arch.rfind("h14", 0) == 0 || arch.rfind("h15", 0) == 0)) {
        return "nf4";
    }
    return "hf4";
}

int default_ane_build_rows() {
    std::string arch = AneMlpEngine::detect_ane_arch();
    if (!arch.empty() &&
        (arch.rfind("h13", 0) == 0 || arch.rfind("h14", 0) == 0 || arch.rfind("h15", 0) == 0)) {
        return 256;
    }
    return 64;
}

bool verify_ane_pack_matches_model(const std::string& model_dir,
                                   const std::string& pack_dir,
                                   const std::string& tag,
                                   bool require_meta,
                                   int expected_rows,
                                   int expected_conv4d,
                                   std::string* out_reason) {
    auto fail = [&](const std::string& r) {
        if (out_reason) *out_reason = r;
        return false;
    };
    try {
        std::error_code ec;
        if (pack_dir.empty() || !fs::is_directory(pack_dir, ec) || ec) {
            return fail("pack directory missing");
        }
        if (tag.empty() || !is_safe_tag(tag)) {
            return fail("invalid tag");
        }
        const bool is_gguf   = is_gguf_model_spec(model_dir);
        const bool is_ollama = !is_gguf && is_ollama_model_spec(model_dir);
        std::string cfg_path = resolve_model_file(model_dir, "config.json");
        if (cfg_path.empty()) return fail("config.json missing");
        Json cfg = parse_json(read_file_to_string(cfg_path));
        const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
        const bool is_qwen4exp_cfg = (tc.contains("model_type") && tc["model_type"].is_string() &&
                                      tc["model_type"].as_string() == "qwen4exp");
        const int64_t hid_i64   = tc["hidden_size"].as_int(0);
        int64_t inter_i64 = tc["intermediate_size"].as_int(0);
        if (is_qwen4exp_cfg) {
            const int64_t sh_i64 = tc["shared_expert_intermediate_size"].as_int(0);
            if (sh_i64 > 0) inter_i64 = sh_i64;
            else if (inter_i64 <= 0) inter_i64 = tc["moe_intermediate_size"].as_int(0);
        }
        const int64_t nl_i64    = tc["num_hidden_layers"].as_int(0);
        if (hid_i64 <= 0 || inter_i64 <= 0 || nl_i64 <= 0 || nl_i64 > 4096) {
            return fail("invalid model config dims");
        }
        const uint32_t HID   = static_cast<uint32_t>(hid_i64);
        const uint32_t INTER = static_cast<uint32_t>(inter_i64);
        const int n_layers   = static_cast<int>(nl_i64);
        const size_t min_weight_bytes = (3ull * HID * INTER) / 2ull;

        std::string want_fp;
        if (is_gguf) {
            want_fp = parse_gguf_model(model_dir).fingerprint;
        } else if (is_ollama) {
            want_fp = parse_ollama_manifest(model_dir).fingerprint;
        } else {
            std::vector<std::string> shards;
            std::string idx_path = model_dir + "/model.safetensors.index.json";
            if (fs::is_regular_file(idx_path, ec) && !ec) {
                Json idx = parse_json(read_file_to_string(idx_path));
                std::unordered_set<std::string> sset;
                for (const auto& kv : idx["weight_map"].as_object()) {
                    sset.insert(kv.second.as_string());
                }
                shards.assign(sset.begin(), sset.end());
            } else {
                std::error_code ec_sf;
                for (auto it = fs::directory_iterator(model_dir, ec_sf);
                     !ec_sf && it != fs::directory_iterator(); it.increment(ec_sf)) {
                    std::error_code ec_f;
                    if (!it->is_regular_file(ec_f) || ec_f) continue;
                    std::string fn = it->path().filename().string();
                    if (fn.size() > 12u && fn.compare(fn.size() - 12u, 12u, ".safetensors") == 0) {
                        shards.push_back(std::move(fn));
                    }
                }
            }
            std::sort(shards.begin(), shards.end());
            want_fp = compute_model_fingerprint_shards(model_dir, shards);
        }

        const std::string meta_path = pack_dir + "/.ane_build_meta_" + tag;
        std::error_code ec_m;
        const bool has_meta = fs::is_regular_file(meta_path, ec_m) && !ec_m;
        if (!has_meta) {
            if (require_meta) return fail("missing .ane_build_meta_" + tag);
        } else {
            std::ifstream mfs(meta_path, std::ios::binary);
            if (!mfs) return fail("unreadable .ane_build_meta_" + tag);
            std::string line;
            std::getline(mfs, line);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::unordered_map<std::string, std::string> kv;
            size_t pos = 0;
            while (pos < line.size()) {
                size_t bar = line.find('|', pos);
                std::string tok = (bar == std::string::npos) ? line.substr(pos) : line.substr(pos, bar - pos);
                size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    kv[tok.substr(0, eq)] = tok.substr(eq + 1);
                }
                if (bar == std::string::npos) break;
                pos = bar + 1;
            }
            if (kv["fp"] != want_fp) {
                return fail("model fingerprint mismatch (pack=" + kv["fp"] + " vs model=" + want_fp + ")");
            }
            if (kv["hid"] != std::to_string(HID) || kv["inter"] != std::to_string(INTER)) {
                return fail("dims mismatch in .ane_build_meta_" + tag);
            }
            if (kv["tag"] != tag) {
                return fail("tag mismatch in .ane_build_meta_" + tag);
            }
            if (expected_rows > 0 && kv["rows"] != std::to_string(expected_rows)) {
                return fail("rows mismatch (pack=" + kv["rows"] + " vs want=" + std::to_string(expected_rows) + ")");
            }
            if (expected_conv4d >= 0 && kv["conv4d"] != std::to_string(expected_conv4d ? 1 : 0)) {
                return fail("layout conv4d mismatch in .ane_build_meta_" + tag);
            }
        }

        // Verify ALL N layers exist (prevents adopting an interrupted/partial build that only finished L0!)
        for (int L = 0; L < n_layers; ++L) {
            const std::string mlc = pack_dir + "/L" + std::to_string(L) + "_mlp_p0_" + tag + ".mlmodelc";
            std::error_code ec_l;
            if (!fs::is_directory(mlc, ec_l) || ec_l) {
                return fail("missing layer L" + std::to_string(L) + " bundle");
            }
            if (!fs::is_regular_file(mlc + "/model.mil", ec_l) || ec_l) {
                return fail("missing layer L" + std::to_string(L) + " model.mil");
            }
            auto wsz = fs::file_size(mlc + "/weights/weight.bin", ec_l);
            if (ec_l || static_cast<size_t>(wsz) < min_weight_bytes) {
                return fail("missing/truncated layer L" + std::to_string(L) + " weight.bin");
            }
        }
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    } catch (...) {
        return fail("unknown error verifying ANE pack");
    }
}

std::string default_ane_cache_dir(const std::string& model_dir, const std::string& fmt, int rows, bool conv4d) {
    std::string base = model_spec_display_name(model_dir);
    if (base.empty() || base == "." || base == "..") base = "model";

    const char* home = std::getenv("HOME");
    std::string root;
    if (home && home[0] != '\0') {
        root = std::string(home) + "/.cache/rawmetal/ane";
    } else {
        const char* tmpdir = std::getenv("TMPDIR");
        if (tmpdir && tmpdir[0] != '\0') {
            std::string t(tmpdir);
            while (t.size() > 1 && t.back() == '/') t.pop_back();
            root = t + "/rawmetal-ane";
        } else {
            root = "/tmp/rawmetal-" + std::to_string(static_cast<unsigned long>(::geteuid())) + "-ane";
            ::mkdir(root.c_str(), 0700);
        }
    }
    std::string dir = root + "/" + base + "-" + fmt;
    if (conv4d) {
        dir += "-r" + std::to_string(rows > 0 ? rows : 256) + "-c4d";
    } else if (rows != 256 && rows > 0) {
        dir += "-r" + std::to_string(rows);
    }
    return dir;
}

AneBuildResult build_ane_mlps_native(const AneBuildOptions& opts) {
    auto t0 = std::chrono::steady_clock::now();
    AneBuildResult res;

    try {
        const bool is_gguf   = is_gguf_model_spec(opts.model_dir);
        const bool is_ollama = !is_gguf && is_ollama_model_spec(opts.model_dir);
        if (!is_gguf && !is_ollama && !fs::is_directory(opts.model_dir)) {
            res.error = "Model directory not found: " + opts.model_dir;
            return res;
        }
        if (opts.rows <= 0 || (opts.rows % 16) != 0 || opts.rows > 512) {
            res.error = "Invalid ANE rows (expected multiple of 16 in 16..512, e.g. 32, 64, or 256): " + std::to_string(opts.rows);
            return res;
        }
        if (opts.rows == 80 || (512 % opts.rows) != 0) {
            std::fprintf(stderr,
                         "[ane-build] Warning: non-power-of-two --ane-rows=%d (recommended: 64, 256, or 32 for G=32/G=8 ANE-Share parity)\n",
                         opts.rows);
        }
        if (!opts.format.empty() && opts.format != "auto" &&
            opts.format != "hf4" && opts.format != "lut4" && opts.format != "nf4") {
            res.error = "Invalid --format \"" + opts.format + "\" (expected auto, hf4, lut4, or nf4)";
            return res;
        }
        if (!std::isfinite(opts.alpha) || opts.alpha < 0.0f || opts.alpha > 1.0f) {
            res.error = "Invalid --alpha (expected finite value in [0.0, 1.0])";
            return res;
        }
        if (!std::isfinite(opts.max_sq_scale) || opts.max_sq_scale < 1.0f) {
            res.error = "Invalid max_sq_scale (expected finite value >= 1.0)";
            return res;
        }

        std::string fmt = resolve_ane_build_format(opts.format);
        std::string tag = (opts.tag.empty() || opts.tag == "auto") ? fmt : opts.tag;
        if (!is_safe_tag(tag)) {
            res.error = "Invalid unsafe --ane-tag \"" + tag + "\" (expected [A-Za-z0-9._-], no path separators or '..')";
            return res;
        }
        std::string out_dir = opts.out_dir.empty() ? default_ane_cache_dir(opts.model_dir, fmt, opts.rows, opts.conv4d) : opts.out_dir;

        res.format = fmt;
        res.tag = tag;
        res.out_dir = out_dir;

        std::string cfg_path = resolve_model_file(opts.model_dir, "config.json");
        if (cfg_path.empty()) {
            res.error = "config.json not found for model: " + opts.model_dir;
            return res;
        }
        Json cfg = parse_json(read_file_to_string(cfg_path));
        const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
        const Json* qcfg = cfg.contains("quantization") ? &cfg["quantization"]
                         : (tc.contains("quantization") ? &tc["quantization"] : nullptr);
        if (qcfg && qcfg->is_object() && qcfg->contains("bits")) {
            int qbits = static_cast<int>((*qcfg)["bits"].as_int(4));
            if (qbits != 4) {
                res.error = "Unsupported quantized model bits=" + std::to_string(qbits) +
                            " for ANE-Share builder (only 4-bit MLX or unquantized F16/BF16/F32 supported)";
                return res;
            }
        }
        if (tc.contains("hidden_act") && tc["hidden_act"].is_string()) {
            const std::string& act = tc["hidden_act"].as_string();
            if (!act.empty() && act != "silu" && act != "swiglu") {
                res.error = "Unsupported hidden_act=\"" + act + "\" for ANE MLP builder (only silu/swiglu supported)";
                return res;
            }
        }

        const bool is_qwen4exp_cfg = (tc.contains("model_type") && tc["model_type"].is_string() &&
                                      tc["model_type"].as_string() == "qwen4exp");
        const int64_t hid_i64   = tc["hidden_size"].as_int(0);
        int64_t inter_i64 = tc["intermediate_size"].as_int(0);
        if (is_qwen4exp_cfg) {
            const int64_t sh_i64 = tc["shared_expert_intermediate_size"].as_int(0);
            if (sh_i64 > 0) inter_i64 = sh_i64;
            else if (inter_i64 <= 0) inter_i64 = tc["moe_intermediate_size"].as_int(0);
        }
        const int64_t nl_i64    = tc["num_hidden_layers"].as_int(0);
        if (hid_i64 <= 0 || hid_i64 > 131072 || inter_i64 <= 0 || inter_i64 > 1048576 || nl_i64 <= 0 || nl_i64 > 4096) {
            res.error = "Invalid or missing MLP config dims in config.json: hidden_size=" + std::to_string(hid_i64) +
                        " intermediate_size=" + std::to_string(inter_i64) +
                        " num_hidden_layers=" + std::to_string(nl_i64);
            return res;
        }
        const uint32_t HID   = static_cast<uint32_t>(hid_i64);
        const uint32_t INTER = static_cast<uint32_t>(inter_i64);
        const int n_layers   = static_cast<int>(nl_i64);

        const uint32_t n_sb = choose_subblocks(INTER, opts.rows);
        if ((HID % 128u) != 0u || n_sb == 0u || (opts.rows <= 64 && HID < 512u)) {
            res.error = "Unsupported MLP dims for ANE-Share (rows=" + std::to_string(opts.rows) +
                        "): HID=" + std::to_string(HID) + " INTER=" + std::to_string(INTER) +
                        ((opts.rows <= 64 && (HID < 512u || INTER < 512u))
                             ? " (G=32 rows<=64 requires HID>=512 and SUB>=512; try --ane-rows 256)"
                             : "");
            return res;
        }
        if (fmt == "lut4" && HID >= 8192u) {
            std::fprintf(stderr,
                         "[ane-build] Warning: --format lut4 with HID=%u risks FP16 accumulation overflow before scaling; recommend --format nf4\n",
                         HID);
        }

        std::unordered_map<std::string, std::string> wmap;
        std::string shard_root_dir = opts.model_dir;
        std::string canon_model_dir = opts.model_dir;
        std::string model_fp;

        GgufModelMeta gguf_meta;
        if (is_gguf) {
            gguf_meta = parse_gguf_model(opts.model_dir);
            const bool is_qwen4exp = (gguf_meta.arch == "qwen4exp");
            if (gguf_meta.is_moe && !is_qwen4exp) {
                res.error = "ANE dense MLP builder is for dense models (MoE GGUF uses GPU MoE kernels)";
                return res;
            }
            shard_root_dir = gguf_meta.meta_dir;
            canon_model_dir = gguf_meta.shard_paths.front();
            model_fp = gguf_meta.fingerprint;
            for (const auto& te : gguf_meta.tensors) {
                if (is_qwen4exp) {
                    std::string mapped = map_qwen4exp_shexp_key(te.gguf_name);
                    if (!mapped.empty()) {
                        wmap.emplace(std::move(mapped), "gguf#" + std::to_string(te.shard_idx));
                    }
                } else if (te.quantize_to_q4 && !te.is_moe_3d) {
                    wmap.emplace(te.canonical_name + ".weight", "gguf#" + std::to_string(te.shard_idx));
                }
            }
        } else if (is_ollama) {
            OllamaManifest om = parse_ollama_manifest(opts.model_dir);
            shard_root_dir = om.blobs_dir;
            canon_model_dir = om.manifest_path;
            model_fp = om.fingerprint;
            for (const auto& kv : om.tensor_blobs) {
                wmap.emplace(kv.first, fs::path(kv.second).filename().string());
            }
        } else {
            std::string idx_path = opts.model_dir + "/model.safetensors.index.json";
            if (fs::is_regular_file(idx_path)) {
                Json idx = parse_json(read_file_to_string(idx_path));
                for (const auto& kv : idx["weight_map"].as_object()) {
                    wmap.emplace(kv.first, kv.second.as_string());
                }
            } else {
                std::vector<std::string> sf_files;
                std::error_code ec_sf;
                for (auto it = fs::directory_iterator(opts.model_dir, ec_sf);
                     !ec_sf && it != fs::directory_iterator(); it.increment(ec_sf)) {
                    std::error_code ec_f;
                    if (!it->is_regular_file(ec_f) || ec_f) continue;
                    std::string fn = it->path().filename().string();
                    if (fn.size() > 12u && fn.compare(fn.size() - 12u, 12u, ".safetensors") == 0) {
                        sf_files.push_back(std::move(fn));
                    }
                }
                std::sort(sf_files.begin(), sf_files.end());
                if (sf_files.empty()) {
                    res.error = "Could not find *.safetensors or model.safetensors.index.json in " + opts.model_dir;
                    return res;
                }
                for (const auto& fn : sf_files) {
                    RawShard sh;
                    if (!sh.open_file(opts.model_dir + "/" + fn)) {
                        res.error = "Could not open safetensors shard " + fn + " in " + opts.model_dir;
                        return res;
                    }
                    for (const auto& kv : sh.metas) wmap.emplace(kv.first, fn);
                }
            }
            std::error_code ec_canon;
            fs::path canon_mp = fs::weakly_canonical(fs::path(opts.model_dir), ec_canon);
            canon_model_dir = ec_canon ? opts.model_dir : canon_mp.string();
            model_fp = compute_model_fingerprint(opts.model_dir, wmap);
        }

        std::string pfx = "language_model.model.";
        if (!wmap.count(pfx + "layers.0.mlp.gate_proj.weight")) {
            if (wmap.count("model.language_model.layers.0.mlp.gate_proj.weight")) {
                pfx = "model.language_model.";
            } else {
                pfx = "model.";
            }
        }

        std::vector<int> layers = parse_layers_spec(opts.layers_spec, n_layers);
        res.total_layers = static_cast<int>(layers.size());

        const uint32_t PW = ((HID + 64u) / 64u) * 64u;
        const std::vector<uint8_t> coremldata_bytes = make_coremldata_bin(opts.rows, static_cast<int>(PW), static_cast<int>(HID), opts.conv4d);
        const size_t min_weight_bytes = (3ull * HID * INTER) / 2ull;
        const size_t min_inv1_bytes   = 64u + static_cast<size_t>(HID) * 2u;

        const std::string expected_meta = make_build_meta_string(
            canon_model_dir, model_fp, fmt, tag, opts.rows, opts.conv4d,
            HID, INTER, n_sb, opts.alpha, opts.max_sq_scale, opts.mse_clip);
        const std::string meta_path = out_dir + "/.ane_build_meta_" + tag;

        auto scan_cache = [&](std::vector<int>& out_todo, int& out_cached, bool& out_meta_match) {
            out_todo.clear();
            out_cached = 0;
            out_meta_match = false;
            std::error_code ec_d;
            if (!fs::is_directory(out_dir, ec_d) || ec_d) {
                out_todo = layers;
                return;
            }
            {
                std::ifstream mfs(meta_path, std::ios::binary);
                if (mfs) {
                    std::ostringstream mss;
                    mss << mfs.rdbuf();
                    out_meta_match = (mss.str() == expected_meta);
                }
            }
            if (!out_meta_match) {
                out_todo = layers;
                return;
            }
            for (int L : layers) {
                if (layer_cache_valid(out_dir, tag, L, coremldata_bytes.size(), min_weight_bytes, min_inv1_bytes)) {
                    ++out_cached;
                } else {
                    out_todo.push_back(L);
                }
            }
        };

        std::error_code ec;
        const bool out_dir_existed = fs::is_directory(out_dir, ec) && !ec;
        if (!out_dir_existed) {
            fs::create_directories(out_dir, ec);
            if (ec) {
                res.error = "Failed to create output directory: " + out_dir;
                return res;
            }
        }
        const bool created_out_dir = !out_dir_existed;

        // Serialize concurrent builds targeting the same (out_dir, tag) BEFORE scanning cache
        // or opening safetensors shards so concurrent invalidations cannot race with ShardPool!
        AdvisoryFileLock build_lock;
        if (!build_lock.acquire(out_dir + "/.ane_build_lock_" + tag)) {
            if (created_out_dir) {
                std::error_code ec_rm;
                fs::remove(out_dir, ec_rm); // only removes if empty
            }
            res.error = "Failed acquiring build lock in " + out_dir;
            return res;
        }
        cleanup_stale_tmp_entries(out_dir);

        std::vector<int> todo;
        int cached = 0;
        bool meta_match = false;
        scan_cache(todo, cached, meta_match);
        res.cached_layers = cached;
        if (todo.empty()) {
            res.ok = true;
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }

        ShardPool pool;
        const bool pool_ok = is_gguf
            ? pool.load_gguf(gguf_meta)
            : pool.load_needed(shard_root_dir, wmap, pfx, todo);
        if (!pool_ok) {
            if (created_out_dir) {
                cleanup_stale_tmp_entries(out_dir);
                std::error_code ec_rm;
                fs::remove_all(out_dir, ec_rm); // still holding build_lock!
            }
            res.error = "Failed opening safetensors shards in " + opts.model_dir;
            return res;
        }

        // Invalidate stale metadata and .hwx_manifest_<tag> before emitting new layer bundles
        if (!meta_match) {
            fs::remove(meta_path, ec);
        }
        fs::remove(out_dir + "/.hwx_manifest_" + tag, ec);

        const size_t est_blob_bytes = (3ull * HID * INTER) / 2ull + 2097152ull;
        int hw_thr = static_cast<int>(std::thread::hardware_concurrency());
        int max_auto_workers = std::min<int>(12, std::max<int>(4, hw_thr));
        if (est_blob_bytes > 268435456ull) max_auto_workers = std::min(max_auto_workers, 4);
        int req_workers = (opts.workers > 0) ? opts.workers : max_auto_workers;
        int n_workers = std::max(1, std::min<int>(req_workers, static_cast<int>(todo.size())));

        std::string arch = AneMlpEngine::detect_ane_arch();
        std::fprintf(stderr,
                     "[ane-build] Native C++ NEON streaming builder | ANE=%s | format=%s | tag=%s | layout=%s | rows=%d | dims=(%ux%u, %u sb) | workers=%d | building %zu/%d layers -> %s\n",
                     arch.empty() ? "unknown" : arch.c_str(), fmt.c_str(), tag.c_str(),
                     opts.conv4d ? "conv4d" : "linear2d", opts.rows,
                     HID, INTER, n_sb, n_workers, todo.size(), res.total_layers, out_dir.c_str());

        // Dynamic work-stealing queue with full exception safety & RAII thread join guard!
        std::atomic<size_t> next_todo{0};
        std::atomic<int> done_cnt{0};
        std::atomic<bool> failed{false};
        std::mutex err_mtx;
        std::string err_msg;

        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_workers));
        {
            ThreadJoinGuard join_guard{threads, failed, true};
            for (int wi = 0; wi < n_workers; ++wi) {
                threads.emplace_back([&]() {
                    try {
                        WorkerScratch ws;
                        ws.bw.reserve(est_blob_bytes);
                        while (!failed.load(std::memory_order_relaxed)) {
                            size_t ti = next_todo.fetch_add(1);
                            if (ti >= todo.size()) break;
                            int L = todo[ti];
                            bool ok = build_one_layer(
                                pool, wmap, pfx, coremldata_bytes, ws, out_dir, fmt, tag,
                                L, HID, INTER, n_sb, opts.rows, opts.conv4d, opts.alpha, opts.max_sq_scale, opts.mse_clip
                            );
                            if (!ok) {
                                failed.store(true, std::memory_order_relaxed);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (err_msg.empty()) err_msg = "Failed building ANE MLP layer L" + std::to_string(L);
                                break;
                            }
                            int c = done_cnt.fetch_add(1) + 1;
                            if (c == static_cast<int>(todo.size()) || (c % 8) == 0) {
                                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                                std::fprintf(stderr, "[ane-build] %d/%zu layers (%.1fs)\n", c, todo.size(), dt);
                            }
                        }
                    } catch (const std::exception& e) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (err_msg.empty()) err_msg = std::string("ANE worker exception: ") + e.what();
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (err_msg.empty()) err_msg = "ANE worker unknown exception";
                    }
                });
            }
            for (auto& th : threads) th.join();
            threads.clear();
            join_guard.dismiss();
        }

        res.built_layers = done_cnt.load();
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (failed.load()) {
            // Clean up newly-created directory WHILE STILL HOLDING build_lock so no concurrent
            // builder can race with removal; ~AdvisoryFileLock() releases the fd on return!
            cleanup_stale_tmp_entries(out_dir);
            if (created_out_dir) {
                std::error_code ec_rm;
                fs::remove_all(out_dir, ec_rm);
            }
            res.error = err_msg.empty() ? "ANE MLP build failed" : err_msg;
            return res;
        }

        // Atomically commit build metadata ONLY when every layer [0..n_layers-1] is certified valid
        // (never certify stale unbuilt layers after a partial `--layers 0-7` build!).
        bool all_layers_certified = (static_cast<int>(layers.size()) == n_layers);
        if (!all_layers_certified && meta_match) {
            all_layers_certified = true;
            for (int L = 0; L < n_layers; ++L) {
                if (!layer_cache_valid(out_dir, tag, L, coremldata_bytes.size(), min_weight_bytes, min_inv1_bytes)) {
                    all_layers_certified = false;
                    break;
                }
            }
        }
        if (all_layers_certified) {
            const std::string tmp_meta = meta_path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) +
                                         "." + std::to_string(g_tmp_seq.fetch_add(1, std::memory_order_relaxed));
            if (write_bytes_fd(tmp_meta, expected_meta.data(), expected_meta.size())) {
                std::error_code ec_rn;
                fs::rename(tmp_meta, meta_path, ec_rn);
                if (ec_rn) {
                    std::error_code ec_rm;
                    fs::remove(tmp_meta, ec_rm);
                }
            }
        }

        std::fprintf(stderr, "[ane-build] Built %d layers (+%d cached) in %.2fs -> %s\n",
                     res.built_layers, res.cached_layers, res.elapsed_sec, out_dir.c_str());
        res.ok = true;
        return res;
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }
}

} // namespace mi
