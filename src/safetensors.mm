#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "safetensors.hpp"
#include "gguf_loader.hpp"
#include "json.hpp"
#include "ollama_loader.hpp"

#include <cmath>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace fs = std::filesystem;

namespace mi {

namespace {

// Official HuggingFace safetensors specification caps header JSON at 100 MB (prevents OOM/DoS).
constexpr uint64_t kMaxSafetensorsHeaderBytes = 100ull * 1024ull * 1024ull;
constexpr size_t   kMaxReadFileBytes          = 256ull * 1024ull * 1024ull;

struct ShardLoadResult {
    bool has_shard = false;
    MappedShard shard;
    std::vector<id> aligned_copies;
    std::vector<std::pair<std::string, TensorView>> tensors;
    size_t mapped_bytes = 0;

    ShardLoadResult() = default;
    ShardLoadResult(ShardLoadResult&&) noexcept = default;
    ShardLoadResult& operator=(ShardLoadResult&&) noexcept = default;
    ShardLoadResult(const ShardLoadResult&) = delete;
    ShardLoadResult& operator=(const ShardLoadResult&) = delete;

    ~ShardLoadResult() {
        // Release ARC Metal buffers inside @autoreleasepool BEFORE dropping shard.region.
        // Each NoCopy MTLBuffer's deallocator also holds a shared_ptr<MmapRegion>, so munmap()
        // never runs while Metal or any external reference still owns a buffer!
        @autoreleasepool {
            tensors.clear();
            aligned_copies.clear();
            shard.mtl_buffer = nil;
            for (auto& sr : shard.sub_ranges) sr.mtl_buffer = nil;
            shard.sub_ranges.clear();
            shard.region.reset();
            shard.mmap_ptr = nullptr;
        }
    }
};

struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    std::atomic<bool>& abort_flag;
    bool abort_on_exit = true;

    ~ThreadJoinGuard() {
        if (abort_on_exit) {
            abort_flag.store(true, std::memory_order_release);
        }
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

bool matches_any_prefix(const std::string& key, const std::vector<std::string>& prefixes) {
    for (const auto& p : prefixes) {
        if (p == "*switch_mlp.") {
            if (key.rfind("mtp.", 0) != 0 && key.find(".layers.") != std::string::npos && key.find(".switch_mlp.") != std::string::npos) return true;
        } else if (key.rfind(p, 0) == 0) {
            return true;
        }
    }
    return false;
}

id<MTLBuffer> make_nocopy_weight_buffer(id<MTLDevice> device,
                                        std::shared_ptr<MmapRegion> region,
                                        size_t offset,
                                        size_t length) {
    if (!region || !region->ptr || region->ptr == MAP_FAILED || length == 0 ||
        offset > region->size || length > region->size - offset) {
        return nil;
    }
    void* buf_ptr = reinterpret_cast<uint8_t*>(region->ptr) + offset;
    __block std::shared_ptr<MmapRegion> owner = std::move(region);
    // Immutable model weights are strictly read-only on GPU -> Untracked avoids per-dispatch
    // driver hazard tracking across all layers while deallocator guarantees safe mmap lifetime!
    return [device newBufferWithBytesNoCopy:buf_ptr
                                     length:length
                                    options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                deallocator:^(void*, NSUInteger) {
                                    owner.reset();
                                }];
}

bool is_unaligned_q4_key(const std::string& key, DType dt) {
    auto ends_with = [](const std::string& s, const char* suf) {
        size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    };
    if (ends_with(key, ".weight") && dt == DType::U32) return true;
    if (ends_with(key, ".scales") && dt == DType::BF16) return true;
    if (ends_with(key, ".biases") && dt == DType::BF16) return true;
    return false;
}

size_t safetensors_dtype_nbytes(const std::string& s) {
    if (s == "F64" || s == "I64" || s == "U64") return 8u;
    if (s == "F32" || s == "I32" || s == "U32") return 4u;
    if (s == "F16" || s == "BF16" || s == "I16" || s == "U16") return 2u;
    if (s == "U8" || s == "I8" || s == "BOOL" || s == "F8_E4M3" || s == "F8_E5M2") return 1u;
    return 0u;
}

std::string resolve_safe_shard_path(const std::string& model_dir, const std::string& rel) {
    if (rel.empty() || rel.front() == '/' || rel.back() == '/' ||
        rel.find('\\') != std::string::npos || rel.find('\0') != std::string::npos) {
        throw std::runtime_error("Unsafe shard path in safetensors index: " + rel);
    }
    fs::path rel_p(rel);
    if (rel_p.is_absolute()) {
        throw std::runtime_error("Absolute shard path in safetensors index: " + rel);
    }
    for (const auto& part : rel_p) {
        if (part == "..") {
            throw std::runtime_error("Path traversal in safetensors index: " + rel);
        }
    }
    std::error_code ec;
    fs::path base_canon = fs::weakly_canonical(fs::path(model_dir), ec);
    if (ec) {
        throw std::runtime_error("Cannot canonicalize model directory: " + model_dir);
    }
    // Keep lexical confinement without dereferencing the leaf shard file so
    // HuggingFace Hub snapshot symlinks (snapshots/<rev>/*.safetensors -> ../../blobs/<sha>)
    // continue to work, while canonicalizing intermediate parent directories to block dir-symlink escapes.
    fs::path cand = (base_canon / rel_p).lexically_normal();
    fs::path rel_check = cand.lexically_relative(base_canon);
    if (rel_check.empty() || rel_check == "." || *rel_check.begin() == ".." ||
        cand.filename().empty() || cand.filename() == ".") {
        throw std::runtime_error("Shard path escapes model directory: " + rel);
    }
    fs::path parent_canon = fs::weakly_canonical(cand.parent_path(), ec);
    if (ec) {
        throw std::runtime_error("Cannot canonicalize shard parent directory: " + rel);
    }
    fs::path parent_rel = parent_canon.lexically_relative(base_canon);
    if (parent_rel.empty() || *parent_rel.begin() == "..") {
        throw std::runtime_error("Shard parent directory escapes model directory: " + rel);
    }
    return (parent_canon / cand.filename()).string();
}

void parse_checked_tensor_meta(const Json& info, size_t data_base, size_t file_size,
                               const std::string& path,
                               DType& out_dtype, size_t& out_elem_sz,
                               std::vector<int64_t>& out_shape,
                               size_t& out_raw_off, size_t& out_nbytes) {
    if (!info.is_object()) {
        throw std::runtime_error("Corrupt safetensors tensor entry in " + path);
    }
    if (!info.contains("dtype") || !info["dtype"].is_string()) {
        throw std::runtime_error("Missing/invalid safetensors dtype in " + path);
    }
    const std::string& dt_str = info["dtype"].as_string();
    size_t elem_sz = safetensors_dtype_nbytes(dt_str);
    if (elem_sz == 0u) {
        throw std::runtime_error("Unsupported safetensors dtype '" + dt_str + "' in " + path);
    }
    out_dtype = parse_dtype(dt_str);
    out_elem_sz = elem_sz;

    if (!info.contains("shape") || !info["shape"].is_array()) {
        throw std::runtime_error("Missing/invalid safetensors shape in " + path);
    }
    const auto& sh_arr = info["shape"].as_array();
    out_shape.clear();
    out_shape.reserve(sh_arr.size());
    uint64_t numel = 1u;
    for (const auto& dim : sh_arr) {
        if (!dim.is_int()) {
            throw std::runtime_error("Non-integer tensor dimension in " + path);
        }
        int64_t d = dim.as_int();
        if (d < 0) {
            throw std::runtime_error("Negative tensor dimension in " + path);
        }
        uint64_t du = static_cast<uint64_t>(d);
        if (du != 0u && numel > std::numeric_limits<uint64_t>::max() / du) {
            throw std::runtime_error("Tensor shape element-count overflow in " + path);
        }
        numel *= du;
        out_shape.push_back(d);
    }

    if (!info.contains("data_offsets") || !info["data_offsets"].is_array()) {
        throw std::runtime_error("Missing/invalid safetensors data_offsets in " + path);
    }
    const auto& offs = info["data_offsets"].as_array();
    if (offs.size() != 2 || !offs[0].is_int() || !offs[1].is_int()) {
        throw std::runtime_error("Corrupt safetensors data_offsets in " + path);
    }
    int64_t s64 = offs[0].as_int();
    int64_t e64 = offs[1].as_int();
    if (s64 < 0 || e64 < s64) {
        throw std::runtime_error("Corrupt safetensors negative/inverted data_offsets in " + path);
    }
    size_t s = static_cast<size_t>(s64);
    size_t e = static_cast<size_t>(e64);
    if (e > file_size - data_base) {
        throw std::runtime_error("Corrupt safetensors data_offsets out of bounds in " + path);
    }
    size_t nbytes = e - s;
    if (numel > std::numeric_limits<uint64_t>::max() / elem_sz ||
        numel * elem_sz != static_cast<uint64_t>(nbytes)) {
        throw std::runtime_error("Corrupt safetensors tensor byte size mismatch in " + path);
    }
    out_raw_off = data_base + s;
    out_nbytes = nbytes;
}

struct PackedCopyItem {
    size_t tensor_idx = 0;
    const uint8_t* src = nullptr;
    size_t nbytes = 0;
    size_t dst_off = 0;
};

void materialize_packed_copies(id<MTLDevice> device, std::vector<PackedCopyItem>& items,
                               size_t total_bytes, ShardLoadResult& out) {
    if (items.empty()) return;
    size_t alloc_len = std::max<size_t>(total_bytes, 64u);
    if (alloc_len > static_cast<size_t>([device maxBufferLength])) {
        throw std::runtime_error("Metal packed aligned copy buffer (" + std::to_string(alloc_len) +
                                 " bytes) exceeds maxBufferLength (" +
                                 std::to_string(static_cast<size_t>([device maxBufferLength])) + ")");
    }
    id<MTLBuffer> packed_buf =
        [device newBufferWithLength:alloc_len
                            options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    if (!packed_buf) {
        throw std::runtime_error("Metal packed aligned copy buffer allocation failed");
    }
    uint8_t* base = reinterpret_cast<uint8_t*>([packed_buf contents]);
    if (!base) {
        throw std::runtime_error("Metal packed aligned copy buffer returned null contents");
    }
    // Zero only inter-item alignment padding & trailing slack (avoids 2x full-buffer memory traffic)
    size_t cursor = 0;
    for (const auto& it : items) {
        if (it.dst_off > cursor) {
            std::memset(base + cursor, 0, it.dst_off - cursor);
        }
        if (it.nbytes > 0 && it.src) {
            std::memcpy(base + it.dst_off, it.src, it.nbytes);
        }
        cursor = it.dst_off + it.nbytes;
        TensorView& tv = out.tensors[it.tensor_idx].second;
        tv.buffer = packed_buf;
        tv.offset = it.dst_off;
        tv.host_ptr = base + it.dst_off;
    }
    if (alloc_len > cursor) {
        std::memset(base + cursor, 0, alloc_len - cursor);
    }
    out.aligned_copies.push_back(packed_buf);
    out.mapped_bytes += alloc_len;
    items.clear();
}

void enqueue_packed_copy(id<MTLDevice> device, std::vector<PackedCopyItem>& items,
                         size_t& packed_bytes, ShardLoadResult& out,
                         size_t tensor_idx, const uint8_t* src, size_t nbytes) {
    constexpr size_t kPackAlign = 64u;
    const size_t dev_max = static_cast<size_t>([device maxBufferLength]);
    const size_t chunk_limit = std::min<size_t>(256ull * 1024ull * 1024ull,
                                                dev_max > 0 ? dev_max : (256ull * 1024ull * 1024ull));
    const size_t slot_len = std::max<size_t>(nbytes, 16u);
    size_t dst_off = (packed_bytes + kPackAlign - 1u) & ~(kPackAlign - 1u);
    if (!items.empty() && (dst_off > chunk_limit || slot_len > chunk_limit - dst_off)) {
        materialize_packed_copies(device, items, packed_bytes, out);
        packed_bytes = 0;
        dst_off = 0;
    }
    items.push_back(PackedCopyItem{tensor_idx, src, nbytes, dst_off});
    packed_bytes = dst_off + slot_len;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { reset(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int new_fd = -1) {
        if (fd >= 0) ::close(fd);
        fd = new_fd;
    }
};

// Issue non-blocking macOS UBC read-ahead via fcntl(F_RDADVISE) in <=64 MiB chunks (fits 32-bit ra_count),
// atomically bounded by `budget` (if non-null) so multi-shard loads never thrash working set or stall boot.
void advise_fd_readahead(int fd, size_t offset, size_t length, std::atomic<size_t>* budget) {
    if (fd < 0 || length == 0) return;
    size_t to_advise = length;
    if (budget) {
        size_t cur = budget->load(std::memory_order_relaxed);
        while (true) {
            if (cur == 0) return;
            size_t claim = std::min(cur, length);
            if (budget->compare_exchange_weak(cur, cur - claim,
                                              std::memory_order_relaxed, std::memory_order_relaxed)) {
                to_advise = claim;
                break;
            }
        }
    }
#ifdef F_RDADVISE
    constexpr size_t kMaxChunk = 64ull * 1024ull * 1024ull; // <= INT_MAX, optimal XNU cluster size
    size_t pos = offset;
    size_t rem = to_advise;
    while (rem > 0) {
        size_t chunk = std::min(rem, kMaxChunk);
        struct radvisory rad{};
        rad.ra_offset = static_cast<off_t>(pos);
        rad.ra_count  = static_cast<int>(chunk);
        if (fcntl(fd, F_RDADVISE, &rad) != 0) break;
        pos += chunk;
        rem -= chunk;
    }
#else
    (void)offset;
    (void)to_advise;
#endif
}

size_t default_working_set_prefetch_budget(id<MTLDevice> device) {
    uint64_t ws = device ? [device recommendedMaxWorkingSetSize] : 0ull;
    if (ws == 0ull) return 8ull * 1024ull * 1024ull * 1024ull;
    // Cap async UBC read-ahead to 75% of GPU working set so large models never trigger VM thrash
    return static_cast<size_t>((ws / 4ull) * 3ull);
}

ShardLoadResult load_shard_isolated(id device_id, const std::string& path, const std::string& key_prefix,
                                    bool prefetch_now,
                                    const std::vector<std::string>& skip_prefixes,
                                    const std::vector<std::string>& include_prefixes,
                                    bool allow_unaligned_q4,
                                    bool allow_unaligned_bf16,
                                    std::atomic<size_t>* prefetch_budget = nullptr) {
    // Declare `out` BEFORE @autoreleasepool so ARC retains out's MTLBuffers across pool drain!
    ShardLoadResult out;
    @autoreleasepool {
        id<MTLDevice> device = device_id;
        ScopedFd fd(open(path.c_str(), O_RDONLY | O_NONBLOCK));
        if (fd.fd < 0) throw std::runtime_error("Cannot open safetensors: " + path);

        struct stat st{};
        if (fstat(fd.fd, &st) != 0) {
            throw std::runtime_error("fstat failed: " + path);
        }
        if (!S_ISREG(st.st_mode)) {
            throw std::runtime_error("Safetensors path is not a regular file: " + path);
        }
        if (st.st_size < static_cast<off_t>(sizeof(uint64_t))) {
            throw std::runtime_error("Corrupt safetensors file (too small): " + path);
        }
        size_t file_size = static_cast<size_t>(st.st_size);
        size_t page_size = static_cast<size_t>(getpagesize());
        size_t aligned_size = ((file_size + page_size - 1) / page_size) * page_size;

        void* ptr = mmap(nullptr, aligned_size, PROT_READ, MAP_SHARED, fd.fd, 0);
        if (ptr == MAP_FAILED) ptr = mmap(nullptr, aligned_size, PROT_READ, MAP_PRIVATE, fd.fd, 0);
        if (ptr == MAP_FAILED) {
            throw std::runtime_error("mmap failed for " + path);
        }
        // Immediately wrap mmap in RAII shared_ptr<MmapRegion>; captured by every NoCopy MTLBuffer deallocator.
        auto region = std::make_shared<MmapRegion>(ptr, aligned_size);

        uint64_t header_len = 0;
        std::memcpy(&header_len, ptr, sizeof(uint64_t));
        if (header_len == 0u || header_len > kMaxSafetensorsHeaderBytes ||
            header_len > file_size - sizeof(uint64_t)) {
            throw std::runtime_error("Corrupt or oversized safetensors header in " + path);
        }
        std::string_view hdr_sv(reinterpret_cast<const char*>(ptr) + 8, static_cast<size_t>(header_len));
        Json hdr = parse_json(hdr_sv);
        if (!hdr.is_object()) {
            throw std::runtime_error("Corrupt safetensors header (not an object): " + path);
        }
        size_t data_base = 8 + static_cast<size_t>(header_len);

        const size_t raw_max_buf = static_cast<size_t>([device maxBufferLength]);
        const size_t max_buf_len = (raw_max_buf >= page_size)
            ? (raw_max_buf & ~(page_size - 1u))
            : raw_max_buf;

        const bool selective = !skip_prefixes.empty() || !include_prefixes.empty();
        const bool use_subranges = selective || (max_buf_len > 0 && aligned_size > max_buf_len);
        auto keep_key = [&](const std::string& full_key) -> bool {
            if (!include_prefixes.empty() && !matches_any_prefix(full_key, include_prefixes)) return false;
            if (!skip_prefixes.empty() && matches_any_prefix(full_key, skip_prefixes)) return false;
            return true;
        };

        std::atomic<size_t> local_budget{0};
        if (prefetch_now && !prefetch_budget) {
            local_budget.store(default_working_set_prefetch_budget(device), std::memory_order_relaxed);
            prefetch_budget = &local_budget;
        }

        if (use_subranges) {
            struct PendingTensor {
                std::string full_key;
                DType dtype;
                size_t elem_sz;
                std::vector<int64_t> shape;
                size_t raw_off;
                size_t nbytes;
            };
            std::vector<PendingTensor> kept;
            std::vector<std::pair<size_t, size_t>> ranges;
            for (const auto& [k, info] : hdr.as_object()) {
                if (k == "__metadata__") continue;
                std::string full_key = key_prefix.empty() ? k : (key_prefix + k);
                if (!keep_key(full_key)) continue;
                size_t raw_off = 0, nbytes = 0, elem_sz = 1;
                PendingTensor pt;
                pt.full_key = std::move(full_key);
                parse_checked_tensor_meta(info, data_base, file_size, path,
                                          pt.dtype, elem_sz, pt.shape, raw_off, nbytes);
                pt.elem_sz = elem_sz;
                pt.raw_off = raw_off;
                pt.nbytes = nbytes;
                if (nbytes > 0) {
                    size_t p_lo = raw_off & ~(page_size - 1u);
                    size_t p_hi = ((raw_off + nbytes + page_size - 1u) / page_size) * page_size;
                    p_hi = std::min(p_hi, aligned_size);
                    if (max_buf_len > 0 && (p_hi - p_lo) > max_buf_len) {
                        throw std::runtime_error("Tensor '" + pt.full_key + "' (" + std::to_string(p_hi - p_lo) +
                                                 " bytes) exceeds Metal maxBufferLength (" +
                                                 std::to_string(max_buf_len) + ") in " + path);
                    }
                    ranges.emplace_back(p_lo, p_hi);
                }
                kept.push_back(std::move(pt));
            }
            if (kept.empty()) {
                return out; // `region` unmaps and `fd` closes cleanly on scope exit
            }
            std::sort(ranges.begin(), ranges.end());
            std::vector<std::pair<size_t, size_t>> merged;
            for (const auto& r : ranges) {
                if (merged.empty() || r.first > merged.back().second) {
                    merged.push_back(r);
                } else {
                    size_t new_hi = std::max(merged.back().second, r.second);
                    if (max_buf_len > 0 && (new_hi - merged.back().first) > max_buf_len) {
                        // Start a new page-aligned sub-range bounded by maxBufferLength
                        merged.push_back(r);
                    } else {
                        merged.back().second = new_hi;
                    }
                }
            }

            out.shard.path = path;
            out.shard.region = region;
            out.shard.mmap_ptr = ptr;
            out.shard.file_size = file_size;
            out.shard.mapped_size = aligned_size;
            out.shard.mtl_buffer = nil;

            for (const auto& [r_lo, r_hi] : merged) {
                size_t r_len = r_hi - r_lo;
                if (prefetch_now && r_lo < file_size) {
                    size_t file_len = std::min(r_len, file_size - r_lo);
                    advise_fd_readahead(fd.fd, r_lo, file_len, prefetch_budget);
                }
                id<MTLBuffer> sub_buf = make_nocopy_weight_buffer(device, region, r_lo, r_len);
                if (!sub_buf) {
                    throw std::runtime_error("Metal newBufferWithBytesNoCopy sub-range failed for " + path +
                                             " (offset=" + std::to_string(r_lo) + ", len=" + std::to_string(r_len) + ")");
                }
                out.shard.sub_ranges.push_back(MappedSubRange{r_lo, r_len, sub_buf});
                out.mapped_bytes += r_len;
            }
            fd.reset();

            out.tensors.reserve(kept.size());
            const size_t n_sr = out.shard.sub_ranges.size();
            std::vector<size_t> item_sr(kept.size(), n_sr);
            std::vector<uint8_t> item_packed(kept.size(), 0);
            std::vector<size_t> sr_direct_bytes(n_sr, 0);
            std::vector<size_t> sr_packed_bytes(n_sr, 0);

            for (size_t i = 0; i < kept.size(); ++i) {
                auto& pt = kept[i];
                TensorView tv;
                tv.dtype = pt.dtype;
                tv.shape = std::move(pt.shape);
                tv.nbytes = pt.nbytes;

                if (pt.nbytes == 0 || n_sr == 0) {
                    item_packed[i] = 1;
                } else {
                    size_t lo = 0, hi = n_sr;
                    while (lo + 1 < hi) {
                        size_t mid = (lo + hi) >> 1;
                        if (out.shard.sub_ranges[mid].offset <= pt.raw_off) lo = mid;
                        else hi = mid;
                    }
                    // Verify [raw_off, raw_off + nbytes] fits in selected sub-range (handles 1-page split overlap)
                    while (lo > 0 &&
                           (pt.raw_off < out.shard.sub_ranges[lo].offset ||
                            pt.raw_off + pt.nbytes > out.shard.sub_ranges[lo].offset + out.shard.sub_ranges[lo].length)) {
                        --lo;
                    }
                    const MappedSubRange& sr = out.shard.sub_ranges[lo];
                    if (pt.raw_off < sr.offset || pt.raw_off + pt.nbytes > sr.offset + sr.length) {
                        throw std::runtime_error("Internal error: tensor '" + pt.full_key +
                                                 "' outside mapped sub-ranges in " + path);
                    }
                    tv.offset = pt.raw_off - sr.offset;
                    tv.host_ptr = reinterpret_cast<const uint8_t*>(ptr) + pt.raw_off;
                    tv.buffer = sr.mtl_buffer;
                    item_sr[i] = lo;

                    // Byte-element tensors (U8 / F8_E4M3) have 1-byte natural alignment and use byte-safe
                    // packed_uchar loads in kernels -> zero-copy MAP_SHARED without multi-GiB aligned_copies!
                    size_t req_align = (tv.dtype == DType::U8 || tv.dtype == DType::F8_E4M3)
                        ? 1u
                        : std::max<size_t>(4, pt.elem_sz);
                    bool skip_copy = (allow_unaligned_q4 && is_unaligned_q4_key(pt.full_key, tv.dtype)) ||
                                     (allow_unaligned_bf16 && (tv.dtype == DType::BF16 || tv.dtype == DType::F16) &&
                                      ((tv.offset & 1u) == 0u));
                    if (!skip_copy && (tv.offset % req_align != 0)) {
                        item_packed[i] = 1;
                        sr_packed_bytes[lo] += tv.nbytes;
                    } else {
                        sr_direct_bytes[lo] += tv.nbytes;
                    }
                }
                out.tensors.emplace_back(std::move(pt.full_key), std::move(tv));
            }

            // If a sub-range already copies more bytes into aligned_copies than stay direct (e.g. safetensors
            // data_base % 4 == 2 where all U32 Q4 weights need 4B alignment while tiny BF16 scales stay direct),
            // promote the remaining direct tensors too so the whole sub-range mmap is released instead of ~2x RAM!
            std::vector<bool> subrange_used(n_sr, false);
            std::vector<uint8_t> drop_sr(n_sr, 0);
            for (size_t s = 0; s < n_sr; ++s) {
                if (sr_packed_bytes[s] > 0 && sr_packed_bytes[s] > sr_direct_bytes[s]) {
                    drop_sr[s] = 1;
                }
            }
            std::vector<PackedCopyItem> packed_items;
            size_t packed_bytes = 0;
            for (size_t i = 0; i < out.tensors.size(); ++i) {
                const size_t lo = item_sr[i];
                const bool need_packed = item_packed[i] || (lo < n_sr && drop_sr[lo]);
                if (need_packed) {
                    const TensorView& tv = out.tensors[i].second;
                    const uint8_t* copy_src = (tv.nbytes > 0) ? tv.host_ptr : nullptr;
                    enqueue_packed_copy(device, packed_items, packed_bytes, out, i, copy_src, tv.nbytes);
                } else if (lo < n_sr) {
                    subrange_used[lo] = true;
                }
            }
            materialize_packed_copies(device, packed_items, packed_bytes, out);

            // Drop any sub-ranges whose tensors were 100% copied into aligned_copies_ (prevents retaining unused mmaps)
            std::vector<MappedSubRange> live_ranges;
            live_ranges.reserve(out.shard.sub_ranges.size());
            for (size_t i = 0; i < out.shard.sub_ranges.size(); ++i) {
                if (subrange_used[i]) {
                    live_ranges.push_back(std::move(out.shard.sub_ranges[i]));
                } else {
                    out.mapped_bytes -= std::min(out.mapped_bytes, out.shard.sub_ranges[i].length);
                    out.shard.sub_ranges[i].mtl_buffer = nil;
                }
            }
            out.shard.sub_ranges = std::move(live_ranges);
            if (out.shard.sub_ranges.empty()) {
                out.shard.region.reset();
                out.shard.mmap_ptr = nullptr;
            }
            out.has_shard = true;
            return out;
        }

        if (prefetch_now) {
            advise_fd_readahead(fd.fd, 0, file_size, prefetch_budget);
        }
        fd.reset();

        id<MTLBuffer> mtl_buf = make_nocopy_weight_buffer(device, region, 0, aligned_size);
        if (!mtl_buf) {
            throw std::runtime_error("Metal newBufferWithBytesNoCopy failed for " + path +
                                     " (size=" + std::to_string(aligned_size) + ")");
        }

        out.shard.path = path;
        out.shard.region = region;
        out.shard.mmap_ptr = ptr;
        out.shard.file_size = file_size;
        out.shard.mapped_size = aligned_size;
        out.shard.mtl_buffer = mtl_buf;
        out.mapped_bytes = file_size;

        std::vector<uint8_t> item_packed;
        size_t total_packed_bytes = 0;
        size_t total_direct_bytes = 0;
        for (const auto& [k, info] : hdr.as_object()) {
            if (k == "__metadata__") continue;
            std::string full_key = key_prefix.empty() ? k : (key_prefix + k);
            TensorView tv;
            size_t raw_off = 0, nbytes = 0, elem_sz = 1;
            parse_checked_tensor_meta(info, data_base, file_size, path,
                                      tv.dtype, elem_sz, tv.shape, raw_off, nbytes);
            tv.offset = raw_off;
            tv.nbytes = nbytes;
            tv.host_ptr = reinterpret_cast<const uint8_t*>(ptr) + tv.offset;
            tv.buffer = mtl_buf;

            size_t req_align = (tv.dtype == DType::U8 || tv.dtype == DType::F8_E4M3)
                ? 1u
                : std::max<size_t>(4, elem_sz);
            bool skip_copy = (allow_unaligned_q4 && is_unaligned_q4_key(full_key, tv.dtype)) ||
                             (allow_unaligned_bf16 && (tv.dtype == DType::BF16 || tv.dtype == DType::F16) &&
                              ((tv.offset & 1u) == 0u));
            // 0-byte tensors at exact page-aligned EOF would have offset == [mtl_buf length] (invalid in Metal)
            bool need_packed = (tv.nbytes == 0) || (!skip_copy && (tv.offset % req_align != 0));
            if (need_packed) total_packed_bytes += tv.nbytes;
            else             total_direct_bytes += tv.nbytes;
            item_packed.push_back(need_packed ? 1u : 0u);
            out.tensors.emplace_back(std::move(full_key), std::move(tv));
        }
        // If >50% of tensor bytes already require aligned copies (e.g. data_base % 4 == 2 where all U32 Q4
        // weights are copied while small BF16 scales/biases stayed direct), copy the small remainder too so
        // the whole-shard mmap is released rather than retaining ~2x RAM!
        const bool drop_whole_mmap = (total_packed_bytes > 0 && total_packed_bytes > total_direct_bytes);
        bool any_direct = false;
        std::vector<PackedCopyItem> packed_items;
        size_t packed_bytes = 0;
        for (size_t i = 0; i < out.tensors.size(); ++i) {
            const bool need_packed = drop_whole_mmap || item_packed[i];
            if (need_packed) {
                const TensorView& tv = out.tensors[i].second;
                const uint8_t* copy_src = (tv.nbytes > 0) ? tv.host_ptr : nullptr;
                enqueue_packed_copy(device, packed_items, packed_bytes, out, i, copy_src, tv.nbytes);
            } else {
                any_direct = true;
            }
        }
        materialize_packed_copies(device, packed_items, packed_bytes, out);
        if (out.tensors.empty()) {
            out.shard.mtl_buffer = nil;
            out.shard.region.reset();
            out.shard.mmap_ptr = nullptr;
            out.mapped_bytes = 0;
            return out;
        }
        if (!any_direct) {
            // Every tensor was copied into aligned_copies_; release unused whole-shard NoCopy buffer & mmap!
            out.mapped_bytes -= std::min(out.mapped_bytes, file_size);
            out.shard.mtl_buffer = nil;
            out.shard.region.reset();
            out.shard.mmap_ptr = nullptr;
        }
        out.has_shard = true;
    }
    return out;
}

inline float read_scalar_raw(const uint8_t* p, DType dt, size_t idx) {
    if (dt == DType::BF16) {
        uint16_t raw = 0;
        std::memcpy(&raw, p + idx * 2u, 2);
        uint32_t u = static_cast<uint32_t>(raw) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    } else if (dt == DType::F16) {
        __fp16 h;
        std::memcpy(&h, p + idx * 2u, 2);
        return static_cast<float>(h);
    } else {
        float f = 0.0f;
        std::memcpy(&f, p + idx * 4u, 4);
        return f;
    }
}

} // namespace

std::string read_file_to_string(const std::string& path) {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        throw std::runtime_error("Not a regular file: " + path);
    }
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > kMaxReadFileBytes) {
        throw std::runtime_error("File exceeds maximum read size (" + std::to_string(kMaxReadFileBytes) +
                                 " bytes): " + path);
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open file: " + path);
    auto sz = ifs.tellg();
    if (sz < 0) throw std::runtime_error("Cannot determine size of file: " + path);
    if (static_cast<uint64_t>(sz) > kMaxReadFileBytes) {
        throw std::runtime_error("File exceeds maximum read size: " + path);
    }
    std::string out(static_cast<size_t>(sz), '\0');
    ifs.seekg(0);
    if (sz > 0) {
        ifs.read(out.data(), sz);
        if (ifs.gcount() != sz) {
            throw std::runtime_error("Short read on file: " + path);
        }
    }
    return out;
}

DType parse_dtype(const std::string& s) {
    if (s == "F32") return DType::F32;
    if (s == "F16") return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "U32") return DType::U32;
    if (s == "I32") return DType::I32;
    if (s == "U8") return DType::U8;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    return DType::UNKNOWN;
}

size_t dtype_size(DType d) {
    switch (d) {
        case DType::F32:
        case DType::U32:
        case DType::I32: return 4;
        case DType::F16:
        case DType::BF16: return 2;
        case DType::U8:
        case DType::F8_E4M3: return 1;
        default: return 1;
    }
}

MmapRegion::~MmapRegion() {
    if (ptr && ptr != MAP_FAILED && size > 0) {
        munmap(ptr, size);
        ptr = nullptr;
        size = 0;
    }
}

SafetensorsStore::~SafetensorsStore() {
    // Release Metal NoCopy buffers inside @autoreleasepool BEFORE releasing shard MmapRegion refs.
    // Even if external callers or in-flight GPU CBs still retain a TensorView::buffer, its deallocator
    // retains its own shared_ptr<MmapRegion>, guaranteeing munmap() never races GPU execution!
    @autoreleasepool {
        tensors_.clear();
        aligned_copies_.clear();
        for (auto& sh : shards_) {
            sh.mtl_buffer = nil;
            for (auto& sr : sh.sub_ranges) sr.mtl_buffer = nil;
            sh.sub_ranges.clear();
            sh.region.reset();
            sh.mmap_ptr = nullptr;
        }
        shards_.clear();
    }
}

namespace {

std::vector<ShardLoadResult> load_shards_parallel(id device_id,
                                                  const std::vector<std::string>& files,
                                                  bool prefetch_now,
                                                  const std::vector<std::string>& skip_prefixes,
                                                  const std::vector<std::string>& include_prefixes,
                                                  bool allow_unaligned_q4,
                                                  bool allow_unaligned_bf16) {
    std::vector<ShardLoadResult> results(files.size());
    std::atomic<size_t> prefetch_budget{
        prefetch_now ? default_working_set_prefetch_budget((id<MTLDevice>)device_id) : 0u
    };
    if (files.size() == 1u) {
        results[0] = load_shard_isolated(device_id, files[0], "", prefetch_now,
                                         skip_prefixes, include_prefixes,
                                         allow_unaligned_q4, allow_unaligned_bf16,
                                         prefetch_now ? &prefetch_budget : nullptr);
        return results;
    }

    std::atomic<size_t> next_i{0};
    std::atomic<bool> abort_flag{false};
    std::mutex exc_mtx;
    std::exception_ptr first_exc = nullptr;
    size_t n_thr = std::min<size_t>(4u, files.size());
    std::vector<std::thread> threads;
    threads.reserve(n_thr);
    {
        // RAII join guard ensures partial thread-launch exceptions join live threads cleanly (never std::terminate!)
        ThreadJoinGuard join_guard{threads, abort_flag};
        for (size_t ti = 0; ti < n_thr; ++ti) {
            threads.emplace_back([&]() {
                @autoreleasepool {
                    while (!abort_flag.load(std::memory_order_acquire)) {
                        size_t idx = next_i.fetch_add(1);
                        if (idx >= files.size()) break;
                        try {
                            results[idx] = load_shard_isolated(device_id, files[idx], "", prefetch_now,
                                                               skip_prefixes, include_prefixes,
                                                               allow_unaligned_q4, allow_unaligned_bf16,
                                                               prefetch_now ? &prefetch_budget : nullptr);
                        } catch (...) {
                            abort_flag.store(true, std::memory_order_release);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!first_exc) first_exc = std::current_exception();
                            break;
                        }
                    }
                }
            });
        }
        // All workers launched cleanly: let them run all shards to completion (only abort if launch threw or a worker fails).
        join_guard.abort_on_exit = false;
    }

    if (first_exc) {
        // ShardLoadResult::~ShardLoadResult() safely releases all MTLBuffers & MmapRegions on unwind
        std::rethrow_exception(first_exc);
    }
    return results;
}

const Json::Object& parse_checked_weight_map(const std::string& index_path, Json& out_idx) {
    out_idx = parse_json(read_file_to_string(index_path));
    if (!out_idx.is_object() || !out_idx.contains("weight_map") || !out_idx["weight_map"].is_object()) {
        throw std::runtime_error("Corrupt safetensors index (missing/invalid weight_map): " + index_path);
    }
    return out_idx["weight_map"].as_object();
}

} // namespace

void SafetensorsStore::load_file(id device_id, const std::string& path, const std::string& key_prefix,
                                 bool prefetch_now, const std::vector<std::string>& skip_prefixes,
                                 bool allow_unaligned_q4, bool allow_unaligned_bf16) {
    ShardLoadResult r = load_shard_isolated(device_id, path, key_prefix, prefetch_now, skip_prefixes, {},
                                            allow_unaligned_q4, allow_unaligned_bf16);
    if (!r.has_shard) return;
    shards_.reserve(shards_.size() + 1u);
    aligned_copies_.reserve(aligned_copies_.size() + r.aligned_copies.size());
    tensors_.reserve(tensors_.size() + r.tensors.size());
    shards_.push_back(std::move(r.shard));
    for (auto& c : r.aligned_copies) aligned_copies_.push_back(c);
    for (auto& kv : r.tensors) tensors_[std::move(kv.first)] = std::move(kv.second);
    total_mapped_bytes_ += r.mapped_bytes;
}

void SafetensorsStore::load_dir(id device_id, const std::string& dir, const std::vector<std::string>& skip_prefixes,
                                bool prefetch_now, bool allow_unaligned_q4, bool allow_unaligned_bf16) {
    if (is_gguf_model_spec(dir)) {
        bool skips_mtp = false;
        for (const auto& p : skip_prefixes) {
            if (p == "mtp.") { skips_mtp = true; break; }
        }
        if (!skips_mtp) {
            std::vector<std::string> base_skips = skip_prefixes;
            base_skips.push_back("mtp.");
            load_gguf(device_id, dir, base_skips, {});
            load_gguf(device_id, dir, {}, {"mtp."});
        } else {
            load_gguf(device_id, dir, skip_prefixes, {});
        }
        return;
    }
    if (is_ollama_model_spec(dir)) {
        bool skips_mtp = false;
        for (const auto& p : skip_prefixes) {
            if (p == "mtp.") { skips_mtp = true; break; }
        }
        if (!skips_mtp) {
            // Keep the ~13.4 GiB main weights cache key identical across MTP, DFlash2, and GPU-only
            // modes, loading the ~220 MiB bundled mtp.* tensors in a tiny second pass (0 GB duplication).
            std::vector<std::string> base_skips = skip_prefixes;
            base_skips.push_back("mtp.");
            load_ollama(device_id, dir, base_skips, {});
            load_ollama(device_id, dir, {}, {"mtp."});
        } else {
            load_ollama(device_id, dir, skip_prefixes, {});
        }
        return;
    }
    std::string index_path = dir + "/model.safetensors.index.json";
    std::set<std::string> shard_files;
    std::error_code ec_idx;
    if (fs::is_regular_file(index_path, ec_idx) && !ec_idx) {
        Json idx;
        bool all_exist = true;
        for (const auto& [k, v] : parse_checked_weight_map(index_path, idx)) {
            if (!v.is_string()) {
                throw std::runtime_error("Non-string shard path in weight_map for key '" + k + "' in " + index_path);
            }
            if (!matches_any_prefix(k, skip_prefixes)) {
                std::string sp = resolve_safe_shard_path(dir, v.as_string());
                std::error_code ec_s;
                if (!fs::is_regular_file(sp, ec_s) || ec_s) {
                    all_exist = false;
                    break;
                }
                shard_files.insert(std::move(sp));
            }
        }
        if (!all_exist) {
            // Some HF/MLX single-file conversions leave behind a stale multi-shard index.json:
            // fall back cleanly to actual *.safetensors files on disk!
            shard_files.clear();
        }
    }
    if (shard_files.empty()) {
        for (const auto& entry : fs::directory_iterator(dir)) {
            std::error_code ec_e;
            if (!entry.is_regular_file(ec_e) || ec_e) continue;
            if (entry.path().extension() == ".safetensors") {
                std::string fname = entry.path().filename().string();
                if (fname.find("mtp") != std::string::npos) continue;
                shard_files.insert(entry.path().string());
            }
        }
    }

    if (shard_files.empty()) {
        throw std::runtime_error("No safetensors shards found in: " + dir);
    }

    std::vector<std::string> files(shard_files.begin(), shard_files.end());
    auto results = load_shards_parallel(device_id, files, prefetch_now, skip_prefixes, {},
                                        allow_unaligned_q4, allow_unaligned_bf16);

    size_t add_shards = 0, add_copies = 0, add_tensors = 0;
    for (const auto& r : results) {
        if (!r.has_shard) continue;
        ++add_shards;
        add_copies += r.aligned_copies.size();
        add_tensors += r.tensors.size();
    }
    shards_.reserve(shards_.size() + add_shards);
    aligned_copies_.reserve(aligned_copies_.size() + add_copies);
    tensors_.reserve(tensors_.size() + add_tensors);

    for (auto& r : results) {
        if (!r.has_shard) continue;
        shards_.push_back(std::move(r.shard));
        for (auto& c : r.aligned_copies) aligned_copies_.push_back(c);
        for (auto& kv : r.tensors) tensors_[std::move(kv.first)] = std::move(kv.second);
        total_mapped_bytes_ += r.mapped_bytes;
    }
}

void SafetensorsStore::load_dir_only(id device_id, const std::string& dir,
                                     const std::vector<std::string>& include_prefixes,
                                     bool prefetch_now, bool allow_unaligned_q4,
                                     bool allow_unaligned_bf16) {
    if (include_prefixes.empty()) return;
    if (is_gguf_model_spec(dir)) {
        load_gguf(device_id, dir, {}, include_prefixes);
        return;
    }
    if (is_ollama_model_spec(dir)) {
        load_ollama(device_id, dir, {}, include_prefixes);
        return;
    }
    std::string index_path = dir + "/model.safetensors.index.json";
    std::set<std::string> shard_files;
    std::error_code ec_idx;
    if (fs::is_regular_file(index_path, ec_idx) && !ec_idx) {
        Json idx;
        bool all_exist = true;
        for (const auto& [k, v] : parse_checked_weight_map(index_path, idx)) {
            if (!v.is_string()) {
                throw std::runtime_error("Non-string shard path in weight_map for key '" + k + "' in " + index_path);
            }
            if (matches_any_prefix(k, include_prefixes)) {
                std::string sp = resolve_safe_shard_path(dir, v.as_string());
                std::error_code ec_s;
                if (!fs::is_regular_file(sp, ec_s) || ec_s) {
                    all_exist = false;
                    break;
                }
                shard_files.insert(std::move(sp));
            }
        }
        if (!all_exist) shard_files.clear();
    }
    if (shard_files.empty()) {
        for (const auto& entry : fs::directory_iterator(dir)) {
            std::error_code ec_e;
            if (!entry.is_regular_file(ec_e) || ec_e) continue;
            if (entry.path().extension() == ".safetensors") {
                shard_files.insert(entry.path().string());
            }
        }
    }
    if (shard_files.empty()) return;

    std::vector<std::string> files(shard_files.begin(), shard_files.end());
    auto results = load_shards_parallel(device_id, files, prefetch_now, {}, include_prefixes,
                                        allow_unaligned_q4, allow_unaligned_bf16);

    size_t add_shards = 0, add_copies = 0, add_tensors = 0;
    for (const auto& r : results) {
        if (!r.has_shard) continue;
        ++add_shards;
        add_copies += r.aligned_copies.size();
        add_tensors += r.tensors.size();
    }
    shards_.reserve(shards_.size() + add_shards);
    aligned_copies_.reserve(aligned_copies_.size() + add_copies);
    tensors_.reserve(tensors_.size() + add_tensors);

    for (auto& r : results) {
        if (!r.has_shard) continue;
        shards_.push_back(std::move(r.shard));
        for (auto& c : r.aligned_copies) aligned_copies_.push_back(c);
        for (auto& kv : r.tensors) tensors_[std::move(kv.first)] = std::move(kv.second);
        total_mapped_bytes_ += r.mapped_bytes;
    }
}

namespace {

inline bool ollama_ends_with(const std::string& s, const char* suf) {
    size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

inline bool is_qwen35_plus1_norm(const std::string& key) {
    if (ollama_ends_with(key, ".linear_attn.norm.weight")) return false;
    return ollama_ends_with(key, ".input_layernorm.weight") ||
           ollama_ends_with(key, ".post_attention_layernorm.weight") ||
           ollama_ends_with(key, ".q_norm.weight") ||
           ollama_ends_with(key, ".k_norm.weight") ||
           ollama_ends_with(key, ".pre_fc_norm_embedding.weight") ||
           ollama_ends_with(key, ".pre_fc_norm_hidden.weight") ||
           ollama_ends_with(key, ".norm.weight") ||
           key == "norm.weight";
}

inline uint16_t ollama_f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

inline float ollama_read_float(const uint8_t* base, DType dt, size_t idx) {
    if (dt == DType::BF16) {
        uint16_t raw = 0;
        std::memcpy(&raw, base + idx * 2u, 2);
        uint32_t u = static_cast<uint32_t>(raw) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    } else if (dt == DType::F16) {
        __fp16 h;
        std::memcpy(&h, base + idx * 2u, 2);
        return static_cast<float>(h);
    } else {
        float f = 0.0f;
        std::memcpy(&f, base + idx * 4u, 4);
        return f;
    }
}

bool read_safetensors_header_only(const std::string& path, Json& out_hdr, size_t& out_data_base, size_t& out_file_size) {
    ScopedFd fd(::open(path.c_str(), O_RDONLY));
    if (fd.fd < 0) return false;
    struct stat st{};
    if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(uint64_t))) {
        return false;
    }
    out_file_size = static_cast<size_t>(st.st_size);
    uint64_t hlen = 0;
    if (::pread(fd.fd, &hlen, sizeof(hlen), 0) != static_cast<ssize_t>(sizeof(hlen))) return false;
    if (hlen == 0u || hlen > kMaxSafetensorsHeaderBytes || hlen > out_file_size - sizeof(uint64_t)) return false;
    std::string hbuf(static_cast<size_t>(hlen), '\0');
    size_t got = 0;
    while (got < static_cast<size_t>(hlen)) {
        ssize_t n = ::pread(fd.fd, hbuf.data() + got, static_cast<size_t>(hlen) - got, static_cast<off_t>(8u + got));
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    out_hdr = parse_json(hbuf);
    if (!out_hdr.is_object()) return false;
    out_data_base = 8u + static_cast<size_t>(hlen);
    return true;
}

inline uint64_t ollama_fnv1a(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

// -1 = disabled (--no-ollama-cache / RAWMETAL_OLLAMA_CACHE=0),
//  0 = auto-read if cache exists, else 0-SSD RAM repack (default),
// +1 = read or build persistent zero-copy mmap cache (--ollama-cache / RAWMETAL_OLLAMA_CACHE=1)
int ollama_cache_mode() {
    const char* env = std::getenv("RAWMETAL_OLLAMA_CACHE");
    if (!env || env[0] == '\0') return 0;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) return -1;
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) return 1;
    return 0;
}

std::string q4_cache_path_for(const std::string& display_name,
                              const std::string& fingerprint,
                              const std::vector<std::string>& skip_prefixes,
                              const std::vector<std::string>& include_prefixes) {
    std::string root;
    if (const char* cd = std::getenv("RAWMETAL_CACHE_DIR"); cd && cd[0] != '\0') {
        root = std::string(cd) + "/ollama-q4";
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        root = std::string(home) + "/.cache/rawmetal/ollama-q4";
    } else {
        return "";
    }
    uint64_t fh = 14695981039346656037ull;
    const char tag[] = "MMQ4C001";
    fh = ollama_fnv1a(fh, tag, sizeof(tag) - 1u);
    uint32_t ns = static_cast<uint32_t>(skip_prefixes.size());
    uint32_t ni = static_cast<uint32_t>(include_prefixes.size());
    fh = ollama_fnv1a(fh, &ns, sizeof(ns));
    for (const auto& s : skip_prefixes) {
        fh = ollama_fnv1a(fh, s.data(), s.size());
        uint8_t sep = 0xFFu;
        fh = ollama_fnv1a(fh, &sep, 1);
    }
    fh = ollama_fnv1a(fh, &ni, sizeof(ni));
    for (const auto& s : include_prefixes) {
        fh = ollama_fnv1a(fh, s.data(), s.size());
        uint8_t sep = 0xFEu;
        fh = ollama_fnv1a(fh, &sep, 1);
    }
    char hbuf[24];
    std::snprintf(hbuf, sizeof(hbuf), "%016llx", static_cast<unsigned long long>(fh));
    return root + "/" + display_name + "-" + fingerprint + "-" + hbuf + ".q4cache";
}

std::string ollama_q4_cache_path(const OllamaManifest& manifest,
                                 const std::vector<std::string>& skip_prefixes,
                                 const std::vector<std::string>& include_prefixes) {
    return q4_cache_path_for(manifest.display_name, manifest.fingerprint, skip_prefixes, include_prefixes);
}

struct OllamaCacheHeaderV1 {
    char     magic[8];
    uint32_t version;
    uint32_t page_size;
    uint32_t num_arenas;
    uint32_t num_tensors;
    uint64_t total_file_size;
};

struct OllamaCacheArenaEntry {
    uint64_t file_offset;
    uint64_t size;
};

struct OllamaCacheTensorEntryHeader {
    uint32_t key_len;
    uint32_t arena_idx;
    uint64_t offset;
    uint64_t nbytes;
    uint32_t dtype;
    uint32_t ndims;
};

#if defined(__aarch64__) || defined(__ARM_NEON)
// Pure ARM64 NEON NVFP4 (4x16 E2M1 nibbles + 4x FP8 E4M3 scales + F32 global_scale) -> Q4_AFFINE_G64.
// Uses single-cycle vqtbl1q_s8 on E2M1*2 int8 LUT + integer vminvq_s8/vmaxvq_s8 + vsli_n_u8 nibble pack!
inline void repack_nvfp4_group64_neon(const uint8_t* wg,
                                      const uint8_t* sg,
                                      float gs,
                                      const float* e4m3,
                                      uint32_t* dst_w8,
                                      uint16_t* dst_s,
                                      uint16_t* dst_b) {
    static constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t lut = vld1q_s8(kE2M1x2);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);

    const uint8x16_t raw0 = vld1q_u8(wg);
    const uint8x16_t raw1 = vld1q_u8(wg + 16);
    const uint8x16_t lo0 = vandq_u8(raw0, mask0f);
    const uint8x16_t hi0 = vshrq_n_u8(raw0, 4);
    const uint8x16_t lo1 = vandq_u8(raw1, mask0f);
    const uint8x16_t hi1 = vshrq_n_u8(raw1, 4);

    const int8x16_t q[4] = {
        vqtbl1q_s8(lut, vzip1q_u8(lo0, hi0)),
        vqtbl1q_s8(lut, vzip2q_u8(lo0, hi0)),
        vqtbl1q_s8(lut, vzip1q_u8(lo1, hi1)),
        vqtbl1q_s8(lut, vzip2q_u8(lo1, hi1))
    };

    const float sc[4] = {
        (e4m3[sg[0]] * gs) * 0.5f,
        (e4m3[sg[1]] * gs) * 0.5f,
        (e4m3[sg[2]] * gs) * 0.5f,
        (e4m3[sg[3]] * gs) * 0.5f
    };

    float wmin = std::numeric_limits<float>::infinity();
    float wmax = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < 4; ++k) {
        const float a = static_cast<float>(vminvq_s8(q[k])) * sc[k];
        const float b = static_cast<float>(vmaxvq_s8(q[k])) * sc[k];
        const float lo_v = (a < b) ? a : b;
        const float hi_v = (a < b) ? b : a;
        if (lo_v < wmin) wmin = lo_v;
        if (hi_v > wmax) wmax = hi_v;
    }

    const float span = wmax - wmin;
    const float scale = (span > 1e-12f) ? (span / 15.0f) : 0.0f;
    const uint16_t s_bf16 = ollama_f32_to_bf16(scale);
    const uint16_t b_bf16 = ollama_f32_to_bf16(wmin);
    *dst_s = s_bf16;
    *dst_b = b_bf16;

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

    for (int k = 0; k < 4; ++k) {
        const float32x4_t vsc = vdupq_n_f32(sc[k]);
        const int16x8_t s16_lo = vmovl_s8(vget_low_s8(q[k]));
        const int16x8_t s16_hi = vmovl_high_s8(q[k]);
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_lo)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_high_s16(s16_lo));
        float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_hi)));
        float32x4_t f3 = vcvtq_f32_s32(vmovl_high_s16(s16_hi));
        f0 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(vmulq_f32(f0, vsc), vb), vinv)), vzero), v15);
        f1 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(vmulq_f32(f1, vsc), vb), vinv)), vzero), v15);
        f2 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(vmulq_f32(f2, vsc), vb), vinv)), vzero), v15);
        f3 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(vmulq_f32(f3, vsc), vb), vinv)), vzero), v15);
        uint16x8_t p01 = vcombine_u16(vmovn_u32(vcvtq_u32_f32(f0)), vmovn_u32(vcvtq_u32_f32(f1)));
        uint16x8_t p23 = vcombine_u16(vmovn_u32(vcvtq_u32_f32(f2)), vmovn_u32(vcvtq_u32_f32(f3)));
        uint8x16_t nib = vcombine_u8(vmovn_u16(p01), vmovn_u16(p23));
        uint8x8_t evens = vuzp1_u8(vget_low_u8(nib), vget_high_u8(nib));
        uint8x8_t odds  = vuzp2_u8(vget_low_u8(nib), vget_high_u8(nib));
        vst1_u8(dst_u8 + k * 8, vsli_n_u8(evens, odds, 4));
    }
}

// Pure ARM64 NEON BF16[64] -> Q4_AFFINE_G64 (zero vals[64] stack array, zero scalar bit-packing!).
inline void repack_bf16_group64_neon(const uint16_t* sp,
                                     uint32_t* dst_w8,
                                     uint16_t* dst_s,
                                     uint16_t* dst_b) {
    float32x4_t v[16];
    uint16x8_t b0 = vld1q_u16(sp + 0);
    v[0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b0), 16));
    v[1] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b0), 16));
    float32x4_t vmin0 = v[0], vmax0 = v[0];
    float32x4_t vmin1 = v[1], vmax1 = v[1];
    for (int i = 1; i < 8; ++i) {
        uint16x8_t bi = vld1q_u16(sp + i * 8);
        float32x4_t a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bi), 16));
        float32x4_t b = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bi), 16));
        v[i * 2 + 0] = a;
        v[i * 2 + 1] = b;
        vmin0 = vminq_f32(vmin0, a);
        vmax0 = vmaxq_f32(vmax0, a);
        vmin1 = vminq_f32(vmin1, b);
        vmax1 = vmaxq_f32(vmax1, b);
    }
    const float wmin = vminvq_f32(vminq_f32(vmin0, vmin1));
    const float wmax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    const float span = wmax - wmin;
    const float scale = (span > 1e-12f) ? (span / 15.0f) : 0.0f;
    const uint16_t s_bf16 = ollama_f32_to_bf16(scale);
    const uint16_t b_bf16 = ollama_f32_to_bf16(wmin);
    *dst_s = s_bf16;
    *dst_b = b_bf16;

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
        float32x4_t f0 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(v[sub * 4 + 0], vb), vinv)), vzero), v15);
        float32x4_t f1 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(v[sub * 4 + 1], vb), vinv)), vzero), v15);
        float32x4_t f2 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(v[sub * 4 + 2], vb), vinv)), vzero), v15);
        float32x4_t f3 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vsubq_f32(v[sub * 4 + 3], vb), vinv)), vzero), v15);
        uint16x8_t p01 = vcombine_u16(vmovn_u32(vcvtq_u32_f32(f0)), vmovn_u32(vcvtq_u32_f32(f1)));
        uint16x8_t p23 = vcombine_u16(vmovn_u32(vcvtq_u32_f32(f2)), vmovn_u32(vcvtq_u32_f32(f3)));
        uint8x16_t nib = vcombine_u8(vmovn_u16(p01), vmovn_u16(p23));
        uint8x8_t evens = vuzp1_u8(vget_low_u8(nib), vget_high_u8(nib));
        uint8x8_t odds  = vuzp2_u8(vget_low_u8(nib), vget_high_u8(nib));
        vst1_u8(dst_u8 + sub * 8, vsli_n_u8(evens, odds, 4));
    }
}
#endif

} // namespace

void SafetensorsStore::load_ollama(id device_id, const std::string& model_spec,
                                   const std::vector<std::string>& skip_prefixes,
                                   const std::vector<std::string>& include_prefixes) {
    auto t0 = std::chrono::steady_clock::now();
    OllamaManifest manifest = parse_ollama_manifest(model_spec);
    id<MTLDevice> device = device_id;
    const size_t page_sz = static_cast<size_t>(getpagesize());
    auto align_page = [page_sz](size_t v) -> size_t { return (v + page_sz - 1u) & ~(page_sz - 1u); };

    // 0. Fast-path zero-copy MAP_SHARED Q4 cache check (0 B dirty RAM, <0.2s warm load!)
    const int cache_mode = ollama_cache_mode();
    const std::string cache_path = (cache_mode >= 0)
        ? ollama_q4_cache_path(manifest, skip_prefixes, include_prefixes)
        : std::string();

    auto try_load_mmap_cache = [&](const std::string& cpath) -> bool {
        if (cpath.empty()) return false;
        auto tc0 = std::chrono::steady_clock::now();
        ScopedFd fd(::open(cpath.c_str(), O_RDONLY));
        if (fd.fd < 0) return false;
        struct stat st{};
        if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(OllamaCacheHeaderV1))) {
            return false;
        }
        const size_t fsz = static_cast<size_t>(st.st_size);
        const size_t aligned_fsz = align_page(fsz);
        void* ptr = mmap(nullptr, aligned_fsz, PROT_READ, MAP_SHARED, fd.fd, 0);
        if (ptr == MAP_FAILED) return false;

        const uint8_t* base = reinterpret_cast<const uint8_t*>(ptr);
        OllamaCacheHeaderV1 hdr{};
        std::memcpy(&hdr, base, sizeof(hdr));
        if (std::memcmp(hdr.magic, "MMQ4C001", 8) != 0 || hdr.version != 1u ||
            hdr.page_size != static_cast<uint32_t>(page_sz) || hdr.num_arenas == 0u ||
            hdr.num_tensors == 0u || hdr.total_file_size != static_cast<uint64_t>(fsz)) {
            munmap(ptr, aligned_fsz);
            return false;
        }

        size_t cur = sizeof(OllamaCacheHeaderV1);
        const size_t arenas_bytes = static_cast<size_t>(hdr.num_arenas) * sizeof(OllamaCacheArenaEntry);
        if (cur > fsz || arenas_bytes > fsz - cur) {
            munmap(ptr, aligned_fsz);
            return false;
        }
        std::vector<OllamaCacheArenaEntry> a_entries(hdr.num_arenas);
        std::memcpy(a_entries.data(), base + cur, arenas_bytes);
        cur += arenas_bytes;
        for (const auto& ae : a_entries) {
            if ((ae.file_offset % page_sz) != 0 || (ae.size % page_sz) != 0 || ae.size == 0 ||
                ae.file_offset > fsz || ae.size > fsz - ae.file_offset) {
                munmap(ptr, aligned_fsz);
                return false;
            }
        }

        struct ParsedCacheTensor {
            std::string key;
            uint32_t arena_idx;
            size_t offset;
            size_t nbytes;
            DType dtype;
            std::vector<int64_t> shape;
        };
        std::vector<ParsedCacheTensor> t_entries;
        t_entries.reserve(hdr.num_tensors);
        for (uint32_t ti = 0; ti < hdr.num_tensors; ++ti) {
            if (cur + sizeof(OllamaCacheTensorEntryHeader) > fsz) {
                munmap(ptr, aligned_fsz);
                return false;
            }
            OllamaCacheTensorEntryHeader th{};
            std::memcpy(&th, base + cur, sizeof(th));
            cur += sizeof(th);
            if (th.arena_idx >= hdr.num_arenas || th.ndims > 8u || th.key_len == 0u || th.key_len > 4096u) {
                munmap(ptr, aligned_fsz);
                return false;
            }
            const size_t shape_bytes = static_cast<size_t>(th.ndims) * sizeof(int64_t);
            if (shape_bytes > fsz - cur || th.key_len > fsz - cur - shape_bytes) {
                munmap(ptr, aligned_fsz);
                return false;
            }
            ParsedCacheTensor pt;
            pt.arena_idx = th.arena_idx;
            pt.offset = static_cast<size_t>(th.offset);
            pt.nbytes = static_cast<size_t>(th.nbytes);
            pt.dtype = static_cast<DType>(th.dtype);
            pt.shape.resize(th.ndims);
            if (shape_bytes > 0) std::memcpy(pt.shape.data(), base + cur, shape_bytes);
            cur += shape_bytes;
            pt.key.assign(reinterpret_cast<const char*>(base + cur), th.key_len);
            cur += th.key_len;
            const auto& ae = a_entries[pt.arena_idx];
            if (pt.offset > ae.size || pt.nbytes > ae.size - pt.offset) {
                munmap(ptr, aligned_fsz);
                return false;
            }
            t_entries.push_back(std::move(pt));
        }

        auto region = std::make_shared<MmapRegion>(ptr, aligned_fsz);
        MappedShard sh;
        sh.path = cpath;
        sh.region = region;
        sh.mmap_ptr = ptr;
        sh.file_size = fsz;
        sh.mapped_size = aligned_fsz;
        sh.mtl_buffer = nil;
        sh.sub_ranges.reserve(a_entries.size());

        std::atomic<size_t> pf_budget{default_working_set_prefetch_budget(device)};
        size_t mapped_sum = 0;
        @autoreleasepool {
            for (const auto& ae : a_entries) {
                advise_fd_readahead(fd.fd, static_cast<size_t>(ae.file_offset), static_cast<size_t>(ae.size), &pf_budget);
                id<MTLBuffer> sub_buf = make_nocopy_weight_buffer(
                    device, region, static_cast<size_t>(ae.file_offset), static_cast<size_t>(ae.size));
                if (!sub_buf) return false;
                sh.sub_ranges.push_back(MappedSubRange{static_cast<size_t>(ae.file_offset), static_cast<size_t>(ae.size), sub_buf});
                mapped_sum += static_cast<size_t>(ae.size);
            }
        }
        fd.reset();

        tensors_.reserve(tensors_.size() + t_entries.size());
        for (auto& pt : t_entries) {
            const auto& sr = sh.sub_ranges[pt.arena_idx];
            TensorView tv;
            tv.buffer = sr.mtl_buffer;
            tv.offset = pt.offset;
            tv.nbytes = pt.nbytes;
            tv.host_ptr = base + sr.offset + pt.offset;
            tv.dtype = pt.dtype;
            tv.shape = std::move(pt.shape);
            tensors_[std::move(pt.key)] = std::move(tv);
        }
        shards_.push_back(std::move(sh));
        total_mapped_bytes_ += mapped_sum;

        const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        std::fprintf(stderr,
                     "[ollama] Loaded %zu tensors from mmap cache (%s) in %.2fs (%.2f GiB zero-copy MAP_SHARED, 0 B dirty RAM)\n",
                     t_entries.size(), manifest.display_name.c_str(), dt_s,
                     static_cast<double>(mapped_sum) / (1024.0 * 1024.0 * 1024.0));
        return true;
    };

    if (!cache_path.empty() && try_load_mmap_cache(cache_path)) {
        return;
    }

    // 1. Detect HF unsanitized conv1d ([C, 1, 4]) so Qwen3.5/3.8 RMSNorm weights receive +1.0 cleanly.
    bool has_unsanitized_conv1d = false;
    for (const auto& [tname, bpath] : manifest.tensor_blobs) {
        if (tname.find("conv1d.weight") == std::string::npos) continue;
        Json hdr;
        size_t dbase = 0, fsz = 0;
        if (read_safetensors_header_only(bpath, hdr, dbase, fsz)) {
            const auto& obj = hdr.as_object();
            auto it = obj.find(tname);
            if (it != obj.end() && it->second.is_object() && it->second.contains("shape") &&
                it->second["shape"].is_array()) {
                const auto& sh = it->second["shape"].as_array();
                if (sh.size() == 3 && sh[2].as_int(1) != 1) {
                    has_unsanitized_conv1d = true;
                }
            }
        }
        break;
    }

    auto keep_key = [&](const std::string& key) -> bool {
        if (!include_prefixes.empty() && !matches_any_prefix(key, include_prefixes)) return false;
        if (!skip_prefixes.empty() && matches_any_prefix(key, skip_prefixes)) return false;
        return true;
    };

    std::vector<std::pair<std::string, std::string>> kept_blobs;
    kept_blobs.reserve(manifest.tensor_blobs.size());
    for (const auto& kv : manifest.tensor_blobs) {
        if (keep_key(kv.first)) {
            kept_blobs.push_back(kv);
        }
    }
    if (kept_blobs.empty()) return;

    enum class OllamaItemKind {
        NVFP4_TO_Q4,
        FLOAT_2D_TO_Q4,
        PLAIN_BF16
    };

    struct OllamaPlanItem {
        OllamaItemKind kind = OllamaItemKind::PLAIN_BF16;
        std::string blob_path;
        std::string out_base_key;   // without .weight for Q4 items, full key for PLAIN_BF16
        size_t file_size = 0;
        DType w_dtype = DType::UNKNOWN;
        std::vector<int64_t> out_shape;
        size_t w_src_off = 0, w_src_nbytes = 0;
        size_t s_src_off = 0, s_src_nbytes = 0;
        size_t gs_src_off = 0;
        uint32_t O = 0, K = 0;
        bool add_one = false;

        // Arena placement
        size_t arena_idx = 0;
        size_t dst_w_off = 0, dst_w_bytes = 0;
        size_t dst_s_off = 0, dst_s_bytes = 0;
        size_t dst_b_off = 0;
    };

    // 2. Parallel header scan across kept blobs (pread header only, zero full-file reads!)
    std::vector<OllamaPlanItem> items(kept_blobs.size());
    std::vector<uint8_t> item_valid(kept_blobs.size(), 0u);
    const unsigned hw_thr = std::max(1u, std::thread::hardware_concurrency());
    const size_t n_thr = std::min<size_t>(std::min<size_t>(8u, hw_thr), std::max<size_t>(1u, kept_blobs.size()));

    {
        std::atomic<size_t> next_i{0};
        std::atomic<bool> abort_flag{false};
        std::mutex exc_mtx;
        std::exception_ptr first_exc;
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        {
            ThreadJoinGuard jg{threads, abort_flag};
            for (size_t ti = 0; ti < n_thr; ++ti) {
                threads.emplace_back([&]() {
                    while (!abort_flag.load(std::memory_order_acquire)) {
                        size_t idx = next_i.fetch_add(1);
                        if (idx >= kept_blobs.size()) break;
                        try {
                            const std::string& tname = kept_blobs[idx].first;
                            const std::string& bpath = kept_blobs[idx].second;
                            Json hdr;
                            size_t data_base = 0, fsz = 0;
                            if (!read_safetensors_header_only(bpath, hdr, data_base, fsz)) {
                                throw std::runtime_error("Failed reading Ollama tensor blob header: " + bpath);
                            }
                            const auto& obj = hdr.as_object();
                            auto it_w = obj.find(tname);
                            if (it_w == obj.end()) {
                                throw std::runtime_error("Ollama blob missing expected tensor '" + tname + "': " + bpath);
                            }

                            DType w_dt = DType::UNKNOWN;
                            size_t w_esz = 1, w_off = 0, w_nb = 0;
                            std::vector<int64_t> w_sh;
                            parse_checked_tensor_meta(it_w->second, data_base, fsz, bpath,
                                                      w_dt, w_esz, w_sh, w_off, w_nb);

                            OllamaPlanItem pi;
                            pi.blob_path = bpath;
                            pi.file_size = fsz;
                            pi.w_dtype = w_dt;
                            pi.w_src_off = w_off;
                            pi.w_src_nbytes = w_nb;

                            auto it_sc = obj.find(tname + ".scale");
                            auto it_gs = obj.find(tname + ".global_scale");
                            if (it_sc != obj.end() && it_gs != obj.end() && w_dt == DType::U32 && w_sh.size() == 2) {
                                DType s_dt = DType::UNKNOWN, gs_dt = DType::UNKNOWN;
                                size_t s_esz = 1, s_off = 0, s_nb = 0;
                                size_t gs_esz = 1, gs_off = 0, gs_nb = 0;
                                std::vector<int64_t> s_sh, gs_sh;
                                parse_checked_tensor_meta(it_sc->second, data_base, fsz, bpath,
                                                          s_dt, s_esz, s_sh, s_off, s_nb);
                                parse_checked_tensor_meta(it_gs->second, data_base, fsz, bpath,
                                                          gs_dt, gs_esz, gs_sh, gs_off, gs_nb);
                                const uint64_t O64 = static_cast<uint64_t>(w_sh[0]);
                                const uint64_t K64 = static_cast<uint64_t>(w_sh[1]) * 8ull;
                                if (s_dt != DType::U8 && s_dt != DType::F8_E4M3) {
                                    throw std::runtime_error("Unexpected NVFP4 scale dtype in " + tname);
                                }
                                if (gs_dt != DType::F32 || gs_nb != 4u) {
                                    throw std::runtime_error("Unexpected NVFP4 global_scale dtype/size in " + tname);
                                }
                                if (s_sh.size() != 2 || static_cast<uint64_t>(s_sh[0]) != O64 ||
                                    static_cast<uint64_t>(s_sh[1]) != K64 / 16ull || (K64 % 64ull) != 0ull) {
                                    throw std::runtime_error("Unsupported NVFP4 shape for group-64 repack in " + tname);
                                }
                                pi.kind = OllamaItemKind::NVFP4_TO_Q4;
                                pi.out_base_key = ollama_ends_with(tname, ".weight")
                                    ? tname.substr(0, tname.size() - 7u) : tname;
                                pi.O = static_cast<uint32_t>(O64);
                                pi.K = static_cast<uint32_t>(K64);
                                pi.s_src_off = s_off;
                                pi.s_src_nbytes = s_nb;
                                pi.gs_src_off = gs_off;
                                pi.dst_w_bytes = static_cast<size_t>(pi.O) * (pi.K / 8u) * sizeof(uint32_t);
                                pi.dst_s_bytes = static_cast<size_t>(pi.O) * (pi.K / 64u) * sizeof(uint16_t);
                            } else if ((w_dt == DType::BF16 || w_dt == DType::F16 || w_dt == DType::F32) &&
                                       w_sh.size() == 2 && w_sh[0] > 0 && w_sh[1] > 0 &&
                                       (w_sh[1] % 64) == 0 && ollama_ends_with(tname, ".weight") &&
                                       tname.find("conv1d.weight") == std::string::npos) {
                                pi.kind = OllamaItemKind::FLOAT_2D_TO_Q4;
                                pi.out_base_key = tname.substr(0, tname.size() - 7u);
                                pi.O = static_cast<uint32_t>(w_sh[0]);
                                pi.K = static_cast<uint32_t>(w_sh[1]);
                                pi.dst_w_bytes = static_cast<size_t>(pi.O) * (pi.K / 8u) * sizeof(uint32_t);
                                pi.dst_s_bytes = static_cast<size_t>(pi.O) * (pi.K / 64u) * sizeof(uint16_t);
                            } else {
                                pi.kind = OllamaItemKind::PLAIN_BF16;
                                pi.out_base_key = tname;
                                pi.out_shape = w_sh;
                                if (ollama_ends_with(tname, "conv1d.weight") &&
                                    w_sh.size() == 3 && w_sh[1] == 1 && w_sh[2] > 1) {
                                    pi.out_shape = {w_sh[0], w_sh[2]};
                                }
                                pi.add_one = (has_unsanitized_conv1d && w_sh.size() == 1 && is_qwen35_plus1_norm(tname));
                                uint64_t numel = 1;
                                for (int64_t d : w_sh) numel *= static_cast<uint64_t>(d);
                                pi.dst_w_bytes = static_cast<size_t>(numel) * sizeof(uint16_t);
                            }

                            items[idx] = std::move(pi);
                            item_valid[idx] = 1u;
                        } catch (...) {
                            abort_flag.store(true, std::memory_order_release);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!first_exc) first_exc = std::current_exception();
                            break;
                        }
                    }
                });
            }
            jg.abort_on_exit = false;
        }
        if (first_exc) std::rethrow_exception(first_exc);
    }

    // 3. Assign 64B-aligned offsets inside <= 1 GiB untracked Metal arenas (100% _a16 fast-path aligned!)
    const size_t dev_max = static_cast<size_t>([device maxBufferLength]);
    const size_t arena_cap = std::min<size_t>(1024ull * 1024ull * 1024ull,
                                              dev_max > 0 ? dev_max : (1024ull * 1024ull * 1024ull));
    constexpr size_t kAlign = 64u;
    auto align64 = [](size_t v) -> size_t { return (v + kAlign - 1u) & ~(kAlign - 1u); };

    std::vector<size_t> arena_sizes;
    arena_sizes.push_back(0u);
    auto alloc_in_arena = [&](size_t bytes, size_t& out_arena, size_t& out_off) {
        size_t need = std::max<size_t>(bytes, 16u);
        size_t cur_off = align64(arena_sizes.back());
        if (cur_off > 0u && (cur_off > arena_cap || need > arena_cap - cur_off)) {
            arena_sizes.push_back(0u);
            cur_off = 0u;
        }
        if (dev_max > 0u && need > dev_max) {
            throw std::runtime_error("Tensor size exceeds Metal maxBufferLength");
        }
        out_arena = arena_sizes.size() - 1u;
        out_off = cur_off;
        arena_sizes.back() = cur_off + need;
    };

    size_t n_nvfp4 = 0, n_f2q4 = 0, n_plain = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!item_valid[i]) continue;
        OllamaPlanItem& pi = items[i];
        if (pi.kind == OllamaItemKind::NVFP4_TO_Q4 || pi.kind == OllamaItemKind::FLOAT_2D_TO_Q4) {
            if (pi.kind == OllamaItemKind::NVFP4_TO_Q4) ++n_nvfp4; else ++n_f2q4;
            size_t total_need = align64(pi.dst_w_bytes) + align64(pi.dst_s_bytes) + pi.dst_s_bytes;
            size_t a_idx = 0, base_off = 0;
            alloc_in_arena(total_need, a_idx, base_off);
            pi.arena_idx = a_idx;
            pi.dst_w_off = base_off;
            pi.dst_s_off = base_off + align64(pi.dst_w_bytes);
            pi.dst_b_off = pi.dst_s_off + align64(pi.dst_s_bytes);
        } else {
            ++n_plain;
            alloc_in_arena(pi.dst_w_bytes, pi.arena_idx, pi.dst_w_off);
        }
    }

    // If --ollama-cache (RAWMETAL_OLLAMA_CACHE=1) is enabled, repack directly into a page-aligned temp
    // file (0 B extra RAM copy!), atomically rename it, and zero-copy MAP_SHARED it via Metal!
    const bool build_cache = (cache_mode > 0 && !cache_path.empty());
    std::string tmp_cache_path;
    void* tmp_cache_map = nullptr;
    size_t tmp_cache_total = 0;
    struct TmpCacheCleanup {
        void*& map_ptr;
        size_t& map_sz;
        std::string& path;
        bool active = false;
        ~TmpCacheCleanup() {
            if (map_ptr && map_ptr != MAP_FAILED && map_sz > 0) {
                munmap(map_ptr, map_sz);
                map_ptr = nullptr;
            }
            if (active && !path.empty()) {
                ::unlink(path.c_str());
            }
        }
    } tmp_guard{tmp_cache_map, tmp_cache_total, tmp_cache_path, false};

    std::vector<id<MTLBuffer>> arenas;
    std::vector<uint8_t*> arena_ptrs;
    size_t new_mapped_bytes = 0;

    if (build_cache) {
        std::error_code ec_mk;
        fs::create_directories(fs::path(cache_path).parent_path(), ec_mk);
        std::vector<uint8_t> hdr_bytes;
        uint32_t num_out_tensors = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            if (!item_valid[i]) continue;
            const auto& pi = items[i];
            num_out_tensors += (pi.kind == OllamaItemKind::NVFP4_TO_Q4 || pi.kind == OllamaItemKind::FLOAT_2D_TO_Q4) ? 3u : 1u;
        }
        std::vector<OllamaCacheArenaEntry> a_entries(arena_sizes.size());
        auto append_raw = [&](const void* d, size_t n) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(d);
            hdr_bytes.insert(hdr_bytes.end(), p, p + n);
        };
        auto append_tensor_hdr = [&](const std::string& key, uint32_t a_idx, size_t off, size_t nb,
                                     DType dt, const std::vector<int64_t>& sh) {
            OllamaCacheTensorEntryHeader th{};
            th.key_len = static_cast<uint32_t>(key.size());
            th.arena_idx = a_idx;
            th.offset = static_cast<uint64_t>(off);
            th.nbytes = static_cast<uint64_t>(nb);
            th.dtype = static_cast<uint32_t>(dt);
            th.ndims = static_cast<uint32_t>(sh.size());
            append_raw(&th, sizeof(th));
            if (!sh.empty()) append_raw(sh.data(), sh.size() * sizeof(int64_t));
            append_raw(key.data(), key.size());
        };

        OllamaCacheHeaderV1 ch{};
        std::memcpy(ch.magic, "MMQ4C001", 8);
        ch.version = 1u;
        ch.page_size = static_cast<uint32_t>(page_sz);
        ch.num_arenas = static_cast<uint32_t>(arena_sizes.size());
        ch.num_tensors = num_out_tensors;
        append_raw(&ch, sizeof(ch));
        append_raw(a_entries.data(), a_entries.size() * sizeof(OllamaCacheArenaEntry));
        for (size_t i = 0; i < items.size(); ++i) {
            if (!item_valid[i]) continue;
            const auto& pi = items[i];
            if (pi.kind == OllamaItemKind::NVFP4_TO_Q4 || pi.kind == OllamaItemKind::FLOAT_2D_TO_Q4) {
                append_tensor_hdr(pi.out_base_key + ".weight", static_cast<uint32_t>(pi.arena_idx),
                                  pi.dst_w_off, pi.dst_w_bytes, DType::U32,
                                  {static_cast<int64_t>(pi.O), static_cast<int64_t>(pi.K / 8u)});
                append_tensor_hdr(pi.out_base_key + ".scales", static_cast<uint32_t>(pi.arena_idx),
                                  pi.dst_s_off, pi.dst_s_bytes, DType::BF16,
                                  {static_cast<int64_t>(pi.O), static_cast<int64_t>(pi.K / 64u)});
                append_tensor_hdr(pi.out_base_key + ".biases", static_cast<uint32_t>(pi.arena_idx),
                                  pi.dst_b_off, pi.dst_s_bytes, DType::BF16,
                                  {static_cast<int64_t>(pi.O), static_cast<int64_t>(pi.K / 64u)});
            } else {
                append_tensor_hdr(pi.out_base_key, static_cast<uint32_t>(pi.arena_idx),
                                  pi.dst_w_off, pi.dst_w_bytes, DType::BF16, pi.out_shape);
            }
        }
        size_t data_cur = align_page(hdr_bytes.size());
        for (size_t ai = 0; ai < arena_sizes.size(); ++ai) {
            const size_t asz = std::max(align_page(arena_sizes[ai]), page_sz);
            a_entries[ai].file_offset = static_cast<uint64_t>(data_cur);
            a_entries[ai].size = static_cast<uint64_t>(asz);
            data_cur += asz;
            new_mapped_bytes += asz;
        }
        ch.total_file_size = static_cast<uint64_t>(data_cur);
        std::memcpy(hdr_bytes.data(), &ch, sizeof(ch));
        std::memcpy(hdr_bytes.data() + sizeof(ch), a_entries.data(), a_entries.size() * sizeof(OllamaCacheArenaEntry));

        tmp_cache_path = cache_path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
        ScopedFd cfd(::open(tmp_cache_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
        if (cfd.fd < 0) {
            throw std::runtime_error("Failed creating Ollama Q4 cache temp file: " + tmp_cache_path);
        }
        tmp_guard.active = true;
        if (::ftruncate(cfd.fd, static_cast<off_t>(data_cur)) != 0) {
            throw std::runtime_error("ftruncate failed for Ollama Q4 cache (" + std::to_string(data_cur) + " bytes)");
        }
        tmp_cache_total = data_cur;
        tmp_cache_map = mmap(nullptr, data_cur, PROT_READ | PROT_WRITE, MAP_SHARED, cfd.fd, 0);
        if (tmp_cache_map == MAP_FAILED) {
            tmp_cache_map = nullptr;
            throw std::runtime_error("mmap(RW) failed for Ollama Q4 cache temp file: " + tmp_cache_path);
        }
        std::memcpy(tmp_cache_map, hdr_bytes.data(), hdr_bytes.size());
        arena_ptrs.reserve(a_entries.size());
        uint8_t* mbase = reinterpret_cast<uint8_t*>(tmp_cache_map);
        for (const auto& ae : a_entries) {
            arena_ptrs.push_back(mbase + ae.file_offset);
        }
    } else {
        arenas.reserve(arena_sizes.size());
        arena_ptrs.reserve(arena_sizes.size());
        @autoreleasepool {
            for (size_t sz : arena_sizes) {
                size_t alloc_sz = std::max<size_t>(align64(sz), 64u);
                id<MTLBuffer> buf =
                    [device newBufferWithLength:alloc_sz
                                        options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
                if (!buf) {
                    throw std::runtime_error("Metal buffer allocation failed during Ollama NVFP4 repack (" +
                                             std::to_string(alloc_sz) + " bytes)");
                }
                uint8_t* ptr = reinterpret_cast<uint8_t*>([buf contents]);
                if (!ptr) throw std::runtime_error("Metal buffer returned null contents during Ollama repack");
                arenas.push_back(buf);
                arena_ptrs.push_back(ptr);
                new_mapped_bytes += alloc_sz;
            }
        }
    }

    // 4. Parallel ARM64 NEON repack (mega-tensors row-striped across all cores, regular tensors 1-per-core!)
    const float* e4m3 = nvfp4_e4m3_lut();
#if !(defined(__aarch64__) || defined(__ARM_NEON))
    const float* e2m1 = nvfp4_e2m1_lut();
#endif

    auto repack_rows = [&](const OllamaPlanItem& pi, const uint8_t* src_base, uint32_t r0, uint32_t r1) {
        uint8_t* abase = arena_ptrs[pi.arena_idx];
        if (pi.kind == OllamaItemKind::NVFP4_TO_Q4) {
            float gs = 1.0f;
            std::memcpy(&gs, src_base + pi.gs_src_off, sizeof(float));
            const uint8_t* w_base = src_base + pi.w_src_off;
            const uint8_t* s_base = src_base + pi.s_src_off;
            uint32_t* dst_w_base  = reinterpret_cast<uint32_t*>(abase + pi.dst_w_off);
            uint16_t* dst_s_base  = reinterpret_cast<uint16_t*>(abase + pi.dst_s_off);
            uint16_t* dst_b_base  = reinterpret_cast<uint16_t*>(abase + pi.dst_b_off);
            const uint32_t ng64   = pi.K / 64u;
            const size_t w_stride = pi.K / 2u;
            const size_t s_stride = pi.K / 16u;
            const size_t dw_stride = pi.K / 8u;

            for (uint32_t r = r0; r < r1; ++r) {
                const uint8_t* wr = w_base + static_cast<size_t>(r) * w_stride;
                const uint8_t* sr = s_base + static_cast<size_t>(r) * s_stride;
                uint32_t* dwr = dst_w_base + static_cast<size_t>(r) * dw_stride;
                uint16_t* dsr = dst_s_base + static_cast<size_t>(r) * ng64;
                uint16_t* dbr = dst_b_base + static_cast<size_t>(r) * ng64;
                for (uint32_t g = 0; g < ng64; ++g) {
                    const uint8_t* wg = wr + static_cast<size_t>(g) * 32u;
                    const uint8_t* sg = sr + static_cast<size_t>(g) * 4u;
#if defined(__aarch64__) || defined(__ARM_NEON)
                    repack_nvfp4_group64_neon(wg, sg, gs, e4m3, dwr + g * 8u, dsr + g, dbr + g);
#else
                    alignas(16) float vals[64];
                    for (uint32_t sub = 0; sub < 4u; ++sub) {
                        const float sc = e4m3[sg[sub]] * gs;
                        const uint8_t* wb = wg + sub * 8u;
                        float* vp = vals + sub * 16u;
                        for (uint32_t bi = 0; bi < 8u; ++bi) {
                            const uint8_t byte = wb[bi];
                            vp[bi * 2u + 0u] = e2m1[byte & 0x0Fu] * sc;
                            vp[bi * 2u + 1u] = e2m1[byte >> 4] * sc;
                        }
                    }
                    quantize_f32_group64_q4_affine(vals, dwr + g * 8u, dsr + g, dbr + g);
#endif
                }
            }
        } else if (pi.kind == OllamaItemKind::FLOAT_2D_TO_Q4) {
            const uint8_t* w_base = src_base + pi.w_src_off;
            uint32_t* dst_w_base  = reinterpret_cast<uint32_t*>(abase + pi.dst_w_off);
            uint16_t* dst_s_base  = reinterpret_cast<uint16_t*>(abase + pi.dst_s_off);
            uint16_t* dst_b_base  = reinterpret_cast<uint16_t*>(abase + pi.dst_b_off);
            const uint32_t ng64   = pi.K / 64u;
            const size_t dw_stride = pi.K / 8u;
            const size_t elem_sz  = dtype_size(pi.w_dtype);
            const size_t row_bytes = static_cast<size_t>(pi.K) * elem_sz;

            for (uint32_t r = r0; r < r1; ++r) {
                const uint8_t* sr = w_base + static_cast<size_t>(r) * row_bytes;
                uint32_t* dwr = dst_w_base + static_cast<size_t>(r) * dw_stride;
                uint16_t* dsr = dst_s_base + static_cast<size_t>(r) * ng64;
                uint16_t* dbr = dst_b_base + static_cast<size_t>(r) * ng64;
                for (uint32_t g = 0; g < ng64; ++g) {
#if defined(__aarch64__) || defined(__ARM_NEON)
                    if (pi.w_dtype == DType::BF16) {
                        const uint16_t* sp = reinterpret_cast<const uint16_t*>(sr) + static_cast<size_t>(g) * 64u;
                        repack_bf16_group64_neon(sp, dwr + g * 8u, dsr + g, dbr + g);
                        continue;
                    }
#endif
                    alignas(16) float vals[64];
                    for (uint32_t j = 0; j < 64u; ++j) {
                        vals[j] = ollama_read_float(sr, pi.w_dtype, static_cast<size_t>(g) * 64u + j);
                    }
                    quantize_f32_group64_q4_affine(vals, dwr + g * 8u, dsr + g, dbr + g);
                }
            }
        } else {
            const uint8_t* src = src_base + pi.w_src_off;
            uint16_t* dst = reinterpret_cast<uint16_t*>(abase + pi.dst_w_off);
            const size_t numel = pi.dst_w_bytes / sizeof(uint16_t);
            if (pi.w_dtype == DType::BF16 && !pi.add_one) {
                std::memcpy(dst, src, pi.dst_w_bytes);
            } else {
                const float offset = pi.add_one ? 1.0f : 0.0f;
                for (size_t i = 0; i < numel; ++i) {
                    dst[i] = ollama_f32_to_bf16(ollama_read_float(src, pi.w_dtype, i) + offset);
                }
            }
        }
    };

    // Split mega-items (e.g. lm_head / embed_tokens with >= 65536 rows) vs normal items
    std::vector<size_t> mega_indices;
    std::vector<size_t> normal_indices;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!item_valid[i]) continue;
        if (items[i].O >= 65536u) mega_indices.push_back(i);
        else normal_indices.push_back(i);
    }
    std::sort(normal_indices.begin(), normal_indices.end(), [&](size_t a, size_t b) {
        return items[a].dst_w_bytes > items[b].dst_w_bytes;
    });

    const size_t worker_thr = std::min<size_t>(8u, hw_thr);

    // 4a. Mega-items: mmap once and stripe rows across all P-cores
    for (size_t idx : mega_indices) {
        const OllamaPlanItem& pi = items[idx];
        ScopedFd fd(::open(pi.blob_path.c_str(), O_RDONLY));
        if (fd.fd < 0) throw std::runtime_error("Cannot open Ollama blob: " + pi.blob_path);
        void* ptr = mmap(nullptr, pi.file_size, PROT_READ, MAP_PRIVATE, fd.fd, 0);
        if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed for Ollama blob: " + pi.blob_path);
        madvise(ptr, pi.file_size, MADV_SEQUENTIAL);
        const uint8_t* src_base = reinterpret_cast<const uint8_t*>(ptr);

        std::atomic<uint32_t> next_row{0};
        std::atomic<bool> abort_flag{false};
        std::mutex exc_mtx;
        std::exception_ptr first_exc;
        std::vector<std::thread> threads;
        threads.reserve(worker_thr);
        {
            ThreadJoinGuard jg{threads, abort_flag};
            for (size_t ti = 0; ti < worker_thr; ++ti) {
                threads.emplace_back([&]() {
                    constexpr uint32_t kStripe = 2048u;
                    while (!abort_flag.load(std::memory_order_acquire)) {
                        uint32_t r0 = next_row.fetch_add(kStripe);
                        if (r0 >= pi.O) break;
                        uint32_t r1 = std::min(pi.O, r0 + kStripe);
                        try {
                            repack_rows(pi, src_base, r0, r1);
                        } catch (...) {
                            abort_flag.store(true, std::memory_order_release);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!first_exc) first_exc = std::current_exception();
                            break;
                        }
                    }
                });
            }
            jg.abort_on_exit = false;
        }
        madvise(ptr, pi.file_size, MADV_DONTNEED);
        munmap(ptr, pi.file_size);
        if (first_exc) std::rethrow_exception(first_exc);
    }

    // 4b. Normal items: parallel work-stealing across all P-cores
    if (!normal_indices.empty()) {
        const size_t n_w = std::min(worker_thr, normal_indices.size());
        std::atomic<size_t> next_i{0};
        std::atomic<bool> abort_flag{false};
        std::mutex exc_mtx;
        std::exception_ptr first_exc;
        std::vector<std::thread> threads;
        threads.reserve(n_w);
        {
            ThreadJoinGuard jg{threads, abort_flag};
            for (size_t ti = 0; ti < n_w; ++ti) {
                threads.emplace_back([&]() {
                    while (!abort_flag.load(std::memory_order_acquire)) {
                        size_t pos = next_i.fetch_add(1);
                        if (pos >= normal_indices.size()) break;
                        const OllamaPlanItem& pi = items[normal_indices[pos]];
                        try {
                            ScopedFd fd(::open(pi.blob_path.c_str(), O_RDONLY));
                            if (fd.fd < 0) throw std::runtime_error("Cannot open Ollama blob: " + pi.blob_path);
                            void* ptr = mmap(nullptr, pi.file_size, PROT_READ, MAP_PRIVATE, fd.fd, 0);
                            if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed for Ollama blob: " + pi.blob_path);
                            madvise(ptr, pi.file_size, MADV_SEQUENTIAL);
                            repack_rows(pi, reinterpret_cast<const uint8_t*>(ptr), 0u, pi.O);
                            madvise(ptr, pi.file_size, MADV_DONTNEED);
                            munmap(ptr, pi.file_size);
                        } catch (...) {
                            abort_flag.store(true, std::memory_order_release);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!first_exc) first_exc = std::current_exception();
                            break;
                        }
                    }
                });
            }
            jg.abort_on_exit = false;
        }
        if (first_exc) std::rethrow_exception(first_exc);
    }

    // 5. Commit arenas & TensorViews into SafetensorsStore (either atomic mmap cache or in-memory Metal arenas)
    if (build_cache) {
        munmap(tmp_cache_map, tmp_cache_total);
        tmp_cache_map = nullptr;
        if (::rename(tmp_cache_path.c_str(), cache_path.c_str()) != 0) {
            throw std::runtime_error("Atomic rename failed for Ollama Q4 cache: " + cache_path);
        }
        tmp_guard.active = false;
        const double dt_build = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "[ollama] Built mmap Q4 cache (%zu NVFP4->Q4, %zu BF16->Q4, %zu plain) in %.2fs -> %s\n",
                     n_nvfp4, n_f2q4, n_plain, dt_build, cache_path.c_str());
        if (!try_load_mmap_cache(cache_path)) {
            throw std::runtime_error("Failed re-mapping freshly built Ollama Q4 cache: " + cache_path);
        }
        return;
    }

    aligned_copies_.reserve(aligned_copies_.size() + arenas.size());
    for (id<MTLBuffer> buf : arenas) {
        aligned_copies_.push_back(buf);
    }
    for (size_t i = 0; i < items.size(); ++i) {
        if (!item_valid[i]) continue;
        const OllamaPlanItem& pi = items[i];
        id<MTLBuffer> buf = arenas[pi.arena_idx];
        uint8_t* abase = arena_ptrs[pi.arena_idx];
        if (pi.kind == OllamaItemKind::NVFP4_TO_Q4 || pi.kind == OllamaItemKind::FLOAT_2D_TO_Q4) {
            TensorView vw{buf, pi.dst_w_off, pi.dst_w_bytes, abase + pi.dst_w_off,
                          DType::U32, {static_cast<int64_t>(pi.O), static_cast<int64_t>(pi.K / 8u)}};
            TensorView vs{buf, pi.dst_s_off, pi.dst_s_bytes, abase + pi.dst_s_off,
                          DType::BF16, {static_cast<int64_t>(pi.O), static_cast<int64_t>(pi.K / 64u)}};
            TensorView vb{buf, pi.dst_b_off, pi.dst_s_bytes, abase + pi.dst_b_off,
                          DType::BF16, {static_cast<int64_t>(pi.O), static_cast<int64_t>(pi.K / 64u)}};
            tensors_[pi.out_base_key + ".weight"] = std::move(vw);
            tensors_[pi.out_base_key + ".scales"] = std::move(vs);
            tensors_[pi.out_base_key + ".biases"] = std::move(vb);
        } else {
            TensorView v{buf, pi.dst_w_off, pi.dst_w_bytes, abase + pi.dst_w_off,
                         DType::BF16, pi.out_shape};
            tensors_[pi.out_base_key] = std::move(v);
        }
    }
    total_mapped_bytes_ += new_mapped_bytes;

    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[ollama] Loaded %zu blobs (%zu NVFP4->Q4, %zu BF16->Q4, %zu plain) from %s in %.2fs (%.2f GiB RAM, 0 B SSD)\n",
                 kept_blobs.size(), n_nvfp4, n_f2q4, n_plain,
                 manifest.display_name.c_str(), dt_s,
                 static_cast<double>(new_mapped_bytes) / (1024.0 * 1024.0 * 1024.0));
}

void SafetensorsStore::load_gguf(id device_id, const std::string& model_spec,
                                 const std::vector<std::string>& skip_prefixes,
                                 const std::vector<std::string>& include_prefixes) {
    auto t0 = std::chrono::steady_clock::now();
    GgufModelMeta meta = parse_gguf_model(model_spec);
    id<MTLDevice> device = device_id;
    const size_t page_sz = static_cast<size_t>(getpagesize());
    auto align_page = [page_sz](size_t v) -> size_t { return (v + page_sz - 1u) & ~(page_sz - 1u); };
    auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };

    // 0. Fast-path zero-copy MAP_SHARED Q4 cache check (0 B dirty RAM, <0.1s warm load!)
    const int cache_mode = ollama_cache_mode();
    const std::string cache_path = (cache_mode >= 0)
        ? q4_cache_path_for(meta.display_name, meta.fingerprint, skip_prefixes, include_prefixes)
        : std::string();

    auto try_load_mmap_cache = [&](const std::string& cpath) -> bool {
        if (cpath.empty()) return false;
        auto tc0 = std::chrono::steady_clock::now();
        ScopedFd fd(::open(cpath.c_str(), O_RDONLY));
        if (fd.fd < 0) return false;
        struct stat st{};
        if (fstat(fd.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(OllamaCacheHeaderV1))) {
            return false;
        }
        const size_t fsz = static_cast<size_t>(st.st_size);
        const size_t aligned_fsz = align_page(fsz);
        void* ptr = mmap(nullptr, aligned_fsz, PROT_READ, MAP_SHARED, fd.fd, 0);
        if (ptr == MAP_FAILED) return false;

        const uint8_t* base = reinterpret_cast<const uint8_t*>(ptr);
        OllamaCacheHeaderV1 hdr{};
        std::memcpy(&hdr, base, sizeof(hdr));
        if (std::memcmp(hdr.magic, "MMQ4C001", 8) != 0 || hdr.version != 1u ||
            hdr.page_size != static_cast<uint32_t>(page_sz) || hdr.num_arenas == 0u ||
            hdr.num_tensors == 0u || hdr.total_file_size != static_cast<uint64_t>(fsz)) {
            munmap(ptr, aligned_fsz);
            return false;
        }

        size_t cur = sizeof(OllamaCacheHeaderV1);
        const size_t arenas_bytes = static_cast<size_t>(hdr.num_arenas) * sizeof(OllamaCacheArenaEntry);
        if (cur > fsz || arenas_bytes > fsz - cur) { munmap(ptr, aligned_fsz); return false; }
        std::vector<OllamaCacheArenaEntry> a_entries(hdr.num_arenas);
        std::memcpy(a_entries.data(), base + cur, arenas_bytes);
        cur += arenas_bytes;
        for (const auto& ae : a_entries) {
            if ((ae.file_offset % page_sz) != 0 || (ae.size % page_sz) != 0 || ae.size == 0 ||
                ae.file_offset > fsz || ae.size > fsz - ae.file_offset) {
                munmap(ptr, aligned_fsz);
                return false;
            }
        }

        struct ParsedCacheTensor {
            std::string key;
            uint32_t arena_idx;
            size_t offset;
            size_t nbytes;
            DType dtype;
            std::vector<int64_t> shape;
        };
        std::vector<ParsedCacheTensor> t_entries;
        t_entries.reserve(hdr.num_tensors);
        for (uint32_t ti = 0; ti < hdr.num_tensors; ++ti) {
            if (cur + sizeof(OllamaCacheTensorEntryHeader) > fsz) { munmap(ptr, aligned_fsz); return false; }
            OllamaCacheTensorEntryHeader th{};
            std::memcpy(&th, base + cur, sizeof(th));
            cur += sizeof(th);
            if (th.arena_idx >= hdr.num_arenas || th.ndims > 8u || th.key_len == 0u || th.key_len > 4096u) {
                munmap(ptr, aligned_fsz);
                return false;
            }
            const size_t shape_bytes = static_cast<size_t>(th.ndims) * sizeof(int64_t);
            if (shape_bytes > fsz - cur || th.key_len > fsz - cur - shape_bytes) {
                munmap(ptr, aligned_fsz);
                return false;
            }
            ParsedCacheTensor pt;
            pt.arena_idx = th.arena_idx;
            pt.offset = static_cast<size_t>(th.offset);
            pt.nbytes = static_cast<size_t>(th.nbytes);
            pt.dtype = static_cast<DType>(th.dtype);
            pt.shape.resize(th.ndims);
            if (shape_bytes > 0) std::memcpy(pt.shape.data(), base + cur, shape_bytes);
            cur += shape_bytes;
            pt.key.assign(reinterpret_cast<const char*>(base + cur), th.key_len);
            cur += th.key_len;
            const auto& ae = a_entries[pt.arena_idx];
            if (pt.offset > ae.size || pt.nbytes > ae.size - pt.offset) {
                munmap(ptr, aligned_fsz);
                return false;
            }
            t_entries.push_back(std::move(pt));
        }

        auto region = std::make_shared<MmapRegion>(ptr, aligned_fsz);
        MappedShard sh;
        sh.path = cpath;
        sh.region = region;
        sh.mmap_ptr = ptr;
        sh.file_size = fsz;
        sh.mapped_size = aligned_fsz;
        sh.mtl_buffer = nil;
        sh.sub_ranges.reserve(a_entries.size());

        std::atomic<size_t> pf_budget{default_working_set_prefetch_budget(device)};
        size_t mapped_sum = 0;
        @autoreleasepool {
            for (const auto& ae : a_entries) {
                advise_fd_readahead(fd.fd, static_cast<size_t>(ae.file_offset), static_cast<size_t>(ae.size), &pf_budget);
                id<MTLBuffer> sub_buf = make_nocopy_weight_buffer(
                    device, region, static_cast<size_t>(ae.file_offset), static_cast<size_t>(ae.size));
                if (!sub_buf) return false;
                sh.sub_ranges.push_back(MappedSubRange{static_cast<size_t>(ae.file_offset), static_cast<size_t>(ae.size), sub_buf});
                mapped_sum += static_cast<size_t>(ae.size);
            }
        }
        fd.reset();

        tensors_.reserve(tensors_.size() + t_entries.size());
        for (auto& pt : t_entries) {
            const auto& sr = sh.sub_ranges[pt.arena_idx];
            TensorView tv;
            tv.buffer = sr.mtl_buffer;
            tv.offset = pt.offset;
            tv.nbytes = pt.nbytes;
            tv.host_ptr = base + sr.offset + pt.offset;
            tv.dtype = pt.dtype;
            tv.shape = std::move(pt.shape);
            tensors_[std::move(pt.key)] = std::move(tv);
        }
        shards_.push_back(std::move(sh));
        total_mapped_bytes_ += mapped_sum;

        const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        std::fprintf(stderr,
                     "[gguf] Loaded %zu tensors from mmap cache (%s) in %.2fs (%.2f GiB zero-copy MAP_SHARED, 0 B dirty RAM)\n",
                     t_entries.size(), meta.display_name.c_str(), dt_s,
                     static_cast<double>(mapped_sum) / (1024.0 * 1024.0 * 1024.0));
        return true;
    };

    if (cache_mode >= 0 && try_load_mmap_cache(cache_path)) {
        return;
    }

    // 1. Filter tensors to load
    bool skip_moe_exps = false;
    for (const auto& p : skip_prefixes) {
        if (p == "*switch_mlp.") { skip_moe_exps = true; break; }
    }
    auto keep_tensor = [&](const GgufTensorEntry& te) -> bool {
        if (skip_moe_exps && te.is_moe_3d && te.canonical_name.find(".layers.") != std::string::npos) return false;
        const std::string probe = te.quantize_to_q4 ? (te.canonical_name + ".weight") : te.canonical_name;
        if (!include_prefixes.empty() && !matches_any_prefix(probe, include_prefixes)) return false;
        if (!skip_prefixes.empty() && matches_any_prefix(probe, skip_prefixes)) return false;
        return true;
    };

    struct GgufPlanItem {
        const GgufTensorEntry* te = nullptr;
        uint64_t total_rows = 0;
        uint32_t K = 0;
        size_t arena_idx = 0;
        size_t dst_w_off = 0, dst_w_bytes = 0;
        size_t dst_s_off = 0, dst_s_bytes = 0;
        size_t dst_b_off = 0;
        std::vector<int64_t> w_shape;
        std::vector<int64_t> sb_shape;
        DType plain_dtype = DType::BF16;
    };

    std::vector<GgufPlanItem> plan;
    plan.reserve(meta.tensors.size());
    size_t n_q4 = 0, n_moe = 0, n_plain = 0;

    // 2. Pack into 2 GiB Metal arenas with 64-byte alignment (enables _a16 kernels on every weight!)
    constexpr size_t kMaxArena = 2ull << 30;
    std::vector<size_t> arena_sizes;
    auto alloc_in_arena = [&](size_t bytes, size_t& out_arena, size_t& out_off) {
        const size_t sz = align64(bytes);
        if (arena_sizes.empty() || (arena_sizes.back() > 0 && arena_sizes.back() + sz > kMaxArena)) {
            arena_sizes.push_back(0);
        }
        out_arena = arena_sizes.size() - 1u;
        out_off = arena_sizes.back();
        arena_sizes.back() += sz;
    };

    for (const auto& te : meta.tensors) {
        if (!keep_tensor(te)) continue;
        GgufPlanItem pi;
        pi.te = &te;
        if (te.quantize_to_q4) {
            if (te.dims.size() < 2 || te.dims.size() > 3) {
                throw std::runtime_error("Expected 2D/3D GGUF weight for " + te.gguf_name);
            }
            const uint64_t K = te.dims.back();
            if ((K % 64ull) != 0ull) {
                throw std::runtime_error("GGUF Q4 weight inner dim not multiple of 64: " + te.gguf_name + " K=" + std::to_string(K));
            }
            uint64_t rows = 1;
            for (size_t d = 0; d + 1 < te.dims.size(); ++d) rows *= te.dims[d];
            pi.total_rows = rows;
            pi.K = static_cast<uint32_t>(K);
            pi.dst_w_bytes = static_cast<size_t>(rows) * static_cast<size_t>(K / 2ull);
            pi.dst_s_bytes = static_cast<size_t>(rows) * static_cast<size_t>(K / 64ull) * sizeof(uint16_t);
            const size_t need = align64(pi.dst_w_bytes) + 2u * align64(pi.dst_s_bytes);
            size_t base_off = 0;
            alloc_in_arena(need, pi.arena_idx, base_off);
            pi.dst_w_off = base_off;
            pi.dst_s_off = base_off + align64(pi.dst_w_bytes);
            pi.dst_b_off = pi.dst_s_off + align64(pi.dst_s_bytes);

            if (te.dims.size() == 3) {
                pi.w_shape  = {static_cast<int64_t>(te.dims[0]), static_cast<int64_t>(te.dims[1]), static_cast<int64_t>(K / 8ull)};
                pi.sb_shape = {static_cast<int64_t>(te.dims[0]), static_cast<int64_t>(te.dims[1]), static_cast<int64_t>(K / 64ull)};
                ++n_moe;
            } else {
                pi.w_shape  = {static_cast<int64_t>(te.dims[0]), static_cast<int64_t>(K / 8ull)};
                pi.sb_shape = {static_cast<int64_t>(te.dims[0]), static_cast<int64_t>(K / 64ull)};
            }
            ++n_q4;
        } else {
            uint64_t nelems = 1;
            pi.w_shape.reserve(te.dims.size());
            for (uint64_t d : te.dims) { nelems *= d; pi.w_shape.push_back(static_cast<int64_t>(d)); }
            pi.K = te.dims.empty() ? 1u : static_cast<uint32_t>(te.dims.back());
            pi.total_rows = (pi.K > 0) ? (nelems / pi.K) : 1ull;
            pi.plain_dtype = te.is_router ? DType::F16 : DType::BF16;
            pi.dst_w_bytes = static_cast<size_t>(nelems) * sizeof(uint16_t);
            alloc_in_arena(pi.dst_w_bytes, pi.arena_idx, pi.dst_w_off);
            ++n_plain;
        }
        plan.push_back(std::move(pi));
    }
    if (plan.empty()) return;

    // 3. Allocate either disk-backed mmap temp cache (when --ollama-cache / RAWMETAL_OLLAMA_CACHE=1) or in-RAM Metal arenas
    const bool build_cache = (cache_mode == 1 && !cache_path.empty());
    std::vector<id<MTLBuffer>> arenas;
    std::vector<uint8_t*> arena_ptrs;
    size_t new_mapped_bytes = 0;

    std::string tmp_cache_path;
    void* tmp_cache_map = nullptr;
    size_t tmp_cache_total = 0;
    struct TmpCacheGuard {
        std::string* path = nullptr;
        void** map_ptr = nullptr;
        size_t* map_sz = nullptr;
        bool active = false;
        ~TmpCacheGuard() {
            if (map_ptr && *map_ptr && *map_ptr != MAP_FAILED && map_sz && *map_sz > 0) {
                munmap(*map_ptr, *map_sz);
                *map_ptr = nullptr;
            }
            if (active && path && !path->empty()) ::unlink(path->c_str());
        }
    } tmp_guard{&tmp_cache_path, &tmp_cache_map, &tmp_cache_total, false};

    if (build_cache) {
        std::error_code ec_dir;
        fs::create_directories(fs::path(cache_path).parent_path(), ec_dir);
        uint32_t total_t = 0;
        for (const auto& pi : plan) total_t += pi.te->quantize_to_q4 ? 3u : 1u;

        OllamaCacheHeaderV1 ch{};
        std::memcpy(ch.magic, "MMQ4C001", 8);
        ch.version = 1u;
        ch.page_size = static_cast<uint32_t>(page_sz);
        ch.num_arenas = static_cast<uint32_t>(arena_sizes.size());
        ch.num_tensors = total_t;

        std::vector<OllamaCacheArenaEntry> a_entries(arena_sizes.size());
        std::vector<uint8_t> hdr_bytes;
        hdr_bytes.reserve(sizeof(ch) + a_entries.size() * sizeof(OllamaCacheArenaEntry) + total_t * 96u);
        auto append_raw = [&](const void* src, size_t n) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(src);
            hdr_bytes.insert(hdr_bytes.end(), p, p + n);
        };
        append_raw(&ch, sizeof(ch));
        append_raw(a_entries.data(), a_entries.size() * sizeof(OllamaCacheArenaEntry));

        auto append_t = [&](const std::string& key, uint32_t aidx, size_t off, size_t nb, DType dt, const std::vector<int64_t>& sh) {
            OllamaCacheTensorEntryHeader th{};
            th.key_len = static_cast<uint32_t>(key.size());
            th.arena_idx = aidx;
            th.offset = static_cast<uint64_t>(off);
            th.nbytes = static_cast<uint64_t>(nb);
            th.dtype = static_cast<uint32_t>(dt);
            th.ndims = static_cast<uint32_t>(sh.size());
            append_raw(&th, sizeof(th));
            if (!sh.empty()) append_raw(sh.data(), sh.size() * sizeof(int64_t));
            append_raw(key.data(), key.size());
        };
        for (const auto& pi : plan) {
            if (pi.te->quantize_to_q4) {
                append_t(pi.te->canonical_name + ".weight", static_cast<uint32_t>(pi.arena_idx), pi.dst_w_off, pi.dst_w_bytes, DType::U32,  pi.w_shape);
                append_t(pi.te->canonical_name + ".scales", static_cast<uint32_t>(pi.arena_idx), pi.dst_s_off, pi.dst_s_bytes, DType::BF16, pi.sb_shape);
                append_t(pi.te->canonical_name + ".biases", static_cast<uint32_t>(pi.arena_idx), pi.dst_b_off, pi.dst_s_bytes, DType::BF16, pi.sb_shape);
            } else {
                append_t(pi.te->canonical_name, static_cast<uint32_t>(pi.arena_idx), pi.dst_w_off, pi.dst_w_bytes, pi.plain_dtype, pi.w_shape);
            }
        }
        size_t data_cur = align_page(hdr_bytes.size());
        for (size_t ai = 0; ai < arena_sizes.size(); ++ai) {
            const size_t asz = std::max(align_page(arena_sizes[ai]), page_sz);
            a_entries[ai].file_offset = static_cast<uint64_t>(data_cur);
            a_entries[ai].size = static_cast<uint64_t>(asz);
            data_cur += asz;
            new_mapped_bytes += asz;
        }
        ch.total_file_size = static_cast<uint64_t>(data_cur);
        std::memcpy(hdr_bytes.data(), &ch, sizeof(ch));
        std::memcpy(hdr_bytes.data() + sizeof(ch), a_entries.data(), a_entries.size() * sizeof(OllamaCacheArenaEntry));

        tmp_cache_path = cache_path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
        ScopedFd cfd(::open(tmp_cache_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
        if (cfd.fd < 0) throw std::runtime_error("Failed creating GGUF Q4 cache temp file: " + tmp_cache_path);
        tmp_guard.active = true;
        if (::ftruncate(cfd.fd, static_cast<off_t>(data_cur)) != 0) {
            throw std::runtime_error("ftruncate failed for GGUF Q4 cache (" + std::to_string(data_cur) + " bytes)");
        }
        tmp_cache_total = data_cur;
        tmp_cache_map = mmap(nullptr, data_cur, PROT_READ | PROT_WRITE, MAP_SHARED, cfd.fd, 0);
        if (tmp_cache_map == MAP_FAILED) {
            tmp_cache_map = nullptr;
            throw std::runtime_error("mmap(RW) failed for GGUF Q4 cache temp file: " + tmp_cache_path);
        }
        std::memcpy(tmp_cache_map, hdr_bytes.data(), hdr_bytes.size());
        arena_ptrs.reserve(a_entries.size());
        uint8_t* mbase = reinterpret_cast<uint8_t*>(tmp_cache_map);
        for (const auto& ae : a_entries) arena_ptrs.push_back(mbase + ae.file_offset);
    } else {
        arenas.reserve(arena_sizes.size());
        arena_ptrs.reserve(arena_sizes.size());
        @autoreleasepool {
            for (size_t sz : arena_sizes) {
                size_t alloc_sz = std::max<size_t>(align64(sz), 64u);
                id<MTLBuffer> buf =
                    [device newBufferWithLength:alloc_sz
                                        options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
                if (!buf) throw std::runtime_error("Metal buffer allocation failed during GGUF repack (" + std::to_string(alloc_sz) + " bytes)");
                uint8_t* ptr = reinterpret_cast<uint8_t*>([buf contents]);
                if (!ptr) throw std::runtime_error("Metal buffer returned null contents during GGUF repack");
                arenas.push_back(buf);
                arena_ptrs.push_back(ptr);
                new_mapped_bytes += alloc_sz;
            }
        }
    }

    // 4. Mmap all GGUF shards read-only and run striped parallel dequant -> NEON Q4_AFFINE_G64 repack
    struct ShardMap {
        void* ptr = MAP_FAILED;
        size_t size = 0;
        ~ShardMap() {
            if (ptr && ptr != MAP_FAILED && size > 0) {
                madvise(ptr, size, MADV_DONTNEED);
                munmap(ptr, size);
            }
        }
    };
    std::vector<ShardMap> shard_maps(meta.shard_paths.size());
    for (size_t si = 0; si < meta.shard_paths.size(); ++si) {
        ScopedFd fd(::open(meta.shard_paths[si].c_str(), O_RDONLY));
        if (fd.fd < 0) throw std::runtime_error("Cannot open GGUF shard: " + meta.shard_paths[si]);
        struct stat st{};
        if (fstat(fd.fd, &st) != 0 || st.st_size <= 0) throw std::runtime_error("Invalid GGUF shard: " + meta.shard_paths[si]);
        size_t fsz = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd.fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed for GGUF shard: " + meta.shard_paths[si]);
        madvise(p, fsz, MADV_SEQUENTIAL);
        shard_maps[si].ptr = p;
        shard_maps[si].size = fsz;
    }

    // Build flat worklist of (plan_idx, r0, r1) tasks so huge 3D MoE & vocab tensors fan out evenly across all cores
    struct WorkChunk {
        size_t plan_idx;
        uint64_t r0;
        uint64_t r1;
    };
    std::vector<WorkChunk> chunks;
    chunks.reserve(plan.size() * 4u);
    constexpr uint64_t kRowStripe = 512ull;
    for (size_t i = 0; i < plan.size(); ++i) {
        const auto& pi = plan[i];
        if (pi.te->quantize_to_q4 && pi.total_rows > kRowStripe) {
            for (uint64_t r0 = 0; r0 < pi.total_rows; r0 += kRowStripe) {
                chunks.push_back(WorkChunk{i, r0, std::min(pi.total_rows, r0 + kRowStripe)});
            }
        } else {
            chunks.push_back(WorkChunk{i, 0, pi.total_rows});
        }
    }

    const uint32_t gdn_hk = static_cast<uint32_t>(std::max(1, meta.lin_num_k_heads));
    const uint32_t gdn_hv = static_cast<uint32_t>(std::max(1, meta.lin_num_v_heads));
    const uint32_t gdn_dk = static_cast<uint32_t>(std::max(1, meta.lin_head_k_dim));
    const uint32_t gdn_dv = static_cast<uint32_t>(std::max(1, meta.lin_head_v_dim));
    const uint32_t gdn_ratio = (gdn_hv >= gdn_hk && (gdn_hv % gdn_hk) == 0u) ? (gdn_hv / gdn_hk) : 1u;
    const uint64_t gdn_qk_rows = 2ull * gdn_hk * gdn_dk;
    auto map_src_row = [&](GgufVHeadPerm perm, uint64_t dst_r) -> uint64_t {
        if (gdn_ratio <= 1u || perm == GgufVHeadPerm::NONE || perm == GgufVHeadPerm::OUT_V_COLS || perm == GgufVHeadPerm::VEC_ELEMS) {
            return dst_r;
        }
        if (perm == GgufVHeadPerm::QKV_V_ROWS) {
            if (dst_r < gdn_qk_rows) return dst_r;
            const uint64_t vo = dst_r - gdn_qk_rows;
            const uint64_t hv_hf = vo / gdn_dv;
            const uint64_t d = vo % gdn_dv;
            const uint64_t hv_gguf = (hv_hf % gdn_ratio) * gdn_hk + (hv_hf / gdn_ratio);
            return gdn_qk_rows + hv_gguf * gdn_dv + d;
        }
        if (perm == GgufVHeadPerm::Z_V_ROWS) {
            const uint64_t hv_hf = dst_r / gdn_dv;
            const uint64_t d = dst_r % gdn_dv;
            const uint64_t hv_gguf = (hv_hf % gdn_ratio) * gdn_hk + (hv_hf / gdn_ratio);
            return hv_gguf * gdn_dv + d;
        }
        if (perm == GgufVHeadPerm::AB_ROWS) {
            return (dst_r % gdn_ratio) * gdn_hk + (dst_r / gdn_ratio);
        }
        return dst_r;
    };

    const unsigned hw_thr = std::max(1u, std::thread::hardware_concurrency());
    const size_t n_w = std::min<size_t>(std::min<size_t>(8u, hw_thr), std::max<size_t>(1u, chunks.size()));
    std::atomic<size_t> next_chunk{0};
    std::atomic<bool> abort_flag{false};
    std::mutex exc_mtx;
    std::exception_ptr first_exc;
    std::vector<std::thread> threads;
    threads.reserve(n_w);
    {
        ThreadJoinGuard jg{threads, abort_flag};
        for (size_t ti = 0; ti < n_w; ++ti) {
            threads.emplace_back([&]() {
                std::vector<float> row_f32;
                std::vector<float> tmp_f32;
                while (!abort_flag.load(std::memory_order_acquire)) {
                    size_t ci = next_chunk.fetch_add(1);
                    if (ci >= chunks.size()) break;
                    const WorkChunk& wc = chunks[ci];
                    const GgufPlanItem& pi = plan[wc.plan_idx];
                    const GgufTensorEntry& te = *pi.te;
                    try {
                        const uint8_t* src_base = reinterpret_cast<const uint8_t*>(shard_maps[te.shard_idx].ptr) + te.file_offset;
                        uint8_t* abase = arena_ptrs[pi.arena_idx];
                        const size_t row_bytes = ggml_row_bytes(te.ggml_type, pi.K);
                        if (row_f32.size() < pi.K) row_f32.resize(pi.K);

                        if (te.quantize_to_q4) {
                            uint32_t* dst_w = reinterpret_cast<uint32_t*>(abase + pi.dst_w_off);
                            uint16_t* dst_s = reinterpret_cast<uint16_t*>(abase + pi.dst_s_off);
                            uint16_t* dst_b = reinterpret_cast<uint16_t*>(abase + pi.dst_b_off);
                            const size_t dw_stride = pi.K / 8u;
                            const size_t ng64 = pi.K / 64u;
                            const bool perm_cols = (te.vhead_perm == GgufVHeadPerm::OUT_V_COLS && gdn_ratio > 1u &&
                                                    pi.K == gdn_hv * gdn_dv);
                            if (perm_cols && tmp_f32.size() < pi.K) tmp_f32.resize(pi.K);
                            for (uint64_t r = wc.r0; r < wc.r1; ++r) {
                                const uint64_t sr = map_src_row(te.vhead_perm, r);
                                if (perm_cols) {
                                    gguf_dequantize_row_to_f32(te.ggml_type, src_base + sr * row_bytes, tmp_f32.data(), pi.K);
                                    for (uint32_t hv_hf = 0; hv_hf < gdn_hv; ++hv_hf) {
                                        const uint32_t hv_gguf = (hv_hf % gdn_ratio) * gdn_hk + (hv_hf / gdn_ratio);
                                        std::memcpy(row_f32.data() + hv_hf * gdn_dv,
                                                    tmp_f32.data() + hv_gguf * gdn_dv,
                                                    gdn_dv * sizeof(float));
                                    }
                                } else {
                                    gguf_dequantize_row_to_f32(te.ggml_type, src_base + sr * row_bytes, row_f32.data(), pi.K);
                                }
                                uint32_t* dwr = dst_w + r * dw_stride;
                                uint16_t* dsr = dst_s + r * ng64;
                                uint16_t* dbr = dst_b + r * ng64;
                                for (size_t g = 0; g < ng64; ++g) {
                                    quantize_f32_group64_q4_affine(row_f32.data() + g * 64u, dwr + g * 8u, dsr + g, dbr + g);
                                }
                            }
                        } else if (te.is_router) {
                            uint16_t* dst_f16 = reinterpret_cast<uint16_t*>(abase + pi.dst_w_off);
                            for (uint64_t r = wc.r0; r < wc.r1; ++r) {
                                gguf_dequantize_row_to_f32(te.ggml_type, src_base + r * row_bytes, row_f32.data(), pi.K);
                                uint16_t* dr = dst_f16 + r * pi.K;
                                for (uint32_t j = 0; j < pi.K; ++j) {
                                    _Float16 h = static_cast<_Float16>(row_f32[j]);
                                    std::memcpy(dr + j, &h, 2);
                                }
                            }
                        } else {
                            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(abase + pi.dst_w_off);
                            const bool perm_vec = (te.vhead_perm == GgufVHeadPerm::VEC_ELEMS && gdn_ratio > 1u &&
                                                   pi.K == gdn_hv);
                            for (uint64_t r = wc.r0; r < wc.r1; ++r) {
                                const uint64_t sr = map_src_row(te.vhead_perm, r);
                                gguf_dequantize_row_to_f32(te.ggml_type, src_base + sr * row_bytes, row_f32.data(), pi.K);
                                uint16_t* dr = dst_bf16 + r * pi.K;
                                if (te.is_ssm_a) {
                                    for (uint32_t j = 0; j < pi.K; ++j) {
                                        const uint32_t sj = perm_vec ? ((j % gdn_ratio) * gdn_hk + (j / gdn_ratio)) : j;
                                        float alog = std::log(std::max(-row_f32[sj], 1e-30f));
                                        dr[j] = ollama_f32_to_bf16(alog);
                                    }
                                } else {
                                    for (uint32_t j = 0; j < pi.K; ++j) {
                                        const uint32_t sj = perm_vec ? ((j % gdn_ratio) * gdn_hk + (j / gdn_ratio)) : j;
                                        dr[j] = ollama_f32_to_bf16(row_f32[sj]);
                                    }
                                }
                            }
                        }
                    } catch (...) {
                        abort_flag.store(true, std::memory_order_release);
                        std::lock_guard<std::mutex> lk(exc_mtx);
                        if (!first_exc) first_exc = std::current_exception();
                        break;
                    }
                }
            });
        }
        jg.abort_on_exit = false;
    }
    shard_maps.clear();
    if (first_exc) std::rethrow_exception(first_exc);

    // 5. Commit arenas or atomically finalize mmap cache
    if (build_cache) {
        munmap(tmp_cache_map, tmp_cache_total);
        tmp_cache_map = nullptr;
        if (::rename(tmp_cache_path.c_str(), cache_path.c_str()) != 0) {
            throw std::runtime_error("Atomic rename failed for GGUF Q4 cache: " + cache_path);
        }
        tmp_guard.active = false;
        const double dt_build = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr,
                     "[gguf] Built mmap Q4 cache (%zu Q4 [%zu MoE-3D], %zu plain) in %.2fs -> %s\n",
                     n_q4, n_moe, n_plain, dt_build, cache_path.c_str());
        if (!try_load_mmap_cache(cache_path)) {
            throw std::runtime_error("Failed re-mapping freshly built GGUF Q4 cache: " + cache_path);
        }
        return;
    }

    aligned_copies_.reserve(aligned_copies_.size() + arenas.size());
    for (id<MTLBuffer> buf : arenas) aligned_copies_.push_back(buf);
    for (const auto& pi : plan) {
        id<MTLBuffer> buf = arenas[pi.arena_idx];
        uint8_t* abase = arena_ptrs[pi.arena_idx];
        if (pi.te->quantize_to_q4) {
            TensorView vw{buf, pi.dst_w_off, pi.dst_w_bytes, abase + pi.dst_w_off, DType::U32,  pi.w_shape};
            TensorView vs{buf, pi.dst_s_off, pi.dst_s_bytes, abase + pi.dst_s_off, DType::BF16, pi.sb_shape};
            TensorView vb{buf, pi.dst_b_off, pi.dst_s_bytes, abase + pi.dst_b_off, DType::BF16, pi.sb_shape};
            tensors_[pi.te->canonical_name + ".weight"] = std::move(vw);
            tensors_[pi.te->canonical_name + ".scales"] = std::move(vs);
            tensors_[pi.te->canonical_name + ".biases"] = std::move(vb);
        } else {
            TensorView v{buf, pi.dst_w_off, pi.dst_w_bytes, abase + pi.dst_w_off, pi.plain_dtype, pi.w_shape};
            tensors_[pi.te->canonical_name] = std::move(v);
        }
    }
    total_mapped_bytes_ += new_mapped_bytes;

    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[gguf] Loaded %zu tensors (%zu Q4 [%zu MoE-3D], %zu plain) from %s in %.2fs (%.2f GiB RAM, 0 B SSD)\n",
                 plan.size(), n_q4, n_moe, n_plain, meta.display_name.c_str(), dt_s,
                 static_cast<double>(new_mapped_bytes) / (1024.0 * 1024.0 * 1024.0));
}

std::vector<id> SafetensorsStore::metal_buffers() const {
    std::vector<id> out;
    out.reserve(shards_.size() + aligned_copies_.size());
    for (const auto& sh : shards_) {
        if (sh.mtl_buffer != nil) out.push_back(sh.mtl_buffer);
        for (const auto& sr : sh.sub_ranges) {
            if (sr.mtl_buffer != nil) out.push_back(sr.mtl_buffer);
        }
    }
    for (id c : aligned_copies_) {
        if (c != nil) out.push_back(c);
    }
    return out;
}

void SafetensorsStore::prefetch_async(size_t max_bytes) const {
    std::vector<std::pair<uintptr_t, uintptr_t>> evicted;
    {
        std::lock_guard<std::mutex> lk(evict_mtx_);
        evicted = evicted_ranges_;
    }
    std::atomic<size_t> budget{max_bytes > 0 ? max_bytes : std::numeric_limits<size_t>::max()};

    for (const auto& sh : shards_) {
        if (!sh.mmap_ptr || sh.mmap_ptr == MAP_FAILED || sh.path.empty()) continue;
        if (budget.load(std::memory_order_relaxed) == 0) break;
        ScopedFd fd(open(sh.path.c_str(), O_RDONLY | O_NONBLOCK));
        if (fd.fd < 0) continue;
        uintptr_t base = reinterpret_cast<uintptr_t>(sh.mmap_ptr);

        auto advise_non_evicted_fd = [&](size_t f_off, size_t f_len) {
            if (f_off >= sh.file_size || f_len == 0) return;
            f_len = std::min(f_len, sh.file_size - f_off);
            uintptr_t lo = base + f_off;
            uintptr_t hi = lo + f_len;
            if (evicted.empty()) {
                advise_fd_readahead(fd.fd, f_off, f_len, &budget);
                return;
            }
            uintptr_t cur = lo;
            for (const auto& [e_lo, e_hi] : evicted) {
                if (e_hi <= cur) continue;
                if (e_lo >= hi) break;
                if (e_lo > cur) {
                    advise_fd_readahead(fd.fd, static_cast<size_t>(cur - base), static_cast<size_t>(e_lo - cur), &budget);
                }
                cur = std::max(cur, e_hi);
                if (cur >= hi) break;
            }
            if (cur < hi) {
                advise_fd_readahead(fd.fd, static_cast<size_t>(cur - base), static_cast<size_t>(hi - cur), &budget);
            }
        };

        if (!sh.sub_ranges.empty()) {
            for (const auto& sr : sh.sub_ranges) {
                advise_non_evicted_fd(sr.offset, sr.length);
            }
        } else if (sh.file_size > 0) {
            advise_non_evicted_fd(0, sh.file_size);
        }
    }
}

void SafetensorsStore::prefetch() const {
    // Copy merged evicted intervals under lock so MADV_WILLNEED NEVER re-faults pages freed by evict_tensor()!
    std::vector<std::pair<uintptr_t, uintptr_t>> evicted;
    {
        std::lock_guard<std::mutex> lk(evict_mtx_);
        evicted = evicted_ranges_;
    }

    auto advise_non_evicted = [&](uintptr_t lo, uintptr_t hi) {
        if (hi <= lo) return;
        if (evicted.empty()) {
            madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_WILLNEED);
            return;
        }
        uintptr_t cur = lo;
        for (const auto& [e_lo, e_hi] : evicted) {
            if (e_hi <= cur) continue;
            if (e_lo >= hi) break;
            if (e_lo > cur) {
                madvise(reinterpret_cast<void*>(cur), e_lo - cur, MADV_WILLNEED);
            }
            cur = std::max(cur, e_hi);
            if (cur >= hi) break;
        }
        if (cur < hi) {
            madvise(reinterpret_cast<void*>(cur), hi - cur, MADV_WILLNEED);
        }
    };

    for (const auto& sh : shards_) {
        if (!sh.mmap_ptr || sh.mmap_ptr == MAP_FAILED) continue;
        uintptr_t base = reinterpret_cast<uintptr_t>(sh.mmap_ptr);
        if (!sh.sub_ranges.empty()) {
            for (const auto& sr : sh.sub_ranges) {
                advise_non_evicted(base + sr.offset, base + sr.offset + sr.length);
            }
        } else if (sh.file_size > 0) {
            advise_non_evicted(base, base + sh.file_size);
        }
    }
}

void SafetensorsStore::evict_tensor(const TensorView& tv) {
    if (!tv.host_ptr || tv.nbytes == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(tv.host_ptr);
    if (tv.nbytes > std::numeric_limits<uintptr_t>::max() - lo) return;
    const uintptr_t hi = lo + tv.nbytes;

    // Verify tv.host_ptr belongs to one of our file-backed shard mmaps (NEVER call MADV_DONTNEED
    // on anonymous aligned_copies_ Metal heap buffers or foreign pointers!).
    bool in_shard_mmap = false;
    for (const auto& sh : shards_) {
        if (!sh.mmap_ptr || sh.mmap_ptr == MAP_FAILED || sh.mapped_size == 0) continue;
        uintptr_t s_lo = reinterpret_cast<uintptr_t>(sh.mmap_ptr);
        uintptr_t s_hi = s_lo + sh.mapped_size;
        if (lo >= s_lo && hi <= s_hi) {
            in_shard_mmap = true;
            break;
        }
    }
    if (!in_shard_mmap) return;

    const size_t ps = static_cast<size_t>(getpagesize());
    if (lo > std::numeric_limits<uintptr_t>::max() - (ps - 1u)) return;
    uintptr_t p_lo = (lo + ps - 1u) & ~(ps - 1u);
    uintptr_t p_hi = hi & ~(ps - 1u);
    if (p_hi > p_lo) {
        madvise(reinterpret_cast<void*>(p_lo), p_hi - p_lo, MADV_DONTNEED);
        std::lock_guard<std::mutex> lk(evict_mtx_);
        evicted_ranges_.emplace_back(p_lo, p_hi);
        std::sort(evicted_ranges_.begin(), evicted_ranges_.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> merged;
        merged.reserve(evicted_ranges_.size());
        for (const auto& er : evicted_ranges_) {
            if (merged.empty() || er.first > merged.back().second) {
                merged.push_back(er);
            } else if (er.second > merged.back().second) {
                merged.back().second = er.second;
            }
        }
        evicted_ranges_ = std::move(merged);
    }
}

bool SafetensorsStore::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorView& SafetensorsStore::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing tensor: " + name);
    }
    return it->second;
}

TensorView SafetensorsStore::get_optional(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return TensorView{};
    return it->second;
}

// ---------------------------------------------------------------------------
// CpuMmapQ4Weight: Zero-Metal-wiring CPU-only Q4_g64 reader (for embed_tokens)
// ---------------------------------------------------------------------------
CpuMmapQ4Weight::~CpuMmapQ4Weight() {
    close();
}

void CpuMmapQ4Weight::close() {
    for (auto& m : maps_) {
        if (m.ptr && m.ptr != MAP_FAILED) {
            munmap(m.ptr, m.size);
        }
    }
    maps_.clear();
    w_ptr_ = nullptr;
    s_ptr_ = nullptr;
    b_ptr_ = nullptr;
    out_dim_ = 0;
    in_dim_ = 0;
    groups_per_row_ = 0;
}

bool CpuMmapQ4Weight::open(const std::string& model_dir, const std::string& prefix) {
    close();
    if (is_ollama_model_spec(model_dir) || is_gguf_model_spec(model_dir)) return false;
    const std::string kw = prefix + ".weight";
    const std::string ks = prefix + ".scales";
    const std::string kb = prefix + ".biases";

    auto map_raw_random = [](const std::string& p, RawMap& out_rm) -> bool {
        int fd = ::open(p.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16) {
            ::close(fd);
            return false;
        }
        // Disable kernel sequential cluster read-ahead so untouched vocab rows stay un-faulted!
#ifdef F_RDAHEAD
        (void)fcntl(fd, F_RDAHEAD, 0);
#endif
        size_t sz = static_cast<size_t>(st.st_size);
        void* ptr = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) ptr = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) return false;
        madvise(ptr, sz, MADV_RANDOM);
        out_rm = RawMap{p, ptr, sz};
        return true;
    };

    struct ParsedHeader {
        bool valid = false;
        size_t data_base = 0;
        Json hdr;
    };
    auto parse_header_once = [](const RawMap& rm, ParsedHeader& ph) -> bool {
        if (ph.valid) return true;
        try {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(rm.ptr);
            if (rm.size < 8u) return false;
            uint64_t hlen = 0;
            std::memcpy(&hlen, base, 8);
            if (hlen == 0u || hlen > kMaxSafetensorsHeaderBytes || hlen > rm.size - 8u) return false;
            ph.data_base = 8u + static_cast<size_t>(hlen);
            ph.hdr = parse_json(std::string_view(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen)));
            if (!ph.hdr.is_object()) return false;
            ph.valid = true;
            return true;
        } catch (...) {
            return false;
        }
    };

    auto locate_in_parsed = [](const RawMap& rm, const ParsedHeader& ph, const std::string& key,
                               DType& dt, std::vector<int64_t>& shape,
                               const uint8_t*& ptr, size_t& nbytes) -> bool {
        if (!ph.valid) return false;
        try {
            const auto& obj = ph.hdr.as_object();
            auto it = obj.find(key);
            if (it == obj.end()) return false;
            size_t raw_off = 0, elem_sz = 1;
            parse_checked_tensor_meta(it->second, ph.data_base, rm.size, rm.path,
                                      dt, elem_sz, shape, raw_off, nbytes);
            ptr = reinterpret_cast<const uint8_t*>(rm.ptr) + raw_off;
            return true;
        } catch (...) {
            return false;
        }
    };

    std::string fw, fs_p, fb;
    std::string index_path = model_dir + "/model.safetensors.index.json";
    std::error_code ec_idx;
    if (fs::is_regular_file(index_path, ec_idx) && !ec_idx) {
        try {
            Json idx;
            const auto& wm = parse_checked_weight_map(index_path, idx);
            auto iw = wm.find(kw), is = wm.find(ks), ib = wm.find(kb);
            if (iw == wm.end() || is == wm.end() || ib == wm.end() ||
                !iw->second.is_string() || !is->second.is_string() || !ib->second.is_string()) {
                return false;
            }
            fw   = resolve_safe_shard_path(model_dir, iw->second.as_string());
            fs_p = resolve_safe_shard_path(model_dir, is->second.as_string());
            fb   = resolve_safe_shard_path(model_dir, ib->second.as_string());
        } catch (...) {
            return false;
        }
    } else {
        // Fallback without index.json: support arbitrary single-file names AND unindexed multi-shard dirs!
        std::set<std::string> cand_files;
        std::error_code ec_dir;
        for (const auto& entry : fs::directory_iterator(model_dir, ec_dir)) {
            if (ec_dir) break;
            std::error_code ec_e;
            if (!entry.is_regular_file(ec_e) || ec_e) continue;
            if (entry.path().extension() == ".safetensors") {
                cand_files.insert(entry.path().string());
            }
        }
        if (cand_files.empty()) return false;
        for (const auto& cand : cand_files) {
            RawMap rm;
            if (!map_raw_random(cand, rm)) continue;
            ParsedHeader ph;
            bool ok = parse_header_once(rm, ph);
            if (ok) {
                const auto& obj = ph.hdr.as_object();
                if (fw.empty()   && obj.find(kw) != obj.end()) fw = cand;
                if (fs_p.empty() && obj.find(ks) != obj.end()) fs_p = cand;
                if (fb.empty()   && obj.find(kb) != obj.end()) fb = cand;
            }
            munmap(rm.ptr, rm.size);
            if (!fw.empty() && !fs_p.empty() && !fb.empty()) break;
        }
        if (fw.empty() || fs_p.empty() || fb.empty()) return false;
    }

    maps_.reserve(3);
    std::vector<ParsedHeader> parsed_hdrs;
    parsed_hdrs.reserve(3);
    auto get_map_idx = [&](const std::string& p) -> ssize_t {
        for (size_t i = 0; i < maps_.size(); ++i) {
            if (maps_[i].path == p) return static_cast<ssize_t>(i);
        }
        RawMap rm;
        if (!map_raw_random(p, rm)) return -1;
        maps_.push_back(std::move(rm));
        parsed_hdrs.emplace_back();
        if (!parse_header_once(maps_.back(), parsed_hdrs.back())) return -1;
        return static_cast<ssize_t>(maps_.size() - 1u);
    };

    const ssize_t iw_idx = get_map_idx(fw);
    const ssize_t is_idx = get_map_idx(fs_p);
    const ssize_t ib_idx = get_map_idx(fb);
    if (iw_idx < 0 || is_idx < 0 || ib_idx < 0) { close(); return false; }

    auto is_float_dt = [](DType d) {
        return d == DType::BF16 || d == DType::F16 || d == DType::F32;
    };

    DType wdt = DType::UNKNOWN;
    std::vector<int64_t> wsh, ssh, bsh;
    const uint8_t* wp = nullptr;
    size_t w_nbytes = 0, s_nbytes = 0, b_nbytes = 0;
    const size_t wi = static_cast<size_t>(iw_idx);
    const size_t si = static_cast<size_t>(is_idx);
    const size_t bi = static_cast<size_t>(ib_idx);
    if (!locate_in_parsed(maps_[wi], parsed_hdrs[wi], kw, wdt, wsh, wp, w_nbytes) || wdt != DType::U32 || wsh.size() != 2 ||
        !locate_in_parsed(maps_[si], parsed_hdrs[si], ks, s_dtype_, ssh, s_ptr_, s_nbytes) || ssh.size() != 2 ||
        !locate_in_parsed(maps_[bi], parsed_hdrs[bi], kb, b_dtype_, bsh, b_ptr_, b_nbytes) || bsh.size() != 2 ||
        !is_float_dt(s_dtype_) || !is_float_dt(b_dtype_)) {
        close();
        return false;
    }

    if (wsh[0] <= 0 || wsh[1] <= 0 || ssh[0] != wsh[0] || ssh[1] <= 0 || bsh != ssh ||
        wsh[0] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        wsh[1] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / 8u) ||
        ssh[1] > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        close();
        return false;
    }

    w_ptr_ = wp;
    out_dim_ = static_cast<uint32_t>(wsh[0]);
    in_dim_ = static_cast<uint32_t>(wsh[1]) * 8u;
    groups_per_row_ = static_cast<uint32_t>(ssh[1]);
    if (groups_per_row_ == 0 || (in_dim_ % groups_per_row_) != 0 || ((in_dim_ / groups_per_row_) & 7u) != 0u) {
        close();
        return false;
    }
    const uint64_t exp_w_bytes = static_cast<uint64_t>(out_dim_) * static_cast<uint64_t>(wsh[1]) * 4ull;
    const uint64_t n_groups    = static_cast<uint64_t>(out_dim_) * static_cast<uint64_t>(groups_per_row_);
    if (w_nbytes < exp_w_bytes ||
        s_nbytes < n_groups * static_cast<uint64_t>(dtype_size(s_dtype_)) ||
        b_nbytes < n_groups * static_cast<uint64_t>(dtype_size(b_dtype_))) {
        close();
        return false;
    }
    return true;
}

void CpuMmapQ4Weight::gather_f32(const int* token_ids, int M, float* out_f32) const {
    if (!w_ptr_ || !token_ids || !out_f32 || M <= 0) return;
    const uint32_t words_per_row = in_dim_ >> 3;
    const uint32_t gsize = in_dim_ / groups_per_row_;
    const uint32_t words_per_g = gsize >> 3;

    for (int m = 0; m < M; ++m) {
        uint32_t row = (token_ids[m] >= 0 && static_cast<uint32_t>(token_ids[m]) < out_dim_)
            ? static_cast<uint32_t>(token_ids[m]) : 0u;
        const uint8_t* wr = w_ptr_ + static_cast<size_t>(row) * words_per_row * 4u;
        float* dst = out_f32 + static_cast<size_t>(m) * in_dim_;

        for (uint32_t g = 0; g < groups_per_row_; ++g) {
            size_t si = static_cast<size_t>(row) * groups_per_row_ + g;
            float sc = read_scalar_raw(s_ptr_, s_dtype_, si);
            float bi = read_scalar_raw(b_ptr_, b_dtype_, si);
#if defined(__aarch64__) || defined(__ARM_NEON)
            const float32x4_t vsc = vdupq_n_f32(sc);
            const float32x4_t vbi = vdupq_n_f32(bi);
            const uint8x8_t vmask = vdup_n_u8(0x0Fu);
            const uint8_t* wg = wr + static_cast<size_t>(g) * words_per_g * 4u;
            float* dg = dst + static_cast<size_t>(g) * gsize;
            uint32_t wi = 0;
            for (; wi + 2u <= words_per_g; wi += 2u) {
                uint8x8_t raw = vld1_u8(wg + static_cast<size_t>(wi) * 4u);
                uint8x8_t lo = vand_u8(raw, vmask);
                uint8x8_t hi = vshr_n_u8(raw, 4);
                uint16x8_t u16_0 = vmovl_u8(vzip1_u8(lo, hi));
                uint16x8_t u16_1 = vmovl_u8(vzip2_u8(lo, hi));
                float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0)));
                float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(u16_0));
                float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_1)));
                float32x4_t f3 = vcvtq_f32_u32(vmovl_high_u16(u16_1));
                vst1q_f32(dg + wi * 8u + 0u,  vfmaq_f32(vbi, f0, vsc));
                vst1q_f32(dg + wi * 8u + 4u,  vfmaq_f32(vbi, f1, vsc));
                vst1q_f32(dg + wi * 8u + 8u,  vfmaq_f32(vbi, f2, vsc));
                vst1q_f32(dg + wi * 8u + 12u, vfmaq_f32(vbi, f3, vsc));
            }
            if (wi < words_per_g) {
                uint8_t tail[8] = {};
                std::memcpy(tail, wg + static_cast<size_t>(wi) * 4u, 4);
                uint8x8_t raw = vld1_u8(tail);
                uint8x8_t lo = vand_u8(raw, vmask);
                uint8x8_t hi = vshr_n_u8(raw, 4);
                uint16x8_t u16_0 = vmovl_u8(vzip1_u8(lo, hi));
                float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0)));
                float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(u16_0));
                vst1q_f32(dg + wi * 8u + 0u, vfmaq_f32(vbi, f0, vsc));
                vst1q_f32(dg + wi * 8u + 4u, vfmaq_f32(vbi, f1, vsc));
            }
#else
            const uint8_t* wg = wr + static_cast<size_t>(g) * words_per_g * 4u;
            float* dg = dst + static_cast<size_t>(g) * gsize;
            for (uint32_t wi = 0; wi < words_per_g; ++wi) {
                uint32_t word = 0;
                std::memcpy(&word, wg + static_cast<size_t>(wi) * 4u, 4);
                for (uint32_t b = 0; b < 8u; ++b) {
                    dg[wi * 8u + b] = static_cast<float>((word >> (4u * b)) & 0xFu) * sc + bi;
                }
            }
#endif
        }
    }
}

std::unordered_map<std::string, SafetensorsLoc> inspect_safetensors_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::unordered_map<std::string, SafetensorsLoc> out;
    std::vector<std::string> files;
    std::error_code ec;
    const std::string idx_p = dir + "/model.safetensors.index.json";
    if (fs::is_regular_file(idx_p, ec) && !ec) {
        Json idx = parse_json(read_file_to_string(idx_p));
        if (idx.contains("weight_map") && idx["weight_map"].is_object()) {
            std::unordered_map<std::string, bool> seen;
            bool all_exist = true;
            for (const auto& kv : idx["weight_map"].as_object()) {
                if (!kv.second.is_string()) continue;
                std::string fn = kv.second.as_string();
                if (!seen[fn]) {
                    seen[fn] = true;
                    std::string fp = dir + "/" + fn;
                    std::error_code ec_s;
                    if (!fs::is_regular_file(fp, ec_s) || ec_s) {
                        all_exist = false;
                        break;
                    }
                    files.push_back(std::move(fp));
                }
            }
            if (!all_exist) files.clear();
        }
    }
    if (files.empty() && fs::is_directory(dir, ec) && !ec) {
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".safetensors") {
                files.push_back(e.path().string());
            }
        }
        std::sort(files.begin(), files.end());
    }
    for (const auto& fp : files) {
        std::ifstream ifs(fp, std::ios::binary);
        if (!ifs) continue;
        uint64_t hlen = 0;
        ifs.read(reinterpret_cast<char*>(&hlen), 8);
        if (!ifs || hlen == 0 || hlen > (128ull << 20)) continue;
        std::string hdr(static_cast<size_t>(hlen), '\0');
        ifs.read(hdr.data(), static_cast<std::streamsize>(hlen));
        if (!ifs) continue;
        const uint64_t data_base = 8ull + hlen;
        Json hj = parse_json(hdr);
        if (!hj.is_object()) continue;
        for (const auto& kv : hj.as_object()) {
            if (kv.first == "__metadata__" || !kv.second.is_object()) continue;
            const Json& obj = kv.second;
            if (!obj.contains("data_offsets") || !obj["data_offsets"].is_array() ||
                obj["data_offsets"].as_array().size() != 2u) continue;
            const uint64_t o0 = static_cast<uint64_t>(obj["data_offsets"][0].as_int(0));
            const uint64_t o1 = static_cast<uint64_t>(obj["data_offsets"][1].as_int(0));
            if (o1 < o0) continue;
            SafetensorsLoc loc;
            loc.shard_path = fp;
            loc.file_offset = data_base + o0;
            loc.nbytes = o1 - o0;
            loc.dtype = parse_dtype(obj.contains("dtype") && obj["dtype"].is_string() ? obj["dtype"].as_string() : "");
            if (obj.contains("shape") && obj["shape"].is_array()) {
                for (const auto& d : obj["shape"].as_array()) loc.shape.push_back(d.as_int(0));
            }
            out.emplace(kv.first, std::move(loc));
        }
    }
    return out;
}

} // namespace mi
