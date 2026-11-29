#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "safetensors.hpp"
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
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
        if (key.rfind(p, 0) == 0) return true;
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
            std::vector<bool> subrange_used(out.shard.sub_ranges.size(), false);
            std::vector<PackedCopyItem> packed_items;
            size_t packed_bytes = 0;
            for (auto& pt : kept) {
                TensorView tv;
                tv.dtype = pt.dtype;
                tv.shape = std::move(pt.shape);
                tv.nbytes = pt.nbytes;

                bool need_packed = false;
                const uint8_t* copy_src = nullptr;
                size_t copy_nbytes = 0;

                if (pt.nbytes == 0 || out.shard.sub_ranges.empty()) {
                    need_packed = true;
                    copy_src = nullptr;
                    copy_nbytes = 0;
                } else {
                    size_t lo = 0, hi = out.shard.sub_ranges.size();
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

                    // Byte-element tensors (U8 / F8_E4M3) have 1-byte natural alignment and use byte-safe
                    // packed_uchar loads in kernels -> zero-copy MAP_SHARED without multi-GiB aligned_copies!
                    size_t req_align = (tv.dtype == DType::U8 || tv.dtype == DType::F8_E4M3)
                        ? 1u
                        : std::max<size_t>(4, pt.elem_sz);
                    bool skip_copy = (allow_unaligned_q4 && is_unaligned_q4_key(pt.full_key, tv.dtype)) ||
                                     (allow_unaligned_bf16 && tv.dtype == DType::BF16);
                    if (!skip_copy && (tv.offset % req_align != 0)) {
                        need_packed = true;
                        copy_src = tv.host_ptr;
                        copy_nbytes = tv.nbytes;
                    } else {
                        subrange_used[lo] = true;
                    }
                }
                size_t tidx = out.tensors.size();
                out.tensors.emplace_back(std::move(pt.full_key), std::move(tv));
                if (need_packed) {
                    enqueue_packed_copy(device, packed_items, packed_bytes, out, tidx, copy_src, copy_nbytes);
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

        bool any_direct = false;
        std::vector<PackedCopyItem> packed_items;
        size_t packed_bytes = 0;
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
                             (allow_unaligned_bf16 && tv.dtype == DType::BF16);
            // 0-byte tensors at exact page-aligned EOF would have offset == [mtl_buf length] (invalid in Metal)
            bool need_packed = (tv.nbytes == 0) || (!skip_copy && (tv.offset % req_align != 0));
            const uint8_t* copy_src = (tv.nbytes > 0) ? tv.host_ptr : nullptr;
            size_t copy_nbytes = tv.nbytes;
            if (!need_packed) any_direct = true;
            size_t tidx = out.tensors.size();
            out.tensors.emplace_back(std::move(full_key), std::move(tv));
            if (need_packed) {
                enqueue_packed_copy(device, packed_items, packed_bytes, out, tidx, copy_src, copy_nbytes);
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
    std::string index_path = dir + "/model.safetensors.index.json";
    std::set<std::string> shard_files;
    std::error_code ec_idx;
    if (fs::is_regular_file(index_path, ec_idx) && !ec_idx) {
        Json idx;
        for (const auto& [k, v] : parse_checked_weight_map(index_path, idx)) {
            if (!v.is_string()) {
                throw std::runtime_error("Non-string shard path in weight_map for key '" + k + "' in " + index_path);
            }
            if (!matches_any_prefix(k, skip_prefixes)) {
                shard_files.insert(resolve_safe_shard_path(dir, v.as_string()));
            }
        }
    } else {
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
    std::string index_path = dir + "/model.safetensors.index.json";
    std::set<std::string> shard_files;
    std::error_code ec_idx;
    if (fs::is_regular_file(index_path, ec_idx) && !ec_idx) {
        Json idx;
        for (const auto& [k, v] : parse_checked_weight_map(index_path, idx)) {
            if (!v.is_string()) {
                throw std::runtime_error("Non-string shard path in weight_map for key '" + k + "' in " + index_path);
            }
            if (matches_any_prefix(k, include_prefixes)) {
                shard_files.insert(resolve_safe_shard_path(dir, v.as_string()));
            }
        }
    } else {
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

} // namespace mi
