#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
typedef void* id;
#endif

namespace mi {

enum class DType {
    F32,
    F16,
    BF16,
    U32,
    I32,
    U8,
    F8_E4M3,
    UNKNOWN
};

struct TensorView {
    id buffer = nil;      // id<MTLBuffer> (shard buffer, zero-copy mmap)
    size_t offset = 0;    // byte offset inside shard buffer
    size_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;

    bool valid() const { return buffer != nil; }
    int64_t numel() const {
        if (shape.empty()) return valid() ? 1 : 0;
        uint64_t n = 1;
        for (int64_t s : shape) {
            if (s < 0) return 0;
            uint64_t su = static_cast<uint64_t>(s);
            if (su != 0 && n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / su) return 0;
            n *= su;
        }
        return static_cast<int64_t>(n);
    }
};

// Ref-counted RAII owner for an mmap'd safetensors shard; captured by NoCopy MTLBuffer deallocators
// so munmap() NEVER executes before Metal finishes GPU work and releases every referencing MTLBuffer.
struct MmapRegion {
    void* ptr = nullptr;
    size_t size = 0;

    MmapRegion() = default;
    MmapRegion(void* p, size_t s) : ptr(p), size(s) {}
    ~MmapRegion();

    MmapRegion(const MmapRegion&) = delete;
    MmapRegion& operator=(const MmapRegion&) = delete;
};

struct MappedSubRange {
    size_t offset = 0;
    size_t length = 0;
    id mtl_buffer = nil; // id<MTLBuffer>
};

struct MappedShard {
    std::string path;
    std::shared_ptr<MmapRegion> region;
    void* mmap_ptr = nullptr; // non-owning view of region->ptr
    size_t file_size = 0;
    size_t mapped_size = 0;
    id mtl_buffer = nil; // id<MTLBuffer> (whole-shard buffer when no skip_prefixes)
    std::vector<MappedSubRange> sub_ranges; // selective page-aligned Metal sub-buffers when filtering
};

class SafetensorsStore {
public:
    SafetensorsStore() = default;
    ~SafetensorsStore();

    SafetensorsStore(const SafetensorsStore&) = delete;
    SafetensorsStore& operator=(const SafetensorsStore&) = delete;

    // Load a model directory (reads model.safetensors.index.json if present, else all *.safetensors).
    // Parallelizes multi-shard mmap + Metal mapping; skips tensors matching any skip_prefix.
    void load_dir(id device, const std::string& dir, const std::vector<std::string>& skip_prefixes = {},
                  bool prefetch_now = true, bool allow_unaligned_q4 = false,
                  bool allow_unaligned_bf16 = false);

    // Load ONLY tensors matching at least one include_prefix (zero mmap/wiring of non-matching shards/tensors).
    void load_dir_only(id device, const std::string& dir, const std::vector<std::string>& include_prefixes,
                       bool prefetch_now = true, bool allow_unaligned_q4 = false,
                       bool allow_unaligned_bf16 = false);

    // Load an Ollama MLX/NVFP4 manifest directly into 64B-aligned Q4_AFFINE_G64 Metal buffers via
    // parallel ARM64 NEON in-RAM repacking (0 bytes extra disk duplication).
    void load_ollama(id device, const std::string& model_spec,
                     const std::vector<std::string>& skip_prefixes = {},
                     const std::vector<std::string>& include_prefixes = {});

    // Load a single/sharded GGUF model (or Ollama GGUF manifest) into 64B-aligned Q4_AFFINE_G64 Metal
    // buffers with optional zero-copy MAP_SHARED Q4 mmap cache (--ollama-cache).
    void load_gguf(id device, const std::string& model_spec,
                   const std::vector<std::string>& skip_prefixes = {},
                   const std::vector<std::string>& include_prefixes = {});

    // Load a single .safetensors file (e.g., mtp.safetensors)
    void load_file(id device, const std::string& path, const std::string& key_prefix = "",
                   bool prefetch_now = true, const std::vector<std::string>& skip_prefixes = {},
                   bool allow_unaligned_q4 = false, bool allow_unaligned_bf16 = false);

    bool has(const std::string& name) const;
    const TensorView& get(const std::string& name) const;
    TensorView get_optional(const std::string& name) const;

    size_t total_mapped_bytes() const { return total_mapped_bytes_; }
    size_t tensor_count() const { return tensors_.size(); }

    // Collect all live MTLBuffer allocations owned by this store (e.g. for MetalContext::add_resident_allocations)
    std::vector<id> metal_buffers() const;

    // Advise OS kernel to asynchronously pre-read non-evicted mapped shards back into RAM
    void prefetch() const;

    // Non-blocking fcntl(F_RDADVISE) bounded prefetch into Unified Buffer Cache (never stalls boot; 0 = unbounded)
    void prefetch_async(size_t max_bytes = 0) const;

    // Release resident pages of an unused mmap'd tensor back to macOS (e.g. GPU MLP weights replaced by ANE_SHARE)
    void evict_tensor(const TensorView& tv);

private:
    std::vector<MappedShard> shards_;
    std::vector<id> aligned_copies_; // fallback only if a tensor offset is misaligned
    std::unordered_map<std::string, TensorView> tensors_;
    mutable std::mutex evict_mtx_;
    std::vector<std::pair<uintptr_t, uintptr_t>> evicted_ranges_;
    size_t total_mapped_bytes_ = 0;
};

// Zero-Metal-wiring CPU-only read-only mmap reader for Q4_g64 embedding tables (e.g. embed_tokens).
// Never creates an MTLBuffer or calls MADV_WILLNEED, so untouched vocab rows stay un-faulted & unwired!
class CpuMmapQ4Weight {
public:
    CpuMmapQ4Weight() = default;
    ~CpuMmapQ4Weight();

    CpuMmapQ4Weight(const CpuMmapQ4Weight&) = delete;
    CpuMmapQ4Weight& operator=(const CpuMmapQ4Weight&) = delete;

    // Open <prefix>.weight / .scales / .biases from model_dir (index.json or model.safetensors)
    bool open(const std::string& model_dir, const std::string& prefix);
    void close();

    bool valid() const { return w_ptr_ != nullptr; }
    uint32_t out_dim() const { return out_dim_; }
    uint32_t in_dim() const { return in_dim_; }

    // Dequantize M requested rows into contiguous float32 out_f32[M * in_dim] using ARM NEON
    void gather_f32(const int* token_ids, int M, float* out_f32) const;

private:
    struct RawMap {
        std::string path;
        void* ptr = nullptr;
        size_t size = 0;
    };
    std::vector<RawMap> maps_;
    const uint8_t*  w_ptr_ = nullptr;
    const uint8_t*  s_ptr_ = nullptr;
    const uint8_t*  b_ptr_ = nullptr;
    DType s_dtype_ = DType::BF16;
    DType b_dtype_ = DType::BF16;
    uint32_t out_dim_ = 0;
    uint32_t in_dim_ = 0;
    uint32_t groups_per_row_ = 0;
};

struct SafetensorsLoc {
    std::string shard_path;
    uint64_t file_offset = 0; // absolute byte offset inside shard file
    uint64_t nbytes = 0;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
};

// Header-only scan of all .safetensors shards in `dir` (0 bytes mmap'd, <2 ms).
// Used by SsdMoeArena to stream cold MLX/HF MoE experts directly via F_NOCACHE pread().
std::unordered_map<std::string, SafetensorsLoc> inspect_safetensors_dir(const std::string& dir);

DType parse_dtype(const std::string& s);
size_t dtype_size(DType d);
std::string read_file_to_string(const std::string& path);

} // namespace mi
