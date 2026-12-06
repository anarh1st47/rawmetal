#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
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

enum class GpuTier : int {
    UNKNOWN = 0,
    APPLE7  = 7,  // M1 family
    APPLE8  = 8,  // M2 family
    APPLE9  = 9,  // M3 / M4 family
    APPLE10 = 10  // M5+ family
};

// Optional AGX compute pipeline compiler hints (100% lossless specialization metadata).
// - tg_size_multiple_of_exec_width: set ONLY when every dispatch uses TG size divisible by 32 (strips SIMD tail guards).
// - max_total_threads_per_tg: >0 bounds threadgroup size so AGX budgets more registers/thread with fewer spills.
// - immutable_buffer_mask: bit i = 1 marks buffer(i) as MTLMutabilityImmutable (read-only weights / constant params).
struct PipelineHints {
    bool tg_size_multiple_of_exec_width = false;
    uint32_t max_total_threads_per_tg = 0;
    uint32_t immutable_buffer_mask = 0;

    static constexpr PipelineHints immutable_buffers(uint32_t mask,
                                                     bool tg_mult32 = false,
                                                     uint32_t max_tg = 0) {
        return PipelineHints{tg_mult32, max_tg, mask};
    }

    // Convenience preset for Q4_g64 / Q8_g64 weight kernels with read-only (W, S, B) at buffer(0..2)
    static constexpr PipelineHints q4_weights(bool tg_mult32 = false, uint32_t max_tg = 0) {
        return PipelineHints{tg_mult32, max_tg, 0x7u};
    }

    bool is_default() const {
        return !tg_size_multiple_of_exec_width && max_total_threads_per_tg == 0u && immutable_buffer_mask == 0u;
    }
};

class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    id device() const { return device_; }
    id queue() const { return queue_; }

    // Checked command-buffer helpers (throws if Metal returns nil or execution fails/times out/OOMs)
    id new_command_buffer(bool retained_references = true) const;
    id new_unretained_command_buffer() const { return new_command_buffer(/*retained_references=*/false); }
    void commit_and_wait(id cb, const char* label = nullptr) const;
    static void check_command_buffer(id cb, const char* label = nullptr);

    // Cross-engine synchronization helper (e.g. ANE <-> GPU MTLSharedEvent pipelining)
    id new_shared_event() const;

    std::string device_name() const;
    uint64_t recommended_max_working_set_size() const;
    GpuTier gpu_tier() const { return gpu_tier_; }
    int estimated_gpu_cores() const { return est_gpu_cores_; }
    double estimated_bandwidth_gbs() const { return est_bw_gbs_; }
    bool supports_apple9() const { return supports_apple9_; }
    bool supports_apple10() const { return supports_apple10_; }
    bool supports_metal4() const { return supports_metal4_; }
    bool is_apple10_m5() const { return gpu_tier_ == GpuTier::APPLE10; }

    // Load precompiled .metallib if present & newer than source, else compile MSL with MTLMathModeRelaxed.
    // Opens/creates a persistent disk MTLBinaryArchive keyed by (GPU, macOS build, shader SHA-256).
    void load_shader_file(const std::string& tag, const std::string& path);

    // Non-throwing Metal 4.0 shader loader (macOS 26.0+).
    // By default restricted to Apple9/Apple10 (for Q4_AFFINE_G64 m4_matmul); pass allow_all_apple_gpus=true
    // for portable MetalPerformancePrimitives (mpp::tensor_ops::matmul2d) kernels that run on Apple7+.
    bool load_library_metal4(const std::string& tag, const std::string& path, bool allow_all_apple_gpus = false);

    // Get or create compute pipeline state (falls back to empty MTLFunctionConstantValues when needed).
    // Uses persistent MTLBinaryArchive + optional MTLComputePipelineDescriptor compiler hints.
    id pipeline(const std::string& tag, const std::string& func_name, PipelineHints hints = {});

    // Get or create specialized compute pipeline state with uint32 (and optional bool) [[function_constant(index)]] values
    id pipeline_u32_constants(const std::string& tag, const std::string& func_name,
                              const std::string& cache_key,
                              const std::vector<std::pair<uint32_t, uint32_t>>& consts,
                              const std::vector<std::pair<uint32_t, bool>>& bool_consts = {},
                              PipelineHints hints = {});

    // Persist any newly compiled PSOs in MTLBinaryArchive(s) to disk atomically (also invoked in ~MetalContext).
    void flush_pso_cache();
    size_t pso_archive_hits() const { return pso_archive_hits_.load(std::memory_order_relaxed); }
    size_t pso_archive_misses() const { return pso_archive_misses_.load(std::memory_order_relaxed); }

    // Queue-level MTLResidencySet (macOS 15+, safe no-op fallback if unavailable).
    // Attach immutable weight buffers, KV slabs, and scratch heaps to keep allocations resident without
    // per-encoder useResource: loops or dummy keep-warm command buffers.
    bool supports_residency_set() const { return residency_set_ != nil; }
    id residency_set() const { return residency_set_; }
    void add_resident_allocation(id alloc, bool commit_now = true);
    void add_resident_allocations(const std::vector<id>& allocs, bool commit_now = true);
    void remove_resident_allocation(id alloc, bool commit_now = true);
    void remove_resident_allocations(const std::vector<id>& allocs, bool commit_now = true);
    void clear_resident_allocations();
    void commit_residency_set();
    size_t residency_allocation_count() const;

    // Allocate GPU buffers
    id alloc_private(size_t bytes);
    id alloc_shared(size_t bytes);
    id alloc_shared_uninit(size_t bytes);
    id alloc_shared_copy(const void* data, size_t bytes);

private:
    struct BinaryArchiveState;

    id create_pipeline_from_function(const std::string& tag, const std::string& key,
                                     id fn, const PipelineHints& hints);

    id device_ = nil;
    id queue_ = nil;
    id residency_set_ = nil;
    GpuTier gpu_tier_ = GpuTier::UNKNOWN;
    int est_gpu_cores_ = 16;
    double est_bw_gbs_ = 200.0;
    bool supports_apple9_ = false;
    bool supports_apple10_ = false;
    bool supports_metal4_ = false;
    std::string os_build_;
    std::string gpu_slug_;
    mutable std::mutex mtx_;
    mutable std::mutex residency_mtx_;
    std::unordered_map<std::string, id> libraries_;
    std::unordered_map<std::string, id> pipelines_;
    std::unordered_map<std::string, std::shared_ptr<BinaryArchiveState>> archives_;
    std::atomic<size_t> pso_archive_hits_{0};
    std::atomic<size_t> pso_archive_misses_{0};
};

} // namespace mi
