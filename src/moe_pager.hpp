#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "metal_ctx.hpp"

namespace mi {

struct MoeArenaLayout {
    size_t off_gw = 0, sz_gw = 0;
    size_t off_gs = 0, sz_gs = 0;
    size_t off_gb = 0, sz_gb = 0;
    size_t off_uw = 0, sz_uw = 0;
    size_t off_us = 0, sz_us = 0;
    size_t off_ub = 0, sz_ub = 0;
    size_t off_dw = 0, sz_dw = 0;
    size_t off_ds = 0, sz_ds = 0;
    size_t off_db = 0, sz_db = 0;
    size_t slot_bytes = 0;       // 4096-byte aligned per-expert contiguous block
    uint32_t w_slot_u32 = 0;     // slot_bytes / 4
    uint32_t sb_slot_u16 = 0;    // slot_bytes / 2
};

struct MoePagerStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t prefetch_hits = 0;
    uint64_t prefetch_loads = 0;
    uint64_t evictions = 0;
    uint64_t bytes_read = 0;
    double   io_wait_ms = 0.0;
};

// Strata-style SSD Expert Streaming Arena for Sparse MoE models (100B-400B+ on 16-64 GB Macs).
// Maintains a single pinned StorageModeShared Metal arena of contiguous 4 KiB-aligned Q4_AFFINE_G64
// expert slots with Clock-LFU eviction, parallel pread() I/O pool, background next-layer prefetch,
// and exact multi-wave prefill support. Supports zero-extra-disk direct GGUF/safetensors streaming
// AND optional packed 4 KiB-aligned .rawmetal_experts store for single-pread() NVMe line rate.
class MoeExpertPager {
public:
    MoeExpertPager(MetalContext& ctx,
                   const std::string& model_spec,
                   int num_layers,
                   int num_experts,
                   int top_k,
                   int hidden_size,
                   int moe_intermediate_size,
                   size_t budget_bytes,
                   bool build_pack_file = false);
    ~MoeExpertPager();

    MoeExpertPager(const MoeExpertPager&) = delete;
    MoeExpertPager& operator=(const MoeExpertPager&) = delete;

    const MoeArenaLayout& layout() const { return layout_; }
    id arena_buffer() const { return arena_buf_; }
    uint32_t num_slots() const { return num_slots_; }
    size_t arena_bytes() const { return static_cast<size_t>(num_slots_) * layout_.slot_bytes; }
    std::string backend_desc() const { return backend_desc_; }
    MoePagerStats stats() const { return stats_; }

    // Called immediately after GPU finishes the router command buffer for `layer_idx` (M <= 8 decode/verify).
    // Resolves `topk_idx[0 .. M*K_top - 1]` into physical arena slots in `out_slot_idx[0 .. M*K_top - 1]`,
    // loading any cold misses in parallel into evicted Clock-LFU slots, pinning active slots against
    // eviction until the next `resolve_*` call, and starting async prefetch for `layer_idx + 1`.
    void resolve_decode(int layer_idx,
                        const uint32_t* topk_idx,
                        uint32_t count,
                        uint32_t* out_slot_idx);

    // Partition unique active experts in `topk_idx[0 .. count - 1]` into waves of size <= num_slots().
    std::vector<std::vector<uint32_t>> plan_prefill_waves(const uint32_t* topk_idx, uint32_t count) const;

    // Load a single prefill wave of experts for `layer_idx` into the arena, populating
    // `out_exp_to_slot[0 .. E - 1]` with physical slot indices (and 0xFFFFFFFFu for non-wave experts).
    // When `is_last_wave` is true and `layer_idx + 1 < num_layers`, starts async prefetch for `layer_idx + 1`.
    void load_prefill_wave(int layer_idx,
                           const std::vector<uint32_t>& wave_experts,
                           uint32_t* out_exp_to_slot,
                           bool is_last_wave);

    // Wait for any in-flight background prefetch before shutdown or reset.
    void flush_prefetch();

    // Compute exact Q4_AFFINE_G64 contiguous slot layout for a given (H, I_exp).
    static MoeArenaLayout compute_layout(uint32_t H, uint32_t I_exp);

private:
    enum class Backend {
        GGUF_DIRECT,
        SAFETENSORS_DIRECT,
        PACKED_FILE,
    };

    struct GgufSliceSpec {
        uint32_t shard_idx = 0;
        uint64_t base_offset = 0;
        uint32_t ggml_type = 0;
        uint64_t expert_bytes = 0; // O_exp * row_bytes
        uint32_t rows_per_expert = 0;
        uint32_t cols = 0;
        size_t   row_bytes = 0;
    };

    struct SfSliceSpec {
        uint32_t shard_idx = 0;
        uint64_t w_base = 0, w_exp_bytes = 0;
        uint64_t s_base = 0, s_exp_bytes = 0;
        uint64_t b_base = 0, b_exp_bytes = 0;
    };

    struct LayerSource {
        GgufSliceSpec g_gate, g_up, g_down;
        SfSliceSpec   s_gate, s_up, s_down;
    };

    struct SlotMeta {
        int32_t  key = -1;       // layer * E + expert, or -1 if empty
        uint64_t pin_gen = 0;    // pinned if == active_cb_gen_
        uint8_t  ref_bits = 0;   // Clock-LFU counter (0..3)
        bool     from_prefetch = false;
    };

    struct LoadJob {
        int32_t  key = -1;
        uint32_t slot = 0;
        uint8_t  slice_mask = 0x7u; // bit0=gate, bit1=up, bit2=down_lo, bit3=down_hi (0xFF=full slot)
    };

    void init_gguf_sources(const std::string& model_spec);
    void init_safetensors_sources(const std::string& model_spec);
    bool try_open_pack_file(const std::string& pack_path);
    void build_pack_file(const std::string& pack_path);
    void load_expert_into_slot(int32_t key, uint8_t* dst_slot, uint8_t slice_mask = 0xFFu);
    uint32_t alloc_victim_slot(bool allow_fail = false, bool cold_only = false);
    void run_jobs_sync(const std::vector<LoadJob>& jobs);
    void start_prefetch_async(int next_layer);
    void wait_prefetch_locked();
    void worker_loop();

    MetalContext& ctx_;
    int num_layers_ = 0;
    int num_experts_ = 0;
    int top_k_ = 8;
    uint32_t H_ = 0;
    uint32_t I_exp_ = 0;
    MoeArenaLayout layout_{};

    Backend backend_ = Backend::GGUF_DIRECT;
    std::string backend_desc_;
    std::string display_name_;
    std::string fingerprint_;

    std::vector<int> shard_fds_;
    std::vector<LayerSource> layer_sources_;
    int pack_fd_ = -1;
    uint64_t pack_data_offset_ = 0;

    id arena_buf_ = nil;
    uint8_t* arena_ptr_ = nullptr;
    uint32_t num_slots_ = 0;

    // Cache directory & Clock-LFU state (accessed only on main thread when worker pool is idle)
    std::vector<int32_t>  key_to_slot_; // [num_layers * E], -1 = not resident
    std::vector<SlotMeta> slots_;       // [num_slots]
    std::vector<uint32_t> layer_freq_;  // [num_layers * E]
    uint32_t clock_hand_ = 0;
    uint64_t active_cb_gen_ = 1;
    MoePagerStats stats_{};

    // Persistent I/O worker pool
    std::vector<std::thread> workers_;
    std::mutex pool_mtx_;
    std::condition_variable pool_cv_;
    std::condition_variable done_cv_;
    bool stop_workers_ = false;
    std::vector<LoadJob> cur_jobs_;
    std::atomic<size_t> next_job_idx_{0};
    size_t jobs_remaining_ = 0;
    uint64_t batch_seq_ = 0;
    bool prefetch_in_flight_ = false;
    std::vector<LoadJob> pending_pf_;
    std::string worker_error_;
};

} // namespace mi
