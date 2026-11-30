#pragma once

#include "metal_ctx.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mi {

// Hardware-calibrated Apple Silicon ANE + GPU profile for cross-chip scheduling (M1-M5 Base/Pro/Max/Ultra).
struct AneChipProfile {
    std::string ane_arch;                 // e.g. "h13g" (M1), "h14g" (M2), "h15g" (M3), "h16g" (M4), "h17g" (M5)
    int ane_gen = 0;                      // 13 (M1) .. 17 (M5), 0 if unknown
    int ane_cores = 16;                   // _ANEDeviceInfo numANECores (16, or 32 on Ultra)
    int num_anes = 1;                     // _ANEDeviceInfo numANEs (1, or 2 on Ultra)
    double estimated_ane_tops = 15.8;     // Peak INT8/FP16-equiv ANE TOPS (scaled by num_anes)
    int gpu_cores = 16;                   // Exact IORegistry gpu-core-count from MetalContext
    double gpu_bandwidth_gbs = 200.0;     // Estimated DRAM bandwidth (GB/s) from MetalContext
    int recommended_wide_dag_m = 64;      // Wide-DAG M* crossover where ANE r64 beats GPU MLP
    double thermal_guard_gdn_ms = 1620.0; // Scaled 48L GDN GPU ceiling (1620 ms @ 40c 546 GB/s M4 Max)

    // Scale thermal_guard_gdn_ms cleanly for arbitrary GDN layer count & hidden width
    double scaled_thermal_guard_gdn_ms(int n_gdn_layers, int hidden_dim) const;
};

// Native C++/Objective-C++ CoreML + Zero-Copy IOSurface ANE MLP engine for Qwen 3.8 27B.
// Eliminates 100% of Python / PyObjC / NumPy / CPU memcpy overhead:
//   - CVPixelBuffer (IOSurface-backed, 0x4C303068 FP16) bound zero-copy to BOTH:
//       (a) MTLBuffer (page-aligned newBufferWithBytesNoCopy for 8x vectorized half8/uint4 GPU pack/add)
//       (b) MTLTexture (R16Float fallback view on the exact same IOSurface)
//   - Lock-free async CoreML hardware-ring submission with optional MTLSharedEvent GPU<->ANE bridge
//   - Dynamic half-chunk scaling up to 1024 tokens/half (MAX_SUBS=16) with sub-block wave streaming
class AneMlpEngine {
public:
    static constexpr int MAX_SLOTS = 2;       // Half A (slot 0) and Half B (slot 1)
    static constexpr int MAX_SUBS  = 16;      // Up to 16 sub-blocks/half (e.g. 16x64=1024, 4x256=1024, 16x32=512)
    static constexpr int MAX_PIECES = 2;      // 1 (full 4-bit MLP) or 2 (halves)

    // Detect Apple Neural Engine architecture string (e.g. "h13g" M1, "h14g" M2, "h15g" M3, "h16g" M4, "h17g" M5)
    static std::string detect_ane_arch();
    // Detect full ANE + GPU chip profile (M1-M5 Base/Pro/Max/Ultra) for thermal guard & M* crossover scaling
    static AneChipProfile detect_chip_profile(const MetalContext& ctx);

    AneMlpEngine(MetalContext& ctx, const std::string& models_dir, int num_layers,
                 int hidden_width = 5120, const std::string& tag = "auto",
                 bool defer_warmup = false, int max_half_tokens = 512);
    ~AneMlpEngine();

    AneMlpEngine(const AneMlpEngine&) = delete;
    AneMlpEngine& operator=(const AneMlpEngine&) = delete;

    // 4-deep async warmup across all 4 (slot, sub) IOSurfaces (can overlap with safetensors mmap!)
    void start_warmup_async();
    void wait_warmup();

    bool ready() const { return ready_; }
    int num_layers() const { return num_layers_; }
    int num_pieces() const { return num_pieces_; }
    int block_rows() const { return block_rows_; } // 256, 64, or 32 (auto-detected from L0 model.mil)
    int active_subs() const { return active_subs_; } // clamp(max_half_tokens / block_rows_, 1, MAX_SUBS)
    int max_half_tokens() const { return active_subs_ * block_rows_; }
    int max_supported_half_tokens() const {
        const int max_subs = std::clamp(1024 / std::max(1, block_rows_), 1, MAX_SUBS);
        return max_subs * block_rows_;
    }
    bool is_conv4d() const { return is_conv4d_; } // true for 4D [1, C, 1, S] conv1x1 planar IOSurfaces, false for 2D [S, C]
    int hidden_width() const { return hidden_width_; }
    int packed_width() const { return packed_width_; }
    double load_time_ms() const { return load_time_ms_; }
    const std::string& tag() const { return tag_; }
    const std::string& ane_arch() const { return ane_arch_; }
    const AneChipProfile& chip_profile() const { return chip_profile_; }

    // Dynamically expand active_subs_ on demand up to max_supported_half_tokens() (e.g. 512 -> 1024
    // for long-context prefills at pos >= 16k without increasing idle 4k RAM footprint).
    // Returns resulting max_half_tokens() (= active_subs_ * block_rows_).
    int ensure_max_half_tokens(int target_half_tokens);

    // Zero-copy Metal textures backed by the ANE IOSurfaces (legacy/fallback accessors)
    id input_texture(int slot, int sub) const;
    id output_texture(int slot, int sub, int piece = 0) const;

    // Zero-copy Metal buffers backed directly by IOSurfaceGetBaseAddress (newBufferWithBytesNoCopy
    // with CVPixelBufferRelease deallocator). Returns nil if unavailable; check has_mtl_buffers().
    id input_mtl_buffer(int slot, int sub = 0) const;
    id output_mtl_buffer(int slot, int sub = 0, int piece = 0) const;
    bool has_mtl_buffers() const;

    // Exact IOSurface strides & buffer sizes for direct MTLBuffer indexing:
    //   conv4d=true:  elem(tok, ch) = buf[ch * row_stride_elems + tok]
    //   conv4d=false: elem(tok, ch) = buf[tok * row_stride_elems + ch]
    size_t input_bytes_per_row(int slot = 0, int sub = 0) const;
    size_t output_bytes_per_row(int slot = 0, int sub = 0, int piece = 0) const;
    size_t input_row_stride_elems(int slot = 0, int sub = 0) const;
    size_t output_row_stride_elems(int slot = 0, int sub = 0, int piece = 0) const;
    size_t input_buffer_bytes(int slot = 0, int sub = 0) const;
    size_t output_buffer_bytes(int slot = 0, int sub = 0, int piece = 0) const;

    // Optional SmoothQuant inv1 buffer (f32[5120]) for layer L; nil if inv1 == 1.0 everywhere
    id inv1_buffer(int layer) const;

    // Persistent per-slot MTLSharedEvent (1 strictly monotonic event per slot for GPU <-> ANE chaining)
    id shared_event(int slot) const;

    // Cross-slot async ANE hardware-ring submission (zero worker thread, zero mutex/CV!)
    void submit_slot(int layer, int slot, int n_subs);
    bool is_slot_done(int slot) const;
    void wait_slot(int slot);
    void drain_all_slots() noexcept;

    // Non-blocking GPU -> ANE -> GPU MTLSharedEvent bridge (eliminates synchronous CPU waitUntilCompleted!):
    //   - If wait_val > 0 and shared_event != nil: waits asynchronously via MTLSharedEventListener
    //     for [gpu_cb encodeSignalEvent:shared_event value:wait_val] before submitting to ANE.
    //   - On completion (success OR error/cancel), advances shared_event.signaledValue to >= signal_val
    //     so downstream GPU CBs on [next_cb encodeWaitForEvent:shared_event value:signal_val] never hang.
    //   - Recommended: use one monotonic MTLSharedEvent per slot (e.g. ane->shared_event(slot)).
    void submit_slot_async_event(int layer, int slot, int n_subs,
                                 id shared_event, uint64_t wait_val, uint64_t signal_val);
    void submit_slot_async_event(int layer, int slot,
                                 id shared_event, uint64_t wait_val, uint64_t signal_val);

    // Sub-block streaming wave: submits disjoint range [sub_begin, sub_begin + n_subs) on `slot`
    // without waiting on other active waves on the same slot (enables overlapping sub-waves).
    void submit_sub_wave_async_event(int layer, int slot, int sub_begin, int n_subs,
                                     id shared_event, uint64_t wait_val, uint64_t signal_val);

    // Non-blocking error inspection & deadlock-free cancellation/drain of pending MTLSharedEvent waits
    bool has_slot_error(int slot) const;
    std::string take_slot_error(int slot);
    void cancel_and_drain_slots() noexcept;

    // Convenience wrappers operating on the most recently submitted slot
    void submit(int layer, int slot, int n_subs);
    void wait();

private:
    struct IoSurfaceBinding {
        void* pixel_buffer = nullptr; // CVPixelBufferRef
        id multi_array = nil;         // MLMultiArray*
        id mtl_texture = nil;         // id<MTLTexture> (zero-copy R16Float on same IOSurface!)
        id mtl_buffer = nil;          // id<MTLBuffer> (zero-copy NoCopy on IOSurfaceGetBaseAddress!)
        size_t bytes_per_row = 0;     // IOSurfaceGetBytesPerRow (always 64B-aligned on Apple Silicon)
        size_t buffer_bytes = 0;      // Page-aligned MTLBuffer length (>= IOSurfaceGetAllocSize)
    };

    struct PieceCall {
        id model = nil;    // MLModel*
        id provider = nil; // MLDictionaryFeatureProvider* (per slot & sub)
        id options = nil;  // MLPredictionOptions* (outputBackings -> out_surf)
        id out_name = nil; // NSString* output feature name (for outputBackings verification)
    };

    struct LayerSlotSub {
        PieceCall pieces[MAX_PIECES];
    };

    struct LayerData {
        id models[MAX_PIECES] = {nil, nil};
        LayerSlotSub calls[MAX_SLOTS][MAX_SUBS];
        id inv1_buf = nil; // f32[5120] or nil if all 1.0
    };

    struct PendingEventWait {
        uint64_t token = 0;
        id shared_event = nil; // id<MTLSharedEvent>
        uint64_t wait_val = 0;
        uint64_t signal_val = 0;
        std::function<void()> abort_pending;
    };

    MetalContext& ctx_;
    int num_layers_ = 0;
    int num_pieces_ = 1;
    int block_rows_ = 256;
    int active_subs_ = 2;
    bool is_conv4d_ = false;
    int hidden_width_ = 5120;
    int packed_width_ = 5184;
    std::string tag_;
    std::string ane_arch_;
    AneChipProfile chip_profile_;
    bool ready_ = false;
    double load_time_ms_ = 0.0;

    // Shared zero-copy IOSurface IO buffers: [slot][sub]
    IoSurfaceBinding in_io_[MAX_SLOTS][MAX_SUBS];
    IoSurfaceBinding out_io_[MAX_SLOTS][MAX_SUBS][MAX_PIECES];
    std::vector<LayerData> layers_;

    // Per-slot persistent CoreML async completion tracking (zero worker thread, zero per-call allocs!)
    id grp_[MAX_SLOTS] = {nil, nil}; // dispatch_group_t under ARC
    id shared_ev_[MAX_SLOTS] = {nil, nil}; // id<MTLSharedEvent> under ARC
    id event_queue_ = nil;    // dispatch_queue_t (USER_INTERACTIVE concurrent)
    id event_listener_ = nil; // MTLSharedEventListener*
    std::atomic<int> slot_rem_[MAX_SLOTS];
    std::atomic<bool> slot_cancelled_[MAX_SLOTS];
    mutable std::mutex err_mtx_;
    std::string slot_err_[MAX_SLOTS];
    std::mutex event_sig_mtx_;
    std::mutex pending_mtx_;
    std::vector<PendingEventWait> pending_events_[MAX_SLOTS];
    std::atomic<uint64_t> next_pending_token_{1};
    int last_slot_ = 0;

    // 4-deep async startup warmup thread
    std::thread warmup_thread_;
    bool warmup_started_ = false;
    std::string warmup_err_;

    IoSurfaceBinding create_iosurface_io(int seq_rows, int channels, bool conv4d);
    void destroy_iosurface_io(IoSurfaceBinding& b);
    void cleanup_iosurfaces() noexcept;
    void run_warmup_4deep();
    void signal_event_monotonic(id shared_event, uint64_t val) noexcept;
    void submit_wave_impl(int layer, int slot, int sub_begin, int n_subs,
                          id shared_event, uint64_t wait_val, uint64_t signal_val,
                          bool wait_prior_slot);
};

} // namespace mi
