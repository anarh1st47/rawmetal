#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "metal_include.hpp"
#include "safetensors.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <mach-o/dyld.h>
#include <stdexcept>
#include <sys/sysctl.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace mi {

namespace {

std::string ns_to_std(NSString* s) {
    if (!s) return "";
    const char* c = [s UTF8String];
    return c ? std::string(c) : std::string();
}

const char* mtl_cb_error_code_name(NSInteger code) {
    switch (code) {
        case MTLCommandBufferErrorNone:             return "None";
        case MTLCommandBufferErrorInternal:         return "Internal";
        case MTLCommandBufferErrorTimeout:          return "Timeout";
        case MTLCommandBufferErrorPageFault:        return "PageFault";
        case MTLCommandBufferErrorAccessRevoked:    return "AccessRevoked";
        case MTLCommandBufferErrorNotPermitted:     return "NotPermitted";
        case MTLCommandBufferErrorOutOfMemory:      return "OutOfMemory";
        case MTLCommandBufferErrorInvalidResource:  return "InvalidResource";
        case MTLCommandBufferErrorMemoryless:       return "Memoryless";
        default:                                    return "Unknown";
    }
}

// Read exact hardware GPU core count from public IOKit ("gpu-core-count") via dlopen,
// matching the exact MTLDevice registryID first (safe on multi-GPU / VM hosts).
int query_ioreg_gpu_cores(uint64_t registry_id) {
    void* iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY);
    if (!iokit) return 0;
    using IdMatchingFn = CFMutableDictionaryRef (*)(uint64_t);
    using MatchingFn = CFMutableDictionaryRef (*)(const char*);
    using GetMatchingFn = uint32_t (*)(uint32_t, CFDictionaryRef);
    using CreatePropFn = CFTypeRef (*)(uint32_t, CFStringRef, CFAllocatorRef, uint32_t);
    using ReleaseFn = int (*)(uint32_t);

    auto fn_id_match = reinterpret_cast<IdMatchingFn>(dlsym(iokit, "IORegistryEntryIDMatching"));
    auto fn_match    = reinterpret_cast<MatchingFn>(dlsym(iokit, "IOServiceMatching"));
    auto fn_get      = reinterpret_cast<GetMatchingFn>(dlsym(iokit, "IOServiceGetMatchingService"));
    auto fn_prop     = reinterpret_cast<CreatePropFn>(dlsym(iokit, "IORegistryEntryCreateCFProperty"));
    auto fn_rel      = reinterpret_cast<ReleaseFn>(dlsym(iokit, "IOObjectRelease"));
    if (!fn_get || !fn_prop || !fn_rel) return 0;

    uint32_t svc = 0u;
    if (registry_id != 0u && fn_id_match) {
        CFMutableDictionaryRef id_match = fn_id_match(registry_id);
        if (id_match) {
            svc = fn_get(0u /* kIOMainPortDefault */, id_match); // consumes `id_match`
        }
    }
    if (svc == 0u && fn_match) {
        CFMutableDictionaryRef matching = fn_match("IOAccelerator");
        if (matching) {
            svc = fn_get(0u /* kIOMainPortDefault */, matching); // consumes `matching`
        }
    }
    if (svc == 0u) return 0;

    int cores = 0;
    CFTypeRef val = fn_prop(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0u);
    if (val) {
        if (CFGetTypeID(val) == CFNumberGetTypeID()) {
            int32_t n = 0;
            if (CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt32Type, &n) && n > 0 && n <= 512) {
                cores = static_cast<int>(n);
            }
        }
        CFRelease(val);
    }
    fn_rel(svc);
    return cores;
}

std::string executable_dir() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz == 0) return "";
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) != 0) return "";
    std::error_code ec;
    fs::path p = fs::weakly_canonical(fs::path(buf.c_str()), ec);
    if (ec) p = fs::path(buf.c_str());
    return p.parent_path().string();
}

bool paths_refer_to_same_dir(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    std::error_code ec_a, ec_b;
    fs::path ca = fs::weakly_canonical(fs::path(a), ec_a);
    fs::path cb = fs::weakly_canonical(fs::path(b), ec_b);
    return !ec_a && !ec_b && ca == cb;
}

void estimate_chip_specs(const std::string& dev_name, uint64_t registry_id,
                         bool apple10, bool apple9, bool apple8, bool apple7,
                         GpuTier& out_tier, int& out_cores, double& out_bw) {
    std::string lo = dev_name;
    for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    const bool is_ultra = (lo.find("ultra") != std::string::npos);
    const bool is_max   = (lo.find("max")   != std::string::npos);
    const bool is_pro   = (lo.find("pro")   != std::string::npos);
    const bool is_m5    = (lo.find("m5")    != std::string::npos);
    const bool is_m4    = (lo.find("m4")    != std::string::npos);
    const bool is_m3    = (lo.find("m3")    != std::string::npos);
    const bool is_m2    = (lo.find("m2")    != std::string::npos);
    const bool is_m1    = (lo.find("m1")    != std::string::npos);

    if (apple10 || is_m5) out_tier = GpuTier::APPLE10;
    else if (apple9)      out_tier = GpuTier::APPLE9;
    else if (apple8)      out_tier = GpuTier::APPLE8;
    else if (apple7)      out_tier = GpuTier::APPLE7;
    else                  out_tier = GpuTier::UNKNOWN;

    if (is_m5 || apple10) {
        if (is_ultra)    { out_cores = 80; out_bw = 1000.0; }
        else if (is_max) { out_cores = 40; out_bw = 600.0; }
        else if (is_pro) { out_cores = 20; out_bw = 300.0; }
        else             { out_cores = 10; out_bw = 153.0; }
    } else if (is_m4) {
        if (is_ultra)    { out_cores = 80; out_bw = 1000.0; }
        else if (is_max) { out_cores = 40; out_bw = 546.0; }
        else if (is_pro) { out_cores = 20; out_bw = 273.0; }
        else             { out_cores = 10; out_bw = 120.0; }
    } else if (is_m3) {
        if (is_ultra)    { out_cores = 80; out_bw = 819.0; }
        else if (is_max) { out_cores = 40; out_bw = 400.0; }
        else if (is_pro) { out_cores = 18; out_bw = 150.0; }
        else             { out_cores = 10; out_bw = 100.0; }
    } else if (is_m2) {
        if (is_ultra)    { out_cores = 76; out_bw = 800.0; }
        else if (is_max) { out_cores = 38; out_bw = 400.0; }
        else if (is_pro) { out_cores = 19; out_bw = 200.0; }
        else             { out_cores = 10; out_bw = 100.0; }
    } else if (is_m1) {
        if (is_ultra)    { out_cores = 64; out_bw = 800.0; }
        else if (is_max) { out_cores = 32; out_bw = 400.0; }
        else if (is_pro) { out_cores = 16; out_bw = 200.0; }
        else             { out_cores = 8;  out_bw = 68.0; }
    } else {
        // Conservative fallback for unrecognized Apple Silicon SKUs
        out_cores = is_ultra ? 64 : (is_max ? 32 : (is_pro ? 16 : 10));
        out_bw    = is_ultra ? 800.0 : (is_max ? 400.0 : (is_pro ? 200.0 : 100.0));
    }

    // Override heuristic core count with exact hardware IORegistry gpu-core-count (and refine binned Max BW)
    const int hw_cores = query_ioreg_gpu_cores(registry_id);
    if (hw_cores > 0) {
        out_cores = hw_cores;
        if (is_m4 && is_max && hw_cores <= 34) out_bw = 410.0;
        else if (is_m3 && is_max && hw_cores <= 32) out_bw = 300.0;
    }
}

std::string sanitize_slug(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    bool prev_us = false;
    for (unsigned char c : in) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(c));
            prev_us = false;
        } else if (!prev_us && !out.empty()) {
            out.push_back('_');
            prev_us = true;
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out.empty() ? "unknown" : out;
}

std::string query_os_build() {
    char buf[128] = {};
    size_t sz = sizeof(buf) - 1u;
    if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
        return sanitize_slug(std::string(buf));
    }
    return "macos";
}

std::string resolve_pso_cache_dir() {
    // MTLGPUDebugDevice (MTL_SHADER_VALIDATION=1) crashes inside Apple's _MTLBinaryArchive loader
    // when opening non-validation PSO archives; disable disk binary archives under shader validation.
    const char* sv = std::getenv("MTL_SHADER_VALIDATION");
    if (sv && sv[0] != '\0' && std::string(sv) != "0") {
        return "";
    }
    const char* env_dir = std::getenv("RAWMETAL_PSO_CACHE_DIR");
    if (env_dir) {
        std::string v(env_dir);
        if (v.empty() || v == "0" || v == "none" || v == "off" || v == "NONE" || v == "OFF") {
            return ""; // Disk binary archive explicitly disabled
        }
        return v;
    }
    const char* home = std::getenv("HOME");
    if (!home || !*home) return "";
    return std::string(home) + "/.cache/rawmetal";
}

std::string sha256_hex16(const void* data, size_t len, const std::string& salt) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    if (!salt.empty()) {
        CC_SHA256_Update(&ctx, salt.data(), static_cast<CC_LONG>(salt.size()));
    }
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = len;
    while (rem > 0) {
        size_t chunk = std::min<size_t>(rem, 1u << 28);
        CC_SHA256_Update(&ctx, p, static_cast<CC_LONG>(chunk));
        p += chunk;
        rem -= chunk;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(16);
    for (int i = 0; i < 8; ++i) {
        hex.push_back(kHex[(digest[i] >> 4) & 0xFu]);
        hex.push_back(kHex[digest[i] & 0xFu]);
    }
    return hex;
}

std::string format_hints_key(const PipelineHints& h) {
    if (h.is_default()) return "";
    return "|h=" + std::string(h.tg_size_multiple_of_exec_width ? "1" : "0") + "," +
           std::to_string(h.max_total_threads_per_tg) + "," +
           std::to_string(h.immutable_buffer_mask);
}

std::atomic<uint64_t> g_tmp_archive_seq{0};

} // namespace

struct MetalContext::BinaryArchiveState {
    std::string cache_dir;
    std::string prune_prefix; // pso_archive_<gpu>_<os>_<tag>_
    std::string final_filename;
    std::string final_path;
    id<MTLBinaryArchive> archive = nil;
    std::mutex mtx;
    std::atomic<bool> has_entries{false};
    bool dirty = false;
};

MetalContext::MetalContext() {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) {
        throw std::runtime_error("No Metal GPU device available");
    }

    id<MTLDevice> dev = (id<MTLDevice>)device_;
    const bool apple7  = [dev supportsFamily:MTLGPUFamilyApple7];
    const bool apple8  = [dev supportsFamily:MTLGPUFamilyApple8];
    const bool apple9  = [dev supportsFamily:MTLGPUFamilyApple9];
    const bool apple10 = [dev supportsFamily:static_cast<MTLGPUFamily>(1010)]; // MTLGPUFamilyApple10
    if (!apple7) {
        std::string name = device_name();
        throw std::runtime_error(
            "Unsupported Metal GPU '" + name + "': rawmetal requires Apple Silicon (MTLGPUFamilyApple7 / M1 or newer) "
            "with Metal 3.0 simdgroup_matrix support.");
    }
    supports_apple9_  = apple9;
    supports_apple10_ = apple10;
    if (@available(macOS 26.0, *)) {
        supports_metal4_ = (apple9 || apple10);
    }
    std::string dname = device_name();
    gpu_slug_ = sanitize_slug(dname);
    os_build_ = query_os_build();
    estimate_chip_specs(dname, [dev registryID], apple10, apple9, apple8, apple7,
                        gpu_tier_, est_gpu_cores_, est_bw_gbs_);

    queue_ = [dev newCommandQueue];
    if (!queue_) {
        throw std::runtime_error("Failed to create MTLCommandQueue");
    }

    // Queue-level MTLResidencySet (macOS 15+): keeps registered weights & KV slabs resident natively
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
            rdesc.label = @"rawmetal.queue_residency";
            rdesc.initialCapacity = 256;
            NSError* rerr = nil;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset) {
                [rset commit];
                [rset requestResidency];
                [(id<MTLCommandQueue>)queue_ addResidencySet:rset];
                residency_set_ = rset;
            }
        }
    }
}

MetalContext::~MetalContext() {
    try {
        flush_pso_cache();
    } catch (...) {
        // Never throw from destructor
    }
    @autoreleasepool {
        if (residency_set_) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
                if (queue_) {
                    [(id<MTLCommandQueue>)queue_ removeResidencySet:rset];
                }
                [rset endResidency];
            }
            residency_set_ = nil;
        }
        archives_.clear();
        pipelines_.clear();
        libraries_.clear();
        queue_ = nil;
        device_ = nil;
    }
}

id MetalContext::new_shared_event() const {
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    if (!dev) {
        throw std::runtime_error("MTLDevice is null");
    }
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (!ev) {
        throw std::runtime_error("Failed to create MTLSharedEvent");
    }
    return ev;
}

void MetalContext::add_resident_allocation(id alloc, bool commit_now) {
    if (!alloc || !residency_set_) return;
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(residency_mtx_);
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
        [rset addAllocation:(id<MTLAllocation>)alloc];
        if (commit_now) {
            [rset commit];
        }
    }
}

void MetalContext::add_resident_allocations(const std::vector<id>& allocs, bool commit_now) {
    if (allocs.empty() || !residency_set_) return;
    if (@available(macOS 15.0, *)) {
        std::vector<__unsafe_unretained id<MTLAllocation>> valid;
        valid.reserve(allocs.size());
        for (id a : allocs) {
            if (a != nil) valid.push_back((id<MTLAllocation>)a);
        }
        if (valid.empty()) return;
        std::lock_guard<std::mutex> lk(residency_mtx_);
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
        [rset addAllocations:valid.data() count:valid.size()];
        if (commit_now) {
            [rset commit];
        }
    }
}

void MetalContext::remove_resident_allocation(id alloc, bool commit_now) {
    if (!alloc || !residency_set_) return;
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(residency_mtx_);
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
        [rset removeAllocation:(id<MTLAllocation>)alloc];
        if (commit_now) {
            [rset commit];
        }
    }
}

void MetalContext::remove_resident_allocations(const std::vector<id>& allocs, bool commit_now) {
    if (allocs.empty() || !residency_set_) return;
    if (@available(macOS 15.0, *)) {
        std::vector<__unsafe_unretained id<MTLAllocation>> valid;
        valid.reserve(allocs.size());
        for (id a : allocs) {
            if (a != nil) valid.push_back((id<MTLAllocation>)a);
        }
        if (valid.empty()) return;
        std::lock_guard<std::mutex> lk(residency_mtx_);
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
        [rset removeAllocations:valid.data() count:valid.size()];
        if (commit_now) {
            [rset commit];
        }
    }
}

void MetalContext::clear_resident_allocations() {
    if (!residency_set_) return;
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            std::lock_guard<std::mutex> lk(residency_mtx_);
            id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
            if ([rset allocationCount] > 0) {
                [rset removeAllAllocations];
                [rset commit];
            }
        }
    }
}

void MetalContext::commit_residency_set() {
    if (!residency_set_) return;
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(residency_mtx_);
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
        [rset commit];
        [rset requestResidency];
    }
}

size_t MetalContext::residency_allocation_count() const {
    if (!residency_set_) return 0u;
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(residency_mtx_);
        id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set_;
        return static_cast<size_t>([rset allocationCount]);
    }
    return 0u;
}

void MetalContext::flush_pso_cache() {
    std::vector<std::shared_ptr<BinaryArchiveState>> snapshot;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        snapshot.reserve(archives_.size());
        for (const auto& kv : archives_) {
            if (kv.second) snapshot.push_back(kv.second);
        }
    }
    for (const auto& st : snapshot) {
        std::lock_guard<std::mutex> alk(st->mtx);
        if (!st->dirty || !st->archive || st->final_path.empty() || st->cache_dir.empty()) continue;

        std::error_code ec;
        fs::create_directories(st->cache_dir, ec);
        if (ec) {
            st->dirty = false; // Unwritable cache dir: degrade silently
            continue;
        }
        const uint64_t seq = g_tmp_archive_seq.fetch_add(1, std::memory_order_relaxed);
        const std::string tmp_path = st->final_path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(seq);

        bool serialized = false;
        @autoreleasepool {
            NSString* ns_tmp = [[NSString alloc] initWithBytes:tmp_path.data()
                                                        length:tmp_path.size()
                                                      encoding:NSUTF8StringEncoding];
            if (ns_tmp) {
                NSURL* url = [NSURL fileURLWithPath:ns_tmp];
                NSError* serr = nil;
                serialized = ([st->archive serializeToURL:url error:&serr] == YES);
            }
        }
        if (serialized) {
            if (::rename(tmp_path.c_str(), st->final_path.c_str()) != 0) {
                ::unlink(tmp_path.c_str());
            } else {
                // Prune superseded archives for the same (gpu, os, tag) so cache stays bounded
                std::error_code ec_it;
                for (const auto& entry : fs::directory_iterator(st->cache_dir, ec_it)) {
                    if (ec_it) break;
                    std::string fn = entry.path().filename().string();
                    if (fn != st->final_filename &&
                        fn.rfind(st->prune_prefix, 0) == 0 &&
                        fn.size() >= 9u &&
                        fn.compare(fn.size() - 9u, 9u, ".metallib") == 0) {
                        std::error_code ec_rm;
                        fs::remove(entry.path(), ec_rm);
                    }
                }
            }
        } else {
            ::unlink(tmp_path.c_str());
        }
        st->dirty = false;
    }
}

id MetalContext::new_command_buffer(bool retained_references) const {
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)queue_;
    if (!q) {
        throw std::runtime_error("MetalCommandQueue is null");
    }
    id<MTLCommandBuffer> cb = retained_references
        ? [q commandBuffer]
        : [q commandBufferWithUnretainedReferences];
    if (!cb) {
        throw std::runtime_error("Failed to allocate MTLCommandBuffer (queue exhausted or GPU device reset)");
    }
    return cb;
}

void MetalContext::check_command_buffer(id cb_id, const char* label) {
    const std::string tag = (label && *label) ? std::string(label) : std::string("GPU command buffer");
    if (!cb_id) {
        throw std::runtime_error("Metal " + tag + " failed: command buffer is nil");
    }
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)cb_id;
    NSError* err = cb.error;
    MTLCommandBufferStatus st = cb.status;
    if (err != nil || st != MTLCommandBufferStatusCompleted) {
        std::string msg = "Metal " + tag + " failed (status=" + std::to_string(static_cast<long>(st));
        if (err != nil) {
            msg += ", code=" + std::to_string(static_cast<long>(err.code)) +
                   " [" + mtl_cb_error_code_name(err.code) + "]";
            std::string desc = ns_to_std([err localizedDescription]);
            if (!desc.empty()) msg += ": " + desc;
        }
        msg += ")";
        throw std::runtime_error(msg);
    }
}

void MetalContext::commit_and_wait(id cb_id, const char* label) const {
    if (!cb_id) {
        check_command_buffer(nil, label);
    }
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)cb_id;
    if (cb.status < MTLCommandBufferStatusCommitted) {
        [cb commit];
    }
    [cb waitUntilCompleted];
    check_command_buffer(cb, label);
}

std::string MetalContext::device_name() const {
    return ns_to_std([(id<MTLDevice>)device_ name]);
}

uint64_t MetalContext::recommended_max_working_set_size() const {
    return [(id<MTLDevice>)device_ recommendedMaxWorkingSetSize];
}

namespace {

struct ShaderTreePair {
    std::string src_path;
    std::string lib_path;
};

std::vector<ShaderTreePair> build_shader_tree_pairs(const std::string& path, const std::string& lib_name) {
    // Build ordered list of COHERENT (source .metal, precompiled .metallib) directory pairs so we NEVER
    // mix a .metallib from one tree (e.g. installed share/rawmetal/shaders) with a .metal from another
    // (e.g. compile-time RAWMETAL_SHADER_DIR git checkout).
    const std::string exe_d = executable_dir();
    const std::string base_name = fs::path(path).filename().string();

    std::string build_d;
#ifdef RAWMETAL_METALLIB_DIR
    build_d = RAWMETAL_METALLIB_DIR;
#endif
    std::string compile_shader_d;
#ifdef RAWMETAL_SHADER_DIR
    compile_shader_d = RAWMETAL_SHADER_DIR;
#endif

    const bool is_dev_build_exe = paths_refer_to_same_dir(exe_d, build_d);
    const bool is_default_shader_path =
        !compile_shader_d.empty() && !base_name.empty() &&
        paths_refer_to_same_dir(fs::path(path).parent_path().string(), compile_shader_d);

    std::vector<ShaderTreePair> trees;
    auto push_pair = [&](const std::string& s, const std::string& l) {
        if (s.empty() && l.empty()) return;
        for (const auto& existing : trees) {
            if (existing.src_path == s && existing.lib_path == l) return;
        }
        trees.push_back(ShaderTreePair{s, l});
    };

    if (!is_default_shader_path) {
        // Explicit caller-supplied shader path: honor its own directory first
        std::string custom_dir = fs::path(path).parent_path().string();
        push_pair(path, custom_dir.empty() ? lib_name : (custom_dir + "/" + lib_name));
    }

    if (is_dev_build_exe) {
        // Running directly out of CMake build directory: pair RAWMETAL_SHADER_DIR with RAWMETAL_METALLIB_DIR first
        push_pair(path, build_d.empty() ? "" : (build_d + "/" + lib_name));
        if (!exe_d.empty() && !base_name.empty()) {
            push_pair(exe_d + "/shaders/" + base_name, exe_d + "/shaders/" + lib_name);
            push_pair(exe_d + "/" + base_name, exe_d + "/" + lib_name);
            push_pair(exe_d + "/../share/rawmetal/shaders/" + base_name,
                      exe_d + "/../share/rawmetal/shaders/" + lib_name);
        }
    } else {
        // Installed or relocated binary: prefer executable-relative installed trees BEFORE hardcoded build dirs
        if (!exe_d.empty() && !base_name.empty()) {
            push_pair(exe_d + "/../share/rawmetal/shaders/" + base_name,
                      exe_d + "/../share/rawmetal/shaders/" + lib_name);
            push_pair(exe_d + "/shaders/" + base_name, exe_d + "/shaders/" + lib_name);
            push_pair(exe_d + "/" + base_name, exe_d + "/" + lib_name);
        }
        // Fallback to build/source tree only if no executable-relative shader tree exists
        push_pair(path, build_d.empty() ? "" : (build_d + "/" + lib_name));
    }
    return trees;
}

} // namespace

void MetalContext::load_shader_file(const std::string& tag, const std::string& path) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (libraries_.count(tag)) return;
    }

    id<MTLDevice> dev = (id<MTLDevice>)device_;
    bool use_m31 = false;
    bool use_m32 = false;
    if (tag == "vision" && supports_apple9_) {
        if (@available(macOS 14.0, *)) {
            use_m31 = true;
        }
    }
    if (tag == "flashnext") {
        if (@available(macOS 15.0, *)) {
            use_m32 = true;
        }
    }

    const std::string lib_name = tag + (use_m32 ? "_m32.metallib" : (use_m31 ? "_m31.metallib" : "_m30.metallib"));
    const std::vector<ShaderTreePair> trees = build_shader_tree_pairs(path, lib_name);

    id<MTLLibrary> lib = nil;
    std::string last_lib_err;
    std::string shader_sha16;
    bool found_any_tree = false;

    for (const auto& tree : trees) {
        std::error_code ec_s, ec_l;
        const bool has_src = !tree.src_path.empty() && fs::is_regular_file(tree.src_path, ec_s) && !ec_s;
        const bool has_lib = !tree.lib_path.empty() && fs::is_regular_file(tree.lib_path, ec_l) && !ec_l;
        if (!has_src && !has_lib) continue;
        found_any_tree = true;

        std::string expanded_src;
        fs::file_time_type newest_src_mtime{};
        bool have_expanded = false;
        if (has_src) {
            expanded_src = read_metal_source_with_includes(tree.src_path, &newest_src_mtime);
            have_expanded = true;
        }

        // Fast path: load co-located precompiled .metallib if present and provably up-to-date
        if (has_lib) {
            bool lib_fresh = true;
            if (has_src) {
                std::error_code ec_tl;
                auto lib_mtime = fs::last_write_time(tree.lib_path, ec_tl);
                // If timestamp lookup fails or .metallib is older than .metal or any included header, NEVER load stale .metallib
                if (ec_tl || !have_expanded || lib_mtime < newest_src_mtime) {
                    lib_fresh = false;
                }
            }
            if (lib_fresh) {
                @autoreleasepool {
                    NSString* ns_cand = [[NSString alloc] initWithBytes:tree.lib_path.data()
                                                                 length:tree.lib_path.size()
                                                               encoding:NSUTF8StringEncoding];
                    if (ns_cand) {
                        NSURL* url = [NSURL fileURLWithPath:ns_cand];
                        NSError* lerr = nil;
                        lib = [dev newLibraryWithURL:url error:&lerr];
                        if (!lib) {
                            std::string emsg = lerr ? ns_to_std([lerr localizedDescription]) : "unknown error";
                            last_lib_err = tree.lib_path + ": " + emsg;
                            std::fprintf(stderr, "[metal] Warning: failed to load precompiled %s (%s)%s\n",
                                         tree.lib_path.c_str(), emsg.c_str(),
                                         has_src ? "; falling back to source compile" : "");
                        } else {
                            try {
                                std::string lib_bytes = read_file_to_string(tree.lib_path);
                                shader_sha16 = sha256_hex16(lib_bytes.data(), lib_bytes.size(),
                                                            use_m32 ? "v1:lib:m32:" : (use_m31 ? "v1:lib:m31:" : "v1:lib:m30:"));
                            } catch (...) {
                                shader_sha16.clear();
                            }
                        }
                    }
                }
            }
        }

        if (!lib && has_src) {
            const std::string& src = expanded_src;
            @autoreleasepool {
                NSString* ns_src = [[NSString alloc] initWithBytes:src.data()
                                                            length:src.size()
                                                          encoding:NSUTF8StringEncoding];
                if (!ns_src) {
                    throw std::runtime_error("Metal shader source is not valid UTF-8: " + tree.src_path);
                }
                MTLCompileOptions* opts = [MTLCompileOptions new];
                const char* math_salt = "fast";
                if (@available(macOS 15.0, *)) {
                    // Relaxed preserves -INFINITY / NaN / isfinite() while keeping FMA & fast fp32 math
                    opts.mathMode = MTLMathModeRelaxed;
                    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
                    math_salt = "relaxed_fp32fast";
                } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
                }
                // Metal 3.0 across M1-M5; Metal 3.1 bfloat8x8 for vision on Apple9+; Metal 3.2 device-scope atomics for flashnext on macOS 15+
                const char* lang_salt = "m30";
                if (use_m32) {
                    if (@available(macOS 15.0, *)) {
                        opts.languageVersion = MTLLanguageVersion3_2;
                        lang_salt = "m32";
                    } else {
                        opts.languageVersion = MTLLanguageVersion3_0;
                    }
                } else if (use_m31) {
                    if (@available(macOS 14.0, *)) {
                        opts.languageVersion = MTLLanguageVersion3_1;
                        lang_salt = "m31";
                    } else {
                        opts.languageVersion = MTLLanguageVersion3_0;
                    }
                } else {
                    opts.languageVersion = MTLLanguageVersion3_0;
                }

                NSError* err = nil;
                lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
                if (!lib) {
                    std::string msg = err ? ns_to_std([err localizedDescription]) : "unknown error";
                    throw std::runtime_error("Metal shader compile failed (" + tree.src_path + "): " + msg);
                }
                shader_sha16 = sha256_hex16(src.data(), src.size(),
                                            std::string("v1:src:") + lang_salt + ":" + math_salt + ":");
            }
        }

        if (lib) break;
    }

    if (!lib) {
        if (!last_lib_err.empty()) {
            throw std::runtime_error("Failed to load Metal shader '" + tag + "' (" + last_lib_err + ")");
        }
        throw std::runtime_error(found_any_tree
            ? ("Failed to load Metal shader '" + tag + "' from '" + path + "'")
            : ("Metal shader not found (tried '" + path + "' and executable-relative paths)"));
    }

    // Open or create persistent disk MTLBinaryArchive keyed by (GPU, macOS build, tag, shader SHA-256)
    std::shared_ptr<BinaryArchiveState> arch_state;
    const std::string cache_dir = resolve_pso_cache_dir();
    if (!cache_dir.empty() && !shader_sha16.empty()) {
        auto st = std::make_shared<BinaryArchiveState>();
        st->cache_dir = cache_dir;
        st->prune_prefix = "pso_archive_" + gpu_slug_ + "_" + os_build_ + "_" + sanitize_slug(tag) + "_" +
                           (use_m31 ? "m31_" : "m30_");
        st->final_filename = st->prune_prefix + shader_sha16 + ".metallib";
        st->final_path = cache_dir + "/" + st->final_filename;

        @autoreleasepool {
            id<MTLBinaryArchive> arch = nil;
            std::error_code ec_f;
            if (fs::is_regular_file(st->final_path, ec_f) && !ec_f) {
                NSString* ns_p = [[NSString alloc] initWithBytes:st->final_path.data()
                                                          length:st->final_path.size()
                                                        encoding:NSUTF8StringEncoding];
                if (ns_p) {
                    MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
                    bdesc.url = [NSURL fileURLWithPath:ns_p];
                    NSError* aerr = nil;
                    arch = [dev newBinaryArchiveWithDescriptor:bdesc error:&aerr];
                    if (arch) {
                        st->has_entries.store(true, std::memory_order_release);
                    }
                }
            }
            if (!arch) {
                MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
                bdesc.url = nil;
                NSError* aerr = nil;
                arch = [dev newBinaryArchiveWithDescriptor:bdesc error:&aerr];
            }
            if (arch) {
                st->archive = arch;
                arch_state = std::move(st);
            }
        }
    }

    std::lock_guard<std::mutex> lk(mtx_);
    libraries_.emplace(tag, lib);
    if (arch_state) {
        archives_.emplace(tag, std::move(arch_state));
    }
}

bool MetalContext::load_library_metal4(const std::string& tag, const std::string& path, bool allow_all_apple_gpus) {
    if (const char* dis = std::getenv("RAWMETAL_DISABLE_METAL4"); dis && std::atoi(dis) != 0) {
        return false;
    }
    if (!allow_all_apple_gpus && !supports_metal4_) return false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (libraries_.count(tag)) return true;
    }

    if (@available(macOS 26.0, *)) {
        try {
            id<MTLDevice> dev = (id<MTLDevice>)device_;
            const std::string lib_name = tag + "_m40.metallib";
            const std::vector<ShaderTreePair> trees = build_shader_tree_pairs(path, lib_name);

            id<MTLLibrary> lib = nil;
            std::string last_err;
            std::string shader_sha16;

            for (const auto& tree : trees) {
                std::error_code ec_s, ec_l;
                const bool has_src = !tree.src_path.empty() && fs::is_regular_file(tree.src_path, ec_s) && !ec_s;
                const bool has_lib = !tree.lib_path.empty() && fs::is_regular_file(tree.lib_path, ec_l) && !ec_l;
                if (!has_src && !has_lib) continue;

                std::string expanded_src;
                fs::file_time_type newest_src_mtime{};
                if (has_src) {
                    expanded_src = read_metal_source_with_includes(tree.src_path, &newest_src_mtime);
                }

                if (has_lib) {
                    bool lib_fresh = true;
                    if (has_src) {
                        std::error_code ec_tl;
                        auto lib_mtime = fs::last_write_time(tree.lib_path, ec_tl);
                        if (ec_tl || lib_mtime < newest_src_mtime) {
                            lib_fresh = false;
                        }
                    }
                    if (lib_fresh) {
                        @autoreleasepool {
                            NSString* ns_cand = [[NSString alloc] initWithBytes:tree.lib_path.data()
                                                                         length:tree.lib_path.size()
                                                                       encoding:NSUTF8StringEncoding];
                            if (ns_cand) {
                                NSURL* url = [NSURL fileURLWithPath:ns_cand];
                                NSError* lerr = nil;
                                lib = [dev newLibraryWithURL:url error:&lerr];
                                if (!lib) {
                                    last_err = lerr ? ns_to_std([lerr localizedDescription]) : "unknown .metallib load error";
                                } else {
                                    try {
                                        std::string lib_bytes = read_file_to_string(tree.lib_path);
                                        shader_sha16 = sha256_hex16(lib_bytes.data(), lib_bytes.size(), "v1:lib:m40:");
                                    } catch (...) {
                                        shader_sha16.clear();
                                    }
                                }
                            }
                        }
                    }
                }

                if (!lib && has_src) {
                    const std::string& src = expanded_src;
                    @autoreleasepool {
                        NSString* ns_src = [[NSString alloc] initWithBytes:src.data()
                                                                    length:src.size()
                                                                  encoding:NSUTF8StringEncoding];
                        if (!ns_src) {
                            last_err = "shader source is not valid UTF-8 (" + tree.src_path + ")";
                            continue;
                        }
                        MTLCompileOptions* opts = [MTLCompileOptions new];
                        opts.mathMode = MTLMathModeRelaxed;
                        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
#if defined(__MAC_26_0)
                        opts.languageVersion = MTLLanguageVersion4_0;
#else
                        opts.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) | 0u);
#endif
                        NSError* err = nil;
                        lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
                        if (!lib) {
                            last_err = err ? ns_to_std([err localizedDescription]) : "unknown Metal 4.0 compile error";
                        } else {
                            shader_sha16 = sha256_hex16(src.data(), src.size(), "v1:src:m40:relaxed_fp32fast:");
                        }
                    }
                }

                if (lib) break;
            }

            if (!lib) {
                if (last_err.empty()) {
                    last_err = "shader not found ('" + path + "')";
                }
                std::fprintf(stderr, "[metal4] Failed to load '%s' (%s); falling back to Metal 3.0\n",
                             tag.c_str(), last_err.c_str());
                return false;
            }

            // Wire up persistent disk MTLBinaryArchive keyed by (GPU, macOS build, tag, m40 shader SHA-256)
            std::shared_ptr<BinaryArchiveState> arch_state;
            const std::string cache_dir = resolve_pso_cache_dir();
            if (!cache_dir.empty() && !shader_sha16.empty()) {
                auto st = std::make_shared<BinaryArchiveState>();
                st->cache_dir = cache_dir;
                st->prune_prefix = "pso_archive_" + gpu_slug_ + "_" + os_build_ + "_" + sanitize_slug(tag) + "_";
                st->final_filename = st->prune_prefix + shader_sha16 + ".metallib";
                st->final_path = cache_dir + "/" + st->final_filename;

                @autoreleasepool {
                    id<MTLBinaryArchive> arch = nil;
                    std::error_code ec_f;
                    if (fs::is_regular_file(st->final_path, ec_f) && !ec_f) {
                        NSString* ns_p = [[NSString alloc] initWithBytes:st->final_path.data()
                                                                  length:st->final_path.size()
                                                                encoding:NSUTF8StringEncoding];
                        if (ns_p) {
                            MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
                            bdesc.url = [NSURL fileURLWithPath:ns_p];
                            NSError* aerr = nil;
                            arch = [dev newBinaryArchiveWithDescriptor:bdesc error:&aerr];
                            if (arch) {
                                st->has_entries.store(true, std::memory_order_release);
                            }
                        }
                    }
                    if (!arch) {
                        MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
                        bdesc.url = nil;
                        NSError* aerr = nil;
                        arch = [dev newBinaryArchiveWithDescriptor:bdesc error:&aerr];
                    }
                    if (arch) {
                        st->archive = arch;
                        arch_state = std::move(st);
                    }
                }
            }

            std::lock_guard<std::mutex> lk(mtx_);
            libraries_.emplace(tag, lib);
            if (arch_state) {
                archives_.emplace(tag, std::move(arch_state));
            }
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[metal4] Failed to load '%s' (%s); falling back to Metal 3.0\n",
                         tag.c_str(), e.what());
            return false;
        } catch (...) {
            std::fprintf(stderr, "[metal4] Failed to load '%s' (unknown error); falling back to Metal 3.0\n",
                         tag.c_str());
            return false;
        }
    }
    return false;
}

id MetalContext::create_pipeline_from_function(const std::string& tag, const std::string& key,
                                               id fn_id, const PipelineHints& hints) {
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    id<MTLFunction> fn = (id<MTLFunction>)fn_id;

    std::shared_ptr<BinaryArchiveState> arch_state;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto ait = archives_.find(tag);
        if (ait != archives_.end()) arch_state = ait->second;
    }

    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    if (hints.tg_size_multiple_of_exec_width) {
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    }
    if (hints.max_total_threads_per_tg > 0u) {
        desc.maxTotalThreadsPerThreadgroup = static_cast<NSUInteger>(hints.max_total_threads_per_tg);
    }
    if (hints.immutable_buffer_mask != 0u) {
        for (uint32_t bi = 0; bi < 31u; ++bi) {
            if (hints.immutable_buffer_mask & (1u << bi)) {
                desc.buffers[bi].mutability = MTLMutabilityImmutable;
            }
        }
    }

    id<MTLComputePipelineState> pso = nil;
    if (arch_state && arch_state->archive != nil) {
        id<MTLBinaryArchive> arch = arch_state->archive;
        // Fast path: probe existing binary archive without mutating or re-serializing on hit
        if (arch_state->has_entries.load(std::memory_order_acquire)) {
            desc.binaryArchives = @[arch];
            NSError* miss_err = nil;
            pso = [dev newComputePipelineStateWithDescriptor:desc
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil
                                                       error:&miss_err];
            if (pso) {
                pso_archive_hits_.fetch_add(1, std::memory_order_relaxed);
                return pso;
            }
        }

        // Archive miss: compile once into archive, then instantiate PSO straight from archive
        pso_archive_misses_.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> alk(arch_state->mtx);
            desc.binaryArchives = nil;
            NSError* aerr = nil;
            if ([arch addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                arch_state->dirty = true;
                arch_state->has_entries.store(true, std::memory_order_release);
            }
        }
        desc.binaryArchives = @[arch];
        NSError* err = nil;
        pso = [dev newComputePipelineStateWithDescriptor:desc
                                                 options:MTLPipelineOptionNone
                                              reflection:nil
                                                   error:&err];
        if (!pso) {
            std::string msg = err ? ns_to_std([err localizedDescription]) : "unknown error";
            throw std::runtime_error("Pipeline creation failed (" + key + "): " + msg);
        }
        return pso;
    }

    NSError* err = nil;
    pso = [dev newComputePipelineStateWithDescriptor:desc
                                             options:MTLPipelineOptionNone
                                          reflection:nil
                                               error:&err];
    if (!pso) {
        std::string msg = err ? ns_to_std([err localizedDescription]) : "unknown error";
        throw std::runtime_error("Pipeline creation failed (" + key + "): " + msg);
    }
    return pso;
}

id MetalContext::pipeline(const std::string& tag, const std::string& func_name, PipelineHints hints) {
    std::string key = tag + "::" + func_name + format_hints_key(hints);
    id<MTLLibrary> lib = nil;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = pipelines_.find(key);
        if (it != pipelines_.end()) return it->second;
        auto lit = libraries_.find(tag);
        if (lit == libraries_.end()) {
            throw std::runtime_error("Shader library not loaded: " + tag);
        }
        lib = lit->second;
    }

    id<MTLComputePipelineState> pso = nil;
    @autoreleasepool {
        NSString* ns_name = [[NSString alloc] initWithBytes:func_name.data()
                                                     length:func_name.size()
                                                   encoding:NSUTF8StringEncoding];
        if (!ns_name) {
            throw std::runtime_error("Invalid UTF-8 Metal function name: " + key);
        }
        id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
        if (!fn || fn.functionConstantsDictionary.count > 0) {
            // Apple Metal returns either nil or an unspecialized MTLFunction (non-empty
            // functionConstantsDictionary) from newFunctionWithName: when a kernel uses
            // [[function_constant]]; specialize with empty MTLFunctionConstantValues so defaults apply.
            MTLFunctionConstantValues* empty_fc = [[MTLFunctionConstantValues alloc] init];
            NSError* ferr = nil;
            fn = [lib newFunctionWithName:ns_name constantValues:empty_fc error:&ferr];
            if (!fn) {
                std::string desc = ferr ? ns_to_std([ferr localizedDescription]) : "";
                std::string msg = !desc.empty() ? (" (" + desc + ")") : "";
                throw std::runtime_error("Metal function not found: " + key + msg);
            }
        }

        pso = (id<MTLComputePipelineState>)create_pipeline_from_function(tag, key, fn, hints);
    }

    std::lock_guard<std::mutex> lk(mtx_);
    return pipelines_.emplace(key, pso).first->second;
}

id MetalContext::pipeline_u32_constants(const std::string& tag, const std::string& func_name,
                                        const std::string& /*cache_key*/,
                                        const std::vector<std::pair<uint32_t, uint32_t>>& consts,
                                        const std::vector<std::pair<uint32_t, bool>>& bool_consts,
                                        PipelineHints hints) {
    // Derive canonical cache key directly from (consts, bool_consts, hints) with last-write-wins semantics
    // matching MTLFunctionConstantValues::setConstantValue:atIndex:, preventing caller cache_key collisions.
    std::vector<std::pair<uint32_t, uint32_t>> canon_u32;
    canon_u32.reserve(consts.size());
    for (const auto& kv : consts) {
        auto it = std::find_if(canon_u32.begin(), canon_u32.end(),
                               [&](const auto& e) { return e.first == kv.first; });
        if (it != canon_u32.end()) it->second = kv.second;
        else canon_u32.push_back(kv);
    }
    std::sort(canon_u32.begin(), canon_u32.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<std::pair<uint32_t, bool>> canon_bool;
    canon_bool.reserve(bool_consts.size());
    for (const auto& kv : bool_consts) {
        auto it = std::find_if(canon_bool.begin(), canon_bool.end(),
                               [&](const auto& e) { return e.first == kv.first; });
        if (it != canon_bool.end()) it->second = kv.second;
        else canon_bool.push_back(kv);
    }
    std::sort(canon_bool.begin(), canon_bool.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::string key = tag + "::" + func_name + "#";
    for (const auto& kv : canon_u32) {
        key += "u" + std::to_string(kv.first) + "=" + std::to_string(kv.second) + ";";
    }
    for (const auto& kv : canon_bool) {
        key += "b" + std::to_string(kv.first) + "=" + (kv.second ? "1;" : "0;");
    }
    key += format_hints_key(hints);

    id<MTLLibrary> lib = nil;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = pipelines_.find(key);
        if (it != pipelines_.end()) return it->second;
        auto lit = libraries_.find(tag);
        if (lit == libraries_.end()) {
            throw std::runtime_error("Shader library not loaded: " + tag);
        }
        lib = lit->second;
    }

    id<MTLComputePipelineState> pso = nil;
    @autoreleasepool {
        NSString* ns_name = [[NSString alloc] initWithBytes:func_name.data()
                                                     length:func_name.size()
                                                   encoding:NSUTF8StringEncoding];
        if (!ns_name) {
            throw std::runtime_error("Invalid UTF-8 Metal function name: " + key);
        }
        MTLFunctionConstantValues* fc = [[MTLFunctionConstantValues alloc] init];
        for (const auto& kv : canon_u32) {
            uint32_t val = kv.second;
            [fc setConstantValue:&val type:MTLDataTypeUInt atIndex:kv.first];
        }
        for (const auto& kv : canon_bool) {
            bool val = kv.second;
            [fc setConstantValue:&val type:MTLDataTypeBool atIndex:kv.first];
        }
        NSError* ferr = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:ns_name constantValues:fc error:&ferr];
        if (!fn) {
            std::string msg = ferr ? ns_to_std([ferr localizedDescription]) : "unknown error";
            throw std::runtime_error("Metal specialized function failed (" + key + "): " + msg);
        }

        pso = (id<MTLComputePipelineState>)create_pipeline_from_function(tag, key, fn, hints);
    }

    std::lock_guard<std::mutex> lk(mtx_);
    return pipelines_.emplace(key, pso).first->second;
}

id MetalContext::alloc_private(size_t bytes) {
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    size_t sz = std::max<size_t>(bytes, 16);
    if (sz > [dev maxBufferLength]) {
        throw std::runtime_error("Private MTLBuffer request (" + std::to_string(sz) +
                                 " bytes) exceeds maxBufferLength (" + std::to_string([dev maxBufferLength]) + ")");
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (!buf) throw std::runtime_error("Failed to alloc private MTLBuffer of " + std::to_string(sz) + " bytes");
    return buf;
}

id MetalContext::alloc_shared(size_t bytes) {
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    size_t sz = std::max<size_t>(bytes, 16);
    if (sz > [dev maxBufferLength]) {
        throw std::runtime_error("Shared MTLBuffer request (" + std::to_string(sz) +
                                 " bytes) exceeds maxBufferLength (" + std::to_string([dev maxBufferLength]) + ")");
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("Failed to alloc shared MTLBuffer of " + std::to_string(sz) + " bytes");
    void* p = [buf contents];
    if (!p) throw std::runtime_error("Shared MTLBuffer returned null contents pointer");
    std::memset(p, 0, sz);
    return buf;
}

id MetalContext::alloc_shared_uninit(size_t bytes) {
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    size_t sz = std::max<size_t>(bytes, 16);
    if (sz > [dev maxBufferLength]) {
        throw std::runtime_error("Shared MTLBuffer request (" + std::to_string(sz) +
                                 " bytes) exceeds maxBufferLength (" + std::to_string([dev maxBufferLength]) + ")");
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("Failed to alloc shared MTLBuffer of " + std::to_string(sz) + " bytes");
    return buf;
}

id MetalContext::alloc_shared_copy(const void* data, size_t bytes) {
    if (bytes > 0 && !data) {
        throw std::invalid_argument("alloc_shared_copy called with null data and non-zero byte count");
    }
    id<MTLDevice> dev = (id<MTLDevice>)device_;
    size_t sz = std::max<size_t>(bytes, 16);
    if (sz > [dev maxBufferLength]) {
        throw std::runtime_error("Shared MTLBuffer request (" + std::to_string(sz) +
                                 " bytes) exceeds maxBufferLength (" + std::to_string([dev maxBufferLength]) + ")");
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("Failed to alloc shared MTLBuffer of " + std::to_string(sz) + " bytes");
    uint8_t* dst = static_cast<uint8_t*>([buf contents]);
    if (!dst) throw std::runtime_error("Shared MTLBuffer returned null contents pointer");
    if (bytes > 0) {
        std::memcpy(dst, data, bytes);
    }
    if (sz > bytes) {
        std::memset(dst + bytes, 0, sz - bytes);
    }
    return buf;
}

} // namespace mi
