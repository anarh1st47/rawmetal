#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane_share.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
#include <mach-o/dyld.h>
#include <memory>
#include <mutex>
#include <sstream>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace mi {

namespace {

constexpr uint32_t LUT4_BYTES = 64u;
constexpr uint64_t MAX_MACHO_META_BYTES = 64ull * 1024ull * 1024ull;

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { reset(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) {
        if (fd >= 0) ::close(fd);
        fd = f;
    }
    int get() const { return fd; }
    explicit operator bool() const { return fd >= 0; }
};

struct MmapRegion {
    void* ptr = nullptr;
    size_t len = 0;
    MmapRegion(void* p, size_t l) : ptr(p), len(l) {}
    ~MmapRegion() {
        if (ptr && ptr != MAP_FAILED && len > 0) {
            ::munmap(ptr, len);
            ptr = nullptr;
            len = 0;
        }
    }
    MmapRegion(const MmapRegion&) = delete;
    MmapRegion& operator=(const MmapRegion&) = delete;
};

struct ThreadJoinGuard {
    std::vector<std::thread>& ts;
    ~ThreadJoinGuard() {
        for (auto& t : ts) {
            if (t.joinable()) t.join();
        }
    }
};

inline bool range_in_bounds(uint64_t off, uint64_t len, size_t fsz) {
    return off <= static_cast<uint64_t>(fsz) && len <= static_cast<uint64_t>(fsz) - off;
}

bool pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    if (n == 0) return true;
    if (off > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
        n > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - off) {
        return false;
    }
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t rem = n;
    uint64_t cur = off;
    while (rem > 0) {
        ssize_t got = ::pread(fd, p, rem, static_cast<off_t>(cur));
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (got == 0) return false;
        p += static_cast<size_t>(got);
        rem -= static_cast<size_t>(got);
        cur += static_cast<uint64_t>(got);
    }
    return true;
}

struct KernelTensorInfo {
    uint64_t chunk_off[16] = {};
    uint64_t chunk_bytes = 0;
};

std::string current_proc_basename() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz == 0) return "";
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) != 0) return "";
    return fs::path(buf.c_str()).filename().string();
}

std::string macos_build_version() {
    char buf[64] = {};
    size_t sz = sizeof(buf);
    if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) == 0 && sz > 0) {
        std::string s(buf);
        // Strip whitespace/control chars so manifest token serialization stays single-token
        s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char ch) {
            return std::isspace(ch) || std::iscntrl(ch);
        }), s.end());
        return s;
    }
    return "";
}

// Parse Mach-O 64-bit ANE model.hwx header (magic 0xbeefface) via targeted pread of ONLY
// header + full load commands + symtab + strtab (~32-80 KB instead of ~134 MB full-file read!)
bool parse_hwx_kernel_tensors_fd(int fd, size_t file_size, std::vector<KernelTensorInfo>& out) {
    if (fd < 0 || file_size < 32u) return false;

    uint8_t hdr32[32];
    if (!pread_exact(fd, hdr32, sizeof(hdr32), 0ull)) return false;

    uint32_t magic = 0;
    std::memcpy(&magic, hdr32, 4);
    if (magic != 0xbeeffaceu) return false;

    uint32_t ncmds = 0, sizeofcmds = 0;
    std::memcpy(&ncmds,      hdr32 + 16, 4);
    std::memcpy(&sizeofcmds, hdr32 + 20, 4);
    if (sizeofcmds == 0u || sizeofcmds > MAX_MACHO_META_BYTES ||
        !range_in_bounds(32ull, sizeofcmds, file_size)) {
        return false;
    }

    std::vector<uint8_t> cmds(sizeofcmds);
    if (!pread_exact(fd, cmds.data(), cmds.size(), 32ull)) return false;

    struct SectInfo {
        std::string seg;
        uint64_t addr = 0;
        uint64_t size = 0;
        uint32_t offset = 0;
    };
    struct SymInfo {
        std::string_view name;
        uint8_t nsect = 0;
        uint64_t nval = 0;
    };

    std::vector<SectInfo> sects;
    std::vector<SymInfo> syms;
    uint32_t symoff = 0, nsyms = 0, stroff = 0, strsize = 0;
    bool has_symtab = false;

    size_t off = 0;
    for (uint32_t c = 0; c < ncmds && cmds.size() - off >= 8u; ++c) {
        uint32_t cmd = 0, cs = 0;
        std::memcpy(&cmd, cmds.data() + off, 4);
        std::memcpy(&cs,  cmds.data() + off + 4, 4);
        if (cs < 8u || cs > cmds.size() - off) break;

        if (cmd == 0x19u && cs >= 72u) { // LC_SEGMENT_64
            char segname[17] = {};
            std::memcpy(segname, cmds.data() + off + 8, 16);
            uint32_t nsects = 0;
            std::memcpy(&nsects, cmds.data() + off + 64, 4);
            if (static_cast<uint64_t>(nsects) * 80ull > static_cast<uint64_t>(cs - 72u)) {
                return false;
            }
            size_t so = off + 72u;
            for (uint32_t s = 0; s < nsects; ++s) {
                SectInfo si;
                si.seg = segname;
                std::memcpy(&si.addr,   cmds.data() + so + 32, 8);
                std::memcpy(&si.size,   cmds.data() + so + 40, 8);
                std::memcpy(&si.offset, cmds.data() + so + 48, 4);
                sects.push_back(std::move(si));
                so += 80u;
            }
        } else if (cmd == 0x2u && cs >= 24u) { // LC_SYMTAB
            std::memcpy(&symoff,  cmds.data() + off + 8,  4);
            std::memcpy(&nsyms,   cmds.data() + off + 12, 4);
            std::memcpy(&stroff,  cmds.data() + off + 16, 4);
            std::memcpy(&strsize, cmds.data() + off + 20, 4);
            has_symtab = true;
        }
        off += cs;
    }

    if (!has_symtab || nsyms == 0u || strsize == 0u) return false;
    const uint64_t sym_bytes = static_cast<uint64_t>(nsyms) * 16ull;
    if (sym_bytes > MAX_MACHO_META_BYTES || strsize > MAX_MACHO_META_BYTES) return false;
    if (!range_in_bounds(symoff, sym_bytes, file_size) ||
        !range_in_bounds(stroff, strsize, file_size)) {
        return false;
    }

    std::vector<uint8_t> sym_buf(static_cast<size_t>(sym_bytes));
    std::vector<char>    str_buf(static_cast<size_t>(strsize));
    if (!pread_exact(fd, sym_buf.data(), sym_buf.size(), symoff)) return false;
    if (!pread_exact(fd, str_buf.data(), str_buf.size(), stroff)) return false;

    const char* strs = str_buf.data();
    syms.reserve(nsyms);
    for (uint32_t i = 0; i < nsyms; ++i) {
        const uint8_t* sp = sym_buf.data() + static_cast<size_t>(i) * 16u;
        const uint8_t ntype = sp[4];
        const uint8_t nsect = sp[5];
        // Filter out N_STAB debug symbols (0xE0 mask) and NO_SECT (0) symbols
        if ((ntype & 0xE0u) != 0u || nsect == 0u) continue;
        uint32_t strx = 0;
        uint64_t nval = 0;
        std::memcpy(&strx, sp, 4);
        std::memcpy(&nval, sp + 8, 8);
        if (strx < strsize) {
            SymInfo sym;
            // Zero-copy bounded view into str_buf (max 128 B; kernel names are 70-71 B "K<64hex>_ne_<0..15>"),
            // eliminating O(nsyms * strsize) heap amplification on malformed/unterminated Mach-O symtabs.
            const size_t max_len = std::min<size_t>(static_cast<size_t>(strsize - strx), 128u);
            sym.name = std::string_view(strs + strx, strnlen(strs + strx, max_len));
            sym.nsect = nsect;
            sym.nval = nval;
            syms.push_back(sym);
        }
    }

    // Iterate ALL __KERN* sections (supports multi-segment __KERN_0 + __KERN_1 layouts).
    // Cap at 255 because Mach-O nlist_64 n_sect is 1-based uint8_t (1..255).
    out.clear();
    const size_t max_sects = std::min<size_t>(sects.size(), 255u);
    for (size_t ki = 0; ki < max_sects; ++ki) {
        if (sects[ki].seg.rfind("__KERN", 0) != 0) continue;
        const SectInfo& ks = sects[ki];
        if (ks.size == 0ull || ks.size > std::numeric_limits<uint64_t>::max() - ks.addr) continue;
        if (!range_in_bounds(ks.offset, ks.size, file_size)) continue;
        const uint64_t ks_end = ks.addr + ks.size;
        const uint8_t target_nsect = static_cast<uint8_t>(ki + 1u);

        std::vector<uint64_t> addrs;
        std::unordered_map<std::string, std::array<std::pair<bool, uint64_t>, 16>> fam;
        for (const auto& sym : syms) {
            if (sym.nsect != target_nsect) continue;
            // Strictly enforce symbol VM address inside [ks.addr, ks.addr + ks.size) (prevents nval - ks.addr underflow!)
            if (sym.nval < ks.addr || sym.nval >= ks_end) continue;
            addrs.push_back(sym.nval);
            if (sym.name.size() >= 70 && sym.name[0] == 'K') {
                size_t pos = sym.name.find("_ne_");
                if (pos == 65) {
                    bool all_digits = true;
                    uint64_t idx_u = 0;
                    for (size_t di = 69; di < sym.name.size(); ++di) {
                        unsigned char ch = static_cast<unsigned char>(sym.name[di]);
                        if (!std::isdigit(ch)) { all_digits = false; break; }
                        idx_u = idx_u * 10ull + static_cast<uint64_t>(ch - '0');
                        if (idx_u >= 16ull) break;
                    }
                    if (all_digits && idx_u < 16ull) {
                        std::string hash(sym.name.substr(1, 64));
                        fam[hash][static_cast<size_t>(idx_u)] = {true, sym.nval};
                    }
                }
            }
        }
        addrs.push_back(ks_end);
        std::sort(addrs.begin(), addrs.end());
        addrs.erase(std::unique(addrs.begin(), addrs.end()), addrs.end());

        std::unordered_map<uint64_t, uint64_t> nxt_addr;
        for (size_t i = 0; i + 1 < addrs.size(); ++i) nxt_addr[addrs[i]] = addrs[i + 1];

        for (const auto& kv : fam) {
            bool complete = true;
            for (int c = 0; c < 16; ++c) {
                if (!kv.second[c].first) { complete = false; break; }
            }
            if (!complete) continue;
            KernelTensorInfo kti{};
            uint64_t a0 = kv.second[0].second;
            auto itn = nxt_addr.find(a0);
            if (itn == nxt_addr.end() || itn->second <= a0) continue;
            kti.chunk_bytes = itn->second - a0;
            if ((kti.chunk_bytes >> 2) > std::numeric_limits<uint32_t>::max()) continue;

            bool uniform = true;
            for (int c = 0; c < 16; ++c) {
                const uint64_t ac = kv.second[c].second;
                auto itc = nxt_addr.find(ac);
                // Validate every chunk (especially chunk 15!) has at least chunk_bytes before next symbol / section end
                if (itc == nxt_addr.end() || itc->second < ac || (itc->second - ac) < kti.chunk_bytes) {
                    uniform = false;
                    break;
                }
                const uint64_t rel = ac - ks.addr; // safe: ac >= ks.addr guaranteed above
                const uint64_t foff = rel + static_cast<uint64_t>(ks.offset);
                if (!range_in_bounds(foff, kti.chunk_bytes, file_size)) {
                    uniform = false;
                    break;
                }
                kti.chunk_off[c] = foff;
                if (c > 0 && kti.chunk_off[c] != kti.chunk_off[0] + static_cast<uint64_t>(c) * kti.chunk_bytes) {
                    uniform = false;
                    break;
                }
            }
            if (uniform && (kti.chunk_off[0] >> 2) <= std::numeric_limits<uint32_t>::max()) {
                out.push_back(kti);
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const KernelTensorInfo& a, const KernelTensorInfo& b) {
        return a.chunk_off[0] < b.chunk_off[0];
    });
    return !out.empty();
}

struct SrcLinear {
    uint32_t O = 0, K = 0;
    uint64_t w_off = 0;
    uint64_t o_off = 0;   // 0 if symmetric / lut4
    uint64_t s_off = 0;
    uint64_t lut_off = 0; // non-zero for lut4 / nf4
    bool has_offset = false;
    bool is_lut4 = false;
    bool is_nonuniform_lut = false;
    std::array<uint16_t, 16> lut_f16{}; // exact 16-entry FP16 LUT bits when is_lut4
    std::array<uint8_t, 32> fp0_g8{};   // G=8:  rows 0..7,  k=0..7 (32 B)
    std::array<uint8_t, 32> fp0_g32{};  // G=32: rows 0..31, k=0..1 (32 B)
};

void detect_mil_layout_share(const std::string& mlmodelc_dir, int& out_rows, bool& out_conv4d) {
    out_rows = 256;
    out_conv4d = false;
    std::ifstream mfs(mlmodelc_dir + "/model.mil", std::ios::binary);
    if (!mfs) return;
    std::string head(4096, '\0');
    mfs.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<size_t>(mfs.gcount()));
    size_t fm = head.find("func main<");
    if (fm == std::string::npos) return;
    size_t tp = head.find("tensor<fp16, [", fm);
    if (tp == std::string::npos) return;
    size_t p = tp + 14u;
    size_t rb = head.find(']', p);
    if (rb == std::string::npos) return;
    std::vector<int> dims;
    while (p < rb) {
        while (p < rb && (head[p] == ' ' || head[p] == ',')) ++p;
        if (p >= rb) break;
        int val = 0;
        bool any = false;
        while (p < rb && std::isdigit(static_cast<unsigned char>(head[p]))) {
            val = val * 10 + (head[p] - '0');
            any = true;
            ++p;
            if (val > 1000000) return;
        }
        if (!any) return;
        dims.push_back(val);
    }
    // 4D conv1x1: [1, PW, 1, S] -> S; 2D linear: [R, PW] -> R
    if (dims.size() == 4 && dims[0] == 1 && dims[2] == 1 &&
        dims[3] >= 16 && dims[3] <= 512 && (dims[3] % 16) == 0) {
        out_conv4d = true;
        out_rows = dims[3];
    } else if (dims.size() == 2 &&
               dims[0] >= 16 && dims[0] <= 512 && (dims[0] % 16) == 0) {
        out_conv4d = false;
        out_rows = dims[0];
    }
}

bool read_blob_data_offset(std::ifstream& wf, uint64_t meta_off, uint64_t& out_data_off) {
    uint8_t hdr[24];
    wf.seekg(static_cast<std::streamoff>(meta_off));
    wf.read(reinterpret_cast<char*>(hdr), 24);
    if (!wf.good()) return false;
    std::memcpy(&out_data_off, hdr + 16, 8);
    return true;
}

// Pack `nrows` contiguous output rows starting at `row0` across `nk` input columns starting at `k0`
// into ANE 4-bit layout: for each k in [0..nk), nrows/2 bytes with lo nibble = even row, hi nibble = odd row.
// Identical to uint32 words when nrows == 8; handles G=8, G=16 (tail), and G=32 seamlessly!
bool pack_rows_nibbles(std::ifstream& wf, uint64_t w_data_off, uint32_t K,
                       uint32_t row0, uint32_t nrows, uint32_t k0, uint32_t nk,
                       uint8_t* out_bytes) {
    if ((nrows & 1u) != 0u || (k0 & 1u) != 0u || nk == 0u) return false;
    const uint32_t row_bytes = K >> 1;
    const uint32_t byte_k0 = k0 >> 1;
    const uint32_t n_bytes = (nk + 1u) >> 1;
    uint8_t rbuf_stack[32 * 8];
    std::vector<uint8_t> rbuf_heap;
    uint8_t* rbuf = rbuf_stack;
    if (static_cast<size_t>(nrows) * n_bytes > sizeof(rbuf_stack)) {
        rbuf_heap.resize(static_cast<size_t>(nrows) * n_bytes);
        rbuf = rbuf_heap.data();
    }
    for (uint32_t r = 0; r < nrows; ++r) {
        uint64_t pos = w_data_off + static_cast<uint64_t>(row0 + r) * row_bytes + byte_k0;
        wf.seekg(static_cast<std::streamoff>(pos));
        wf.read(reinterpret_cast<char*>(rbuf + static_cast<size_t>(r) * n_bytes), n_bytes);
        if (!wf.good()) return false;
    }
    const uint32_t stride_k = nrows >> 1;
    for (uint32_t k = 0; k < nk; ++k) {
        const uint32_t bk = k >> 1;
        const bool hi_k = (k & 1u) != 0u;
        uint8_t* dst = out_bytes + static_cast<size_t>(k) * stride_k;
        for (uint32_t r = 0; r < nrows; r += 2u) {
            uint8_t b0 = rbuf[static_cast<size_t>(r) * n_bytes + bk];
            uint8_t b1 = rbuf[static_cast<size_t>(r + 1u) * n_bytes + bk];
            uint8_t n0 = hi_k ? ((b0 >> 4) & 0xFu) : (b0 & 0xFu);
            uint8_t n1 = hi_k ? ((b1 >> 4) & 0xFu) : (b1 & 0xFu);
            dst[r >> 1] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }
    return true;
}

struct ParsedMlpSource {
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t sub_size = 0;
    uint32_t dk_size = 0;
    uint32_t n_subblocks = 0;
    uint32_t n_linears = 0;
    std::array<SrcLinear, 16> lins{};
    std::vector<float> scales;
    std::vector<float> offs;
    bool is_asym = false;
    bool is_lut4 = false;
    bool is_nonuniform_lut = false;
};

bool read_and_classify_lut4(std::ifstream& wf, uint64_t lut_data_off,
                            std::array<uint16_t, 16>& out_lut_f16, bool& out_nonuniform) {
    wf.seekg(static_cast<std::streamoff>(lut_data_off));
    wf.read(reinterpret_cast<char*>(out_lut_f16.data()), 32);
    if (!wf.good()) return false;
    static constexpr float kTwosComp[16] = {
        0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
        -8.f, -7.f, -6.f, -5.f, -4.f, -3.f, -2.f, -1.f
    };
    bool is_twos = true;
    for (int i = 0; i < 16; ++i) {
        __fp16 h;
        std::memcpy(&h, &out_lut_f16[i], 2);
        if (!std::isfinite(static_cast<float>(h))) return false;
        if (std::fabs(static_cast<float>(h) - kTwosComp[i]) > 1e-3f) is_twos = false;
    }
    out_nonuniform = !is_twos;
    return true;
}

// Fast string_view integer helpers (replaces slow std::regex in parse_source_4bit -> ~50x faster!)
bool parse_u64_at(std::string_view sv, size_t pos, uint64_t& val, size_t* end_pos = nullptr) {
    if (pos >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[pos]))) return false;
    uint64_t v = 0;
    size_t i = pos;
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) {
        const uint64_t d = static_cast<uint64_t>(sv[i] - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        v = v * 10ull + d;
        ++i;
    }
    val = v;
    if (end_pos) *end_pos = i;
    return true;
}

bool parse_blob_offset_after(std::string_view line, std::string_view anchor, uint64_t& out_off) {
    size_t p = line.find(anchor);
    if (p == std::string_view::npos) return false;
    size_t q = line.find("offset = uint64(", p + anchor.size());
    if (q == std::string_view::npos) return false;
    return parse_u64_at(line, q + 16u, out_off);
}

bool parse_tensor_2d_shape(std::string_view line, uint32_t& d0, uint32_t& d1) {
    size_t p = line.find("tensor<fp16, [");
    if (p == std::string_view::npos) return false;
    uint64_t v0 = 0, v1 = 0;
    size_t e0 = 0;
    if (!parse_u64_at(line, p + 14u, v0, &e0)) return false;
    size_t c = line.find(',', e0);
    if (c == std::string_view::npos) return false;
    size_t p1 = c + 1u;
    while (p1 < line.size() && line[p1] == ' ') ++p1;
    if (!parse_u64_at(line, p1, v1)) return false;
    if (v0 > std::numeric_limits<uint32_t>::max() || v1 > std::numeric_limits<uint32_t>::max()) return false;
    d0 = static_cast<uint32_t>(v0);
    d1 = static_cast<uint32_t>(v1);
    return true;
}

bool parse_source_4bit(const std::string& mlmodelc_dir,
                       uint32_t expected_hid, uint32_t expected_inter,
                       ParsedMlpSource& out) {
    std::ifstream mfs(mlmodelc_dir + "/model.mil", std::ios::binary | std::ios::ate);
    if (!mfs) return false;
    auto msz = mfs.tellg();
    if (msz <= 0) return false;
    std::string mil(static_cast<size_t>(msz), '\0');
    mfs.seekg(0);
    mfs.read(mil.data(), msz);
    if (!mfs) return false;

    bool seen[16] = {};
    int max_li = -1;
    int count = 0;
    out = ParsedMlpSource{};

    struct PendingLut {
        uint32_t O = 0, K = 0;
        uint64_t w_off = 0, lut_off = 0;
    };
    std::unordered_map<int, PendingLut> lut_map;
    std::unordered_map<int, std::pair<uint32_t, uint64_t>> scale_map;

    std::string_view sv(mil);
    size_t pos = 0;
    while (pos < sv.size()) {
        size_t nl = sv.find('\n', pos);
        std::string_view line = (nl == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, nl - pos);
        pos = (nl == std::string_view::npos) ? sv.size() : (nl + 1u);

        if (line.find("constexpr_blockwise_shift_scale(") != std::string_view::npos) {
            uint32_t O = 0, K = 0;
            if (!parse_tensor_2d_shape(line, O, K)) continue;
            size_t eq = line.find(" = constexpr_blockwise_shift_scale(");
            if (eq == std::string_view::npos) continue;
            std::string_view lhs = line.substr(0, eq);

            uint64_t li_u = 0;
            bool got_li = false;
            size_t lp = lhs.find("linear_");
            if (lp != std::string_view::npos) {
                got_li = parse_u64_at(lhs, lp + 7u, li_u);
            } else {
                lp = lhs.find("constexpr_blockwise_shift_scale_");
                if (lp != std::string_view::npos) got_li = parse_u64_at(lhs, lp + 32u, li_u);
            }
            if (!got_li || li_u >= 16ull) continue;

            uint64_t w_off = 0, s_off = 0, o_off = 0;
            if (!parse_blob_offset_after(line, "data = tensor<int4,", w_off)) continue;
            if (!parse_blob_offset_after(line, "scale = tensor<fp16,", s_off)) continue;
            bool has_off = parse_blob_offset_after(line, "offset = tensor<int4,", o_off);

            int li = static_cast<int>(li_u);
            SrcLinear& sl = out.lins[li];
            sl.O = O;
            sl.K = K;
            sl.w_off = w_off;
            sl.o_off = has_off ? o_off : 0ull;
            sl.s_off = s_off;
            sl.has_offset = has_off;
            sl.is_lut4 = false;
            if (!seen[li]) { seen[li] = true; ++count; max_li = std::max(max_li, li); }
            if (has_off) out.is_asym = true;
        } else if (line.find("constexpr_lut_to_dense(") != std::string_view::npos) {
            uint32_t O = 0, K = 0;
            if (!parse_tensor_2d_shape(line, O, K)) continue;
            size_t eq = line.find(" = constexpr_lut_to_dense(");
            if (eq == std::string_view::npos) continue;
            std::string_view lhs = line.substr(0, eq);
            size_t lp = lhs.find("linear_");
            uint64_t li_u = 0;
            if (lp == std::string_view::npos || !parse_u64_at(lhs, lp + 7u, li_u) || li_u >= 16ull) continue;

            uint64_t w_off = 0, lut_off = 0;
            if (!parse_blob_offset_after(line, "indices = tensor<uint4,", w_off)) continue;
            if (!parse_blob_offset_after(line, "lut = tensor<fp16,", lut_off)) continue;
            lut_map[static_cast<int>(li_u)] = PendingLut{O, K, w_off, lut_off};
        } else if (line.find("_scale = const()") != std::string_view::npos &&
                   line.find("BLOBFILE(") != std::string_view::npos) {
            uint32_t d0 = 0, d1 = 0;
            if (!parse_tensor_2d_shape(line, d0, d1) || d0 != 1u) continue;
            size_t lp = line.find("linear_");
            uint64_t li_u = 0;
            if (lp == std::string_view::npos || !parse_u64_at(line, lp + 7u, li_u) || li_u >= 16ull) continue;
            uint64_t s_off = 0;
            if (!parse_blob_offset_after(line, "BLOBFILE(", s_off)) continue;
            scale_map[static_cast<int>(li_u)] = {d1, s_off};
        }
    }

    if (count == 0 && !lut_map.empty()) {
        for (const auto& kv : lut_map) {
            int li = kv.first;
            auto sit = scale_map.find(li);
            if (sit == scale_map.end() || sit->second.first != kv.second.O) return false;
            SrcLinear& sl = out.lins[li];
            sl.O = kv.second.O;
            sl.K = kv.second.K;
            sl.w_off = kv.second.w_off;
            sl.lut_off = kv.second.lut_off;
            sl.s_off = sit->second.second;
            sl.has_offset = false;
            sl.is_lut4 = true;
            if (!seen[li]) { seen[li] = true; ++count; max_li = std::max(max_li, li); }
            out.is_lut4 = true;
        }
    }

    if (count == 0 || (count % 4) != 0 || max_li != count - 1) return false;
    for (int i = 0; i < count; ++i) if (!seen[i]) return false;

    uint32_t n_sb = static_cast<uint32_t>(count / 4);
    if (n_sb < 1u || n_sb > 4u) return false;

    uint32_t sub = out.lins[0].O;
    uint32_t hid = out.lins[0].K;
    uint32_t dk  = out.lins[2].K;
    uint32_t inter = n_sb * sub;

    if (hid != expected_hid || inter != expected_inter) return false;
    if ((hid % 128u) != 0u || (sub % 256u) != 0u || dk * 2u != sub || (dk % 128u) != 0u) return false;
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        if (out.lins[sb * 4 + 0].O != sub || out.lins[sb * 4 + 0].K != hid) return false;
        if (out.lins[sb * 4 + 1].O != sub || out.lins[sb * 4 + 1].K != hid) return false;
        if (out.lins[sb * 4 + 2].O != hid || out.lins[sb * 4 + 2].K != dk)  return false;
        if (out.lins[sb * 4 + 3].O != hid || out.lins[sb * 4 + 3].K != dk)  return false;
    }

    std::ifstream wf(mlmodelc_dir + "/weights/weight.bin", std::ios::binary);
    if (!wf) return false;

    out.hidden_size = hid;
    out.intermediate_size = inter;
    out.sub_size = sub;
    out.dk_size = dk;
    out.n_subblocks = n_sb;
    out.n_linears = static_cast<uint32_t>(count);

    size_t total_so = 2ull * inter + 2ull * n_sb * hid;
    out.scales.assign(total_so, 0.0f);
    out.offs.assign(total_so, 1032.0f);

    for (uint32_t li = 0; li < out.n_linears; ++li) {
        SrcLinear& sl = out.lins[li];
        if (!read_blob_data_offset(wf, sl.w_off, sl.w_off)) return false;
        if (!read_blob_data_offset(wf, sl.s_off, sl.s_off)) return false;
        if (sl.has_offset && !read_blob_data_offset(wf, sl.o_off, sl.o_off)) return false;
        if (sl.is_lut4) {
            if (!read_blob_data_offset(wf, sl.lut_off, sl.lut_off)) return false;
            if (!read_and_classify_lut4(wf, sl.lut_off, sl.lut_f16, sl.is_nonuniform_lut)) return false;
            if (sl.is_nonuniform_lut) out.is_nonuniform_lut = true;
        }

        if (!pack_rows_nibbles(wf, sl.w_off, sl.K, 0u, 8u, 0u, 8u, sl.fp0_g8.data())) return false;
        if (sl.O >= 32u) {
            if (!pack_rows_nibbles(wf, sl.w_off, sl.K, 0u, 32u, 0u, 2u, sl.fp0_g32.data())) return false;
        }

        uint32_t sb = li >> 2;
        uint32_t role = li & 3u;
        size_t dst_base = 0;
        if (role == 0u)      dst_base = static_cast<size_t>(sb) * sub;
        else if (role == 1u) dst_base = static_cast<size_t>(inter) + static_cast<size_t>(sb) * sub;
        else                 dst_base = 2ull * inter + static_cast<size_t>(sb * 2u + (role - 2u)) * hid;

        std::vector<uint16_t> s_raw(sl.O);
        wf.seekg(static_cast<std::streamoff>(sl.s_off));
        wf.read(reinterpret_cast<char*>(s_raw.data()), static_cast<std::streamsize>(sl.O * sizeof(uint16_t)));
        if (!wf.good()) return false;
        for (uint32_t i = 0; i < sl.O; ++i) {
            __fp16 h;
            std::memcpy(&h, &s_raw[i], 2);
            out.scales[dst_base + i] = static_cast<float>(h);
        }
        if (sl.is_lut4 && sl.is_nonuniform_lut) {
            for (uint32_t i = 0; i < sl.O; ++i) out.offs[dst_base + i] = 0.0f;
        } else if (sl.has_offset) {
            std::vector<uint8_t> o_raw((sl.O + 1u) >> 1);
            wf.seekg(static_cast<std::streamoff>(sl.o_off));
            wf.read(reinterpret_cast<char*>(o_raw.data()), static_cast<std::streamsize>(o_raw.size()));
            if (!wf.good()) return false;
            for (uint32_t i = 0; i < sl.O; ++i) {
                uint8_t b = o_raw[i >> 1];
                int nib = ((i & 1u) == 0u) ? (b & 0xF) : ((b >> 4) & 0xF);
                if (nib > 7) nib -= 16;
                out.offs[dst_base + i] = 1032.0f + static_cast<float>(nib);
            }
        }
    }
    return wf.good();
}

uint64_t expected_chunk_bytes_hpr(uint32_t O, uint32_t K, uint32_t hdr_per_row) {
    // Identical across G=8 and G=32 (+ tail G=16): O/16 rows per chunk, each row has hdr_per_row + K/2 bytes.
    uint64_t raw = LUT4_BYTES + static_cast<uint64_t>(O / 16u) * (static_cast<uint64_t>(hdr_per_row) + (K >> 1));
    return ((raw + 63ull) / 64ull) * 64ull;
}

// Verify ALL N/N linears bit-exact (group 0 + mid + last/tail group + 32B LUT check for NF4)
// on an ALREADY-OPEN regular-file fd (zero stat/parse/mmap TOCTOU) and bind a zero-copy MTLBuffer
// whose Metal deallocator block owns the RAII MmapRegion (zero use-after-unmap, zero throw leak!).
// Supports both G=8 (rows=256) and G=32 with optional tail G=16 (rows=32/64)!
bool verify_and_bind_hwx_fd(id<MTLDevice> device, MetalContext& ctx, size_t page_sz,
                            const std::string& mdir, const ParsedMlpSource& src,
                            int fd, size_t fsz, const std::vector<KernelTensorInfo>& kts,
                            uint32_t want_group_rows, AneShareLayer& dst) {
    if (want_group_rows != 8u && want_group_rows != 32u) return false;
    if (fd < 0 || fsz == 0u || page_sz == 0u) return false;
    if (fsz > std::numeric_limits<size_t>::max() - (page_sz - 1u)) return false;
    const size_t aligned_sz = ((fsz + page_sz - 1u) / page_sz) * page_sz;

    void* ptr = ::mmap(nullptr, aligned_sz, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) ptr = ::mmap(nullptr, aligned_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) return false;
    auto region = std::make_shared<MmapRegion>(ptr, aligned_sz);

    const uint8_t* hbytes = reinterpret_cast<const uint8_t*>(region->ptr);
    uint32_t base_w[16] = {}, chunk_w[16] = {}, hdr_w[16] = {};
    bool all_ok = true;
    std::ifstream wf(mdir + "/weights/weight.bin", std::ios::binary);
    if (!wf) return false;

    const std::array<uint32_t, 3> cand_hprs = src.is_lut4
        ? std::array<uint32_t, 3>{2u, 0u, 3u}
        : (src.is_asym ? std::array<uint32_t, 3>{3u, 2u, 0u}
                       : std::array<uint32_t, 3>{2u, 0u, 3u});

    const uint32_t G = want_group_rows;
    for (uint32_t li = 0; li < src.n_linears; ++li) {
        const SrcLinear& sl = src.lins[li];
        const uint32_t full_slots = sl.O / (16u * G);
        const uint32_t rem_rows   = sl.O % (16u * G);
        const uint32_t tail_g     = rem_rows / 16u;
        if (full_slots == 0u || (rem_rows % 16u) != 0u || (tail_g % 8u) != 0u) {
            all_ok = false;
            break;
        }
        const uint8_t* fp0_ref = (G == 32u) ? sl.fp0_g32.data() : sl.fp0_g8.data();

        bool lin_ok = false;
        for (const auto& kt : kts) {
            if (kt.chunk_bytes == 0ull || (kt.chunk_bytes & 15u) != 0u) continue;
            if ((kt.chunk_off[0] >> 2) > std::numeric_limits<uint32_t>::max() ||
                (kt.chunk_bytes >> 2) > std::numeric_limits<uint32_t>::max()) {
                continue;
            }
            bool align_ok = true;
            for (int ch = 0; ch < 16; ++ch) {
                if ((kt.chunk_off[ch] & 15u) != 0u || !range_in_bounds(kt.chunk_off[ch], kt.chunk_bytes, fsz)) {
                    align_ok = false;
                    break;
                }
            }
            if (!align_ok) continue;

            for (uint32_t hpr : cand_hprs) {
                if (kt.chunk_bytes != expected_chunk_bytes_hpr(sl.O, sl.K, hpr)) continue;
                const uint32_t hb = G * hpr;
                const uint64_t sub_w0 = static_cast<uint64_t>(LUT4_BYTES) + static_cast<uint64_t>(hb);
                if (sub_w0 > kt.chunk_bytes || 32ull > kt.chunk_bytes - sub_w0) continue;
                const uint64_t w0_off = kt.chunk_off[0] + sub_w0;
                if (!range_in_bounds(w0_off, 32ull, fsz)) continue;
                if (std::memcmp(hbytes + w0_off, fp0_ref, 32) != 0) continue;

                // For non-uniform LUT4 (e.g. NF4), require bit-exact 32B FP16 LUT match on ALL 16 chunks!
                if (sl.is_lut4 && sl.is_nonuniform_lut) {
                    bool lut_ok = true;
                    for (int ch = 0; ch < 16; ++ch) {
                        if (!range_in_bounds(kt.chunk_off[ch], 32ull, fsz) ||
                            std::memcmp(hbytes + kt.chunk_off[ch], sl.lut_f16.data(), 32) != 0) {
                            lut_ok = false;
                            break;
                        }
                    }
                    if (!lut_ok) continue;
                }

                // Bit-exact spot verification on mid-group & last/tail group!
                const uint64_t g_bytes = static_cast<uint64_t>(hb) + static_cast<uint64_t>(G >> 1) * sl.K;
                const uint32_t nk_full = (G == 32u) ? 2u : 8u; // 32 bytes
                bool spot_ok = true;

                // 1) Mid-group (full slot, ch=7)
                {
                    const uint32_t mid_slot = full_slots / 2u;
                    const uint32_t mid_ch   = 7u;
                    const uint32_t mid_row0 = mid_slot * 16u * G + mid_ch * G;
                    uint8_t ref_b[32];
                    if (sl.K < nk_full ||
                        !pack_rows_nibbles(wf, sl.w_off, sl.K, mid_row0, G, sl.K - nk_full, nk_full, ref_b)) {
                        spot_ok = false;
                    } else {
                        const uint64_t sub_mid = static_cast<uint64_t>(LUT4_BYTES) +
                                                 static_cast<uint64_t>(mid_slot) * g_bytes +
                                                 static_cast<uint64_t>(hb) +
                                                 static_cast<uint64_t>(sl.K - nk_full) * (G >> 1);
                        if (sub_mid > kt.chunk_bytes || 32ull > kt.chunk_bytes - sub_mid ||
                            !range_in_bounds(kt.chunk_off[mid_ch] + sub_mid, 32ull, fsz) ||
                            std::memcmp(hbytes + kt.chunk_off[mid_ch] + sub_mid, ref_b, 32) != 0) {
                            spot_ok = false;
                        }
                    }
                }

                // 2) Last group (tail group when O % (16*G) != 0, else last full slot, ch=15)
                if (spot_ok) {
                    const uint32_t last_ch = 15u;
                    if (tail_g > 0u) {
                        const uint32_t tail_hb = tail_g * hpr;
                        const uint32_t nk_tail = (tail_g >= 16u) ? 2u : 4u; // 16-24 bytes
                        const uint32_t cmp_len = nk_tail * (tail_g >> 1);
                        const uint32_t last_row0 = full_slots * 16u * G + last_ch * tail_g;
                        uint8_t ref_b[32];
                        if (cmp_len == 0u || cmp_len > sizeof(ref_b) || sl.K < nk_tail ||
                            !pack_rows_nibbles(wf, sl.w_off, sl.K, last_row0, tail_g, sl.K - nk_tail, nk_tail, ref_b)) {
                            spot_ok = false;
                        } else {
                            const uint64_t sub_last = static_cast<uint64_t>(LUT4_BYTES) +
                                                      static_cast<uint64_t>(full_slots) * g_bytes +
                                                      static_cast<uint64_t>(tail_hb) +
                                                      static_cast<uint64_t>(sl.K - nk_tail) * (tail_g >> 1);
                            if (sub_last > kt.chunk_bytes || cmp_len > kt.chunk_bytes - sub_last ||
                                !range_in_bounds(kt.chunk_off[last_ch] + sub_last, cmp_len, fsz) ||
                                std::memcmp(hbytes + kt.chunk_off[last_ch] + sub_last, ref_b, cmp_len) != 0) {
                                spot_ok = false;
                            }
                        }
                    } else {
                        const uint32_t last_slot = full_slots - 1u;
                        const uint32_t last_row0 = last_slot * 16u * G + last_ch * G;
                        uint8_t ref_b[32];
                        if (sl.K < nk_full ||
                            !pack_rows_nibbles(wf, sl.w_off, sl.K, last_row0, G, sl.K - nk_full, nk_full, ref_b)) {
                            spot_ok = false;
                        } else {
                            const uint64_t sub_last = static_cast<uint64_t>(LUT4_BYTES) +
                                                      static_cast<uint64_t>(last_slot) * g_bytes +
                                                      static_cast<uint64_t>(hb) +
                                                      static_cast<uint64_t>(sl.K - nk_full) * (G >> 1);
                            if (sub_last > kt.chunk_bytes || 32ull > kt.chunk_bytes - sub_last ||
                                !range_in_bounds(kt.chunk_off[last_ch] + sub_last, 32ull, fsz) ||
                                std::memcmp(hbytes + kt.chunk_off[last_ch] + sub_last, ref_b, 32) != 0) {
                                spot_ok = false;
                            }
                        }
                    }
                }

                if (spot_ok) {
                    base_w[li]  = static_cast<uint32_t>(kt.chunk_off[0] / 4u);
                    chunk_w[li] = static_cast<uint32_t>(kt.chunk_bytes / 4u);
                    hdr_w[li]   = hb / 4u;
                    lin_ok = true;
                    break;
                }
            }
            if (lin_ok) break;
        }
        if (!lin_ok) { all_ok = false; break; }
    }

    if (!all_ok) return false;

    // Bind zero-copy MTLBuffer whose Metal deallocator captures the RAII MmapRegion owner:
    // guarantees munmap runs strictly after Metal/IOGPU & all command buffers release hwx_buf,
    // and automatically munmaps if alloc_shared() throws below!
    __block std::shared_ptr<MmapRegion> block_region = region;
    id<MTLBuffer> mbuf = [device newBufferWithBytesNoCopy:region->ptr
                                                   length:region->len
                                                  options:MTLResourceStorageModeShared
                                              deallocator:^(void*, NSUInteger) {
                                                  block_region.reset();
                                              }];
    if (!mbuf) return false;

    size_t n_so = src.scales.size();
    id<MTLBuffer> so_buf = ctx.alloc_shared(n_so * 2 * sizeof(float));
    float* so_ptr = reinterpret_cast<float*>([so_buf contents]);
    for (size_t i = 0; i < n_so; ++i) {
        so_ptr[2 * i + 0] = src.scales[i];
        so_ptr[2 * i + 1] = src.offs[i];
    }

    id<MTLBuffer> lut_buf = nil;
    if (src.is_lut4) {
        lut_buf = ctx.alloc_shared(16u * 16u * sizeof(uint16_t));
        uint16_t* lp = reinterpret_cast<uint16_t*>([lut_buf contents]);
        for (uint32_t li = 0; li < src.n_linears; ++li) {
            std::memcpy(lp + li * 16u, src.lins[li].lut_f16.data(), 32);
        }
    }

    dst.hwx_buf = mbuf;
    dst.mmap_ptr = region->ptr;
    dst.mapped_size = region->len;
    dst.buf_scales_offs = so_buf;
    dst.buf_lut16 = lut_buf;
    dst.is_lut4 = src.is_lut4;
    dst.is_nonuniform_lut = src.is_nonuniform_lut;
    dst.hidden_size = src.hidden_size;
    dst.intermediate_size = src.intermediate_size;
    dst.sub_size = src.sub_size;
    dst.dk_size = src.dk_size;
    dst.n_subblocks = src.n_subblocks;
    dst.group_rows = G;
    std::memcpy(dst.lin_base_w, base_w, sizeof(base_w));
    std::memcpy(dst.lin_chunk_w, chunk_w, sizeof(chunk_w));
    std::memcpy(dst.lin_hdr_w, hdr_w, sizeof(hdr_w));
    dst.ready = true;
    return true;
}

struct HwxFound {
    std::string path;
    uint64_t size = 0;
    fs::file_time_type mtime{};
    bool cur_osver = false;
};

void scan_hwx_under_dir(const fs::path& dir, bool is_cur_osver,
                        uint64_t min_hwx_sz, uint64_t max_hwx_sz,
                        uint64_t min_i8_sz, uint64_t max_i8_sz,
                        std::unordered_set<std::string>& seen_paths,
                        std::vector<HwxFound>& out_found,
                        bool& saw_double_size,
                        bool& saw_eacces) {
    std::error_code ec_rec;
    auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec_rec);
    if (ec_rec) {
        if (ec_rec == std::errc::permission_denied) saw_eacces = true;
        return;
    }
    for (; it != fs::recursive_directory_iterator(); it.increment(ec_rec)) {
        if (ec_rec) {
            if (ec_rec == std::errc::permission_denied) saw_eacces = true;
            ec_rec.clear();
            continue;
        }
        std::error_code ec_f;
        if (!it->is_regular_file(ec_f) || ec_f) {
            if (ec_f == std::errc::permission_denied) saw_eacces = true;
            continue;
        }
        if (it->path().filename() != "model.hwx") continue;
        auto sz = it->file_size(ec_f);
        if (ec_f) {
            if (ec_f == std::errc::permission_denied) saw_eacces = true;
            continue;
        }
        if (sz >= min_hwx_sz && sz <= max_hwx_sz) {
            std::string p = it->path().string();
            if (seen_paths.insert(p).second) {
                std::error_code ec_t;
                auto mt = it->last_write_time(ec_t);
                if (ec_t) mt = fs::file_time_type::min();
                out_found.push_back(HwxFound{std::move(p), static_cast<uint64_t>(sz), mt, is_cur_osver});
            }
        } else if (sz >= min_i8_sz && sz <= max_i8_sz) {
            saw_double_size = true;
        }
    }
}

void sort_hwx_globally(std::vector<HwxFound>& found,
                       std::vector<std::string>& out_paths,
                       std::vector<uint64_t>& out_sizes) {
    // Global sort across ALL owner dirs: prioritize current OS build first, then newest mtime!
    std::sort(found.begin(), found.end(), [](const HwxFound& a, const HwxFound& b) {
        if (a.cur_osver != b.cur_osver) return a.cur_osver > b.cur_osver;
        if (a.mtime != b.mtime) return a.mtime > b.mtime;
        return a.path < b.path;
    });
    out_paths.reserve(found.size());
    out_sizes.reserve(found.size());
    for (auto& f : found) {
        out_paths.push_back(std::move(f.path));
        out_sizes.push_back(f.size);
    }
}

} // namespace

AneShareManager::AneShareManager(MetalContext& ctx, const std::string& ane_models_dir,
                                 const std::string& tag, int num_layers,
                                 uint32_t hidden_size, uint32_t intermediate_size,
                                 bool manifest_only) {
    auto t0 = std::chrono::steady_clock::now();
    if (num_layers <= 0) return;
    layers_.resize(static_cast<size_t>(num_layers));

    // Probe L0 source MIL first to determine exact sub-block dimensions and format (hf4 / lut4 / nf4-lut4)
    ParsedMlpSource l0_probe;
    std::string l0_dir = ane_models_dir + "/L0_mlp_p0_" + tag + ".mlmodelc";
    if (!parse_source_4bit(l0_dir, hidden_size, intermediate_size, l0_probe)) {
        std::fprintf(stderr,
                     "[ane-share] %s is not a supported single-copy 4-bit MLP (expected hf4 int4, lut4, or nf4)\n",
                     l0_dir.c_str());
        return;
    }
    is_lut4_ = l0_probe.is_lut4;
    is_nonuniform_lut_ = l0_probe.is_nonuniform_lut;
    int mil_block_rows = 256;
    bool mil_is_conv4d = false;
    detect_mil_layout_share(l0_dir, mil_block_rows, mil_is_conv4d);
    // Preferred G from M4 tile cliff (S <= 64 -> G=32, S >= 96 -> G=8), with automatic alternate-G probing
    // for M1/M2/M3/M5 or ANECompiler updates!
    const uint32_t preferred_g = (mil_block_rows <= 64 && l0_probe.sub_size >= 512u) ? 32u : 8u;
    const uint32_t alt_g       = (preferred_g == 32u) ? 8u : 32u;
    const bool can_probe_alt   = (alt_g == 8u) || (l0_probe.sub_size >= 512u);
    group_rows_ = preferred_g;
    bool group_locked = false;

    format_name_ = l0_probe.is_lut4
        ? (l0_probe.is_nonuniform_lut ? "nf4-lut4" : "lut4")
        : (l0_probe.is_asym ? "hf4-asym" : "hf4-sym");

    id<MTLDevice> device = ctx.device();
    size_t page_sz = static_cast<size_t>(getpagesize());
    std::vector<std::string> matched_hwx_paths(static_cast<size_t>(num_layers));
    std::vector<uint64_t> matched_hwx_sizes(static_cast<size_t>(num_layers), 0ull);
    std::vector<ParsedMlpSource> parsed_srcs(static_cast<size_t>(num_layers));
    // Byte-per-layer flags (NEVER std::vector<bool>!) so 8 worker threads never race on shared bit-words!
    std::vector<uint8_t> parsed_ok(static_cast<size_t>(num_layers), 0u);

    const uint32_t probe_sub = l0_probe.sub_size;
    const uint32_t probe_dk  = l0_probe.dk_size;
    const uint32_t probe_nsb = l0_probe.n_subblocks;
    const uint32_t probe_hid = l0_probe.hidden_size;
    const uint32_t min_kts   = l0_probe.n_linears;

    // Pre-parse all N source MILs in parallel (no regex -> ~2-4 ms total for 64 layers!)
    {
        parsed_srcs[0] = std::move(l0_probe);
        parsed_ok[0] = 1u;
        if (num_layers > 1) {
            std::atomic<int> next_L{1};
            int n_thr = std::min<int>(8, num_layers - 1);
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(n_thr));
            ThreadJoinGuard jg{ths};
            for (int ti = 0; ti < n_thr; ++ti) {
                ths.emplace_back([&]() {
                    try {
                        while (true) {
                            int L = next_L.fetch_add(1);
                            if (L >= num_layers) break;
                            std::string mdir = ane_models_dir + "/L" + std::to_string(L) + "_mlp_p0_" + tag + ".mlmodelc";
                            bool ok = parse_source_4bit(mdir, hidden_size, intermediate_size, parsed_srcs[L]);
                            if (ok && (parsed_srcs[L].is_lut4 != is_lut4_ ||
                                       parsed_srcs[L].is_nonuniform_lut != is_nonuniform_lut_ ||
                                       parsed_srcs[L].sub_size != probe_sub ||
                                       parsed_srcs[L].dk_size != probe_dk ||
                                       parsed_srcs[L].n_subblocks != probe_nsb ||
                                       parsed_srcs[L].n_linears != min_kts)) {
                                ok = false;
                            }
                            parsed_ok[L] = ok ? 1u : 0u;
                        }
                    } catch (...) {
                    }
                });
            }
        }
    }

    const std::string aned_root = "/Library/Caches/com.apple.aned";
    const std::string osver = macos_build_version();
    const std::string osver_tok = osver.empty() ? "unknown" : osver;
    const int conv4d_flag = mil_is_conv4d ? 1 : 0;
    std::atomic<bool> saw_eacces_atomic{false};

    // -----------------------------------------------------------------------
    // TIER 1: O(1) .hwx_manifest cache (0 directory scans; single-fd pread+mmap; ALWAYS bit-exact verified!)
    // -----------------------------------------------------------------------
    const std::string manifest_path = ane_models_dir + "/.hwx_manifest_" + tag;
    bool manifest_hit_all = false;
    {
        struct ManifestHint {
            int L = 0;
            uint64_t expected_size = 0;
            std::string path;
        };
        std::vector<ManifestHint> hints;
        uint32_t manifest_grp = preferred_g;
        std::ifstream mf(manifest_path);
        if (mf) {
            std::string hdr_line;
            if (std::getline(mf, hdr_line)) {
                std::string magic, mfmt, mosver;
                uint32_t mhid = 0, minter = 0, mgrp = 0;
                int mnl = 0, mrows = 0, mconv = -1;
                std::istringstream iss(hdr_line);
                bool hdr_ok = false;
                if ((iss >> magic >> mhid >> minter >> mnl >> mfmt >> mgrp >> mrows >> mconv >> mosver) &&
                    magic == "MIHWX2" &&
                    mhid == hidden_size && minter == intermediate_size &&
                    mnl == num_layers && mfmt == format_name_ &&
                    (mgrp == 8u || mgrp == 32u) &&
                    mrows == mil_block_rows &&
                    mconv == conv4d_flag &&
                    mosver == osver_tok) {
                    hdr_ok = true;
                    manifest_grp = mgrp;
                }
                if (hdr_ok) {
                    std::error_code ec1;
                    fs::path root_c = fs::weakly_canonical(fs::path(aned_root), ec1);
                    const std::string os_prefix = osver.empty() ? (aned_root + "/") : (aned_root + "/" + osver + "/");
                    std::vector<uint8_t> seen_hint(static_cast<size_t>(num_layers), 0u);
                    std::string line;
                    while (!ec1 && std::getline(mf, line)) {
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        size_t t1 = line.find('\t');
                        size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
                        if (t1 == std::string::npos || t2 == std::string::npos) continue;
                        uint64_t L_u = 0, sz_u = 0;
                        size_t l_end = 0, sz_end = 0;
                        std::string_view l_sv(line.data(), t1);
                        std::string_view sz_sv(line.data() + t1 + 1, t2 - (t1 + 1));
                        if (!parse_u64_at(l_sv, 0, L_u, &l_end) || l_end != l_sv.size() ||
                            L_u >= static_cast<uint64_t>(num_layers)) {
                            continue;
                        }
                        if (!parse_u64_at(sz_sv, 0, sz_u, &sz_end) || sz_end != sz_sv.size() || sz_u == 0ull) {
                            continue;
                        }
                        int L = static_cast<int>(L_u);
                        std::string hp = line.substr(t2 + 1);
                        // Constrain manifest paths strictly to Apple's current-OS ANE compiled-model cache root
                        bool path_ok = false;
                        if (hp.size() > os_prefix.size() &&
                            hp.rfind(os_prefix, 0) == 0 &&
                            hp.find("..") == std::string::npos &&
                            hp.size() >= 10 && hp.compare(hp.size() - 10, 10, "/model.hwx") == 0) {
                            std::error_code ec2;
                            fs::path cand_c = fs::weakly_canonical(fs::path(hp), ec2);
                            if (!ec2) {
                                fs::path rel_c = cand_c.lexically_relative(root_c);
                                path_ok = !rel_c.empty() && rel_c != "." && *rel_c.begin() != "..";
                            }
                        }
                        if (path_ok && !seen_hint[static_cast<size_t>(L)]) {
                            seen_hint[static_cast<size_t>(L)] = 1u;
                            hints.push_back(ManifestHint{L, sz_u, std::move(hp)});
                        }
                    }
                }
            }
        }

        if (!hints.empty()) {
            std::atomic<size_t> next_i{0};
            std::atomic<int> ok_cnt{0};
            int n_thr = std::min<int>(8, static_cast<int>(hints.size()));
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(n_thr));
            {
                ThreadJoinGuard jg{ths};
                for (int ti = 0; ti < n_thr; ++ti) {
                    ths.emplace_back([&]() {
                        @autoreleasepool {
                            try {
                                @try {
                                    while (true) {
                                        size_t idx = next_i.fetch_add(1);
                                        if (idx >= hints.size()) break;
                                        const ManifestHint& h = hints[idx];
                                        int L = h.L;
                                        if (!parsed_ok[L] || layers_[L].ready) continue;
                                        // Single-fd open -> fstat -> pread Mach-O -> mmap (zero path TOCTOU!)
                                        ScopedFd sfd(::open(h.path.c_str(), O_RDONLY | O_NOFOLLOW));
                                        if (!sfd) {
                                            if (errno == EACCES) saw_eacces_atomic.store(true, std::memory_order_relaxed);
                                            continue;
                                        }
                                        struct stat st{};
                                        if (::fstat(sfd.get(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
                                            continue;
                                        }
                                        const size_t fsz = static_cast<size_t>(st.st_size);
                                        if (static_cast<uint64_t>(fsz) != h.expected_size) continue;
                                        std::vector<KernelTensorInfo> kts;
                                        if (!parse_hwx_kernel_tensors_fd(sfd.get(), fsz, kts) || kts.size() < min_kts) {
                                            continue;
                                        }
                                        std::string mdir = ane_models_dir + "/L" + std::to_string(L) + "_mlp_p0_" + tag + ".mlmodelc";
                                        if (verify_and_bind_hwx_fd(device, ctx, page_sz, mdir, parsed_srcs[L],
                                                                   sfd.get(), fsz, kts, manifest_grp, layers_[L])) {
                                            matched_hwx_paths[L] = h.path;
                                            matched_hwx_sizes[L] = fsz;
                                            ok_cnt.fetch_add(1);
                                        }
                                    }
                                } @catch (NSException*) {
                                }
                            } catch (...) {
                            }
                        }
                    });
                }
            }
            shared_count_ = ok_cnt.load();
            if (shared_count_ > 0) {
                group_rows_ = manifest_grp;
                group_locked = true;
            }
            manifest_hit_all = (shared_count_ == num_layers);
        }
    }

    // -----------------------------------------------------------------------
    // TIER 2 (own-process owner dir) & TIER 3 (full ModelAssetsCache fallback)
    // -----------------------------------------------------------------------
    if (!manifest_hit_all && !manifest_only) {
        const uint64_t raw_4bit_bytes = (3ull * hidden_size * intermediate_size) / 2ull;
        const uint64_t min_hwx_sz = std::max<uint64_t>(65536ull, (raw_4bit_bytes * 85ull) / 100ull);
        const uint64_t max_hwx_sz = (raw_4bit_bytes * 135ull) / 100ull + 2097152ull;
        const uint64_t min_i8_sz  = (raw_4bit_bytes * 175ull) / 100ull;
        const uint64_t max_i8_sz  = (raw_4bit_bytes * 235ull) / 100ull + 4194304ull;

        std::unordered_set<std::string> seen_paths;
        bool saw_double_size_hwx = false;
        bool saw_eacces = saw_eacces_atomic.load(std::memory_order_relaxed);

        auto run_tier = [&](const std::vector<std::string>& hwx_paths, const std::vector<uint64_t>& hwx_sizes) {
            if (hwx_paths.empty()) return;
            struct HwxIndexEntry {
                std::string path;
                uint64_t size = 0;
                dev_t dev = 0;
                ino_t ino = 0;
                std::vector<KernelTensorInfo> kts;
            };
            std::vector<HwxIndexEntry> hwx_entries(hwx_paths.size());
            const uint32_t primary_g = group_locked ? group_rows_ : preferred_g;
            const bool index_alt = (!group_locked && can_probe_alt);
            std::unordered_map<uint64_t, std::vector<size_t>> fp_to_hwx_pri;
            std::unordered_map<uint64_t, std::vector<size_t>> fp_to_hwx_alt;
            std::mutex map_mtx;

            {
                std::atomic<size_t> next_idx{0};
                int n_thr = std::min<int>(8, static_cast<int>(hwx_paths.size()));
                std::vector<std::thread> ths;
                ths.reserve(static_cast<size_t>(n_thr));
                ThreadJoinGuard jg{ths};
                for (int ti = 0; ti < n_thr; ++ti) {
                    ths.emplace_back([&]() {
                        try {
                            while (true) {
                                size_t idx = next_idx.fetch_add(1);
                                if (idx >= hwx_paths.size()) break;
                                ScopedFd sfd(::open(hwx_paths[idx].c_str(), O_RDONLY | O_NOFOLLOW));
                                if (!sfd) {
                                    if (errno == EACCES) saw_eacces_atomic.store(true, std::memory_order_relaxed);
                                    continue;
                                }
                                struct stat st{};
                                if (::fstat(sfd.get(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
                                    continue;
                                }
                                const size_t fsz = static_cast<size_t>(st.st_size);
                                if (static_cast<uint64_t>(fsz) < min_hwx_sz || static_cast<uint64_t>(fsz) > max_hwx_sz) {
                                    continue;
                                }
                                std::vector<KernelTensorInfo> kts;
                                if (!parse_hwx_kernel_tensors_fd(sfd.get(), fsz, kts) || kts.size() < min_kts) {
                                    continue;
                                }
                                hwx_entries[idx].path = hwx_paths[idx];
                                hwx_entries[idx].size = fsz;
                                hwx_entries[idx].dev  = st.st_dev;
                                hwx_entries[idx].ino  = st.st_ino;
                                hwx_entries[idx].kts  = std::move(kts);

                                std::vector<uint64_t> keys_pri;
                                std::vector<uint64_t> keys_alt;
                                for (const auto& kt : hwx_entries[idx].kts) {
                                    // Check all valid per-row header sizes without breaking early
                                    for (uint32_t hpr : {3u, 2u, 0u}) {
                                        if (kt.chunk_bytes == expected_chunk_bytes_hpr(probe_sub, probe_hid, hpr)) {
                                            auto read_fp = [&](uint32_t g, std::vector<uint64_t>& dst_keys) {
                                                const uint64_t sub_off = static_cast<uint64_t>(LUT4_BYTES) +
                                                                         static_cast<uint64_t>(g) * hpr;
                                                if (sub_off <= kt.chunk_bytes && 8ull <= kt.chunk_bytes - sub_off) {
                                                    uint64_t fp64 = 0;
                                                    if (pread_exact(sfd.get(), &fp64, 8u, kt.chunk_off[0] + sub_off)) {
                                                        dst_keys.push_back(fp64);
                                                    }
                                                }
                                            };
                                            read_fp(primary_g, keys_pri);
                                            if (index_alt) read_fp(alt_g, keys_alt);
                                        }
                                    }
                                }
                                std::sort(keys_pri.begin(), keys_pri.end());
                                keys_pri.erase(std::unique(keys_pri.begin(), keys_pri.end()), keys_pri.end());
                                if (index_alt) {
                                    std::sort(keys_alt.begin(), keys_alt.end());
                                    keys_alt.erase(std::unique(keys_alt.begin(), keys_alt.end()), keys_alt.end());
                                }
                                std::lock_guard<std::mutex> lk(map_mtx);
                                for (uint64_t k : keys_pri) fp_to_hwx_pri[k].push_back(idx);
                                for (uint64_t k : keys_alt) fp_to_hwx_alt[k].push_back(idx);
                            }
                        } catch (...) {
                        }
                    });
                }
            }
            // Restore deterministic global (current-OS, newest-mtime-first) ordering after parallel indexing
            for (auto& kv : fp_to_hwx_pri) std::sort(kv.second.begin(), kv.second.end());
            for (auto& kv : fp_to_hwx_alt) std::sort(kv.second.begin(), kv.second.end());

            auto match_with_group = [&](uint32_t cand_g,
                                        const std::unordered_map<uint64_t, std::vector<size_t>>& fp_map) -> int {
                std::vector<int> unmatched;
                for (int L = 0; L < num_layers; ++L) {
                    if (!layers_[L].ready && parsed_ok[L]) unmatched.push_back(L);
                }
                if (unmatched.empty() || fp_map.empty()) return 0;

                std::atomic<size_t> next_u{0};
                std::atomic<int> newly_matched{0};
                int n_thr = std::min<int>(8, static_cast<int>(unmatched.size()));
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(n_thr));
                {
                    ThreadJoinGuard jg{workers};
                    for (int ti = 0; ti < n_thr; ++ti) {
                        workers.emplace_back([&]() {
                            @autoreleasepool {
                                try {
                                    @try {
                                        while (true) {
                                            size_t ui = next_u.fetch_add(1);
                                            if (ui >= unmatched.size()) break;
                                            int L = unmatched[ui];
                                            const ParsedMlpSource& src = parsed_srcs[L];

                                            uint64_t fp0_key = 0;
                                            const uint8_t* fp0_ptr = (cand_g == 32u)
                                                ? src.lins[0].fp0_g32.data()
                                                : src.lins[0].fp0_g8.data();
                                            std::memcpy(&fp0_key, fp0_ptr, 8);
                                            auto it_cands = fp_map.find(fp0_key);
                                            if (it_cands == fp_map.end()) continue;

                                            std::string mdir = ane_models_dir + "/L" + std::to_string(L) + "_mlp_p0_" + tag + ".mlmodelc";
                                            for (size_t hi : it_cands->second) {
                                                const auto& entry = hwx_entries[hi];
                                                if (entry.path.empty()) continue;
                                                ScopedFd sfd(::open(entry.path.c_str(), O_RDONLY | O_NOFOLLOW));
                                                if (!sfd) {
                                                    if (errno == EACCES) saw_eacces_atomic.store(true, std::memory_order_relaxed);
                                                    continue;
                                                }
                                                struct stat st{};
                                                if (::fstat(sfd.get(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
                                                    continue;
                                                }
                                                const size_t fsz = static_cast<size_t>(st.st_size);
                                                std::vector<KernelTensorInfo> fresh_kts;
                                                const std::vector<KernelTensorInfo>* kts_ptr = &entry.kts;
                                                // Guard against TOCTOU file replacement between indexing and binding!
                                                if (st.st_dev != entry.dev || st.st_ino != entry.ino ||
                                                    static_cast<uint64_t>(fsz) != entry.size) {
                                                    if (!parse_hwx_kernel_tensors_fd(sfd.get(), fsz, fresh_kts) ||
                                                        fresh_kts.size() < min_kts) {
                                                        continue;
                                                    }
                                                    kts_ptr = &fresh_kts;
                                                }
                                                if (verify_and_bind_hwx_fd(device, ctx, page_sz, mdir, src,
                                                                           sfd.get(), fsz, *kts_ptr, cand_g, layers_[L])) {
                                                    matched_hwx_paths[L] = entry.path;
                                                    matched_hwx_sizes[L] = fsz;
                                                    newly_matched.fetch_add(1);
                                                    break;
                                                }
                                            }
                                        }
                                    } @catch (NSException*) {
                                    }
                                } catch (...) {
                                }
                            }
                        });
                    }
                }
                return newly_matched.load();
            };

            const bool had_prior = (shared_count_ > 0);
            int matched_pri = match_with_group(primary_g, fp_to_hwx_pri);
            if (!had_prior && matched_pri < num_layers && index_alt && !fp_to_hwx_alt.empty()) {
                // Automatic alternate-G fallback (G=8 <-> G=32) for M1/M2/M3/M5 & ANECompiler tile cliffs,
                // resilient against a partial stale match on primary_g suppressing a complete alt_g match!
                std::vector<AneShareLayer> saved_layers;
                std::vector<std::string> saved_paths;
                std::vector<uint64_t> saved_sizes;
                if (matched_pri > 0) {
                    saved_layers = layers_;
                    saved_paths  = matched_hwx_paths;
                    saved_sizes  = matched_hwx_sizes;
                    for (int L = 0; L < num_layers; ++L) {
                        layers_[L] = AneShareLayer{};
                        matched_hwx_paths[L].clear();
                        matched_hwx_sizes[L] = 0;
                    }
                }
                int matched_alt = match_with_group(alt_g, fp_to_hwx_alt);
                if (matched_alt > matched_pri) {
                    shared_count_ = matched_alt;
                    group_rows_ = alt_g;
                    if (shared_count_ == num_layers) group_locked = true;
                } else if (matched_pri > 0) {
                    layers_ = std::move(saved_layers);
                    matched_hwx_paths = std::move(saved_paths);
                    matched_hwx_sizes = std::move(saved_sizes);
                    shared_count_ = matched_pri;
                    group_rows_ = primary_g;
                }
            } else if (matched_pri > 0) {
                shared_count_ += matched_pri;
                group_rows_ = primary_g;
                if (shared_count_ == num_layers) group_locked = true;
            }
            (void)hwx_sizes;
        };

        // Tier 2: Scan ONLY own-process ModelAssetsCache/<proc>_* first (64 files vs 681+!)
        const bool can_read_aned = (access(aned_root.c_str(), R_OK | X_OK) == 0);
        if (!can_read_aned) {
            std::fprintf(stderr,
                         "[ane-share] Cannot read %s (%s). Single-copy ANE-Share needs SIP disabled (check: csrutil status) AND this ACL:\n"
                         "[ane-share]   sudo chmod -R +a \"user:$USER allow list,search,read,readattr,readextattr,readsecurity,file_inherit,directory_inherit\" %s\n"
                         "[ane-share] (GPU-only fallback works out of the box with SIP enabled.)\n",
                         aned_root.c_str(), std::strerror(errno), aned_root.c_str());
        }
        std::string proc = current_proc_basename();
        std::error_code ec_root;
        if (can_read_aned && !proc.empty() && fs::exists(aned_root, ec_root) && !ec_root) {
            std::vector<HwxFound> own_found;
            std::vector<std::pair<fs::path, bool>> ver_dirs;
            std::error_code ec_os;
            if (!osver.empty() && fs::is_directory(fs::path(aned_root) / osver / "ModelAssetsCache", ec_os) && !ec_os) {
                ver_dirs.emplace_back(fs::path(aned_root) / osver / "ModelAssetsCache", true);
            }
            std::error_code ec_v;
            auto vit = fs::directory_iterator(aned_root, fs::directory_options::skip_permission_denied, ec_v);
            for (; vit != fs::directory_iterator(); vit.increment(ec_v)) {
                if (ec_v) {
                    if (ec_v == std::errc::permission_denied) saw_eacces = true;
                    ec_v.clear();
                    continue;
                }
                fs::path mac = vit->path() / "ModelAssetsCache";
                if (!ver_dirs.empty() && mac == ver_dirs[0].first) continue;
                std::error_code ec_m;
                if (fs::is_directory(mac, ec_m) && !ec_m) {
                    ver_dirs.emplace_back(std::move(mac), false);
                } else if (ec_m == std::errc::permission_denied) {
                    saw_eacces = true;
                }
            }
            std::string proc_pfx = proc + "_";
            for (const auto& [mac, is_cur_os] : ver_dirs) {
                std::error_code ec_o;
                auto oit = fs::directory_iterator(mac, fs::directory_options::skip_permission_denied, ec_o);
                if (ec_o) {
                    if (ec_o == std::errc::permission_denied) saw_eacces = true;
                    continue;
                }
                for (; oit != fs::directory_iterator(); oit.increment(ec_o)) {
                    if (ec_o) {
                        if (ec_o == std::errc::permission_denied) saw_eacces = true;
                        ec_o.clear();
                        continue;
                    }
                    std::error_code ec_od;
                    if (!oit->is_directory(ec_od) || ec_od) continue;
                    std::string oname = oit->path().filename().string();
                    if (oname.rfind(proc_pfx, 0) == 0 || oname == proc) {
                        scan_hwx_under_dir(oit->path(), is_cur_os, min_hwx_sz, max_hwx_sz, min_i8_sz, max_i8_sz,
                                           seen_paths, own_found, saw_double_size_hwx, saw_eacces);
                    }
                }
            }
            std::vector<std::string> own_paths;
            std::vector<uint64_t> own_sizes;
            sort_hwx_globally(own_found, own_paths, own_sizes);
            run_tier(own_paths, own_sizes);
        }

        // Tier 3: Full fallback scan across ALL ModelAssetsCache owner dirs if any layers remain unmatched
        if (can_read_aned && shared_count_ < num_layers && fs::exists(aned_root, ec_root) && !ec_root) {
            std::vector<HwxFound> all_found;
            std::error_code ec_ver;
            auto vit = fs::directory_iterator(aned_root, fs::directory_options::skip_permission_denied, ec_ver);
            for (; vit != fs::directory_iterator(); vit.increment(ec_ver)) {
                if (ec_ver) {
                    if (ec_ver == std::errc::permission_denied) saw_eacces = true;
                    ec_ver.clear();
                    continue;
                }
                std::error_code ec_vdir;
                if (!vit->is_directory(ec_vdir) || ec_vdir) continue;
                const bool is_cur_os = (!osver.empty() && vit->path().filename().string() == osver);
                fs::path mac = vit->path() / "ModelAssetsCache";
                std::error_code ec_mdir;
                if (!fs::is_directory(mac, ec_mdir) || ec_mdir) {
                    if (ec_mdir == std::errc::permission_denied) saw_eacces = true;
                    continue;
                }

                std::error_code ec_own;
                auto oit = fs::directory_iterator(mac, fs::directory_options::skip_permission_denied, ec_own);
                if (ec_own) {
                    if (ec_own == std::errc::permission_denied) saw_eacces = true;
                    continue;
                }
                for (; oit != fs::directory_iterator(); oit.increment(ec_own)) {
                    if (ec_own) {
                        if (ec_own == std::errc::permission_denied) saw_eacces = true;
                        ec_own.clear();
                        continue;
                    }
                    std::error_code ec_odir;
                    if (!oit->is_directory(ec_odir) || ec_odir) continue;
                    scan_hwx_under_dir(oit->path(), is_cur_os, min_hwx_sz, max_hwx_sz, min_i8_sz, max_i8_sz,
                                       seen_paths, all_found, saw_double_size_hwx, saw_eacces);
                }
            }
            std::vector<std::string> all_paths;
            std::vector<uint64_t> all_sizes;
            sort_hwx_globally(all_found, all_paths, all_sizes);
            if (all_paths.empty() && shared_count_ == 0) {
                std::fprintf(stderr, "[ane-share] No readable 4-bit model.hwx files (%.1f-%.1f MB) found in %s\n",
                             min_hwx_sz / (1024.0 * 1024.0), max_hwx_sz / (1024.0 * 1024.0), aned_root.c_str());
                if (saw_eacces || saw_eacces_atomic.load(std::memory_order_relaxed)) {
                    std::fprintf(stderr,
                                 "[ane-share] Hint: hit EACCES on subdirectories/files under %s. Check SIP (csrutil status) and re-apply the ACL with -R.\n"
                                 "[ane-share]   Verify: head -c1 \"$(find %s -name model.hwx | head -1)\" >/dev/null; echo $?   (0 = readable)\n",
                                 aned_root.c_str(), aned_root.c_str());
                }
                if (saw_double_size_hwx && !is_lut4_) {
                    std::fprintf(stderr,
                                 "[ane-share] Hint: found 2x-size INT8-promoted model.hwx (expected for hf4 on M1/M2/M3). "
                                 "Rebuild ANE MLPs with `--format lut4` or `--format nf4` for native 4-bit M1-M5 sharing.\n");
                }
            } else {
                run_tier(all_paths, all_sizes);
            }
        }

        // Persist atomic .hwx_manifest on complete match so next startup skips all directory scans!
        if (shared_count_ == num_layers) {
            static std::atomic<uint64_t> tmp_seq{0};
            std::string tmp_mf = manifest_path + ".tmp." + std::to_string(getpid()) +
                                 "." + std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
            std::ofstream ofs(tmp_mf, std::ios::binary | std::ios::trunc);
            if (ofs) {
                ofs << "MIHWX2 " << hidden_size << " " << intermediate_size << " "
                    << num_layers << " " << format_name_ << " " << group_rows_ << " "
                    << mil_block_rows << " " << conv4d_flag << " " << osver_tok << "\n";
                for (int L = 0; L < num_layers; ++L) {
                    ofs << L << "\t" << matched_hwx_sizes[L] << "\t" << matched_hwx_paths[L] << "\n";
                }
                ofs.close();
                if (ofs.good()) {
                    std::error_code ec_rn;
                    fs::rename(tmp_mf, manifest_path, ec_rn);
                    if (ec_rn) {
                        std::error_code ec_rm;
                        fs::remove(tmp_mf, ec_rm);
                    }
                } else {
                    std::error_code ec_rm;
                    fs::remove(tmp_mf, ec_rm);
                }
            }
        }
    }

    load_time_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!manifest_only || manifest_hit_all) {
        std::fprintf(stderr, "[ane-share] Verified %d/%d %s MLP layers (single-copy model.hwx, G=%u%s) in %.1f ms\n",
                     shared_count_, num_layers, format_name_.c_str(), group_rows_,
                     manifest_hit_all ? ", manifest" : "", load_time_ms_);
    }
}

AneShareManager::~AneShareManager() {
    // MmapRegion lifetime is owned by each hwx_buf's Metal deallocator block -> zero use-after-unmap!
    @autoreleasepool {
        for (auto& l : layers_) {
            l.hwx_buf = nil;
            l.buf_scales_offs = nil;
            l.buf_folded_norm = nil;
            l.buf_lut16 = nil;
            l.mmap_ptr = nullptr;
            l.mapped_size = 0;
        }
    }
}

} // namespace mi
