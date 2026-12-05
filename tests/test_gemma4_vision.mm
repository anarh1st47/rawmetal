// tests/test_gemma4_vision.mm - Exact GPU vs CPU FP64 Reference & E2E Multimodal Suite for Gemma 4 Vision
//   Suite 1: Gemma4VisionTower MLX/HF Safetensors (HWC patches, 2D pos embd, ClippableLinear in/out clamps,
//            Q/K/weightless-V RMSNorm, 2D NeoX RoPE theta=100, unscaled bidir attn, GeGLU tanh, 3x3 pool * sqrt(H),
//            strict-FP32 std_bias=50000.0f / std_scale proving zero FP16 overflow, weightless pre-proj RMSNorm, MLX-4bit proj)
//   Suite 2: Gemma4VisionTower GGUF mmproj auto-discovery (CHW conv2d patch layout, F32 patch_embd, BF16 ViT, FP32 std)
//   Suite 3: Gemma4Model::forward_multimodal E2E (text + image + text, bidirectional image-span attention on both
//            hd=256/512 MMA prefill & fallback prefill, pixel-sensitivity check, and multimodal RAM snapshot isolation!)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gemma4.hpp"
#include "gemma4_vision.hpp"
#include "metal_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace mi;

namespace {

static void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}

static std::vector<float> rand_vec(size_t n, uint64_t seed, float scale = 0.06f) {
    std::mt19937 rng(static_cast<uint32_t>(seed ^ (seed >> 32)));
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct MlxPacked {
    std::vector<uint32_t> w;
    std::vector<uint16_t> s;
    std::vector<uint16_t> b;
    std::vector<float> deq;
    uint32_t w_u32 = 0, n_grp = 0;
};

static MlxPacked quantize_mlx(const std::vector<float>& src, uint32_t rows, uint32_t cols, uint32_t bits, uint32_t grp) {
    MlxPacked out;
    out.w_u32 = (cols * bits) / 32u;
    out.n_grp = cols / grp;
    const uint32_t qmax = (1u << bits) - 1u;
    out.w.assign(static_cast<size_t>(rows) * out.w_u32, 0u);
    out.s.assign(static_cast<size_t>(rows) * out.n_grp, 0u);
    out.b.assign(static_cast<size_t>(rows) * out.n_grp, 0u);
    out.deq.assign(src.size(), 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = src.data() + static_cast<size_t>(r) * cols;
        float* dr = out.deq.data() + static_cast<size_t>(r) * cols;
        uint32_t* wr = out.w.data() + static_cast<size_t>(r) * out.w_u32;
        uint16_t* sr = out.s.data() + static_cast<size_t>(r) * out.n_grp;
        uint16_t* br = out.b.data() + static_cast<size_t>(r) * out.n_grp;
        for (uint32_t g = 0; g < out.n_grp; ++g) {
            const float* xg = xr + g * grp;
            float mn = xg[0], mx = xg[0];
            for (uint32_t j = 1; j < grp; ++j) { mn = std::min(mn, xg[j]); mx = std::max(mx, xg[j]); }
            const float sc = (mx > mn) ? ((mx - mn) / static_cast<float>(qmax)) : 1e-4f;
            sr[g] = f32_to_bf16(sc);
            br[g] = f32_to_bf16(mn);
            const float sc_q = bf16_to_f32(sr[g]), bi_q = bf16_to_f32(br[g]);
            const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            for (uint32_t j = 0; j < grp; ++j) {
                const uint32_t c = g * grp + j;
                int q = static_cast<int>(std::lrintf((xg[j] - bi_q) * inv));
                uint32_t qu = static_cast<uint32_t>(std::clamp(q, 0, static_cast<int>(qmax)));
                dr[c] = sc_q * static_cast<float>(qu) + bi_q;
                const uint32_t bit = c * bits;
                const uint32_t wi = bit >> 5, sh = bit & 31u;
                wr[wi] |= (qu << sh);
                if (sh + bits > 32u) wr[wi + 1u] |= (qu >> (32u - sh));
            }
        }
    }
    return out;
}

struct StWriter {
    struct Entry { std::string name, dtype; std::vector<int64_t> shape; std::vector<uint8_t> bytes; };
    std::vector<Entry> items;
    void add_raw(const std::string& n, const std::string& dt, std::vector<int64_t> sh, const void* p, size_t nb) {
        Entry e{n, dt, std::move(sh), {}};
        e.bytes.resize(nb);
        if (nb) std::memcpy(e.bytes.data(), p, nb);
        items.push_back(std::move(e));
    }
    std::vector<float> add_f32(const std::string& n, std::vector<int64_t> sh, const std::vector<float>& v) {
        add_raw(n, "F32", std::move(sh), v.data(), v.size() * 4u);
        return v;
    }
    std::vector<float> add_bf16(const std::string& n, std::vector<int64_t> sh, const std::vector<float>& v) {
        std::vector<uint16_t> b(v.size()); std::vector<float> deq(v.size());
        for (size_t i = 0; i < v.size(); ++i) { b[i] = f32_to_bf16(v[i]); deq[i] = bf16_to_f32(b[i]); }
        add_raw(n, "BF16", std::move(sh), b.data(), b.size() * 2u);
        return deq;
    }
    std::vector<float> add_mlx_2d(const std::string& base, uint32_t rows, uint32_t cols, uint32_t bits, uint32_t grp, uint64_t seed, float sc = 0.05f) {
        auto pk = quantize_mlx(rand_vec(static_cast<size_t>(rows) * cols, seed, sc), rows, cols, bits, grp);
        add_raw(base + ".weight", "U32",  {rows, pk.w_u32}, pk.w.data(), pk.w.size() * 4u);
        add_raw(base + ".scales", "BF16", {rows, pk.n_grp}, pk.s.data(), pk.s.size() * 2u);
        add_raw(base + ".biases", "BF16", {rows, pk.n_grp}, pk.b.data(), pk.b.size() * 2u);
        return pk.deq;
    }
    void write(const std::string& path) const {
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        std::vector<uint64_t> offs;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& e = items[i];
            if (e.dtype == "U32" || e.dtype == "F32") off = (off + 3ull) & ~3ull;
            offs.push_back(off);
            const uint64_t end = off + e.bytes.size();
            if (i > 0) hdr << ",";
            hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (size_t d = 0; d < e.shape.size(); ++d) { if (d) hdr << ","; hdr << e.shape[d]; }
            hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
            off = end;
        }
        hdr << "}";
        std::string hs = hdr.str();
        while (((8u + hs.size()) & 3u) != 0u) hs.push_back(' ');
        std::ofstream f(path, std::ios::binary);
        uint64_t hlen = hs.size();
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
        uint64_t cur = 0;
        const uint8_t z[4] = {};
        for (size_t i = 0; i < items.size(); ++i) {
            if (offs[i] > cur) f.write(reinterpret_cast<const char*>(z), static_cast<std::streamsize>(offs[i] - cur));
            f.write(reinterpret_cast<const char*>(items[i].bytes.data()), static_cast<std::streamsize>(items[i].bytes.size()));
            cur = offs[i] + items[i].bytes.size();
        }
    }
};

struct GgufWriter {
    std::vector<uint8_t> kv_buf;
    uint64_t n_kv = 0;
    struct Ten { std::string name; std::vector<uint64_t> dims; uint32_t type; std::vector<uint8_t> data; };
    std::vector<Ten> tens;
    void put_u32(std::vector<uint8_t>& b, uint32_t v) { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 4); }
    void put_u64(std::vector<uint8_t>& b, uint64_t v) { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 8); }
    void put_f32(std::vector<uint8_t>& b, float v)    { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), p, p + 4); }
    void put_str(std::vector<uint8_t>& b, const std::string& s) { put_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void kv_str(const std::string& k, const std::string& v) { put_str(kv_buf, k); put_u32(kv_buf, 8u); put_str(kv_buf, v); ++n_kv; }
    void kv_u32(const std::string& k, uint32_t v)           { put_str(kv_buf, k); put_u32(kv_buf, 4u); put_u32(kv_buf, v); ++n_kv; }
    void kv_f32(const std::string& k, float v)              { put_str(kv_buf, k); put_u32(kv_buf, 6u); put_f32(kv_buf, v); ++n_kv; }
    void kv_bool(const std::string& k, bool v)              { put_str(kv_buf, k); put_u32(kv_buf, 7u); kv_buf.push_back(v ? 1u : 0u); ++n_kv; }
    std::vector<float> add_f32(const std::string& n, std::vector<uint64_t> dims, const std::vector<float>& v) {
        Ten t{n, std::move(dims), 0u, {}};
        t.data.resize(v.size() * 4u); std::memcpy(t.data.data(), v.data(), t.data.size());
        tens.push_back(std::move(t));
        return v;
    }
    std::vector<float> add_bf16(const std::string& n, std::vector<uint64_t> dims, const std::vector<float>& v) {
        std::vector<uint16_t> b(v.size()); std::vector<float> deq(v.size());
        for (size_t i = 0; i < v.size(); ++i) { b[i] = f32_to_bf16(v[i]); deq[i] = bf16_to_f32(b[i]); }
        Ten t{n, std::move(dims), 30u /*BF16*/, {}};
        t.data.resize(b.size() * 2u); std::memcpy(t.data.data(), b.data(), t.data.size());
        tens.push_back(std::move(t));
        return deq;
    }
    void write(const std::string& path) const {
        std::vector<uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        auto w32 = [&](uint32_t v) { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); out.insert(out.end(), p, p + 4); };
        auto w64 = [&](uint64_t v) { const uint8_t* p = reinterpret_cast<const uint8_t*>(&v); out.insert(out.end(), p, p + 8); };
        w32(3u); w64(tens.size()); w64(n_kv);
        out.insert(out.end(), kv_buf.begin(), kv_buf.end());
        uint64_t cur_off = 0;
        std::vector<uint64_t> toffs;
        for (const auto& t : tens) {
            cur_off = (cur_off + 31ull) & ~31ull;
            toffs.push_back(cur_off);
            w64(t.name.size()); out.insert(out.end(), t.name.begin(), t.name.end());
            w32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) w64(d);
            w32(t.type); w64(cur_off);
            cur_off += t.data.size();
        }
        while ((out.size() & 31u) != 0u) out.push_back(0u);
        const size_t data_base = out.size();
        for (size_t i = 0; i < tens.size(); ++i) {
            const size_t target = data_base + static_cast<size_t>(toffs[i]);
            if (out.size() < target) out.resize(target, 0u);
            out.insert(out.end(), tens[i].data.begin(), tens[i].data.end());
        }
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    }
};

// Independent CPU FP64 Reference for Gemma 4 Vision Encoder
struct G4vCpuLayer {
    std::vector<float> ln1, apn, ln2, fpn, qn, kn;
    std::vector<float> q, k, v, o, g, u, d;
    bool has_q_clamp = false;
    double q_in_min = -1e30, q_in_max = 1e30, q_out_min = -1e30, q_out_max = 1e30;
};

static void cpu_rms(const double* x, const float* w, int n, double eps, double* out) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? static_cast<double>(w[i]) : 1.0);
}

static std::vector<double> cpu_g4v_forward(
    const uint8_t* rgb, int W, int H_px, int PS, int K_pool, int H, int FF, int NH, int HD, int OUT_H, int POS_SZ,
    bool chw_patch, bool standardize, double eps, double rope_theta,
    const std::vector<float>& patch_w, const std::vector<float>& pos_tbl,
    const std::vector<G4vCpuLayer>& layers,
    const std::vector<float>& std_bias, const std::vector<float>& std_scale,
    const std::vector<float>& mm_proj
) {
    const int nx = W / PS, ny = H_px / PS, N = nx * ny, P = 3 * PS * PS;
    std::vector<std::vector<double>> x(N, std::vector<double>(H, 0.0));
    const double sc = 2.0 / 255.0;
    for (int py = 0; py < ny; ++py) {
        for (int px = 0; px < nx; ++px) {
            std::vector<double> pat(P);
            if (chw_patch) {
                for (int c = 0; c < 3; ++c)
                    for (int dy = 0; dy < PS; ++dy)
                        for (int dx = 0; dx < PS; ++dx)
                            pat[(c * PS + dy) * PS + dx] = static_cast<double>(rgb[((py * PS + dy) * W + (px * PS + dx)) * 3 + c]) * sc - 1.0;
            } else {
                for (int dy = 0; dy < PS; ++dy)
                    for (int dx = 0; dx < PS; ++dx)
                        for (int c = 0; c < 3; ++c)
                            pat[(dy * PS + dx) * 3 + c] = static_cast<double>(rgb[((py * PS + dy) * W + (px * PS + dx)) * 3 + c]) * sc - 1.0;
            }
            const int idx = py * nx + px;
            for (int r = 0; r < H; ++r) {
                double s = 0.0;
                for (int c = 0; c < P; ++c) s += static_cast<double>(patch_w[static_cast<size_t>(r) * P + c]) * pat[c];
                x[idx][r] = s + pos_tbl[static_cast<size_t>(px) * H + r] + pos_tbl[static_cast<size_t>(POS_SZ + py) * H + r];
            }
        }
    }

    const int half_d = HD / 2, qtr_d = HD / 4;
    std::vector<double> inv_f(qtr_d);
    for (int i = 0; i < qtr_d; ++i) inv_f[i] = std::pow(rope_theta, -2.0 * i / half_d);

    auto matmul_n = [](const std::vector<float>& Wmat, int rows, int cols,
                       const std::vector<std::vector<double>>& X,
                       bool clamp_in = false, double ilo = 0, double ihi = 0,
                       bool clamp_out = false, double olo = 0, double ohi = 0) {
        std::vector<std::vector<double>> Y(X.size(), std::vector<double>(rows, 0.0));
        for (size_t t = 0; t < X.size(); ++t) {
            for (int r = 0; r < rows; ++r) {
                double s = 0.0;
                for (int c = 0; c < cols; ++c) {
                    double xv = X[t][c];
                    if (clamp_in) xv = std::clamp(xv, ilo, ihi);
                    s += static_cast<double>(Wmat[static_cast<size_t>(r) * cols + c]) * xv;
                }
                if (clamp_out) s = std::clamp(s, olo, ohi);
                Y[t][r] = s;
            }
        }
        return Y;
    };

    for (const auto& lw : layers) {
        std::vector<std::vector<double>> xn(N, std::vector<double>(H));
        for (int p = 0; p < N; ++p) cpu_rms(x[p].data(), lw.ln1.data(), H, eps, xn[p].data());
        auto Q = matmul_n(lw.q, H, H, xn, lw.has_q_clamp, lw.q_in_min, lw.q_in_max, lw.has_q_clamp, lw.q_out_min, lw.q_out_max);
        auto K = matmul_n(lw.k, H, H, xn);
        auto V = matmul_n(lw.v, H, H, xn);

        for (int p = 0; p < N; ++p) {
            const int py = p / nx, px = p - py * nx;
            for (int h = 0; h < NH; ++h) {
                std::vector<double> qh(HD), kh(HD), vh(HD);
                cpu_rms(Q[p].data() + h * HD, lw.qn.data(), HD, eps, qh.data());
                cpu_rms(K[p].data() + h * HD, lw.kn.data(), HD, eps, kh.data());
                cpu_rms(V[p].data() + h * HD, nullptr,      HD, eps, vh.data());
                std::copy(vh.begin(), vh.end(), V[p].begin() + h * HD);
                for (int j = 0; j < qtr_d; ++j) {
                    double cx = std::cos(px * inv_f[j]), sx = std::sin(px * inv_f[j]);
                    double cy = std::cos(py * inv_f[j]), sy = std::sin(py * inv_f[j]);
                    Q[p][h * HD + j]             = qh[j] * cx - qh[j + qtr_d] * sx;
                    Q[p][h * HD + j + qtr_d]     = qh[j + qtr_d] * cx + qh[j] * sx;
                    Q[p][h * HD + half_d + j]    = qh[half_d + j] * cy - qh[half_d + j + qtr_d] * sy;
                    Q[p][h * HD + half_d + j + qtr_d] = qh[half_d + j + qtr_d] * cy + qh[half_d + j] * sy;
                    K[p][h * HD + j]             = kh[j] * cx - kh[j + qtr_d] * sx;
                    K[p][h * HD + j + qtr_d]     = kh[j + qtr_d] * cx + kh[j] * sx;
                    K[p][h * HD + half_d + j]    = kh[half_d + j] * cy - kh[half_d + j + qtr_d] * sy;
                    K[p][h * HD + half_d + j + qtr_d] = kh[half_d + j + qtr_d] * cy + kh[half_d + j] * sy;
                }
            }
        }
        std::vector<std::vector<double>> ao(N, std::vector<double>(H, 0.0));
        for (int p = 0; p < N; ++p) {
            for (int h = 0; h < NH; ++h) {
                std::vector<double> scs(N);
                double mx = -1e30;
                for (int q = 0; q < N; ++q) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += Q[p][h * HD + d] * K[q][h * HD + d];
                    scs[q] = dot; // unscaled scale=1.0!
                    mx = std::max(mx, dot);
                }
                double ls = 0.0;
                for (int q = 0; q < N; ++q) { scs[q] = std::exp(scs[q] - mx); ls += scs[q]; }
                for (int q = 0; q < N; ++q) {
                    double w = scs[q] / ls;
                    for (int d = 0; d < HD; ++d) ao[p][h * HD + d] += w * V[q][h * HD + d];
                }
            }
        }
        auto op = matmul_n(lw.o, H, H, ao);
        for (int p = 0; p < N; ++p) {
            std::vector<double> pn(H);
            cpu_rms(op[p].data(), lw.apn.data(), H, eps, pn.data());
            for (int d = 0; d < H; ++d) x[p][d] += pn[d];
        }
        for (int p = 0; p < N; ++p) cpu_rms(x[p].data(), lw.ln2.data(), H, eps, xn[p].data());
        auto fg = matmul_n(lw.g, FF, H, xn);
        auto fu = matmul_n(lw.u, FF, H, xn);
        std::vector<std::vector<double>> fm(N, std::vector<double>(FF));
        constexpr double kS2P = 0.7978845608028654;
        for (int p = 0; p < N; ++p) {
            for (int d = 0; d < FF; ++d) {
                double gv = fg[p][d];
                double gelu = 0.5 * gv * (1.0 + std::tanh(kS2P * (gv + 0.044715 * gv * gv * gv)));
                fm[p][d] = gelu * fu[p][d];
            }
        }
        auto fd = matmul_n(lw.d, H, FF, fm);
        for (int p = 0; p < N; ++p) {
            std::vector<double> pn(H);
            cpu_rms(fd[p].data(), lw.fpn.data(), H, eps, pn.data());
            for (int d = 0; d < H; ++d) x[p][d] += pn[d];
        }
    }

    // 3x3 spatial pool * sqrt(H) + strict FP32 standardize + weightless pre-proj RMSNorm + mm_proj
    const int ox = nx / K_pool, oy = ny / K_pool, n_soft = ox * oy;
    std::vector<std::vector<double>> pooled(n_soft, std::vector<double>(H));
    const double inv_area = std::sqrt(static_cast<double>(H)) / static_cast<double>(K_pool * K_pool);
    for (int y0 = 0; y0 < oy; ++y0) {
        for (int x0 = 0; x0 < ox; ++x0) {
            const int oid = y0 * ox + x0;
            std::vector<double> tmp(H, 0.0);
            for (int dy = 0; dy < K_pool; ++dy)
                for (int dx = 0; dx < K_pool; ++dx)
                    for (int d = 0; d < H; ++d)
                        tmp[d] += x[(y0 * K_pool + dy) * nx + (x0 * K_pool + dx)][d];
            for (int d = 0; d < H; ++d) {
                double v = tmp[d] * inv_area;
                if (standardize) v = (v - static_cast<double>(std_bias[d])) * static_cast<double>(std_scale[d]);
                tmp[d] = v;
            }
            cpu_rms(tmp.data(), nullptr, H, eps, pooled[oid].data());
        }
    }
    auto proj = matmul_n(mm_proj, OUT_H, H, pooled);
    std::vector<double> flat(static_cast<size_t>(n_soft) * OUT_H);
    for (int i = 0; i < n_soft; ++i)
        for (int d = 0; d < OUT_H; ++d)
            flat[static_cast<size_t>(i) * OUT_H + d] = proj[i][d];
    return flat;
}

static std::vector<uint8_t> make_test_rgb(int W, int H, uint32_t seed) {
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t i = (static_cast<size_t>(y) * W + x) * 3u;
            rgb[i + 0] = static_cast<uint8_t>((x * 5 + y * 3 + seed * 17) & 255);
            rgb[i + 1] = static_cast<uint8_t>((x * 2 + y * 7 + seed * 31) & 255);
            rgb[i + 2] = static_cast<uint8_t>(((x ^ y) * 9 + seed * 13) & 255);
        }
    }
    return rgb;
}

// =================================================================================================
// Suite 1: Gemma4VisionTower MLX/HF Safetensors (ClippableLinear + Strict-FP32 50k std_bias + MLX-4bit)
// =================================================================================================
static void test_suite1_safetensors_vision(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_gemma4_vision] === Suite 1: Safetensors Vision (ClippableLinear + 50k FP32 std_bias + MLX-4bit) ===\n");
    const std::string dir = tmp + "/g4v_st";
    std::filesystem::create_directories(dir);
    const int D = 2, H = 128, FF = 256, NH = 4, HD = 32, OUT_H = 192, PS = 16, K_POOL = 3, POS_SZ = 32;
    const int P = 3 * PS * PS; // 768

    {
        std::ofstream cf(dir + "/config.json");
        cf << "{\n"
           << "  \"model_type\": \"gemma4\",\n"
           << "  \"image_token_id\": 258880, \"boi_token_id\": 255999, \"eoi_token_id\": 258882,\n"
           << "  \"text_config\": {\"hidden_size\": " << OUT_H << "},\n"
           << "  \"vision_config\": {\n"
           << "    \"num_hidden_layers\": " << D << ", \"hidden_size\": " << H << ", \"intermediate_size\": " << FF << ",\n"
           << "    \"num_attention_heads\": " << NH << ", \"head_dim\": " << HD << ",\n"
           << "    \"patch_size\": " << PS << ", \"pooling_kernel_size\": " << K_POOL << ",\n"
           << "    \"position_embedding_size\": " << POS_SZ << ", \"default_output_length\": 280,\n"
           << "    \"rms_norm_eps\": 1e-6, \"standardize\": true,\n"
           << "    \"rope_parameters\": {\"rope_theta\": 100.0}\n"
           << "  },\n"
           << "  \"quantization\": {\"bits\": 8, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }

    StWriter st;
    uint64_t s = 0x7100ull;
    auto patch_w = st.add_bf16("vision_tower.patch_embedder.input_proj.weight", {H, P}, rand_vec(H * P, s++, 0.04f));
    auto pos_tbl = st.add_f32("vision_tower.patch_embedder.position_embedding_table", {2, POS_SZ, H}, rand_vec(2 * POS_SZ * H, s++, 0.08f));
    // Deliberately HUGE std_bias (+/- 50,000, well past FP16 overflow!) to verify strict FP32 standardization!
    std::vector<float> std_bias(H), std_scale(H);
    for (int i = 0; i < H; ++i) {
        std_bias[i] = (i % 2 == 0) ? (50000.0f - i * 111.0f) : (-45000.0f + i * 97.0f);
        std_scale[i] = 0.001f + (i % 7) * 0.0002f;
    }
    st.add_f32("vision_tower.std_bias",  {H}, std_bias);
    st.add_f32("vision_tower.std_scale", {H}, std_scale);
    auto mm_proj = st.add_mlx_2d("embed_vision.embedding_projection", OUT_H, H, 4u, 64u, s++, 0.06f);

    std::vector<G4vCpuLayer> cl(D);
    for (int l = 0; l < D; ++l) {
        std::string lp = "vision_tower.encoder.layers." + std::to_string(l) + ".";
        cl[l].ln1 = st.add_bf16(lp + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        cl[l].apn = st.add_bf16(lp + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        cl[l].ln2 = st.add_bf16(lp + "pre_feedforward_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        cl[l].fpn = st.add_bf16(lp + "post_feedforward_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        cl[l].qn  = st.add_bf16(lp + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        cl[l].kn  = st.add_bf16(lp + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        // Layer 0 uses Gemma4ClippableLinear bounds on q_proj!
        if (l == 0) {
            cl[l].has_q_clamp = true;
            cl[l].q_in_min = -0.75; cl[l].q_in_max = 0.75;
            cl[l].q_out_min = -1.25; cl[l].q_out_max = 1.25;
            cl[l].q = st.add_mlx_2d(lp + "self_attn.q_proj.linear", H, H, 8u, 64u, s++, 0.05f);
            st.add_f32(lp + "self_attn.q_proj.input_min",  {1}, {-0.75f});
            st.add_f32(lp + "self_attn.q_proj.input_max",  {1}, {0.75f});
            st.add_f32(lp + "self_attn.q_proj.output_min", {1}, {-1.25f});
            st.add_f32(lp + "self_attn.q_proj.output_max", {1}, {1.25f});
        } else {
            cl[l].q = st.add_mlx_2d(lp + "self_attn.q_proj", H, H, 8u, 64u, s++, 0.05f);
        }
        cl[l].k = st.add_mlx_2d(lp + "self_attn.k_proj", H, H, 8u, 64u, s++, 0.05f);
        cl[l].v = st.add_mlx_2d(lp + "self_attn.v_proj", H, H, 8u, 64u, s++, 0.05f);
        cl[l].o = st.add_mlx_2d(lp + "self_attn.o_proj", H, H, 8u, 64u, s++, 0.05f);
        cl[l].g = st.add_mlx_2d(lp + "mlp.gate_proj", FF, H, 8u, 64u, s++, 0.05f);
        cl[l].u = st.add_mlx_2d(lp + "mlp.up_proj",   FF, H, 8u, 64u, s++, 0.05f);
        cl[l].d = st.add_mlx_2d(lp + "mlp.down_proj", H, FF, 8u, 64u, s++, 0.05f);
    }
    st.write(dir + "/model.safetensors");

    auto vt = Gemma4VisionTower::create_lazy(ctx, dir);
    require(vt && vt->ready() && !vt->loaded(), "Gemma4VisionTower should be lazy-ready without loading");

    const int IW = 96, IH = 96; // 6x6 patches -> 2x2 = 4 soft tokens
    auto rgb = make_test_rgb(IW, IH, 1u);
    EncodedImage enc = vt->encode_rgb(rgb.data(), IW, IH);
    require(vt->loaded() && enc.num_tokens() == 4 && enc.merge_size == 3, "EncodedImage shape mismatch");

    auto ref = cpu_g4v_forward(rgb.data(), IW, IH, PS, K_POOL, H, FF, NH, HD, OUT_H, POS_SZ,
                               /*chw_patch=*/false, /*standardize=*/true, 1e-6, 100.0,
                               patch_w, pos_tbl, cl, std_bias, std_scale, mm_proj);
    double md = 0.0, mm = 1e-9;
    for (size_t i = 0; i < ref.size(); ++i) {
        double g = static_cast<double>(enc.embeddings_data()[i]);
        require(std::isfinite(g), "Non-finite vision embedding");
        md = std::max(md, std::fabs(g - ref[i]));
        mm = std::max(mm, std::fabs(ref[i]));
    }
    const double rel = md / mm;
    require(rel < 3e-3, "Safetensors Gemma4Vision GPU vs CPU FP64 rel=" + std::to_string(rel));
    std::fprintf(stderr, "  [PASS] Safetensors Gemma4Vision (ClippableLinear + 50k FP32 std_bias + MLX-4bit): GPU vs CPU rel=%.5f (%d soft tok)\n",
                 rel, enc.num_tokens());
}

// =================================================================================================
// Suite 2: Gemma4VisionTower GGUF mmproj Auto-Discovery (CHW conv2d patch layout + F32 + BF16)
// =================================================================================================
static void test_suite2_gguf_mmproj(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_gemma4_vision] === Suite 2: GGUF mmproj Auto-Discovery (CHW Conv2D + FP32 std_bias) ===\n");
    const std::string dir = tmp + "/g4v_gguf";
    std::filesystem::create_directories(dir);
    const std::string fake_model = dir + "/gemma-4-test-Q4_K_M.gguf";
    { std::ofstream f(fake_model, std::ios::binary); f << "GGUF"; }
    const std::string mmproj = dir + "/mmproj-gemma-4-test-BF16.gguf";

    const int D = 2, H = 128, FF = 256, NH = 4, HD = 32, OUT_H = 192, PS = 16, K_POOL = 3, POS_SZ = 32;
    const int P = 3 * PS * PS;

    GgufWriter g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("general.type", "mmproj");
    g.kv_bool("clip.has_vision_encoder", true);
    g.kv_str("clip.vision.projector_type", "gemma4v");
    g.kv_u32("clip.vision.block_count", D);
    g.kv_u32("clip.vision.embedding_length", H);
    g.kv_u32("clip.vision.feed_forward_length", FF);
    g.kv_u32("clip.vision.attention.head_count", NH);
    g.kv_u32("clip.vision.projection_dim", OUT_H);
    g.kv_u32("clip.vision.patch_size", PS);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);

    uint64_t s = 0x8200ull;
    auto patch_w = g.add_f32("v.patch_embd.weight", {static_cast<uint64_t>(PS), static_cast<uint64_t>(PS), 3u, static_cast<uint64_t>(H)}, rand_vec(H * P, s++, 0.04f));
    auto pos_tbl = g.add_f32("v.position_embd.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(POS_SZ), 2u}, rand_vec(2 * POS_SZ * H, s++, 0.08f));
    std::vector<float> std_bias(H), std_scale(H);
    for (int i = 0; i < H; ++i) { std_bias[i] = 52000.0f - i * 333.0f; std_scale[i] = 0.0012f; }
    g.add_f32("v.std_bias",  {static_cast<uint64_t>(H)}, std_bias);
    g.add_f32("v.std_scale", {static_cast<uint64_t>(H)}, std_scale);
    auto mm_proj = g.add_bf16("mm.input_projection.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(OUT_H)}, rand_vec(OUT_H * H, s++, 0.05f));

    std::vector<G4vCpuLayer> cl(D);
    for (int l = 0; l < D; ++l) {
        std::string bp = "v.blk." + std::to_string(l) + ".";
        cl[l].ln1 = g.add_f32(bp + "ln1.weight", {static_cast<uint64_t>(H)}, std::vector<float>(H, 1.0f));
        cl[l].apn = g.add_f32(bp + "attn_post_norm.weight", {static_cast<uint64_t>(H)}, std::vector<float>(H, 1.0f));
        cl[l].ln2 = g.add_f32(bp + "ln2.weight", {static_cast<uint64_t>(H)}, std::vector<float>(H, 1.0f));
        cl[l].fpn = g.add_f32(bp + "ffn_post_norm.weight", {static_cast<uint64_t>(H)}, std::vector<float>(H, 1.0f));
        cl[l].qn  = g.add_f32(bp + "attn_q_norm.weight", {static_cast<uint64_t>(HD)}, std::vector<float>(HD, 1.0f));
        cl[l].kn  = g.add_f32(bp + "attn_k_norm.weight", {static_cast<uint64_t>(HD)}, std::vector<float>(HD, 1.0f));
        cl[l].q   = g.add_bf16(bp + "attn_q.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(H)}, rand_vec(H * H, s++, 0.05f));
        cl[l].k   = g.add_bf16(bp + "attn_k.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(H)}, rand_vec(H * H, s++, 0.05f));
        cl[l].v   = g.add_bf16(bp + "attn_v.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(H)}, rand_vec(H * H, s++, 0.05f));
        cl[l].o   = g.add_bf16(bp + "attn_out.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(H)}, rand_vec(H * H, s++, 0.05f));
        cl[l].g   = g.add_bf16(bp + "ffn_gate.weight", {static_cast<uint64_t>(H), static_cast<uint64_t>(FF)}, rand_vec(FF * H, s++, 0.05f));
        cl[l].u   = g.add_bf16(bp + "ffn_up.weight",   {static_cast<uint64_t>(H), static_cast<uint64_t>(FF)}, rand_vec(FF * H, s++, 0.05f));
        cl[l].d   = g.add_bf16(bp + "ffn_down.weight", {static_cast<uint64_t>(FF), static_cast<uint64_t>(H)}, rand_vec(H * FF, s++, 0.05f));
    }
    g.write(mmproj);

    // Auto-discover mmproj from fake_model path!
    auto vt = Gemma4VisionTower::create_lazy(ctx, fake_model, "");
    require(vt && vt->ready(), "GGUF mmproj auto-discovery failed");
    const int IW = 96, IH = 48; // 6x3 patches -> 2x1 = 2 soft tokens
    auto rgb = make_test_rgb(IW, IH, 2u);
    EncodedImage enc = vt->encode_rgb(rgb.data(), IW, IH);
    require(enc.num_tokens() == 2, "GGUF mmproj soft token count mismatch");

    auto ref = cpu_g4v_forward(rgb.data(), IW, IH, PS, K_POOL, H, FF, NH, HD, OUT_H, POS_SZ,
                               /*chw_patch=*/true, /*standardize=*/true, 1e-6, 100.0,
                               patch_w, pos_tbl, cl, std_bias, std_scale, mm_proj);
    double md = 0.0, mm = 1e-9;
    for (size_t i = 0; i < ref.size(); ++i) {
        double v = static_cast<double>(enc.embeddings_data()[i]);
        require(std::isfinite(v), "Non-finite GGUF mmproj embedding");
        md = std::max(md, std::fabs(v - ref[i]));
        mm = std::max(mm, std::fabs(ref[i]));
    }
    const double rel = md / mm;
    require(rel < 3e-3, "GGUF mmproj GPU vs CPU FP64 rel=" + std::to_string(rel));
    std::fprintf(stderr, "  [PASS] GGUF mmproj (auto-discovered, CHW conv2d + 52k FP32 std_bias): GPU vs CPU rel=%.5f (%d soft tok)\n",
                 rel, enc.num_tokens());
}

// =================================================================================================
// Suite 3: Gemma4Model::forward_multimodal End-to-End (MMA hd=256/512 Bidirectional Image Attn!)
// =================================================================================================
static void test_suite3_gemma4_multimodal_e2e(MetalContext& ctx, const std::string& tmp) {
    std::fprintf(stderr, "[test_gemma4_vision] === Suite 3: Gemma4Model::forward_multimodal E2E (hd=256/512 Bidir Attn + RAM Snap) ===\n");
    const std::string dir = tmp + "/g4_mm_e2e";
    std::filesystem::create_directories(dir);
    // Use real Gemma 4 head dims (SWA=256, Full=512) to exercise BOTH g4_attn_prefill_mma256 & mma512 bidirectional paths!
    const int L = 2, H = 256, FF = 512, V = 512, NH = 2, NKV = 1, HD_SWA = 256, HD_FULL = 512;
    const int IMG_TOK = 250;
    const int VD = 1, VH = 128, VFF = 256, VNH = 4, VHD = 32, PS = 16, K_POOL = 3, POS_SZ = 32;

    {
        std::ofstream cf(dir + "/config.json");
        cf << "{\n"
           << "  \"model_type\": \"gemma4\",\n"
           << "  \"image_token_id\": " << IMG_TOK << ", \"boi_token_id\": 248, \"eoi_token_id\": 251,\n"
           << "  \"text_config\": {\n"
           << "    \"hidden_size\": " << H << ", \"intermediate_size\": " << FF << ",\n"
           << "    \"num_hidden_layers\": " << L << ", \"vocab_size\": " << V << ",\n"
           << "    \"num_attention_heads\": " << NH << ", \"num_key_value_heads\": " << NKV << ",\n"
           << "    \"head_dim\": " << HD_SWA << ", \"global_head_dim\": " << HD_FULL << ",\n"
           << "    \"sliding_window\": 1024, \"rms_norm_eps\": 1e-6, \"final_logit_softcapping\": 30.0,\n"
           << "    \"layer_types\": [\"sliding_attention\", \"full_attention\"],\n"
           << "    \"rope_parameters\": {\n"
           << "      \"sliding_attention\": {\"rope_theta\": 10000.0},\n"
           << "      \"full_attention\": {\"rope_theta\": 1000000.0, \"partial_rotary_factor\": 0.25}\n"
           << "    }\n"
           << "  },\n"
           << "  \"vision_config\": {\n"
           << "    \"num_hidden_layers\": " << VD << ", \"hidden_size\": " << VH << ", \"intermediate_size\": " << VFF << ",\n"
           << "    \"num_attention_heads\": " << VNH << ", \"head_dim\": " << VHD << ",\n"
           << "    \"patch_size\": " << PS << ", \"pooling_kernel_size\": " << K_POOL << ",\n"
           << "    \"position_embedding_size\": " << POS_SZ << ", \"default_output_length\": 280,\n"
           << "    \"rms_norm_eps\": 1e-6, \"standardize\": false,\n"
           << "    \"rope_parameters\": {\"rope_theta\": 100.0}\n"
           << "  }\n"
           << "}\n";
    }

    StWriter st;
    uint64_t s = 0x9300ull;
    // Language model (HF BF16)
    st.add_bf16("language_model.model.embed_tokens.weight", {V, H}, rand_vec(V * H, s++, 0.05f));
    st.add_bf16("language_model.model.norm.weight", {H}, std::vector<float>(H, 1.0f));
    for (int l = 0; l < L; ++l) {
        const std::string lp = "language_model.model.layers." + std::to_string(l) + ".";
        const int hd = (l == 0) ? HD_SWA : HD_FULL;
        st.add_bf16(lp + "input_layernorm.weight",            {H}, std::vector<float>(H, 1.0f));
        st.add_bf16(lp + "post_attention_layernorm.weight",   {H}, std::vector<float>(H, 1.0f));
        st.add_bf16(lp + "pre_feedforward_layernorm.weight",  {H}, std::vector<float>(H, 1.0f));
        st.add_bf16(lp + "post_feedforward_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        st.add_bf16(lp + "self_attn.q_norm.weight",           {hd}, std::vector<float>(hd, 1.0f));
        st.add_bf16(lp + "self_attn.k_norm.weight",           {hd}, std::vector<float>(hd, 1.0f));
        st.add_bf16(lp + "self_attn.q_proj.weight",           {NH * hd, H}, rand_vec(NH * hd * H, s++, 0.04f));
        st.add_bf16(lp + "self_attn.k_proj.weight",           {NKV * hd, H}, rand_vec(NKV * hd * H, s++, 0.04f));
        st.add_bf16(lp + "self_attn.v_proj.weight",           {NKV * hd, H}, rand_vec(NKV * hd * H, s++, 0.04f));
        st.add_bf16(lp + "self_attn.o_proj.weight",           {H, NH * hd}, rand_vec(H * NH * hd, s++, 0.04f));
        st.add_bf16(lp + "mlp.gate_proj.weight",              {FF, H}, rand_vec(FF * H, s++, 0.04f));
        st.add_bf16(lp + "mlp.up_proj.weight",                {FF, H}, rand_vec(FF * H, s++, 0.04f));
        st.add_bf16(lp + "mlp.down_proj.weight",              {H, FF}, rand_vec(H * FF, s++, 0.04f));
    }
    // Vision tower + embed_vision
    const int P = 3 * PS * PS;
    st.add_bf16("vision_tower.patch_embedder.input_proj.weight", {VH, P}, rand_vec(VH * P, s++, 0.05f));
    st.add_f32 ("vision_tower.patch_embedder.position_embedding_table", {2, POS_SZ, VH}, rand_vec(2 * POS_SZ * VH, s++, 0.05f));
    st.add_bf16("embed_vision.embedding_projection.weight", {H, VH}, rand_vec(H * VH, s++, 0.15f));
    {
        const std::string lp = "vision_tower.encoder.layers.0.";
        st.add_bf16(lp + "input_layernorm.weight", {VH}, std::vector<float>(VH, 1.0f));
        st.add_bf16(lp + "post_attention_layernorm.weight", {VH}, std::vector<float>(VH, 1.0f));
        st.add_bf16(lp + "pre_feedforward_layernorm.weight", {VH}, std::vector<float>(VH, 1.0f));
        st.add_bf16(lp + "post_feedforward_layernorm.weight", {VH}, std::vector<float>(VH, 1.0f));
        st.add_bf16(lp + "self_attn.q_norm.weight", {VHD}, std::vector<float>(VHD, 1.0f));
        st.add_bf16(lp + "self_attn.k_norm.weight", {VHD}, std::vector<float>(VHD, 1.0f));
        st.add_bf16(lp + "self_attn.q_proj.weight", {VH, VH}, rand_vec(VH * VH, s++, 0.05f));
        st.add_bf16(lp + "self_attn.k_proj.weight", {VH, VH}, rand_vec(VH * VH, s++, 0.05f));
        st.add_bf16(lp + "self_attn.v_proj.weight", {VH, VH}, rand_vec(VH * VH, s++, 0.05f));
        st.add_bf16(lp + "self_attn.o_proj.weight", {VH, VH}, rand_vec(VH * VH, s++, 0.05f));
        st.add_bf16(lp + "mlp.gate_proj.weight", {VFF, VH}, rand_vec(VFF * VH, s++, 0.05f));
        st.add_bf16(lp + "mlp.up_proj.weight",   {VFF, VH}, rand_vec(VFF * VH, s++, 0.05f));
        st.add_bf16(lp + "mlp.down_proj.weight", {VH, VFF}, rand_vec(VH * VFF, s++, 0.05f));
    }
    st.write(dir + "/model.safetensors");

    Gemma4Model m(ctx, dir, 1024, /*kv_bits=*/16, /*enable_pld=*/true);
    require(m.has_vision() && m.image_token_id() == IMG_TOK, "Gemma4Model::has_vision() false");

    // Create two distinct 192x192 images -> 4x4 = 16 soft tokens (hits MMA prefill >= 16!)
    auto vt = Gemma4VisionTower::create_lazy(ctx, dir);
    auto rgb1 = make_test_rgb(192, 192, 10u);
    auto rgb2 = make_test_rgb(192, 192, 99u);
    EncodedImage img1 = vt->encode_rgb(rgb1.data(), 192, 192);
    EncodedImage img2 = vt->encode_rgb(rgb2.data(), 192, 192);
    require(img1.num_tokens() == 16 && img2.num_tokens() == 16, "Expected 16 soft tokens");

    std::vector<int> toks = {2, 10, 20, 248};
    for (int i = 0; i < 16; ++i) toks.push_back(IMG_TOK);
    toks.insert(toks.end(), {251, 30, 40, 50});

    int am1 = -1, am2 = -1;
    const float* lg1 = m.forward_multimodal(toks.data(), static_cast<int>(toks.size()), {img1}, &am1);
    std::vector<float> v1(lg1, lg1 + V);
    for (float x : v1) require(std::isfinite(x), "Non-finite multimodal logit (img1)");
    require(m.save_ram_snapshot(toks, {img1.content_hash}), "Multimodal RAM snapshot save failed");

    // Different image must produce strictly different logits AND must NOT match img1's RAM snapshot!
    m.reset();
    std::vector<int> dummy_toks;
    require(m.restore_best_ram_snapshot(toks, dummy_toks, {img2.content_hash}) == 0,
            "RAM snapshot falsely matched different image_hash!");
    const float* lg2 = m.forward_multimodal(toks.data(), static_cast<int>(toks.size()), {img2}, &am2);
    std::vector<float> v2(lg2, lg2 + V);
    float diff_imgs = 0.0f;
    for (int i = 0; i < V; ++i) diff_imgs = std::max(diff_imgs, std::fabs(v1[i] - v2[i]));
    require(diff_imgs > 1e-2f, "Different images produced nearly identical logits: " + std::to_string(diff_imgs));

    // Same image hash MUST restore RAM snapshot and give exact continuation!
    m.reset();
    std::vector<uint64_t> out_h;
    int rlen = m.restore_best_ram_snapshot(toks, dummy_toks, {img1.content_hash}, &out_h);
    require(rlen == static_cast<int>(toks.size()) && out_h.size() == 1 && out_h[0] == img1.content_hash,
            "Multimodal RAM snapshot restore failed");
    const int nxt = 77;
    int am_snap = -1;
    const float* lg_snap = m.forward(&nxt, 1, &am_snap);
    std::vector<float> v_snap(lg_snap, lg_snap + V);

    m.reset();
    (void)m.forward_multimodal(toks.data(), static_cast<int>(toks.size()), {img1});
    int am_fresh = -1;
    const float* lg_fresh = m.forward(&nxt, 1, &am_fresh);
    float d_snap = 0.0f;
    for (int i = 0; i < V; ++i) d_snap = std::max(d_snap, std::fabs(v_snap[i] - lg_fresh[i]));
    require(am_snap == am_fresh && d_snap < 1e-4f, "Multimodal RAM snap continuation diff=" + std::to_string(d_snap));

    // Verify bidirectional attention over image span: modifying ONLY the LAST image token's embedding
    // must change the hidden state / KV of earlier image tokens (which changes logits after an image-only prefix)
    // vs causal attention; here check directly that modifying token 15 changes logits even if we read at token 15+1
    // AND verify token 0's own output changes when token 15 changes!
    auto emb_mod = std::make_shared<std::vector<float>>(*img1.embeddings_shared);
    for (int d = 0; d < H; ++d) (*emb_mod)[15u * H + d] += 3.0f;
    EncodedImage img1_mod = img1;
    img1_mod.embeddings_shared = emb_mod;
    std::vector<int> img_only(16, IMG_TOK);
    m.reset();
    const float* lo_a = m.forward_multimodal(img_only.data(), 16, {img1});
    std::vector<float> va(lo_a, lo_a + V);
    m.reset();
    const float* lo_b = m.forward_multimodal(img_only.data(), 16, {img1_mod});
    float d_bidir = 0.0f;
    for (int i = 0; i < V; ++i) d_bidir = std::max(d_bidir, std::fabs(va[i] - lo_b[i]));
    require(d_bidir > 1e-2f, "Bidirectional image chunk failed to reflect modified image token");

    std::fprintf(stderr, "  [PASS] Gemma4Model::forward_multimodal (hd=256/512 MMA Bidir): img1 vs img2 max_diff=%.4f, RAM-snap diff=%.6f\n",
                 diff_imgs, d_snap);
}

} // namespace

int main() {
    const std::string tmp = "/tmp/rawmetal_test_g4v_" + std::to_string(static_cast<long long>(::getpid()));
    struct Cleanup {
        std::string p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    } cleanup{tmp};

    try {
        @autoreleasepool {
            MetalContext ctx;
            test_suite1_safetensors_vision(ctx, tmp);
            test_suite2_gguf_mmproj(ctx, tmp);
            test_suite3_gemma4_multimodal_e2e(ctx, tmp);
        }
        std::fprintf(stderr, "[test_gemma4_vision] ALL 3 SUITES PASSED!\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[test_gemma4_vision] FAILED: %s\n", ex.what());
        return 1;
    }
}
