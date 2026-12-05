// Wave 1 CPU Regression, Exact Losslessness & Statistical Proof Suite
// Built directly to /tmp/test_wave1_cpu (zero external test dependencies).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "prefix_cache.hpp"
#include "sampler.hpp"
#include "suffix_cache.hpp"
#include "wide_dag.hpp"

using namespace mi;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg, ...)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                               \
            return false;                                                              \
        }                                                                              \
    } while (0)

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<float> probs_to_logits(const std::vector<double>& probs) {
    std::vector<float> lg(probs.size(), -1e9f);
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            lg[i] = static_cast<float>(std::log(probs[i]));
        }
    }
    return lg;
}

int sample_discrete(const std::vector<double>& probs, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double r = u01(rng);
    double acc = 0.0;
    int last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] <= 0.0) continue;
        last = static_cast<int>(i);
        acc += probs[i];
        if (r <= acc) return last;
    }
    return last;
}

DraftDist make_draft_dist(const std::vector<double>& q_probs, int sampled_id) {
    DraftDist d{};
    struct Item { int id; float p; };
    std::vector<Item> items;
    items.reserve(q_probs.size());
    for (size_t i = 0; i < q_probs.size(); ++i) {
        if (q_probs[i] > 0.0) {
            items.push_back(Item{static_cast<int>(i), static_cast<float>(q_probs[i])});
        }
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.p > b.p; });
    d.count = static_cast<uint32_t>(std::min<size_t>(items.size(), 256u));
    d.q_top1 = items.empty() ? 0.0f : items[0].p;
    d.sampled_id = static_cast<uint32_t>(std::max(0, sampled_id));
    d.sampled_q = (sampled_id >= 0 && static_cast<size_t>(sampled_id) < q_probs.size())
        ? static_cast<float>(q_probs[static_cast<size_t>(sampled_id)]) : 0.0f;
    d.alt_count = 0u;
    for (uint32_t i = 0; i < d.count; ++i) {
        d.cands[i] = LogitCand{items[i].p, static_cast<uint32_t>(items[i].id)};
        if (i > 0u && d.alt_count < 3u) {
            d.alt_id[d.alt_count++] = static_cast<uint32_t>(items[i].id);
        }
    }
    return d;
}

void compute_chi2_tv(const std::vector<uint64_t>& counts, const std::vector<double>& p,
                     uint64_t N, double& out_chi2, double& out_tv) {
    out_chi2 = 0.0;
    out_tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(N);
        out_tv += 0.5 * std::fabs(emp - p[i]);
        if (p[i] > 1e-12) {
            const double exp_c = p[i] * static_cast<double>(N);
            const double diff = static_cast<double>(counts[i]) - exp_c;
            out_chi2 += (diff * diff) / exp_c;
        }
    }
}

// Conservative upper critical value for Pearson chi-squared at alpha ~ 1e-5 (p-value < 1e-5 fails).
double chi2_crit_1e5(int df) {
    if (df <= 1) return 19.51;
    if (df == 2) return 23.03;
    if (df == 3) return 25.90;
    if (df == 4) return 28.47;
    if (df == 5) return 30.86;
    // Wilson-Hilferty approximation at z = 4.42 (alpha ~ 5e-6)
    const double d = static_cast<double>(df);
    const double h = 2.0 / (9.0 * d);
    const double t = 1.0 - h + 4.42 * std::sqrt(h);
    return d * t * t * t;
}

Sampler make_unit_temp_sampler(uint64_t seed) {
    SamplerConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k = 0;
    cfg.top_p = 1.0f;
    cfg.presence_penalty = 0.0f;
    cfg.repeat_penalty = 1.0f;
    cfg.seed = seed;
    return Sampler(cfg);
}

// Populate contiguous logits matrix [dag.n_nodes x V] from exact root target p0 and
// conditional child targets p1[parent_tok][next_tok] (and p2 for depth >= 2).
void fill_dag_logits(
    const WideDag& dag,
    int V,
    const std::vector<float>& lg0,
    const std::vector<std::vector<float>>& lg1_by_tok,
    const std::vector<float>& lg_deep,
    std::vector<float>& out_logits
) {
    out_logits.resize(static_cast<size_t>(dag.n_nodes) * static_cast<size_t>(V));
    for (uint32_t u = 0; u < dag.n_nodes; ++u) {
        const float* src = lg_deep.data();
        if (u == 0u) {
            src = lg0.data();
        } else if (dag.depth[u] == 1u) {
            const int tok = dag.token_id[u];
            if (tok >= 0 && tok < static_cast<int>(lg1_by_tok.size())) {
                src = lg1_by_tok[static_cast<size_t>(tok)].data();
            }
        }
        std::memcpy(out_logits.data() + static_cast<size_t>(u) * static_cast<size_t>(V),
                    src, static_cast<size_t>(V) * sizeof(float));
    }
}

// ============================================================================
// Test 1: CanOT2-BTV Exact Analytical Enumeration + 200k-Trial MC Chi-Squared
// ============================================================================
bool test_canot2_btv_exact_and_mc() {
    constexpr int V = 4;
    // Asymmetric target p vs flat/overlapping draft q (q_top1 = 0.41 < 0.45 -> CanOT-2 sweet spot)
    const std::vector<double> p0 = {0.12, 0.38, 0.40, 0.10};
    const std::vector<double> q0 = {0.41, 0.29, 0.18, 0.12};
    const std::vector<std::vector<double>> p1 = {
        {0.50, 0.20, 0.20, 0.10},
        {0.15, 0.45, 0.25, 0.15},
        {0.10, 0.25, 0.50, 0.15},
        {0.35, 0.30, 0.20, 0.15},
    };
    const std::vector<std::vector<double>> q1 = {
        {0.35, 0.30, 0.20, 0.15},
        {0.25, 0.35, 0.25, 0.15},
        {0.20, 0.25, 0.35, 0.20},
        {0.25, 0.25, 0.25, 0.25},
    };
    const std::vector<double> p_deep = {0.25, 0.25, 0.25, 0.25};

    // Part A: Exact analytical enumeration of CanOT-2 (both without and with deterministic sibling det_s)
    double max_exact_err_plain = 0.0;
    double max_exact_err_with_det = 0.0;
    double max_qis_err = 0.0;

    for (int mode_det = 0; mode_det < 2; ++mode_det) {
        const int det_tok = 3;
        const int* det_ptr = (mode_det == 1) ? &det_tok : nullptr;
        const int n_det = (mode_det == 1) ? 1 : 0;

        int p_ids[V] = {0, 1, 2, 3};
        DraftDist qd = make_draft_dist(q0, 0);
        CanOt2Marginal marg{};
        Sampler::solve_canot2_marginal(p_ids, p0.data(), V, qd, marg, det_ptr, n_det, 10);
        CHECK(marg.valid, "solve_canot2_marginal returned invalid (mode_det=%d)", mode_det);

        // Build normalized conditional draft q_c on S_comp using the exact FP32-stored qd.cands
        std::vector<double> qc(V, 0.0);
        double qc_sum = 0.0;
        for (uint32_t j = 0; j < qd.count; ++j) {
            const int v = static_cast<int>(qd.cands[j].id);
            if (mode_det == 1 && v == det_tok) continue;
            qc[static_cast<size_t>(v)] += static_cast<double>(qd.cands[j].val);
            qc_sum += static_cast<double>(qd.cands[j].val);
        }
        for (int v = 0; v < V; ++v) qc[static_cast<size_t>(v)] /= qc_sum;

        // Verify exact importance-selection marginal matches marg.q_is[v] AND exact emitted P_out(y) == p0(y)
        std::vector<double> q_is_exact(V, 0.0);
        std::vector<double> p_out_exact(V, 0.0);

        double rem_sum = 0.0;
        std::vector<double> rem(V, 0.0);
        for (int y = 0; y < V; ++y) {
            const double d = p0[y] - marg.lookup_q_is(y);
            if (d > 0.0) { rem[y] = d; rem_sum += d; }
        }

        double total_pair_prob = 0.0;
        for (int x1 = 0; x1 < V; ++x1) {
            if (qc[x1] <= 0.0) continue;
            const int i1 = marg.find_index(x1);
            CHECK(i1 >= 0, "Missing x1=%d in CanOt2Marginal", x1);
            for (int x2 = 0; x2 < V; ++x2) {
                if (x2 == x1 || qc[x2] <= 0.0) continue;
                const int i2 = marg.find_index(x2);
                CHECK(i2 >= 0, "Missing x2=%d in CanOt2Marginal", x2);
                const double p_pair = qc[x1] * (qc[x2] / (1.0 - qc[x1]));
                total_pair_prob += p_pair;

                const double w1 = marg.w[i1];
                const double w2 = marg.w[i2];
                const double sel1 = w1 / (w1 + w2);
                const double sel2 = w2 / (w1 + w2);
                q_is_exact[x1] += p_pair * sel1;
                q_is_exact[x2] += p_pair * sel2;

                // Branch star = x1
                const double acc1 = std::min(1.0, p0[x1] / marg.q_is[i1]);
                p_out_exact[x1] += p_pair * sel1 * acc1;
                const double rej1 = p_pair * sel1 * (1.0 - acc1);
                if (rem_sum > 0.0) {
                    for (int y = 0; y < V; ++y) p_out_exact[y] += rej1 * (rem[y] / rem_sum);
                }

                // Branch star = x2
                const double acc2 = std::min(1.0, p0[x2] / marg.q_is[i2]);
                p_out_exact[x2] += p_pair * sel2 * acc2;
                const double rej2 = p_pair * sel2 * (1.0 - acc2);
                if (rem_sum > 0.0) {
                    for (int y = 0; y < V; ++y) p_out_exact[y] += rej2 * (rem[y] / rem_sum);
                }
            }
        }
        CHECK(std::fabs(total_pair_prob - 1.0) < 1e-12, "WoR pair probs sum %.15f != 1", total_pair_prob);

        for (int v = 0; v < V; ++v) {
            max_qis_err = std::max(max_qis_err, std::fabs(q_is_exact[v] - marg.lookup_q_is(v)));
            const double err = std::fabs(p_out_exact[v] - p0[v]);
            if (mode_det == 0) max_exact_err_plain = std::max(max_exact_err_plain, err);
            else max_exact_err_with_det = std::max(max_exact_err_with_det, err);
        }
    }
    CHECK(max_qis_err < 1e-12, "CanOT-2 q_IS exact marginal mismatch: %.3e", max_qis_err);
    CHECK(max_exact_err_plain < 1e-12, "CanOT-2 exact losslessness mismatch (plain): %.3e", max_exact_err_plain);
    CHECK(max_exact_err_with_det < 1e-12, "CanOT-2 exact losslessness mismatch (with det): %.3e", max_exact_err_with_det);

    // Part B: 200,000-trial MC of direct prepare_canot2_proposals + verify_tree_node_canot2 (with det sibling)
    constexpr uint64_t N = 200000;
    const std::vector<float> lg0 = probs_to_logits(p0);
    std::vector<std::vector<float>> lg1(V);
    for (int a = 0; a < V; ++a) lg1[a] = probs_to_logits(p1[a]);
    const std::vector<float> lg_deep = probs_to_logits(p_deep);

    Sampler sampler_direct = make_unit_temp_sampler(1101ULL);
    std::mt19937_64 draft_rng(1102ULL);
    std::vector<uint64_t> cnt_direct(V, 0);
    const int det_sib = 3;
    for (uint64_t t = 0; t < N; ++t) {
        const int x0 = sample_discrete(q0, draft_rng);
        const DraftDist qd = make_draft_dist(q0, x0);
        int x1 = -1, x2 = -1;
        float q1p = 0.0f, q2p = 0.0f;
        const bool ok = sampler_direct.prepare_canot2_proposals(
            qd, x1, x2, q1p, q2p, &det_sib, 1, true);
        CHECK(ok && x1 >= 0 && x2 >= 0 && x1 != x2 && x1 != det_sib && x2 != det_sib,
              "prepare_canot2_proposals produced invalid pair (%d,%d)", x1, x2);
        int children[3] = {x1, x2, det_sib};
        int chosen = -1;
        const int tok = sampler_direct.verify_tree_node_canot2(
            nullptr, 0, 0, lg0.data(), V, children, 3, &qd, chosen);
        CHECK(tok >= 0 && tok < V, "verify_tree_node_canot2 emitted invalid tok=%d", tok);
        cnt_direct[static_cast<size_t>(tok)]++;
    }
    double chi2_dir = 0.0, tv_dir = 0.0;
    compute_chi2_tv(cnt_direct, p0, N, chi2_dir, tv_dir);
    CHECK(tv_dir < 0.004 && chi2_dir < chi2_crit_1e5(V - 1),
          "Direct CanOT-2 MC failed: TV=%.5f chi2=%.2f (crit=%.2f)",
          tv_dir, chi2_dir, chi2_crit_1e5(V - 1));

    // Part C: 200,000-trial MC end-to-end build_dflash_btv_tree(CANOT2_BTV) + verify_wide_dag_btv (root + 2-tok joint!)
    Sampler sampler_e2e = make_unit_temp_sampler(1103ULL);
    std::mt19937_64 e2e_rng(1104ULL);
    SubmodularTreeDP dp;
    WideDag dag;
    DraftDist out_dists[16];
    std::vector<float> dag_logits;
    std::vector<uint64_t> cnt_root(V, 0);
    std::vector<uint64_t> cnt_joint(V * V, 0);
    std::vector<double> p_joint(V * V, 0.0);
    for (int a = 0; a < V; ++a)
        for (int b = 0; b < V; ++b)
            p_joint[static_cast<size_t>(a * V + b)] = p0[a] * p1[a][b];

    uint64_t multi_accepts = 0;
    for (uint64_t t = 0; t < N; ++t) {
        const int x0 = sample_discrete(q0, e2e_rng);
        DraftDist df[4]{};
        df[0] = make_draft_dist(q0, x0);
        for (int d = 1; d < 4; ++d) {
            const int xd = sample_discrete(q1[static_cast<size_t>(x0)], e2e_rng);
            df[d] = make_draft_dist(q1[static_cast<size_t>(x0)], xd);
        }
        auto bigram_fn = [&](int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool {
            if (child_depth_idx == 1 && parent_tok >= 0 && parent_tok < V) {
                out_q = make_draft_dist(q1[static_cast<size_t>(parent_tok)], 0);
                return true;
            }
            return false;
        };
        const BtvTreeResult bres = dp.build_dflash_btv_tree(
            dag, /*root_tok=*/0, /*base_pos=*/10u, /*spine_len=*/4,
            /*T_ms=*/nullptr, /*sampled=*/true, &sampler_e2e,
            df, out_dists, 16, bigram_fn, /*M_max=*/8u, /*M_min=*/1u,
            nullptr, 0, nullptr, nullptr, -1, true, BtvTreeMode::CANOT2_BTV);
        CHECK(bres.selected_mode == BtvTreeMode::CANOT2_BTV, "Expected CANOT2_BTV mode");

        fill_dag_logits(dag, V, lg0, lg1, lg_deep, dag_logits);
        const WideDagVerifyResult vres = verify_wide_dag_btv(
            dag, sampler_e2e, dag_logits.data(), V, nullptr, nullptr, 0,
            out_dists, bres.num_dists, false, false, nullptr);
        CHECK(!vres.emitted_tokens.empty(), "verify_wide_dag_btv emitted 0 tokens");
        const int y0 = vres.emitted_tokens[0];
        CHECK(y0 >= 0 && y0 < V, "Invalid y0=%d", y0);
        cnt_root[static_cast<size_t>(y0)]++;

        int y1 = -1;
        if (vres.emitted_tokens.size() >= 2u) {
            y1 = vres.emitted_tokens[1];
            multi_accepts++;
        } else {
            // Next step drawn from exact conditional target p1(. | y0)
            y1 = sample_discrete(p1[static_cast<size_t>(y0)], e2e_rng);
        }
        CHECK(y1 >= 0 && y1 < V, "Invalid y1=%d", y1);
        cnt_joint[static_cast<size_t>(y0 * V + y1)]++;
    }
    double chi2_r = 0.0, tv_r = 0.0, chi2_j = 0.0, tv_j = 0.0;
    compute_chi2_tv(cnt_root, p0, N, chi2_r, tv_r);
    compute_chi2_tv(cnt_joint, p_joint, N, chi2_j, tv_j);
    CHECK(multi_accepts > N / 2, "CanOT2-BTV expected >50%% root accept rate, got %llu/%llu",
          (unsigned long long)multi_accepts, (unsigned long long)N);
    CHECK(tv_r < 0.004 && chi2_r < chi2_crit_1e5(V - 1),
          "CanOT2-BTV e2e root failed: TV=%.5f chi2=%.2f", tv_r, chi2_r);
    CHECK(tv_j < 0.004 && chi2_j < chi2_crit_1e5(V * V - 1),
          "CanOT2-BTV e2e 2-tok joint failed: TV=%.5f chi2=%.2f", tv_j, chi2_j);

    std::printf("  [OK] CanOT2-BTV: exact_err=%.1e (det=%.1e), direct_TV=%.5f, e2e_root_TV=%.5f (chi2=%.2f), e2e_joint_TV=%.5f (chi2=%.2f), acc=%.1f%%\n",
                max_exact_err_plain, max_exact_err_with_det, tv_dir, tv_r, chi2_r, tv_j, chi2_j,
                100.0 * static_cast<double>(multi_accepts) / static_cast<double>(N));
    return true;
}

// ============================================================================
// Test 2: KH-BTV Exact Analytical Enumeration + 200k-Trial MC Chi-Squared
// ============================================================================
bool test_kh_btv_exact_and_mc() {
    constexpr int V = 4;
    const std::vector<double> p0 = {0.42, 0.30, 0.18, 0.10};
    const std::vector<double> q0 = {0.58, 0.22, 0.12, 0.08}; // q_top1 = 0.58 -> KH-BTV sweet spot
    const std::vector<std::vector<double>> p1 = {
        {0.15, 0.55, 0.20, 0.10},
        {0.40, 0.15, 0.30, 0.15},
        {0.20, 0.20, 0.45, 0.15},
        {0.30, 0.25, 0.25, 0.20},
    };
    const std::vector<std::vector<double>> q1 = {
        {0.25, 0.45, 0.20, 0.10},
        {0.35, 0.20, 0.30, 0.15},
        {0.15, 0.25, 0.45, 0.15},
        {0.25, 0.25, 0.25, 0.25},
    };
    const std::vector<double> p_deep = {0.25, 0.25, 0.25, 0.25};

    // Part A: Exact analytical enumeration of Kantorovich-Hybrid verification
    // S = {s0 = 0}, residual proposal X_K ~ q0(. | != s0).
    // Verify exact output marginal over all realizations of X_K matches p0 to < 1e-12!
    const int s0 = 0;
    const double q_comp_sum = 1.0 - q0[s0];
    std::vector<double> q_cond(V, 0.0);
    for (int v = 0; v < V; ++v) {
        if (v != s0) q_cond[v] = q0[v] / q_comp_sum;
    }
    const double p_comp = 1.0 - p0[s0];
    std::vector<double> p_cond(V, 0.0);
    for (int v = 0; v < V; ++v) {
        if (v != s0) p_cond[v] = p0[v] / p_comp;
    }
    std::vector<double> p_out_exact(V, 0.0);
    // Deterministic sibling s0 accepted with probability p0[s0]:
    p_out_exact[s0] += p0[s0];
    // Given s0 rejected (prob p_comp), test X_K ~ q_cond against p_cond via maximal coupling:
    double res_sum = 0.0;
    std::vector<double> res_w(V, 0.0);
    for (int v = 0; v < V; ++v) {
        if (v == s0) continue;
        const double d = p_cond[v] - q_cond[v];
        if (d > 0.0) { res_w[v] = d; res_sum += d; }
    }
    for (int xk = 0; xk < V; ++xk) {
        if (xk == s0) continue;
        const double acc = std::min(1.0, p_cond[xk] / q_cond[xk]);
        p_out_exact[xk] += p_comp * q_cond[xk] * acc;
        const double rej = p_comp * q_cond[xk] * (1.0 - acc);
        if (res_sum > 0.0) {
            for (int v = 0; v < V; ++v) {
                p_out_exact[v] += rej * (res_w[v] / res_sum);
            }
        }
    }
    double max_exact_err = 0.0;
    for (int v = 0; v < V; ++v) {
        max_exact_err = std::max(max_exact_err, std::fabs(p_out_exact[v] - p0[v]));
    }
    CHECK(max_exact_err < 1e-12, "KH-BTV exact analytical losslessness mismatch: %.3e", max_exact_err);

    // Part B: 350,000-trial MC end-to-end build_dflash_btv_tree(KH_BTV) + verify_wide_dag_btv
    constexpr uint64_t N = 350000;
    const std::vector<float> lg0 = probs_to_logits(p0);
    std::vector<std::vector<float>> lg1(V);
    for (int a = 0; a < V; ++a) lg1[a] = probs_to_logits(p1[a]);
    const std::vector<float> lg_deep = probs_to_logits(p_deep);

    Sampler sampler = make_unit_temp_sampler(2201ULL);
    std::mt19937_64 rng(2202ULL);
    SubmodularTreeDP dp;
    WideDag dag;
    DraftDist out_dists[16];
    std::vector<float> dag_logits;

    std::vector<uint64_t> cnt_root(V, 0);
    std::vector<uint64_t> cnt_joint(V * V, 0);
    std::vector<double> p_joint(V * V, 0.0);
    for (int a = 0; a < V; ++a)
        for (int b = 0; b < V; ++b)
            p_joint[static_cast<size_t>(a * V + b)] = p0[a] * p1[a][b];

    const int extra_det[1] = {2};
    uint64_t root_accepts = 0;
    for (uint64_t t = 0; t < N; ++t) {
        const int x0 = sample_discrete(q0, rng);
        DraftDist df[4]{};
        df[0] = make_draft_dist(q0, x0);
        for (int d = 1; d < 4; ++d) {
            const int xd = sample_discrete(q1[static_cast<size_t>(x0)], rng);
            df[d] = make_draft_dist(q1[static_cast<size_t>(x0)], xd);
        }
        auto bigram_fn = [&](int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool {
            if (child_depth_idx == 1 && parent_tok >= 0 && parent_tok < V) {
                out_q = make_draft_dist(q1[static_cast<size_t>(parent_tok)], 0);
                return true;
            }
            return false;
        };
        const BtvTreeResult bres = dp.build_dflash_btv_tree(
            dag, /*root_tok=*/0, /*base_pos=*/20u, /*spine_len=*/4,
            /*T_ms=*/nullptr, /*sampled=*/true, &sampler,
            df, out_dists, 16, bigram_fn, /*M_max=*/8u, /*M_min=*/1u,
            extra_det, 1, nullptr, nullptr, -1, true, BtvTreeMode::KH_BTV);
        CHECK(bres.selected_mode == BtvTreeMode::KH_BTV, "Expected KH_BTV mode");

        fill_dag_logits(dag, V, lg0, lg1, lg_deep, dag_logits);
        const WideDagVerifyResult vres = verify_wide_dag_btv(
            dag, sampler, dag_logits.data(), V, nullptr, nullptr, 0,
            out_dists, bres.num_dists, false, false, nullptr);
        CHECK(!vres.emitted_tokens.empty(), "KH-BTV emitted 0 tokens");
        const int y0 = vres.emitted_tokens[0];
        cnt_root[static_cast<size_t>(y0)]++;
        int y1 = -1;
        if (vres.emitted_tokens.size() >= 2u) {
            y1 = vres.emitted_tokens[1];
            root_accepts++;
        } else {
            y1 = sample_discrete(p1[static_cast<size_t>(y0)], rng);
        }
        cnt_joint[static_cast<size_t>(y0 * V + y1)]++;
    }
    double chi2_r = 0.0, tv_r = 0.0, chi2_j = 0.0, tv_j = 0.0;
    compute_chi2_tv(cnt_root, p0, N, chi2_r, tv_r);
    compute_chi2_tv(cnt_joint, p_joint, N, chi2_j, tv_j);
    CHECK(tv_r < 0.004 && chi2_r < chi2_crit_1e5(V - 1),
          "KH-BTV root failed: TV=%.5f chi2=%.2f", tv_r, chi2_r);
    CHECK(tv_j < 0.004 && chi2_j < chi2_crit_1e5(V * V - 1),
          "KH-BTV 2-tok joint failed: TV=%.5f chi2=%.2f", tv_j, chi2_j);

    std::printf("  [OK] KH-BTV: exact_err=%.1e, root_TV=%.5f (chi2=%.2f), joint_TV=%.5f (chi2=%.2f), acc=%.1f%%\n",
                max_exact_err, tv_r, chi2_r, tv_j, chi2_j,
                100.0 * static_cast<double>(root_accepts) / static_cast<double>(N));
    return true;
}

// ============================================================================
// Test 3: verify_linear_block Exact Enumeration + 200k MC + BTV Rescue + Penalties & EOS
// ============================================================================
bool test_verify_linear_block_exact_mc_and_penalties() {
    constexpr int V = 3;
    // Deliberately make step 0 have p0(0) < q0(0) (over-proposed) while step 1 has p1(0|0) > q1(0|0)
    // so Block Verification rescues (x0=0, x1=0) far more often than token-by-token Leviathan!
    const std::vector<double> p0 = {0.30, 0.45, 0.25};
    const std::vector<double> q0 = {0.60, 0.25, 0.15};
    const std::vector<std::vector<double>> p1 = {
        {0.75, 0.15, 0.10},
        {0.20, 0.55, 0.25},
        {0.15, 0.25, 0.60},
    };
    const std::vector<std::vector<double>> q1 = {
        {0.40, 0.35, 0.25},
        {0.40, 0.35, 0.25},
        {0.35, 0.35, 0.30},
    };
    const std::vector<double> p2 = {0.25, 0.50, 0.25};
    const std::vector<double> q2 = {0.35, 0.35, 0.30};

    // Part A: Exact analytical enumeration of 2-step Block Verification (Sun et al. NeurIPS 2024)
    // Verify emitted 2-token distribution P_out(y0, y1) == p0(y0) * p1(y1 | y0) to < 1e-12!
    std::vector<double> p_joint_true(V * V, 0.0);
    for (int a = 0; a < V; ++a)
        for (int b = 0; b < V; ++b)
            p_joint_true[static_cast<size_t>(a * V + b)] = p0[a] * p1[a][b];

    std::vector<double> p_joint_btv(V * V, 0.0);
    double exact_btv_exp_accept = 0.0;
    double exact_lev_exp_accept = 0.0;

    for (int x0 = 0; x0 < V; ++x0) {
        const double b0 = 1.0;
        const double b1 = std::min(1.0, b0 * p0[x0] / q0[x0]);
        for (int x1 = 0; x1 < V; ++x1) {
            const double p_draft = q0[x0] * q1[x0][x1];
            const double b2 = std::min(1.0, b1 * p1[x0][x1] / q1[x0][x1]);

            // Token-by-token Leviathan expected accepted tokens for comparison
            const double lev_a0 = std::min(1.0, p0[x0] / q0[x0]);
            const double lev_a1 = std::min(1.0, p1[x0][x1] / q1[x0][x1]);
            exact_lev_exp_accept += p_draft * (lev_a0 + lev_a0 * lev_a1);

            // Backward BTV pass (K = 2):
            // Case 1: accept all 2 tokens with prob b2
            const double prob_acc2 = b2;
            p_joint_btv[static_cast<size_t>(x0 * V + x1)] += p_draft * prob_acc2;

            // Case 2: reject at depth 1 (accept x0, sample y1 from residual r1) with prob (1 - b2) * stop_1
            // Exact Sun et al. NeurIPS 2024 backward stopping probability: stop_1 = Z_1 / ((1 - b1) + Z_1)
            double z1 = 0.0;
            double r1[V]{};
            for (int v = 0; v < V; ++v) {
                r1[v] = std::max(0.0, b1 * p1[x0][v] - q1[x0][v]);
                z1 += r1[v];
            }
            const double rem_after_2 = 1.0 - b2;
            const double denom1 = std::max(0.0, 1.0 - b1) + z1;
            const double accept_len1_given_lt2 = (denom1 > 1e-15) ? (z1 / denom1) : 1.0;
            const double prob_acc1 = rem_after_2 * accept_len1_given_lt2;
            if (z1 > 1e-15) {
                for (int y1 = 0; y1 < V; ++y1) {
                    p_joint_btv[static_cast<size_t>(x0 * V + y1)] += p_draft * prob_acc1 * (r1[y1] / z1);
                }
            }

            // Case 3: reject at depth 0 (accept 0, sample y0 from r0, then next step y1 ~ p1(.|y0))
            const double prob_acc0 = 1.0 - prob_acc2 - prob_acc1;
            double z0 = 0.0;
            double r0[V]{};
            for (int v = 0; v < V; ++v) {
                r0[v] = std::max(0.0, p0[v] - q0[v]);
                z0 += r0[v];
            }
            if (z0 > 1e-15 && prob_acc0 > 0.0) {
                for (int y0 = 0; y0 < V; ++y0) {
                    for (int y1 = 0; y1 < V; ++y1) {
                        p_joint_btv[static_cast<size_t>(y0 * V + y1)] +=
                            p_draft * prob_acc0 * (r0[y0] / z0) * p1[y0][y1];
                    }
                }
            }

            exact_btv_exp_accept += p_draft * (2.0 * prob_acc2 + 1.0 * prob_acc1);
        }
    }
    double max_exact_err = 0.0;
    for (int i = 0; i < V * V; ++i) {
        max_exact_err = std::max(max_exact_err, std::fabs(p_joint_btv[static_cast<size_t>(i)] - p_joint_true[static_cast<size_t>(i)]));
    }
    CHECK(max_exact_err < 1e-12, "verify_linear_block exact 2-step joint mismatch: %.3e", max_exact_err);
    CHECK(exact_btv_exp_accept > exact_lev_exp_accept + 0.02,
          "Expected BTV rescue gain over Leviathan: btv=%.4f vs lev=%.4f",
          exact_btv_exp_accept, exact_lev_exp_accept);

    // Part B: 200,000-trial MC of Sampler::verify_linear_block(K=3)
    constexpr uint64_t N = 200000;
    const std::vector<float> lg0 = probs_to_logits(p0);
    std::vector<std::vector<float>> lg1(V);
    for (int a = 0; a < V; ++a) lg1[a] = probs_to_logits(p1[a]);
    const std::vector<float> lg2 = probs_to_logits(p2);

    Sampler sampler = make_unit_temp_sampler(3301ULL);
    std::mt19937_64 rng(3302ULL);
    std::vector<uint64_t> cnt_root(V, 0);
    std::vector<uint64_t> cnt_joint(V * V, 0);
    double sum_acc = 0.0;

    for (uint64_t t = 0; t < N; ++t) {
        const int x0 = sample_discrete(q0, rng);
        const int x1 = sample_discrete(q1[static_cast<size_t>(x0)], rng);
        const int x2 = sample_discrete(q2, rng);
        const int draft_toks[3] = {x0, x1, x2};
        const DraftDist draft_dists[3] = {
            make_draft_dist(q0, x0),
            make_draft_dist(q1[static_cast<size_t>(x0)], x1),
            make_draft_dist(q2, x2),
        };
        const float* rows[4] = {lg0.data(), lg1[static_cast<size_t>(x0)].data(), lg2.data(), lg2.data()};
        const LinearBlockVerifyResult vres = sampler.verify_linear_block(
            3, draft_toks, draft_dists, rows, V, nullptr, nullptr, 0, false, -1);
        CHECK(vres.accepted_count >= 0 && vres.accepted_count <= 3, "Invalid accepted_count=%d", vres.accepted_count);
        sum_acc += static_cast<double>(vres.accepted_count);

        const int y0 = (vres.accepted_count >= 1) ? x0 : vres.bonus_token;
        int y1 = -1;
        if (vres.accepted_count >= 2) y1 = x1;
        else if (vres.accepted_count == 1) y1 = vres.bonus_token;
        else y1 = sample_discrete(p1[static_cast<size_t>(y0)], rng);
        CHECK(y0 >= 0 && y0 < V && y1 >= 0 && y1 < V, "Invalid emitted (%d,%d)", y0, y1);
        cnt_root[static_cast<size_t>(y0)]++;
        cnt_joint[static_cast<size_t>(y0 * V + y1)]++;
    }
    double chi2_r = 0.0, tv_r = 0.0, chi2_j = 0.0, tv_j = 0.0;
    compute_chi2_tv(cnt_root, p0, N, chi2_r, tv_r);
    compute_chi2_tv(cnt_joint, p_joint_true, N, chi2_j, tv_j);
    const double mc_exp_acc = sum_acc / static_cast<double>(N);
    CHECK(mc_exp_acc > exact_lev_exp_accept,
          "verify_linear_block MC E[acc]=%.4f did not exceed 2-step Leviathan=%.4f",
          mc_exp_acc, exact_lev_exp_accept);
    CHECK(tv_r < 0.004 && chi2_r < chi2_crit_1e5(V - 1),
          "verify_linear_block MC root failed: TV=%.5f chi2=%.2f", tv_r, chi2_r);
    CHECK(tv_j < 0.004 && chi2_j < chi2_crit_1e5(V * V - 1),
          "verify_linear_block MC 2-tok joint failed: TV=%.5f chi2=%.2f", tv_j, chi2_j);

    // Part C: observe_tokens=true with penalties + exact EOS truncation!
    {
        SamplerConfig pcfg{};
        pcfg.temperature = 1.0f;
        pcfg.top_k = 0;
        pcfg.top_p = 1.0f;
        pcfg.repeat_penalty = 1.35f;
        pcfg.presence_penalty = 0.50f;
        pcfg.seed = 3399ULL;

        // Check EOS truncation: if draft_toks[1] == EOS (2), accepted_count MUST be <= 2 and
        // if draft_toks[1] is accepted, stopped_at_eos == true (no post-EOS leak!).
        Sampler sp = Sampler(pcfg);
        const int eos_id = 2;
        const std::vector<float> flat_lg = {0.2f, 0.3f, 0.5f};
        const float* rows[4] = {flat_lg.data(), flat_lg.data(), flat_lg.data(), flat_lg.data()};
        const int dt[3] = {0, eos_id, 1};
        const DraftDist dd[3] = {
            make_draft_dist({0.33, 0.33, 0.34}, 0),
            make_draft_dist({0.33, 0.33, 0.34}, eos_id),
            make_draft_dist({0.33, 0.33, 0.34}, 1),
        };
        int eos_stops = 0;
        for (int iter = 0; iter < 500; ++iter) {
            sp.reset(3399ULL + static_cast<uint64_t>(iter));
            const auto r = sp.verify_linear_block(3, dt, dd, rows, V, nullptr, nullptr, 0, true, eos_id);
            CHECK(r.accepted_count <= 2, "Draft EOS at pos 1 was exceeded: accepted_count=%d", r.accepted_count);
            if (r.accepted_count == 2) {
                CHECK(r.stopped_at_eos, "Accepted EOS draft token must set stopped_at_eos=true");
                eos_stops++;
            }
            if (r.bonus_token == eos_id) {
                CHECK(r.stopped_at_eos, "Bonus EOS token must set stopped_at_eos=true");
                eos_stops++;
            }
        }
        CHECK(eos_stops > 50, "Expected EOS stops during 500 trials, got %d", eos_stops);

        // Verify penalty observation matches exact step-by-step autoregressive marginal (60k trials)!
        constexpr uint64_t N_PEN = 60000;
        const std::vector<float> base_lg = {1.0f, 0.8f, 0.4f};
        // Compute exact target p0 (empty history) and exact p1(. | y0) (after observing y0 with penalties!)
        auto apply_pen_softmax = [&](const std::vector<float>& lg, int prev_tok) -> std::vector<double> {
            std::vector<double> z(V);
            double mx = -1e300;
            for (int v = 0; v < V; ++v) {
                double lv = static_cast<double>(lg[static_cast<size_t>(v)]);
                if (v == prev_tok) {
                    lv -= static_cast<double>(pcfg.presence_penalty);
                    lv = (lv > 0.0) ? (lv / pcfg.repeat_penalty) : (lv * pcfg.repeat_penalty);
                }
                z[static_cast<size_t>(v)] = lv;
                mx = std::max(mx, lv);
            }
            double s = 0.0;
            for (int v = 0; v < V; ++v) { z[static_cast<size_t>(v)] = std::exp(z[static_cast<size_t>(v)] - mx); s += z[static_cast<size_t>(v)]; }
            for (int v = 0; v < V; ++v) z[static_cast<size_t>(v)] /= s;
            return z;
        };
        const std::vector<double> pp0 = apply_pen_softmax(base_lg, -1);
        std::vector<std::vector<double>> pp1(V);
        std::vector<double> pp_joint(V * V, 0.0);
        for (int a = 0; a < V; ++a) {
            pp1[static_cast<size_t>(a)] = apply_pen_softmax(base_lg, a);
            for (int b = 0; b < V; ++b) {
                pp_joint[static_cast<size_t>(a * V + b)] = pp0[static_cast<size_t>(a)] * pp1[static_cast<size_t>(a)][static_cast<size_t>(b)];
            }
        }
        std::vector<uint64_t> cnt_pen_joint(V * V, 0);
        const std::vector<double> qp = {0.45, 0.35, 0.20};
        for (uint64_t t = 0; t < N_PEN; ++t) {
            sp.reset(40000ULL + t);
            const int x0 = sample_discrete(qp, rng);
            const int x1 = sample_discrete(qp, rng);
            const int dtoks[2] = {x0, x1};
            const DraftDist dd2[2] = {make_draft_dist(qp, x0), make_draft_dist(qp, x1)};
            const float* r2[3] = {base_lg.data(), base_lg.data(), base_lg.data()};
            const auto vr = sp.verify_linear_block(2, dtoks, dd2, r2, V, nullptr, nullptr, 0, true, -1);
            const int y0 = (vr.accepted_count >= 1) ? x0 : vr.bonus_token;
            int y1 = -1;
            if (vr.accepted_count >= 2) {
                y1 = x1;
            } else if (vr.accepted_count == 1) {
                y1 = vr.bonus_token;
            } else {
                // On rejection at step 0, verify_linear_block rolled back draft observations cleanly;
                // observe y0 now and sample y1 from sp to prove rollback was exact!
                sp.observe(y0);
                y1 = sp.sample(base_lg.data(), V);
            }
            cnt_pen_joint[static_cast<size_t>(y0 * V + y1)]++;
        }
        double chi2_p = 0.0, tv_p = 0.0;
        compute_chi2_tv(cnt_pen_joint, pp_joint, N_PEN, chi2_p, tv_p);
        CHECK(tv_p < 0.006 && chi2_p < chi2_crit_1e5(V * V - 1),
              "verify_linear_block observe_tokens+penalties joint failed: TV=%.5f chi2=%.2f", tv_p, chi2_p);
    }

    std::printf("  [OK] verify_linear_block: exact_err=%.1e, BTV_E[acc]=%.3f vs Lev=%.3f, MC_root_TV=%.5f, MC_joint_TV=%.5f (chi2=%.2f), penalties+EOS PASS\n",
                max_exact_err, exact_btv_exp_accept, exact_lev_exp_accept, tv_r, tv_j, chi2_j);
    return true;
}

// ============================================================================
// Test 4: HPYP Suffix-DFlash Fusion Exact + 200k-Trial MC Losslessness (Root + Mid-Block)
// ============================================================================
bool test_hpyp_suffix_dflash_fusion_exact_and_mc() {
    constexpr int V = 4;
    const std::vector<double> p0 = {0.20, 0.50, 0.20, 0.10};
    const std::vector<double> q0 = {0.55, 0.20, 0.15, 0.10};
    const std::vector<std::vector<double>> p1 = {
        {0.25, 0.40, 0.25, 0.10},
        {0.10, 0.20, 0.55, 0.15},
        {0.40, 0.20, 0.20, 0.20},
        {0.25, 0.25, 0.25, 0.25},
    };
    const std::vector<std::vector<double>> q1 = {
        {0.35, 0.30, 0.20, 0.15},
        {0.35, 0.30, 0.20, 0.15},
        {0.25, 0.25, 0.25, 0.25},
        {0.25, 0.25, 0.25, 0.25},
    };
    const std::vector<double> p_deep = {0.25, 0.25, 0.25, 0.25};

    // Build SuffixCache containing a 12-token prefix [100..111] followed by known continuations
    // (1 -> 2 -> 0 -> 1 -> 2) multiple times AND (0 -> 1 -> 2 -> 3 -> 0) so BOTH root (d=0)
    // AND mid-block (d=1..4) HPYP fusions trigger!
    SuffixCache sc;
    std::vector<int> prefix_ctx;
    for (int i = 0; i < 12; ++i) prefix_ctx.push_back(100 + i);
    for (int rep = 0; rep < 4; ++rep) {
        sc.begin_turn();
        for (int tok : prefix_ctx) sc.push_session_token(tok);
        sc.push_session_token(1);
        sc.push_session_token(2);
        sc.push_session_token(0);
        sc.push_session_token(1);
        sc.push_session_token(2);
    }
    for (int rep = 0; rep < 2; ++rep) {
        sc.begin_turn();
        for (int tok : prefix_ctx) sc.push_session_token(tok);
        sc.push_session_token(0);
        sc.push_session_token(1);
        sc.push_session_token(2);
        sc.push_session_token(3);
        sc.push_session_token(0);
    }
    std::vector<int> hist(prefix_ctx.begin(), prefix_ctx.end() - 1);
    const int root_tok = prefix_ctx.back(); // 111

    // Part A: Verify fuse_dflash_hpyp_dist exact mixture math & exact analytic verification
    const HpypSuffixDist h0 = sc.lookup_hpyp_dist(hist, root_tok, nullptr, 0, -1, true, 16);
    CHECK(h0.n_cands >= 2 && h0.best_match_len >= 10,
          "Expected >=2 HPYP root cands with match_len>=10, got n=%d mlen=%d",
          h0.n_cands, h0.best_match_len);

    DraftDist qdf = make_draft_dist(q0, 0);
    DraftDist qmix{};
    Sampler samp_mix = make_unit_temp_sampler(4401ULL);
    const float w = fuse_dflash_hpyp_dist(qdf, h0, qmix, &samp_mix, 4);
    CHECK(w > 0.1f && w <= 0.96f, "Expected HPYP fusion weight in (0.1, 0.96], got %.4f", w);

    double qmix_sum = 0.0;
    std::vector<double> qm_vec(V, 0.0);
    for (uint32_t i = 0; i < qmix.count; ++i) {
        CHECK(qmix.cands[i].id < static_cast<uint32_t>(V), "Unexpected token id %u in qmix", qmix.cands[i].id);
        qm_vec[qmix.cands[i].id] += static_cast<double>(qmix.cands[i].val);
        qmix_sum += static_cast<double>(qmix.cands[i].val);
    }
    CHECK(std::fabs(qmix_sum - 1.0) < 1e-5, "Fused qmix does not sum to 1: %.8f", qmix_sum);

    // Check exact convex combination formula q_mix = (1-w)*q_df + w*q_hpyp
    std::vector<double> h_vec(V, 0.0);
    double h_sum = 0.0;
    for (int i = 0; i < h0.n_cands; ++i) { h_vec[static_cast<size_t>(h0.cands[i].tok)] += h0.cands[i].prob; h_sum += h0.cands[i].prob; }
    double max_mix_err = 0.0;
    for (int v = 0; v < V; ++v) {
        const double expected = (1.0 - static_cast<double>(w)) * q0[v] + static_cast<double>(w) * (h_vec[v] / h_sum);
        max_mix_err = std::max(max_mix_err, std::fabs(qm_vec[v] - expected));
    }
    CHECK(max_mix_err < 1e-5, "fuse_dflash_hpyp_dist convex mixture error: %.3e", max_mix_err);

    // Exact analytic Leviathan verification against q_mix -> must equal p0 to < 1e-12!
    double res_sum = 0.0;
    std::vector<double> res_w(V, 0.0);
    for (int v = 0; v < V; ++v) {
        const double d = p0[v] - qm_vec[v] / qmix_sum;
        if (d > 0.0) { res_w[v] = d; res_sum += d; }
    }
    std::vector<double> p_out_exact(V, 0.0);
    for (int x = 0; x < V; ++x) {
        const double qx = qm_vec[x] / qmix_sum;
        if (qx <= 0.0) continue;
        const double acc = std::min(1.0, p0[x] / qx);
        p_out_exact[x] += qx * acc;
        const double rej = qx * (1.0 - acc);
        if (res_sum > 0.0) {
            for (int y = 0; y < V; ++y) p_out_exact[y] += rej * (res_w[y] / res_sum);
        }
    }
    double max_exact_err = 0.0;
    for (int v = 0; v < V; ++v) max_exact_err = std::max(max_exact_err, std::fabs(p_out_exact[v] - p0[v]));
    CHECK(max_exact_err < 1e-12, "HPYP fused exact verification error: %.3e", max_exact_err);

    // Part B: 300,000-trial MC end-to-end build_dflash_btv_tree (with SuffixCache root+midblock fusion) + verify_wide_dag_btv!
    constexpr uint64_t N = 300000;
    const std::vector<float> lg0 = probs_to_logits(p0);
    std::vector<std::vector<float>> lg1(V);
    for (int a = 0; a < V; ++a) lg1[a] = probs_to_logits(p1[a]);
    const std::vector<float> lg_deep = probs_to_logits(p_deep);

    Sampler sampler = make_unit_temp_sampler(4402ULL);
    std::mt19937_64 rng(4403ULL);
    SubmodularTreeDP dp;
    WideDag dag;
    DraftDist out_dists[16];
    std::vector<float> dag_logits;
    std::vector<uint64_t> cnt_root(V, 0);
    std::vector<uint64_t> cnt_joint(V * V, 0);
    std::vector<double> p_joint(V * V, 0.0);
    for (int a = 0; a < V; ++a)
        for (int b = 0; b < V; ++b)
            p_joint[static_cast<size_t>(a * V + b)] = p0[a] * p1[a][b];

    uint64_t total_midblock_grafts = 0;
    for (uint64_t t = 0; t < N; ++t) {
        const int x0 = sample_discrete(q0, rng);
        DraftDist df[4]{};
        df[0] = make_draft_dist(q0, x0);
        for (int d = 1; d < 4; ++d) {
            const int xd = sample_discrete(q1[static_cast<size_t>(x0)], rng);
            df[d] = make_draft_dist(q1[static_cast<size_t>(x0)], xd);
        }
        auto bigram_fn = [&](int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool {
            if (child_depth_idx == 1 && parent_tok >= 0 && parent_tok < V) {
                out_q = make_draft_dist(q1[static_cast<size_t>(parent_tok)], 0);
                return true;
            }
            return false;
        };
        const BtvTreeResult bres = dp.build_dflash_btv_tree(
            dag, root_tok, /*base_pos=*/100u, /*spine_len=*/4,
            /*T_ms=*/nullptr, /*sampled=*/true, &sampler,
            df, out_dists, 16, bigram_fn, /*M_max=*/8u, /*M_min=*/1u,
            nullptr, 0, &sc, &hist, -1, true, BtvTreeMode::AUTO);
        CHECK(bres.root_hpyp_weight > 0.1f, "Expected root HPYP fusion weight > 0.1, got %.4f", bres.root_hpyp_weight);
        total_midblock_grafts += static_cast<uint64_t>(bres.midblock_grafts);

        fill_dag_logits(dag, V, lg0, lg1, lg_deep, dag_logits);
        const WideDagVerifyResult vres = verify_wide_dag_btv(
            dag, sampler, dag_logits.data(), V, nullptr, nullptr, 0,
            out_dists, bres.num_dists, false, false, nullptr);
        const int y0 = vres.emitted_tokens[0];
        cnt_root[static_cast<size_t>(y0)]++;
        int y1 = (vres.emitted_tokens.size() >= 2u) ? vres.emitted_tokens[1] : sample_discrete(p1[static_cast<size_t>(y0)], rng);
        cnt_joint[static_cast<size_t>(y0 * V + y1)]++;
    }
    CHECK(total_midblock_grafts >= N, "Expected mid-block HPYP grafts on every trial, got %llu/%llu",
          (unsigned long long)total_midblock_grafts, (unsigned long long)N);

    double chi2_r = 0.0, tv_r = 0.0, chi2_j = 0.0, tv_j = 0.0;
    compute_chi2_tv(cnt_root, p0, N, chi2_r, tv_r);
    compute_chi2_tv(cnt_joint, p_joint, N, chi2_j, tv_j);
    CHECK(tv_r < 0.004 && chi2_r < chi2_crit_1e5(V - 1),
          "HPYP+DFlash fusion root MC failed: TV=%.5f chi2=%.2f", tv_r, chi2_r);
    CHECK(tv_j < 0.004 && chi2_j < chi2_crit_1e5(V * V - 1),
          "HPYP+DFlash fusion 2-tok joint MC failed: TV=%.5f chi2=%.2f", tv_j, chi2_j);

    std::printf("  [OK] HPYP Suffix-DFlash fusion: w=%.3f, mix_err=%.1e, exact_err=%.1e, midblock_grafts=%llu, root_TV=%.5f (chi2=%.2f), joint_TV=%.5f (chi2=%.2f)\n",
                w, max_mix_err, max_exact_err, (unsigned long long)total_midblock_grafts, tv_r, chi2_r, tv_j, chi2_j);
    return true;
}

// ============================================================================
// Test 5: qwen-spec-mtp #142 Adversarial X_0-Conditioned dflash_dists[1..6] Test
// ============================================================================
bool test_adversarial_x0_conditioned_dflash_dists_142() {
    constexpr uint64_t N = 300000;
    SubmodularTreeDP dp;
    WideDag dag;
    DraftDist out_dists[16];
    std::vector<float> dag_logits;

    // Timing curve specifically tuned so that reading dflash_dists[1..6].q_top1 (0.98 vs 0.12)
    // WOULD flip M_budget between M=2/4 and M=8 (or flip mode between LINEAR_BTV and KH/CANOT2),
    // causing severe bias (TV ~ 0.125!) if any X_0 conditioning leaks into root tree construction!
    float T_ms[17]{};
    T_ms[1] = 10.0f;
    T_ms[2] = 11.0f;
    T_ms[3] = 12.0f;
    T_ms[4] = 13.5f;
    T_ms[5] = 15.0f;
    T_ms[6] = 16.5f;
    T_ms[7] = 18.0f;
    T_ms[8] = 19.5f;
    for (int m = 9; m <= 16; ++m) T_ms[m] = 19.5f + 2.5f * static_cast<float>(m - 8);

    // Case A: Exact #142 minimal 2-token killer: p=(0.25, 0.75), q_0=(0.50, 0.50)
    {
        constexpr int V = 2;
        const std::vector<double> p0 = {0.25, 0.75};
        const std::vector<double> q0 = {0.50, 0.50};
        const std::vector<std::vector<double>> p1 = {{0.80, 0.20}, {0.30, 0.70}};
        const std::vector<float> lg0 = probs_to_logits(p0);
        const std::vector<std::vector<float>> lg1 = {probs_to_logits(p1[0]), probs_to_logits(p1[1])};
        const std::vector<float> lg_deep = probs_to_logits({0.50, 0.50});

        Sampler sampler = make_unit_temp_sampler(5501ULL);
        std::mt19937_64 rng(5502ULL);
        std::vector<uint64_t> cnt_root(V, 0);
        uint32_t expected_m = 0;
        BtvTreeMode expected_mode = BtvTreeMode::AUTO;

        for (uint64_t t = 0; t < N; ++t) {
            const int x0 = sample_discrete(q0, rng);
            DraftDist df[7]{};
            df[0] = make_draft_dist(q0, x0);
            // Adversarially condition dflash_dists[1..6] on X_0!
            const std::vector<double> q_adv = (x0 == 0)
                ? std::vector<double>{0.98, 0.02}
                : std::vector<double>{0.51, 0.49};
            for (int d = 1; d < 7; ++d) {
                const int xd = sample_discrete(q_adv, rng);
                df[d] = make_draft_dist(q_adv, xd);
                if (x0 == 1) df[d].q_top1 = 0.12f; // extreme adversarial q_top1 flip
            }
            auto no_bigram = [](int, int, DraftDist&) -> bool { return false; };
            const BtvTreeResult bres = dp.build_dflash_btv_tree(
                dag, /*root_tok=*/0, /*base_pos=*/50u, /*spine_len=*/7,
                T_ms, /*sampled=*/true, &sampler,
                df, out_dists, 16, no_bigram, /*M_max=*/8u, /*M_min=*/1u,
                nullptr, 0, nullptr, nullptr, -1, true, BtvTreeMode::AUTO);

            if (t == 0) {
                expected_m = bres.dp.best_m;
                expected_mode = bres.selected_mode;
            } else {
                CHECK(bres.dp.best_m == expected_m,
                      "#142 X_0 leak! best_m changed from %u to %u when x0=%d",
                      expected_m, bres.dp.best_m, x0);
                CHECK(bres.selected_mode == expected_mode,
                      "#142 X_0 leak! selected_mode changed when x0=%d", x0);
            }

            fill_dag_logits(dag, V, lg0, lg1, lg_deep, dag_logits);
            const WideDagVerifyResult vres = verify_wide_dag_btv(
                dag, sampler, dag_logits.data(), V, nullptr, nullptr, 0,
                out_dists, bres.num_dists, false, false, nullptr);
            CHECK(!vres.emitted_tokens.empty() && vres.emitted_tokens[0] >= 0 && vres.emitted_tokens[0] < V, "Invalid emit");
            cnt_root[static_cast<size_t>(vres.emitted_tokens[0])]++;
        }
        double chi2_a = 0.0, tv_a = 0.0;
        compute_chi2_tv(cnt_root, p0, N, chi2_a, tv_a);
        CHECK(tv_a < 0.004 && chi2_a < chi2_crit_1e5(V - 1),
              "#142 Case A (2-tok killer) BIASED! TV=%.5f chi2=%.2f (P(0)=%.5f vs 0.25000)",
              tv_a, chi2_a, static_cast<double>(cnt_root[0]) / static_cast<double>(N));
        std::printf("  [OK] #142 Adversarial X_0 Case A (2-tok): 0 leaks (M=%u, mode=%u), TV=%.5f, chi2=%.2f, P(0)=%.5f\n",
                    expected_m, static_cast<unsigned>(expected_mode), tv_a, chi2_a,
                    static_cast<double>(cnt_root[0]) / static_cast<double>(N));
    }

    // Case B: 4-token multi-level test with BtvTreeMode::AUTO, M_max=16, checking BOTH root AND 2-tok joint!
    {
        constexpr int V = 4;
        const std::vector<double> p0 = {0.25, 0.45, 0.20, 0.10};
        const std::vector<double> q0 = {0.42, 0.30, 0.18, 0.10};
        const std::vector<std::vector<double>> p1 = {
            {0.60, 0.20, 0.10, 0.10},
            {0.15, 0.50, 0.25, 0.10},
            {0.20, 0.20, 0.40, 0.20},
            {0.30, 0.30, 0.20, 0.20},
        };
        const std::vector<float> lg0 = probs_to_logits(p0);
        std::vector<std::vector<float>> lg1(V);
        for (int a = 0; a < V; ++a) lg1[a] = probs_to_logits(p1[a]);
        const std::vector<float> lg_deep = probs_to_logits({0.25, 0.25, 0.25, 0.25});

        Sampler sampler = make_unit_temp_sampler(5503ULL);
        std::mt19937_64 rng(5504ULL);
        std::vector<uint64_t> cnt_root(V, 0);
        std::vector<uint64_t> cnt_joint(V * V, 0);
        std::vector<double> p_joint(V * V, 0.0);
        for (int a = 0; a < V; ++a)
            for (int b = 0; b < V; ++b)
                p_joint[static_cast<size_t>(a * V + b)] = p0[a] * p1[a][b];

        uint32_t expected_m = 0;
        BtvTreeMode expected_mode = BtvTreeMode::AUTO;

        for (uint64_t t = 0; t < N; ++t) {
            const int x0 = sample_discrete(q0, rng);
            DraftDist df[7]{};
            df[0] = make_draft_dist(q0, x0);
            // Adversarially condition dflash_dists[1..6] strongly on X_0!
            const std::vector<double> q_d = (x0 == 0)
                ? std::vector<double>{0.94, 0.03, 0.02, 0.01}
                : std::vector<double>{0.26, 0.25, 0.25, 0.24};
            for (int d = 1; d < 7; ++d) {
                const int xd = sample_discrete(q_d, rng);
                df[d] = make_draft_dist(q_d, xd);
            }
            auto no_bigram = [](int, int, DraftDist&) -> bool { return false; };
            const BtvTreeResult bres = dp.build_dflash_btv_tree(
                dag, /*root_tok=*/0, /*base_pos=*/60u, /*spine_len=*/7,
                T_ms, /*sampled=*/true, &sampler,
                df, out_dists, 16, no_bigram, /*M_max=*/16u, /*M_min=*/1u,
                nullptr, 0, nullptr, nullptr, -1, true, BtvTreeMode::AUTO);

            if (t == 0) {
                expected_m = bres.dp.best_m;
                expected_mode = bres.selected_mode;
            } else {
                CHECK(bres.dp.best_m == expected_m && bres.selected_mode == expected_mode,
                      "#142 Case B X_0 leak! (M=%u vs %u, mode=%u vs %u)",
                      bres.dp.best_m, expected_m,
                      static_cast<unsigned>(bres.selected_mode), static_cast<unsigned>(expected_mode));
            }

            fill_dag_logits(dag, V, lg0, lg1, lg_deep, dag_logits);
            const WideDagVerifyResult vres = verify_wide_dag_btv(
                dag, sampler, dag_logits.data(), V, nullptr, nullptr, 0,
                out_dists, bres.num_dists, false, false, nullptr);
            const int y0 = vres.emitted_tokens[0];
            cnt_root[static_cast<size_t>(y0)]++;
            const int y1 = (vres.emitted_tokens.size() >= 2u) ? vres.emitted_tokens[1] : sample_discrete(p1[static_cast<size_t>(y0)], rng);
            cnt_joint[static_cast<size_t>(y0 * V + y1)]++;
        }
        double chi2_r = 0.0, tv_r = 0.0, chi2_j = 0.0, tv_j = 0.0;
        compute_chi2_tv(cnt_root, p0, N, chi2_r, tv_r);
        compute_chi2_tv(cnt_joint, p_joint, N, chi2_j, tv_j);
        CHECK(tv_r < 0.004 && chi2_r < chi2_crit_1e5(V - 1),
              "#142 Case B root BIASED! TV=%.5f chi2=%.2f", tv_r, chi2_r);
        CHECK(tv_j < 0.004 && chi2_j < chi2_crit_1e5(V * V - 1),
              "#142 Case B 2-tok joint BIASED! TV=%.5f chi2=%.2f", tv_j, chi2_j);

        std::printf("  [OK] #142 Adversarial X_0 Case B (4-tok, M=%u, mode=%u): root_TV=%.5f (chi2=%.2f), joint_TV=%.5f (chi2=%.2f)\n",
                    expected_m, static_cast<unsigned>(expected_mode), tv_r, chi2_r, tv_j, chi2_j);
    }
    return true;
}

// ============================================================================
// Test 6: SuffixCache O(1) Cursor Fast-Path + lookup_hpyp_dist Correctness & <1 us Latency
// ============================================================================
bool test_suffix_cache_hpyp_cursor_and_latency() {
    SuffixCache sc;
    std::mt19937_64 rng(6601ULL);

    // 1. Ingest 16,384 background tokens to exercise realistic hash table load
    sc.begin_turn();
    for (int i = 0; i < 16384; ++i) {
        sc.push_session_token(10000 + static_cast<int>(rng() % 8000));
    }

    // 2. Ingest a unique 48-token verbatim passage for O(1) cursor fast-path testing
    sc.begin_turn();
    const int32_t passage_start = static_cast<int32_t>(sc.session_token_count());
    std::vector<int> passage(48);
    for (int i = 0; i < 48; ++i) {
        passage[static_cast<size_t>(i)] = 500 + i;
        sc.push_session_token(passage[static_cast<size_t>(i)]);
    }

    // 3. Ingest a branching 10-token context with 3 distinct continuations (5x tok 901, 2x tok 902, 1x tok 903)
    //    to verify multi-candidate Pitman-Yor discounting when cursor_hint == -1.
    std::vector<int> branch_ctx(10);
    for (int i = 0; i < 10; ++i) branch_ctx[static_cast<size_t>(i)] = 2000 + i;
    const int branch_nexts[8] = {901, 901, 901, 901, 901, 902, 902, 903};
    for (int r = 0; r < 8; ++r) {
        sc.begin_turn();
        for (int tok : branch_ctx) sc.push_session_token(tok);
        sc.push_session_token(branch_nexts[r]);
        sc.push_session_token(950 + r);
        sc.push_session_token(960 + r);
        sc.push_session_token(970 + r);
    }

    // Check A: Multi-candidate HPYP distribution (cold lookup, cursor_hint = -1)
    {
        std::vector<int> hist(branch_ctx.begin(), branch_ctx.end() - 1);
        const int anchor = branch_ctx.back();
        const HpypSuffixDist h = sc.lookup_hpyp_dist(hist, anchor, nullptr, 0, -1, true, 16);
        CHECK(h.n_cands == 3, "Expected 3 branching HPYP cands, got %d", h.n_cands);
        CHECK(!h.cursor_locked, "Cold lookup should not set cursor_locked");
        CHECK(h.best_match_len == 10, "Expected match_len=10, got %d", h.best_match_len);
        CHECK(h.cands[0].tok == 901 && h.cands[1].tok == 902 && h.cands[2].tok == 903,
              "Wrong HPYP ranking: (%d, %d, %d)", h.cands[0].tok, h.cands[1].tok, h.cands[2].tok);
        CHECK(h.cands[0].prob > h.cands[1].prob && h.cands[1].prob > h.cands[2].prob,
              "Non-monotonic HPYP probs: (%.4f, %.4f, %.4f)",
              h.cands[0].prob, h.cands[1].prob, h.cands[2].prob);
        const double psum = h.cands[0].prob + h.cands[1].prob + h.cands[2].prob;
        CHECK(std::fabs(psum - 1.0) < 1e-5, "HPYP probs sum %.7f != 1", psum);
    }

    // Check B: O(1) Cursor Fast-Path at root (d=0) AND mid-block virtual_prefix (d=1..4)
    // Match the first 24 tokens of `passage`: hist = passage[0..22], anchor = passage[23].
    // cursor_hint = arena index of hist.back() = passage_start + 22 -> exp_cursor_p = passage_start + 23.
    std::vector<int> p_hist(passage.begin(), passage.begin() + 23);
    const int p_anchor = passage[23];
    const int32_t cursor_hint = passage_start + 22;

    const HpypSuffixDist h_cold = sc.lookup_hpyp_dist(p_hist, p_anchor, nullptr, 0, -1, true, 16);
    const HpypSuffixDist h_fast = sc.lookup_hpyp_dist(p_hist, p_anchor, nullptr, 0, cursor_hint, true, 16);
    CHECK(h_fast.cursor_locked, "O(1) cursor fast-path did not activate (mlen=%d)", h_fast.best_match_len);
    CHECK(h_fast.n_cands == 1 && h_fast.cands[0].tok == passage[24],
          "O(1) cursor root wrong tok: got %d expected %d", h_fast.cands[0].tok, passage[24]);
    CHECK(std::fabs(h_fast.cands[0].prob - 1.0f) < 1e-6f, "O(1) cursor root prob %.6f != 1.0", h_fast.cands[0].prob);
    CHECK(h_fast.best_match_len >= 24 && h_fast.best_pos == passage_start + 23,
          "O(1) cursor root metadata mismatch: mlen=%d pos=%d", h_fast.best_match_len, h_fast.best_pos);
    CHECK(h_cold.n_cands >= 1 && h_cold.cands[0].tok == h_fast.cands[0].tok &&
          h_cold.cands[0].cont_len == h_fast.cands[0].cont_len,
          "O(1) cursor root disagrees with cold hash-table lookup");
    for (int j = 0; j < h_fast.cands[0].cont_len; ++j) {
        CHECK(h_fast.cands[0].cont[j] == passage[static_cast<size_t>(24 + j)],
              "O(1) cursor cont[%d]=%d != expected %d", j, h_fast.cands[0].cont[j], passage[static_cast<size_t>(24 + j)]);
    }

    // Mid-block virtual_prefix d = 1..4
    for (int d = 1; d <= 4; ++d) {
        int vpref[4]{};
        for (int k = 0; k < d; ++k) vpref[k] = passage[static_cast<size_t>(24 + k)];
        const HpypSuffixDist hm_fast = sc.lookup_hpyp_dist(p_hist, p_anchor, vpref, d, cursor_hint, true, 16);
        const HpypSuffixDist hm_cold = sc.lookup_hpyp_dist(p_hist, p_anchor, vpref, d, -1, true, 16);
        CHECK(hm_fast.cursor_locked, "O(1) cursor mid-block d=%d did not activate", d);
        CHECK(hm_fast.n_cands == 1 && hm_fast.cands[0].tok == passage[static_cast<size_t>(24 + d)],
              "O(1) cursor mid-block d=%d wrong tok: %d vs %d",
              d, hm_fast.cands[0].tok, passage[static_cast<size_t>(24 + d)]);
        CHECK(hm_cold.n_cands >= 1 && hm_cold.cands[0].tok == hm_fast.cands[0].tok,
              "O(1) cursor mid-block d=%d disagrees with cold lookup", d);
    }

    // Check C: Latency benchmark (< 1.0 us average over 20,000 O(1) cursor calls, root + mid-block)
    constexpr int ITERS = 20000;
    const int vpref2[2] = {passage[24], passage[25]};
    volatile int64_t sink = 0;
    // Warmup
    for (int i = 0; i < 500; ++i) {
        const auto r0 = sc.lookup_hpyp_dist(p_hist, p_anchor, nullptr, 0, cursor_hint, true, 16);
        sink += r0.cands[0].tok;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ITERS; ++i) {
        const auto r0 = sc.lookup_hpyp_dist(p_hist, p_anchor, nullptr, 0, cursor_hint, true, 16);
        const auto r2 = sc.lookup_hpyp_dist(p_hist, p_anchor, vpref2, 2, cursor_hint, true, 16);
        sink += r0.cands[0].tok + r2.cands[0].tok;
    }
    const double total_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
    const double avg_us = total_us / static_cast<double>(ITERS * 2);
    CHECK(sink != 0, "Unexpected zero sink");
    CHECK(avg_us < 1.0, "O(1) cursor lookup_hpyp_dist too slow: %.3f us (>= 1.0 us)", avg_us);

    std::printf("  [OK] SuffixCache HPYP + O(1) cursor: root+midblock(d=1..4) exact parity, latency=%.3f us (< 1.0 us)\n",
                avg_us);
    return true;
}

// ============================================================================
// Test 7: BayesRiskM1Gate + OnlineTempCalibrator Causality & Stability
// ============================================================================
bool test_bayes_risk_m1_gate_and_online_temp_calibrator() {
    // --- Part A: BayesRiskM1Gate ---
    {
        BayesRiskM1Gate::Config cfg{};
        cfg.probe_interval = 6;
        BayesRiskM1Gate gate(cfg);

        // Cold prior: init_alpha=5, init_beta=3 -> mean = 0.625, should NOT skip on Apple Silicon roofline timings
        CHECK(std::fabs(gate.accept_mean() - 0.625f) < 1e-4f, "Unexpected cold prior %.4f", gate.accept_mean());
        CHECK(!gate.should_skip_to_m1(20.0f, 23.0f, 26.0f, 34.0f),
              "Cold prior should not prematurely skip to M=1");

        // Sustained drought (0 accepted out of 7 repeatedly) -> triggers M=1 skip
        for (int i = 0; i < 20; ++i) gate.observe(0, 7, 1.5f);
        CHECK(gate.accept_mean() < 0.25f && gate.accept_lcb() < 0.15f,
              "Drought did not reduce posterior: mean=%.3f lcb=%.3f", gate.accept_mean(), gate.accept_lcb());
        CHECK(gate.should_skip_to_m1(20.0f, 24.0f, 28.0f, 36.0f),
              "Gate failed to skip to M=1 during severe drought");

        // Periodic probe_interval recovery: after `probe_interval` skips, MUST return false to re-probe!
        for (int s = 0; s < cfg.probe_interval - 1; ++s) {
            gate.observe_m1_skip();
            CHECK(gate.should_skip_to_m1(20.0f, 24.0f, 28.0f, 36.0f),
                  "Premature probe at skip %d", s + 1);
        }
        gate.observe_m1_skip();
        CHECK(!gate.should_skip_to_m1(20.0f, 24.0f, 28.0f, 36.0f),
              "Gate failed to re-probe at probe_interval=%d", cfg.probe_interval);

        // Recovery on strong speculation (6/7 accepted)
        for (int i = 0; i < 15; ++i) gate.observe(6, 7, 0.5f);
        CHECK(gate.accept_mean() > 0.70f, "Gate failed to recover: mean=%.3f", gate.accept_mean());
        CHECK(!gate.should_skip_to_m1(20.0f, 24.0f, 28.0f, 36.0f),
              "Gate still skipping after strong recovery");

        // High bonus entropy penalty makes skipping trigger at borderline acceptance
        BayesRiskM1Gate g_ent(cfg);
        for (int i = 0; i < 12; ++i) g_ent.observe(1, 7, 1.0f);
        const bool skip_low_ent = g_ent.should_skip_to_m1(20.0f, 34.0f, 38.0f, 0.0f, 0.5f);
        const bool skip_hi_ent  = g_ent.should_skip_to_m1(20.0f, 34.0f, 38.0f, 0.0f, 8.0f);
        CHECK(!skip_low_ent && skip_hi_ent,
              "High bonus entropy discount failed (low=%d hi=%d, lcb=%.3f)",
              skip_low_ent ? 1 : 0, skip_hi_ent ? 1 : 0, g_ent.accept_lcb());

        // select_optimal_m_bucket picks M=1 vs M=4 vs M=8 vs M=16 accurately
        CHECK(BayesRiskM1Gate::select_optimal_m_bucket(1.1f, 1.15f, 1.2f, 20.0f, 24.0f, 28.0f, 36.0f, 16, 1) == 1,
              "select_optimal_m_bucket should pick M=1 when spec yield is tiny");
        CHECK(BayesRiskM1Gate::select_optimal_m_bucket(3.2f, 4.8f, 5.2f, 20.0f, 23.0f, 26.0f, 36.0f, 16, 1) == 8,
              "select_optimal_m_bucket should pick M=8 when M=8 has peak tok/ms");
        CHECK(BayesRiskM1Gate::select_optimal_m_bucket(3.2f, 5.0f, 9.0f, 20.0f, 23.0f, 26.0f, 34.0f, 16, 1) == 16,
              "select_optimal_m_bucket should pick M=16 when M=16 has peak tok/ms");

        // 50,000-step long-horizon numerical stability (bounded mass, zero NaN/Inf)
        for (int i = 0; i < 50000; ++i) {
            gate.observe((i % 5 == 0) ? 7 : 0, 7, (i % 7 == 0) ? std::numeric_limits<float>::quiet_NaN() : 1.2f);
        }
        CHECK(std::isfinite(gate.accept_mean()) && std::isfinite(gate.accept_lcb()),
              "BayesRiskM1Gate produced non-finite value after 50k steps");
    }

    // --- Part B: OnlineTempCalibrator ---
    {
        OnlineTempCalibrator cal;
        // Strict causality: initial beta[d] == 1.0 for all depths; out-of-range returns 1.0 safely
        for (int d = 0; d < OnlineTempCalibrator::MAX_DEPTH; ++d) {
            CHECK(std::fabs(cal.get(d) - 1.0f) < 1e-6f, "Initial beta[%d] != 1.0", d);
        }
        CHECK(std::fabs(cal.get(-1) - 1.0f) < 1e-6f &&
              std::fabs(cal.get(99) - cal.get(OnlineTempCalibrator::MAX_DEPTH - 1)) < 1e-6f,
              "OOB get() clamping check failed");

        // Pure rescaling: beta == 1.0 is identity; arbitrary beta produces valid normalized DraftDist
        const std::vector<double> base_logits = {2.0, 1.0, 0.2, -0.5};
        auto softmax_t = [&](double inv_temp) -> std::vector<double> {
            std::vector<double> p(base_logits.size());
            double mx = -1e300;
            for (size_t i = 0; i < base_logits.size(); ++i) mx = std::max(mx, inv_temp * base_logits[i]);
            double s = 0.0;
            for (size_t i = 0; i < base_logits.size(); ++i) {
                p[i] = std::exp(inv_temp * base_logits[i] - mx);
                s += p[i];
            }
            for (double& v : p) v /= s;
            return p;
        };
        const std::vector<double> p_true = softmax_t(1.0);
        const std::vector<double> q_overconf = softmax_t(2.2);   // too sharp -> beta should decrease < 1.0
        const std::vector<double> q_underconf = softmax_t(0.45); // too flat  -> beta should increase > 1.0
        const int p_ids[4] = {0, 1, 2, 3};

        DraftDist q_in = make_draft_dist(q_overconf, 0);
        DraftDist q_id{};
        OnlineTempCalibrator::apply_beta_rescaling(q_in, 1.0f, q_id);
        for (uint32_t i = 0; i < q_in.count; ++i) {
            CHECK(std::fabs(q_id.cands[i].val - q_in.cands[i].val) < 1e-6f,
                  "apply_beta_rescaling(beta=1.0) altered cand %u", i);
        }

        // Causality check: updating depth 0 MUST NOT alter depth 1, and reading before update sees prior beta!
        const float b0_before = cal.get(0);
        const float b1_before = cal.get(1);
        for (int step = 0; step < 60; ++step) {
            cal.update_depth(0, p_ids, p_true.data(), 4, make_draft_dist(q_overconf, 0), 0.04f);
        }
        CHECK(std::fabs(cal.get(1) - b1_before) < 1e-6f, "update_depth(0) leaked into depth 1");
        CHECK(cal.get(0) < b0_before - 0.10f && cal.get(0) >= cal.min_beta - 1e-6f,
              "Overconfident draft did not drive beta[0] downward: %.4f", cal.get(0));

        // Underconfident draft at depth 1 drives beta[1] upward toward max_beta
        for (int step = 0; step < 60; ++step) {
            cal.update_depth(1, p_ids, p_true.data(), 4, make_draft_dist(q_underconf, 0), 0.04f);
        }
        CHECK(cal.get(1) > 1.10f && cal.get(1) <= cal.max_beta + 1e-6f,
              "Underconfident draft did not drive beta[1] upward: %.4f", cal.get(1));

        // Verify rescaled acceptance sum_v min(p(v), q_beta(v)) STRICTLY improved on both depths!
        auto overlap = [&](const DraftDist& q) -> double {
            double acc = 0.0;
            for (uint32_t i = 0; i < q.count; ++i) {
                acc += std::min(p_true[q.cands[i].id], static_cast<double>(q.cands[i].val));
            }
            return acc;
        };
        DraftDist q_over_cal{}, q_under_cal{};
        const DraftDist q_over_raw = make_draft_dist(q_overconf, 0);
        const DraftDist q_under_raw = make_draft_dist(q_underconf, 0);
        OnlineTempCalibrator::apply_beta_rescaling(q_over_raw, cal.get(0), q_over_cal);
        OnlineTempCalibrator::apply_beta_rescaling(q_under_raw, cal.get(1), q_under_cal);
        CHECK(overlap(q_over_cal) > overlap(q_over_raw) + 0.02,
              "Calibrated overconfident draft failed to lift acceptance: %.4f vs %.4f",
              overlap(q_over_cal), overlap(q_over_raw));
        CHECK(overlap(q_under_cal) > overlap(q_under_raw) + 0.02,
              "Calibrated underconfident draft failed to lift acceptance: %.4f vs %.4f",
              overlap(q_under_cal), overlap(q_under_raw));

        // Degenerate / NaN / OOB inputs must never corrupt state
        DraftDist q_bad{};
        q_bad.count = 3;
        q_bad.cands[0] = LogitCand{std::numeric_limits<float>::quiet_NaN(), 0u};
        q_bad.cands[1] = LogitCand{-1.0f, 1u};
        q_bad.cands[2] = LogitCand{std::numeric_limits<float>::infinity(), 2u};
        const float b0_saved = cal.get(0);
        cal.update_depth(0, p_ids, p_true.data(), 4, q_bad, 0.04f);
        cal.update_depth(-5, p_ids, p_true.data(), 4, q_over_raw, 0.04f);
        cal.update_depth(99, p_ids, p_true.data(), 4, q_over_raw, 0.04f);
        CHECK(std::fabs(cal.get(0) - b0_saved) < 1e-6f && std::isfinite(cal.get(0)),
              "Degenerate input corrupted OnlineTempCalibrator beta[0]");

        std::printf("  [OK] BayesRiskM1Gate + OnlineTempCalibrator: overconf_beta=%.3f (acc %.3f->%.3f), underconf_beta=%.3f (acc %.3f->%.3f)\n",
                    cal.get(0), overlap(q_over_raw), overlap(q_over_cal),
                    cal.get(1), overlap(q_under_raw), overlap(q_under_cal));
    }
    return true;
}

// ============================================================================
// Test 8: PrefixCacheManager True-LRU Regression (Disk try_restore + RAM touch_prefix)
// ============================================================================
bool test_prefix_cache_true_lru() {
    namespace fs = std::filesystem;

    struct TempDirGuard {
        fs::path root;
        explicit TempDirGuard(fs::path p) : root(std::move(p)) {
            std::error_code ec;
            fs::remove_all(root, ec);
            fs::create_directories(root, ec);
        }
        ~TempDirGuard() {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    };

    static constexpr uint64_t kLruPayloadBytes = 256ull * 1024ull;

    class LruStubModel final : public Model {
    public:
        LruStubModel() {
            info_.arch = "qwen38_test_lru";
            info_.model_dir = "/tmp/rawmetal_lru_stub_model";
            info_.quant_desc = "Q4 + KV4";
            info_.vocab_size = 1024;
            info_.hidden_size = 256;
            info_.num_layers = 1;
            info_.num_visits = 0;
            info_.max_seq_len = 4096;
            info_.mapped_weight_bytes = 1024;
        }

        const ModelInfo& info() const override { return info_; }
        void reset() override { pos_ = 0; }
        int position() const override { return pos_; }
        const float* forward(const int*, int n_tokens, int*, StepStats*) override {
            pos_ += n_tokens;
            return nullptr;
        }
        int forward_greedy(int, StepStats*) override {
            ++pos_;
            return 0;
        }

        bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override {
            std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
            if (!ofs) return false;
            PrefixCacheHeader hdr{};
            std::memcpy(hdr.magic, "MICACHE1", 8);
            hdr.model_hash = compute_model_hash(info_);
            hdr.pos = static_cast<uint32_t>(tokens.size());
            hdr.reserved = 0u;
            hdr.state_bytes = kLruPayloadBytes;
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(tokens.data()),
                      static_cast<std::streamsize>(tokens.size() * sizeof(int)));
            std::vector<uint8_t> payload(static_cast<size_t>(kLruPayloadBytes), 0xA5u);
            ofs.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size()));
            return ofs.good();
        }

        bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) return false;
            PrefixCacheHeader hdr{};
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!ifs || std::memcmp(hdr.magic, "MICACHE1", 8) != 0) return false;
            if (hdr.model_hash != compute_model_hash(info_) || hdr.pos == 0u) return false;
            out_tokens.resize(hdr.pos);
            ifs.read(reinterpret_cast<char*>(out_tokens.data()),
                     static_cast<std::streamsize>(static_cast<size_t>(hdr.pos) * sizeof(int)));
            if (!ifs) return false;
            ifs.seekg(0, std::ios::end);
            const std::streamoff fsz = ifs.tellg();
            const uint64_t need = sizeof(PrefixCacheHeader) +
                                  static_cast<uint64_t>(hdr.pos) * sizeof(int) + hdr.state_bytes;
            if (fsz < 0 || static_cast<uint64_t>(fsz) < need) return false;
            pos_ = static_cast<int>(hdr.pos);
            return true;
        }

    private:
        ModelInfo info_{};
        int pos_ = 0;
    };

    const fs::path base_tmp = fs::path("/tmp") / ("rawmetal_test_lru_" + std::to_string(static_cast<long>(getpid())));
    TempDirGuard tmp_guard(base_tmp);

    LruStubModel model;
    constexpr size_t kTokLen = 64u;
    const uint64_t file_size = sizeof(PrefixCacheHeader) +
                               static_cast<uint64_t>(kTokLen) * sizeof(int) +
                               kLruPayloadBytes;

    // Exact match to PrefixCacheManager::estimate_checkpoint_bytes(info_, kTokLen, 0):
    //   num_layers=1, quant_desc="Q4 + KV4" -> fixed_state=2 MiB, per_tok_kv=max(4096, 20480*1/64)=4096 B/tok.
    const uint64_t est_incoming =
        (sizeof(PrefixCacheHeader) + sizeof(MultimodalCacheMeta) + sizeof(MicacheV3Ext) +
         static_cast<uint64_t>(kTokLen) * sizeof(int) + 16ull) +
        (1ull * 2ull * 1024ull * 1024ull) +
        (static_cast<uint64_t>(kTokLen) * 4096ull);
    // Budget after subtracting est_incoming = 1.5 * file_size: holds 1 existing file, evicts 1 of 2 on save C!
    const uint64_t max_bytes = est_incoming + file_size + (file_size / 2ull);

    std::vector<int> toks_A(kTokLen), toks_B(kTokLen), toks_C(kTokLen);
    for (size_t i = 0; i < kTokLen; ++i) {
        toks_A[i] = 1000 + static_cast<int>(i);
        toks_B[i] = 2000 + static_cast<int>(i);
        toks_C[i] = 3000 + static_cast<int>(i);
    }

    const uint64_t mhash = compute_model_hash(model.info());
    auto ckpt_path = [&](const fs::path& dir, const std::vector<int>& toks) -> fs::path {
        return dir / token_prefix_filename(mhash, toks);
    };

    // (a) Disk-hit LRU via try_restore()
    {
        const fs::path dir_a = base_tmp / "disk_hit";
        PrefixCacheManager cache(dir_a.string(), max_bytes);

        CHECK(cache.save(model, toks_A), "Case (a): failed to save checkpoint A");
        CHECK(cache.save(model, toks_B), "Case (a): failed to save checkpoint B");
        const fs::path pA = ckpt_path(dir_a, toks_A);
        const fs::path pB = ckpt_path(dir_a, toks_B);
        const fs::path pC = ckpt_path(dir_a, toks_C);
        CHECK(fs::exists(pA) && fs::exists(pB), "Case (a): A and B must both exist before backdating");
        CHECK(fs::file_size(pA) == file_size, "Case (a): unexpected A size %llu vs %llu",
              static_cast<unsigned long long>(fs::file_size(pA)),
              static_cast<unsigned long long>(file_size));

        const auto now = fs::file_time_type::clock::now();
        fs::last_write_time(pA, now - std::chrono::seconds(120));
        fs::last_write_time(pB, now - std::chrono::seconds(60));
        CHECK(fs::last_write_time(pA) < fs::last_write_time(pB), "Case (a): backdate A < B failed");

        std::vector<int> prompt_A = toks_A;
        prompt_A.push_back(9999); // try_restore requires cached prefix strictly shorter than prompt
        std::vector<int> restored;
        const int n_rest = cache.try_restore(model, prompt_A, restored);
        CHECK(n_rest == static_cast<int>(kTokLen) && restored == toks_A,
              "Case (a): try_restore expected %zu tokens matching A, got %d", kTokLen, n_rest);
        CHECK(fs::last_write_time(pA) > fs::last_write_time(pB),
              "Case (a): try_restore did not refresh A mtime above B");

        CHECK(cache.save(model, toks_C), "Case (a): failed to save checkpoint C");
        CHECK(fs::exists(pA), "Case (a): MRU checkpoint A was evicted!");
        CHECK(!fs::exists(pB), "Case (a): LRU checkpoint B should have been evicted!");
        CHECK(fs::exists(pC), "Case (a): newly saved checkpoint C missing!");
    }

    // (b) RAM-hit LRU via touch_prefix() (no try_restore() call!)
    {
        const fs::path dir_b = base_tmp / "ram_touch";
        PrefixCacheManager cache(dir_b.string(), max_bytes);

        CHECK(cache.save(model, toks_A), "Case (b): failed to save checkpoint A");
        CHECK(cache.save(model, toks_B), "Case (b): failed to save checkpoint B");
        const fs::path pA = ckpt_path(dir_b, toks_A);
        const fs::path pB = ckpt_path(dir_b, toks_B);
        const fs::path pC = ckpt_path(dir_b, toks_C);
        CHECK(fs::exists(pA) && fs::exists(pB), "Case (b): A and B must both exist before backdating");

        const auto now = fs::file_time_type::clock::now();
        fs::last_write_time(pA, now - std::chrono::seconds(120));
        fs::last_write_time(pB, now - std::chrono::seconds(60));
        CHECK(fs::last_write_time(pA) < fs::last_write_time(pB), "Case (b): backdate A < B failed");

        CHECK(!cache.touch_prefix(model, toks_C), "Case (b): touch_prefix should return false for unsaved C");
        CHECK(cache.touch_prefix(model, toks_A), "Case (b): touch_prefix should return true for saved A");
        CHECK(fs::last_write_time(pA) > fs::last_write_time(pB),
              "Case (b): touch_prefix did not refresh A mtime above B");

        CHECK(cache.save(model, toks_C), "Case (b): failed to save checkpoint C");
        CHECK(fs::exists(pA), "Case (b): RAM-touched MRU checkpoint A was evicted!");
        CHECK(!fs::exists(pB), "Case (b): LRU checkpoint B should have been evicted!");
        CHECK(fs::exists(pC), "Case (b): newly saved checkpoint C missing!");
    }

    // (c) Identical-prompt N - 1 prefix reuse invariant:
    //     try_restore() requires strictly shorter prefix (< prompt.size()) so the final prompt
    //     token still runs forward() for logits. Saving length N returns 0 on identical toks_N,
    //     whereas saving N - 1 (toks_N[0 .. N-2]) restores all N - 1 tokens cleanly!
    {
        const fs::path dir_c = base_tmp / "n_minus_1_reuse";
        PrefixCacheManager cache(dir_c.string(), max_bytes * 4ull);

        const std::vector<int>& toks_N = toks_A; // length N = kTokLen
        const std::vector<int> toks_N_minus_1(toks_N.begin(), toks_N.end() - 1);
        std::vector<int> restored;

        CHECK(cache.save(model, toks_N), "Case (c): failed to save length-N checkpoint");
        const int n_exact = cache.try_restore(model, toks_N, restored);
        CHECK(n_exact == 0 && restored.empty(),
              "Case (c): length-N checkpoint must return 0 for identical length-N prompt, got %d", n_exact);

        CHECK(cache.save(model, toks_N_minus_1), "Case (c): failed to save length-(N-1) checkpoint");
        const int n_m1 = cache.try_restore(model, toks_N, restored);
        CHECK(n_m1 == static_cast<int>(kTokLen - 1u) && restored == toks_N_minus_1,
              "Case (c): length-(N-1) checkpoint expected %zu restored tokens on identical prompt, got %d",
              kTokLen - 1u, n_m1);
    }

    std::printf("  [OK] PrefixCacheManager true-LRU: disk try_restore, RAM touch_prefix & N-1 reuse invariant PASS\n");
    return true;
}

// ============================================================================
// Test 9: Adaptive M=2..8 Cost Curve + BayesRiskM1Gate t2_ms + Monotonic Calibration
// ============================================================================
bool test_adaptive_m2_to_m8_cost_and_calibration() {
    // Part A: BayesRiskM1Gate with t2_ms evaluates M=2 before throttling to M=1,
    // and consec_skips() tracks & resets cleanly around probe_interval=4.
    {
        BayesRiskM1Gate gate; // default probe_interval = 4
        for (int i = 0; i < 6; ++i) gate.observe(0, 7, 1.0f);
        // Tune acceptance into the ~0.26 band where M=4 (56ms) & M=8 (66ms) lose to M=1 (38ms),
        // while fast qmv_mr+reg4d M=2 (44ms) still beats M=1: (1+0.26)/44 = 0.0286 > 1/38 = 0.0263.
        BayesRiskM1Gate g2;
        for (int i = 0; i < 4; ++i) g2.observe(1, 7, 1.0f);
        for (int i = 0; i < 6; ++i) g2.observe(0, 7, 1.0f);
        const float lcb = g2.accept_lcb();
        CHECK(lcb > 0.10f && lcb < 0.35f, "Unexpected borderline lcb=%.3f", lcb);
        // Choose t1, t2, t4, t8 so (1+lcb)/t2 > 1/t1 while (1+lcb+lcb^2+lcb^3)/t4 < 1/t1:
        const float t1 = 38.0f;
        const float t2 = t1 * (1.0f + 0.5f * lcb);       // strictly dominated by M=2
        const float t4 = t1 * (1.0f + 2.5f * lcb + 0.25f); // M=4 loses to M=1
        const float t8 = t4 * 1.25f;
        CHECK(g2.should_skip_to_m1(t1, t4, t8, 0.0f, -1.0f, 1.0f, 0.0f),
              "Without t2_ms, gate should skip to M=1 when M=4/8 lose");
        CHECK(!g2.should_skip_to_m1(t1, t4, t8, 0.0f, -1.0f, 1.0f, t2),
              "With fast M=2 t2_ms=%.2f, gate must prefer M=2 over M=1 (lcb=%.3f)", t2, lcb);

        // Verify consec_skips() getter increments on observe_m1_skip() and resets on observe()
        CHECK(gate.consec_skips() == 0, "Expected consec_skips==0 initially");
        gate.observe_m1_skip();
        gate.observe_m1_skip();
        CHECK(gate.consec_skips() == 2, "Expected consec_skips==2, got %d", gate.consec_skips());
        gate.observe(1, 3, 1.0f);
        CHECK(gate.consec_skips() == 0, "Expected consec_skips==0 after observe(), got %d", gate.consec_skips());
    }

    // Part B: SubmodularTreeDP::build_dflash_btv_tree (T==0, M_min=2..M_max=8) with realistic 67k
    // reg4d+qmv_mr per-M cost table preserves M=8 on confident streaks even at low est_accept_rate=0.20,
    // and shrinks cleanly to M<=4 on uncertain flat guesses!
    {
        // Realistic 67k Qwen3.8-27B DFlash2 cost curve (verify + gdn + cb1 = 4.8ms)
        float T_ms[17]{};
        T_ms[0] = 1.0f;
        T_ms[1] = 38.2f;
        T_ms[2] = 47.2f;
        T_ms[3] = 53.5f;
        T_ms[4] = 55.4f;
        T_ms[5] = 60.0f;
        T_ms[6] = 66.1f;
        T_ms[7] = 66.1f;
        T_ms[8] = 66.1f;

        SubmodularTreeDP dp;
        WideDag dag;
        DraftDist out_dists[16];

        // Case 1: High-confidence boilerplate streak (q=0.94 across all 7 depths) despite low est_accept_rate=0.20
        DraftDist df_sharp[7]{};
        for (int d = 0; d < 7; ++d) {
            df_sharp[d] = make_draft_dist({0.94, 0.03, 0.02, 0.01}, 0);
        }
        auto bigram_sharp = [&](int child_depth_idx, int, DraftDist& out_q) -> bool {
            if (child_depth_idx >= 1 && child_depth_idx < 7) {
                out_q = df_sharp[child_depth_idx];
                return true;
            }
            return false;
        };
        const BtvTreeResult r_sharp = dp.build_dflash_btv_tree(
            dag, /*root_tok=*/0, /*base_pos=*/67000u, /*spine_len=*/7,
            T_ms, /*sampled=*/false, /*sampler=*/nullptr,
            df_sharp, out_dists, 16, bigram_sharp,
            /*M_max=*/8u, /*M_min=*/2u,
            nullptr, 0, nullptr, nullptr, -1, false,
            BtvTreeMode::GREEDY_PQ, nullptr, /*est_accept_rate=*/0.20f);
        CHECK(r_sharp.dp.best_m == 8u,
              "Monotonic calibration failed: sharp q=0.94 streak truncated to M=%u (expected 8) at est=0.20",
              r_sharp.dp.best_m);

        // Case 2: High-entropy 12-way flat distribution (q_top1 = 1/12 = 0.083) at 67k with est=0.18 -> downsizes to M<=4!
        const std::vector<double> p_flat(12, 1.0 / 12.0);
        DraftDist df_flat[7]{};
        for (int d = 0; d < 7; ++d) {
            df_flat[d] = make_draft_dist(p_flat, 0);
        }
        auto bigram_flat = [&](int child_depth_idx, int, DraftDist& out_q) -> bool {
            if (child_depth_idx >= 1 && child_depth_idx < 7) {
                out_q = df_flat[child_depth_idx];
                return true;
            }
            return false;
        };
        const BtvTreeResult r_flat = dp.build_dflash_btv_tree(
            dag, /*root_tok=*/0, /*base_pos=*/67000u, /*spine_len=*/7,
            T_ms, /*sampled=*/false, /*sampler=*/nullptr,
            df_flat, out_dists, 16, bigram_flat,
            /*M_max=*/8u, /*M_min=*/2u,
            nullptr, 0, nullptr, nullptr, -1, false,
            BtvTreeMode::GREEDY_PQ, nullptr, /*est_accept_rate=*/0.18f);
        CHECK(r_flat.dp.best_m >= 2u && r_flat.dp.best_m <= 4u,
              "Flat q=0.18 distribution at 67k failed to downsize (got M=%u, expected 2..4)",
              r_flat.dp.best_m);

        std::printf("  [OK] Adaptive M=2..8 cost + t2_ms gate + monotonic cal: sharp->M=%u, flat@67k->M=%u\n",
                    r_sharp.dp.best_m, r_flat.dp.best_m);
    }
    return true;
}

void run_test(const char* name, bool (*fn)()) {
    std::printf("[RUN ] %s\n", name);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = fn();
    const double ms = elapsed_ms(t0);
    if (ok) {
        g_passed++;
        std::printf("[PASS] %s (%.1f ms)\n", name, ms);
    } else {
        g_failed++;
        std::printf("[FAIL] %s (%.1f ms)\n", name, ms);
    }
}

} // namespace

int main() {
    std::printf("=== Wave 1 CPU Regression & Losslessness Suite ===\n");
    run_test("1. CanOT2-BTV exact enumeration + 200k MC chi-squared", test_canot2_btv_exact_and_mc);
    run_test("2. KH-BTV exact enumeration + 200k MC chi-squared", test_kh_btv_exact_and_mc);
    run_test("3. verify_linear_block exact + 200k MC + penalties & EOS", test_verify_linear_block_exact_mc_and_penalties);
    run_test("4. HPYP Suffix-DFlash fusion exact + 200k MC (root+midblock)", test_hpyp_suffix_dflash_fusion_exact_and_mc);
    run_test("5. #142 Adversarial X_0-conditioned dflash_dists[1..6] (200k MC)", test_adversarial_x0_conditioned_dflash_dists_142);
    run_test("6. SuffixCache O(1) cursor fast-path + lookup_hpyp_dist (<1 us)", test_suffix_cache_hpyp_cursor_and_latency);
    run_test("7. BayesRiskM1Gate + OnlineTempCalibrator causality & stability", test_bayes_risk_m1_gate_and_online_temp_calibrator);
    run_test("8. PrefixCacheManager true-LRU (disk try_restore + RAM touch_prefix)", test_prefix_cache_true_lru);
    run_test("9. Adaptive M=2..8 cost curve + BayesRiskM1Gate t2_ms + monotonic cal", test_adaptive_m2_to_m8_cost_and_calibration);

    std::printf("=== Summary: %d passed, %d failed ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
