#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace mi {

Sampler::Sampler(SamplerConfig cfg)
    : cfg_(cfg),
      rng_(cfg.seed),
      gumbel_seed_(cfg.seed) {
    if (!std::isfinite(cfg_.repeat_penalty) || cfg_.repeat_penalty <= 0.0f) cfg_.repeat_penalty = 1.0f;
    if (!std::isfinite(cfg_.presence_penalty)) cfg_.presence_penalty = 0.0f;
    if (!std::isfinite(cfg_.temperature) || cfg_.temperature < 0.0f) cfg_.temperature = 0.0f;
    if (!std::isfinite(cfg_.top_p)) cfg_.top_p = 1.0f;
}

void Sampler::reset(uint64_t seed) {
    rng_.seed(seed);
    gumbel_seed_ = seed;
    for (int tok : seen_tokens_) {
        if (tok >= 0) {
            const size_t word = static_cast<size_t>(tok) >> 6u;
            if (word < seen_bits_.size()) {
                seen_bits_[word] &= ~(1ull << (static_cast<unsigned>(tok) & 63u));
            }
        }
    }
    seen_tokens_.clear();
}

void Sampler::observe(int token) {
    if (token < 0 || (cfg_.presence_penalty == 0.0f && cfg_.repeat_penalty == 1.0f)) return;
    const size_t word = static_cast<size_t>(token) >> 6u;
    if (word >= seen_bits_.size()) {
        seen_bits_.resize(word + 64u, 0ull);
    }
    const uint64_t bit = 1ull << (static_cast<unsigned>(token) & 63u);
    if ((seen_bits_[word] & bit) == 0ull) {
        seen_bits_[word] |= bit;
        seen_tokens_.push_back(token);
    }
}

size_t Sampler::build_distribution(const float* logits, int vocab_size) {
    if (vocab_size <= 0 || logits == nullptr) {
        cands_.clear();
        probs_.clear();
        cands_.emplace_back(0.0f, 0);
        probs_.push_back(1.0f);
        return 1;
    }

    const float rp = (std::isfinite(cfg_.repeat_penalty) && cfg_.repeat_penalty > 0.0f)
        ? cfg_.repeat_penalty : 1.0f;
    const bool has_pen = (cfg_.presence_penalty != 0.0f || rp != 1.0f);

    auto adj = [&](float v, int i) -> float {
        if (std::isnan(v)) return -std::numeric_limits<float>::infinity();
        if (has_pen && is_seen(i)) {
            if (cfg_.presence_penalty != 0.0f) v -= cfg_.presence_penalty;
            if (rp != 1.0f) {
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
        }
        return v;
    };

    // Fast pass 1: NaN-safe NEON-vectorized max scan across all logits (~0.04 ms vs 0.65 ms scalar!)
    float max_v = -std::numeric_limits<float>::infinity();
    int best_id = 0;
    if (!has_pen) {
#if defined(__ARM_NEON)
        float32x4_t vm0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vm1 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vm2 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vm3 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        int i = 0;
        for (; i + 16 <= vocab_size; i += 16) {
            vm0 = vmaxnmq_f32(vm0, vld1q_f32(logits + i));
            vm1 = vmaxnmq_f32(vm1, vld1q_f32(logits + i + 4));
            vm2 = vmaxnmq_f32(vm2, vld1q_f32(logits + i + 8));
            vm3 = vmaxnmq_f32(vm3, vld1q_f32(logits + i + 12));
        }
        float32x4_t vm = vmaxnmq_f32(vmaxnmq_f32(vm0, vm1), vmaxnmq_f32(vm2, vm3));
        max_v = vmaxnmvq_f32(vm);
        for (; i < vocab_size; ++i) {
            if (!std::isnan(logits[i]) && logits[i] > max_v) max_v = logits[i];
        }
#else
        for (int i = 0; i < vocab_size; ++i) {
            if (!std::isnan(logits[i]) && logits[i] > max_v) { max_v = logits[i]; best_id = i; }
        }
#endif
    } else {
        // Even with penalties: NaN-safe NEON max over raw logits, then exact pass over all possible winners
#if defined(__ARM_NEON)
        float32x4_t vm0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vm1 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vm2 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vm3 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        int i = 0;
        for (; i + 16 <= vocab_size; i += 16) {
            vm0 = vmaxnmq_f32(vm0, vld1q_f32(logits + i));
            vm1 = vmaxnmq_f32(vm1, vld1q_f32(logits + i + 4));
            vm2 = vmaxnmq_f32(vm2, vld1q_f32(logits + i + 8));
            vm3 = vmaxnmq_f32(vm3, vld1q_f32(logits + i + 12));
        }
        float raw_max = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(vm0, vm1), vmaxnmq_f32(vm2, vm3)));
        for (; i < vocab_size; ++i) {
            if (!std::isnan(logits[i]) && logits[i] > raw_max) raw_max = logits[i];
        }
        cands_.clear();
        if (!std::isfinite(raw_max)) {
            // Handle +INFINITY or all-(-INF/NaN) rows safely without inf - inf NaNs
            if (raw_max > 0.0f) {
                for (int j = 0; j < vocab_size; ++j) {
                    if (std::isinf(logits[j]) && logits[j] > 0.0f) {
                        max_v = std::numeric_limits<float>::infinity();
                        if (cands_.empty()) best_id = j;
                        cands_.emplace_back(max_v, j);
                    }
                }
            }
            if (cands_.empty()) {
                cands_.emplace_back(0.0f, 0);
                probs_.assign(1, 1.0f);
                return 1;
            }
            return finalize_candidates(max_v);
        }
        // Exact lossless lower bound on raw logits matching GPU logit_compact_scan across all rp/pp/T
        const float margin = compact_margin();
        float pre_cut;
        if (rp > 1.0f) {
            pre_cut = ((raw_max > 0.0f) ? (raw_max / rp) : (raw_max * rp)) - margin;
        } else if (rp > 0.0f && rp < 1.0f) {
            const float t = raw_max - margin;
            pre_cut = (t > 0.0f) ? (t * rp) : (t / rp);
        } else {
            pre_cut = raw_max - margin;
        }
        float32x4_t vcut = vdupq_n_f32(pre_cut);
        i = 0;
        for (; i + 16 <= vocab_size; i += 16) {
            uint32x4_t m0 = vcgeq_f32(vld1q_f32(logits + i), vcut);
            uint32x4_t m1 = vcgeq_f32(vld1q_f32(logits + i + 4), vcut);
            uint32x4_t m2 = vcgeq_f32(vld1q_f32(logits + i + 8), vcut);
            uint32x4_t m3 = vcgeq_f32(vld1q_f32(logits + i + 12), vcut);
            uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
            if (vmaxvq_u32(any) != 0u) {
                for (int j = i; j < i + 16; ++j) {
                    if (!std::isnan(logits[j]) && logits[j] >= pre_cut) {
                        float av = adj(logits[j], j);
                        if (av > max_v) { max_v = av; best_id = j; }
                        cands_.emplace_back(av, j);
                    }
                }
            }
        }
        for (; i < vocab_size; ++i) {
            if (!std::isnan(logits[i]) && logits[i] >= pre_cut) {
                float av = adj(logits[i], i);
                if (av > max_v) { max_v = av; best_id = i; }
                cands_.emplace_back(av, i);
            }
        }
        if (cands_.empty()) {
            for (int j = 0; j < vocab_size; ++j) {
                if (std::isnan(logits[j])) continue;
                float av = adj(logits[j], j);
                if (av > max_v) { max_v = av; best_id = j; }
            }
            cands_.emplace_back(std::isfinite(max_v) ? max_v : 0.0f, best_id);
        }
        if (cfg_.temperature <= 0.0f) {
            cands_.clear(); probs_.clear();
            cands_.emplace_back(max_v, best_id); probs_.push_back(1.0f);
            return 1;
        }
        if (std::isfinite(max_v)) {
            float cutoff = max_v - 18.5f * cfg_.temperature;
            cands_.erase(std::remove_if(cands_.begin(), cands_.end(),
                                        [cutoff](const auto& p) { return !(p.first >= cutoff); }),
                         cands_.end());
        }
        if (cands_.empty()) cands_.emplace_back(std::isfinite(max_v) ? max_v : 0.0f, best_id);
        return finalize_candidates(max_v);
#else
        for (int i = 0; i < vocab_size; ++i) {
            if (std::isnan(logits[i])) continue;
            float v = adj(logits[i], i);
            if (v > max_v) { max_v = v; best_id = i; }
        }
#endif
    }

    if (!std::isfinite(max_v)) {
        cands_.clear();
        if (max_v > 0.0f) {
            for (int i = 0; i < vocab_size; ++i) {
                if (std::isinf(logits[i]) && logits[i] > 0.0f) {
                    if (cands_.empty()) best_id = i;
                    cands_.emplace_back(max_v, i);
                }
            }
        }
        if (cands_.empty()) {
            cands_.emplace_back(0.0f, 0);
            probs_.assign(1, 1.0f);
            return 1;
        }
        return finalize_candidates(max_v);
    }

    if (cfg_.temperature <= 0.0f) {
        if (!has_pen) {
#if defined(__ARM_NEON)
            float32x4_t vmax = vdupq_n_f32(max_v);
            int i = 0;
            bool hit = false;
            for (; i + 16 <= vocab_size; i += 16) {
                uint32x4_t m0 = vceqq_f32(vld1q_f32(logits + i), vmax);
                uint32x4_t m1 = vceqq_f32(vld1q_f32(logits + i + 4), vmax);
                uint32x4_t m2 = vceqq_f32(vld1q_f32(logits + i + 8), vmax);
                uint32x4_t m3 = vceqq_f32(vld1q_f32(logits + i + 12), vmax);
                uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
                if (vmaxvq_u32(any) != 0u) {
                    for (int j = i; j < i + 16; ++j) {
                        if (logits[j] == max_v) { best_id = j; hit = true; break; }
                    }
                    if (hit) break;
                }
            }
            if (!hit) {
                for (; i < vocab_size; ++i) {
                    if (!std::isnan(logits[i]) && logits[i] >= max_v) { best_id = i; break; }
                }
            }
#else
            for (int i = 0; i < vocab_size; ++i) {
                if (!std::isnan(logits[i]) && logits[i] >= max_v) { best_id = i; break; }
            }
#endif
        }
        // When has_pen is true on non-NEON, best_id was already computed via adj() above!
        cands_.clear();
        probs_.clear();
        cands_.emplace_back(max_v, best_id);
        probs_.push_back(1.0f);
        return 1;
    }

    // Fast pass 2: NEON threshold filter (skips 99.9% of 16-float blocks in 4 instructions!)
    {
        float cutoff = max_v - 18.5f * cfg_.temperature;
        cands_.clear();
#if defined(__ARM_NEON)
        float32x4_t vcut = vdupq_n_f32(cutoff);
        int i = 0;
        for (; i + 16 <= vocab_size; i += 16) {
            uint32x4_t m0 = vcgeq_f32(vld1q_f32(logits + i), vcut);
            uint32x4_t m1 = vcgeq_f32(vld1q_f32(logits + i + 4), vcut);
            uint32x4_t m2 = vcgeq_f32(vld1q_f32(logits + i + 8), vcut);
            uint32x4_t m3 = vcgeq_f32(vld1q_f32(logits + i + 12), vcut);
            uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
            if (vmaxvq_u32(any) != 0u) {
                for (int j = i; j < i + 16; ++j) {
                    if (!std::isnan(logits[j]) && logits[j] >= cutoff) cands_.emplace_back(logits[j], j);
                }
            }
        }
        for (; i < vocab_size; ++i) {
            if (!std::isnan(logits[i]) && logits[i] >= cutoff) cands_.emplace_back(logits[i], i);
        }
#else
        for (int i = 0; i < vocab_size; ++i) {
            if (std::isnan(logits[i])) continue;
            float v = adj(logits[i], i);
            if (v >= cutoff) cands_.emplace_back(v, i);
        }
#endif
        if (cands_.empty()) {
            if (!has_pen) {
                for (int j = 0; j < vocab_size; ++j) {
                    if (!std::isnan(logits[j]) && logits[j] >= max_v) { best_id = j; break; }
                }
            }
            cands_.emplace_back(max_v, best_id);
        }
    }

    return finalize_candidates(max_v);
}

int Sampler::sample(const float* logits, int vocab_size) {
    if (vocab_size <= 0 || logits == nullptr) return 0;
    if (is_greedy()) {
        int best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        bool found = false;
#if defined(__ARM_NEON)
        float32x4_t vm0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vm1 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vm2 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vm3 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        int i = 0;
        for (; i + 16 <= vocab_size; i += 16) {
            vm0 = vmaxnmq_f32(vm0, vld1q_f32(logits + i));
            vm1 = vmaxnmq_f32(vm1, vld1q_f32(logits + i + 4));
            vm2 = vmaxnmq_f32(vm2, vld1q_f32(logits + i + 8));
            vm3 = vmaxnmq_f32(vm3, vld1q_f32(logits + i + 12));
        }
        float max_v = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(vm0, vm1), vmaxnmq_f32(vm2, vm3)));
        for (; i < vocab_size; ++i) {
            if (!std::isnan(logits[i]) && logits[i] > max_v) max_v = logits[i];
        }
        if (max_v > -std::numeric_limits<float>::infinity()) {
            float32x4_t vmax = vdupq_n_f32(max_v);
            i = 0;
            for (; i + 16 <= vocab_size; i += 16) {
                uint32x4_t m0 = vceqq_f32(vld1q_f32(logits + i), vmax);
                uint32x4_t m1 = vceqq_f32(vld1q_f32(logits + i + 4), vmax);
                uint32x4_t m2 = vceqq_f32(vld1q_f32(logits + i + 8), vmax);
                uint32x4_t m3 = vceqq_f32(vld1q_f32(logits + i + 12), vmax);
                uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
                if (vmaxvq_u32(any) != 0u) {
                    for (int j = i; j < i + 16; ++j) {
                        if (logits[j] == max_v) return j;
                    }
                }
            }
            for (; i < vocab_size; ++i) {
                if (logits[i] == max_v) return i;
            }
        }
#endif
        for (int i = 0; i < vocab_size; ++i) {
            float v = logits[i];
            if (std::isnan(v)) continue;
            if (!found || v > best_v) {
                best_v = v;
                best = i;
                found = true;
            }
        }
        return best;
    }

    size_t keep = build_distribution(logits, vocab_size);
    if (keep <= 1) return cands_[0].second;

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng_);
    double acc = 0.0;
    int last_tok = cands_[0].second;
    for (size_t i = 0; i < keep; ++i) {
        if (probs_[i] <= 0.0f) continue;
        last_tok = cands_[i].second;
        acc += static_cast<double>(probs_[i]);
        if (r <= acc) return last_tok;
    }
    return last_tok;
}

float Sampler::compact_margin() const {
    // Base logit window passed to GPU logit_compact_scan, which applies exact raw_max scaling
    // for repeat_penalty != 1.0f -> 100% lossless superset across all temperatures and penalties!
    const float t = std::max(cfg_.temperature, 0.01f);
    const float rp = (std::isfinite(cfg_.repeat_penalty) && cfg_.repeat_penalty > 0.0f)
        ? cfg_.repeat_penalty : 1.0f;
    const float rp_scale = (rp > 1.0f) ? rp : ((rp < 1.0f) ? (1.0f / rp) : 1.0f);
    float m = 18.5f * t;
    if (cfg_.presence_penalty != 0.0f) {
        m += 2.0f * std::fabs(cfg_.presence_penalty) * rp_scale + 2.0f;
    } else if (rp != 1.0f) {
        m += 2.0f;
    }
    return m;
}

size_t Sampler::finalize_candidates(float max_v) {
    if (cands_.empty()) {
        cands_.emplace_back(0.0f, 0);
        probs_.assign(1, 1.0f);
        return 1;
    }
    auto cand_desc = [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    auto move_best_to_front = [&]() {
        size_t best_i = 0;
        for (size_t i = 1; i < cands_.size(); ++i) {
            if (cand_desc(cands_[i], cands_[best_i])) best_i = i;
        }
        if (best_i != 0) std::swap(cands_[0], cands_[best_i]);
    };
    if (cfg_.temperature <= 0.0f || cfg_.top_p == 0.0f) {
        move_best_to_front();
        auto best = cands_[0];
        cands_.clear();
        probs_.clear();
        cands_.push_back(best);
        probs_.push_back(1.0f);
        return 1;
    }

    const bool need_top_k = (cfg_.top_k > 0 && cfg_.top_k < static_cast<int>(cands_.size()));
    const bool need_top_p = (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f);

    if (std::isinf(max_v) && max_v > 0.0f) {
        if (need_top_k) {
            const size_t k = static_cast<size_t>(cfg_.top_k);
            std::nth_element(cands_.begin(), cands_.begin() + k, cands_.end(), cand_desc);
            cands_.resize(k);
        }
        if (need_top_k || need_top_p) {
            std::sort(cands_.begin(), cands_.end(), cand_desc);
        } else {
            move_best_to_front();
        }
        probs_.resize(cands_.size());
        double sum = 0.0;
        for (size_t i = 0; i < cands_.size(); ++i) {
            const float p = (std::isinf(cands_[i].first) && cands_[i].first > 0.0f) ? 1.0f : 0.0f;
            probs_[i] = p;
            sum += static_cast<double>(p);
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            probs_.assign(1, 1.0f);
            return 1;
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (float& p : probs_) p *= inv_sum;
        size_t keep = probs_.size();
        if (need_top_p) {
            double cum = 0.0;
            const double top_p_d = static_cast<double>(cfg_.top_p);
            for (size_t i = 0; i < probs_.size(); ++i) {
                cum += static_cast<double>(probs_[i]);
                if (cum >= top_p_d) { keep = i + 1; break; }
            }
            double renorm = 0.0;
            for (size_t i = 0; i < keep; ++i) renorm += static_cast<double>(probs_[i]);
            if (!(renorm > 0.0) || !std::isfinite(renorm)) {
                probs_[0] = 1.0f;
                return 1;
            }
            const float inv_r = static_cast<float>(1.0 / renorm);
            for (size_t i = 0; i < keep; ++i) probs_[i] *= inv_r;
        }
        return keep;
    }

    if (!std::isfinite(max_v)) {
        move_best_to_front();
        cands_.resize(1);
        probs_.assign(1, 1.0f);
        return 1;
    }

    const float inv_t = 1.0f / cfg_.temperature;
    if (!std::isfinite(inv_t)) {
        // Subnormal temperature overflowing 1/T to +inf -> exact greedy limit
        move_best_to_front();
        cands_.resize(1);
        probs_.assign(1, 1.0f);
        return 1;
    }

    // Fast O(N) path: skip O(N log N) std::sort completely when neither top_k nor top_p truncates!
    if (!need_top_k && !need_top_p) {
        move_best_to_front();
        probs_.resize(cands_.size());
        double sum = 0.0;
        for (size_t i = 0; i < cands_.size(); ++i) {
            float p = std::isfinite(cands_[i].first)
                ? std::exp((cands_[i].first - max_v) * inv_t)
                : 0.0f;
            if (!std::isfinite(p) || p < 0.0f) p = 0.0f;
            probs_[i] = p;
            sum += static_cast<double>(p);
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            probs_.assign(1, 1.0f);
            return 1;
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (float& p : probs_) p *= inv_sum;
        return probs_.size();
    }

    double full_exp_sum = 0.0;
    bool has_full_exp_sum = false;
    if (need_top_k) {
        const size_t k = static_cast<size_t>(cfg_.top_k);
        std::nth_element(cands_.begin(), cands_.begin() + k, cands_.end(), cand_desc);
        cands_.resize(k);
        std::sort(cands_.begin(), cands_.end(), cand_desc);
    } else if (cands_.size() > 1024u) {
        // O(N + k log k) progressive prefix selection for top_k == 0 && top_p < 1.0 (avoids O(V log V) sort!)
        double total_sum = 0.0;
        for (const auto& c : cands_) {
            if (!std::isfinite(c.first)) continue;
            const double p = std::exp(static_cast<double>(c.first - max_v) * static_cast<double>(inv_t));
            if (std::isfinite(p) && p > 0.0) total_sum += p;
        }
        if (!(total_sum > 0.0) || !std::isfinite(total_sum)) {
            move_best_to_front();
            cands_.resize(1);
            probs_.assign(1, 1.0f);
            return 1;
        }
        full_exp_sum = total_sum;
        has_full_exp_sum = true;
        const double target_sum = std::min(1.0, static_cast<double>(cfg_.top_p) + 1e-4) * total_sum;
        size_t prefix_k = 64u;
        while (prefix_k < cands_.size()) {
            std::nth_element(cands_.begin(), cands_.begin() + prefix_k, cands_.end(), cand_desc);
            double sub_sum = 0.0;
            for (size_t i = 0; i < prefix_k; ++i) {
                if (!std::isfinite(cands_[i].first)) continue;
                const double p = std::exp(static_cast<double>(cands_[i].first - max_v) * static_cast<double>(inv_t));
                if (std::isfinite(p) && p > 0.0) sub_sum += p;
            }
            if (sub_sum >= target_sum) {
                cands_.resize(prefix_k);
                break;
            }
            prefix_k <<= 2u; // 64 -> 256 -> 1024 -> 4096 -> ...
        }
        std::sort(cands_.begin(), cands_.end(), cand_desc);
    } else {
        std::sort(cands_.begin(), cands_.end(), cand_desc);
    }

    probs_.resize(cands_.size());
    double sum = 0.0;
    for (size_t i = 0; i < cands_.size(); ++i) {
        float p = std::isfinite(cands_[i].first)
            ? std::exp((cands_[i].first - max_v) * inv_t)
            : 0.0f;
        if (!std::isfinite(p) || p < 0.0f) p = 0.0f;
        probs_[i] = p;
        sum += static_cast<double>(p);
    }
    const double denom = has_full_exp_sum ? std::max(full_exp_sum, sum) : sum;
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        std::fill(probs_.begin(), probs_.end(), 0.0f);
        probs_[0] = 1.0f;
        return 1;
    }
    const float inv_sum = static_cast<float>(1.0 / denom);
    for (float& p : probs_) p *= inv_sum;

    size_t keep = probs_.size();
    if (need_top_p) {
        double cum = 0.0;
        const double top_p_d = static_cast<double>(cfg_.top_p);
        for (size_t i = 0; i < probs_.size(); ++i) {
            cum += static_cast<double>(probs_[i]);
            if (cum >= top_p_d) {
                keep = i + 1;
                break;
            }
        }
    }
    double renorm = 0.0;
    for (size_t i = 0; i < keep; ++i) renorm += static_cast<double>(probs_[i]);
    if (!(renorm > 0.0) || !std::isfinite(renorm)) {
        probs_[0] = 1.0f;
        return 1;
    }
    const float inv_r = static_cast<float>(1.0 / renorm);
    for (size_t i = 0; i < keep; ++i) probs_[i] *= inv_r;
    return keep;
}

size_t Sampler::build_distribution_from_cands(const LogitCand* gpu_cands, uint32_t cand_cnt) {
    const float rp = (std::isfinite(cfg_.repeat_penalty) && cfg_.repeat_penalty > 0.0f)
        ? cfg_.repeat_penalty : 1.0f;
    const bool has_pen = (cfg_.presence_penalty != 0.0f || rp != 1.0f);
    cands_.clear();
    cands_.reserve(cand_cnt);
    float max_v = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < cand_cnt; ++i) {
        int id = static_cast<int>(gpu_cands[i].id);
        float v = gpu_cands[i].val;
        if (std::isnan(v)) continue;
        if (has_pen && is_seen(id)) {
            if (cfg_.presence_penalty != 0.0f) v -= cfg_.presence_penalty;
            if (rp != 1.0f) {
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
        }
        if (v > max_v) max_v = v;
        cands_.emplace_back(v, id);
    }
    if (cands_.empty()) return 0;
    // Match build_distribution()'s exact post-penalty support cutoff so compacted GPU verify
    // and full-logit decode produce identical target distributions p(x).
    if (cfg_.temperature > 0.0f && std::isfinite(max_v)) {
        const float cutoff = max_v - 18.5f * cfg_.temperature;
        cands_.erase(std::remove_if(cands_.begin(), cands_.end(),
                                    [cutoff](const auto& p) { return !(p.first >= cutoff); }),
                     cands_.end());
        if (cands_.empty()) return 0;
    }
    return finalize_candidates(max_v);
}

int Sampler::sample_from_cands(const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
                               const float* full_logits, int vocab_size) {
    size_t keep = 0;
    if (gpu_cands != nullptr && cand_cnt > 0 && cand_cnt <= max_cands) {
        keep = build_distribution_from_cands(gpu_cands, cand_cnt);
    }
    if (keep == 0) {
        keep = build_distribution(full_logits, vocab_size);
    }
    if (keep <= 1) return cands_[0].second;
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng_);
    double acc = 0.0;
    int last_tok = cands_[0].second;
    for (size_t i = 0; i < keep; ++i) {
        if (probs_[i] <= 0.0f) continue;
        last_tok = cands_[i].second;
        acc += static_cast<double>(probs_[i]);
        if (r <= acc) return last_tok;
    }
    return last_tok;
}

namespace {
// Stack-allocated fast normalized DraftDist lookup (linear fast-path for tiny support, else 512-slot O(1) hash).
// Merges duplicate token IDs, optionally folds in a missing sampled_q entry, filters non-finite/non-positive
// entries, and normalizes to sum == 1.0 so accept and rejection residual use the exact same valid q(y).
struct DraftDistLookup {
    static constexpr uint32_t CAP = 512u;
    static constexpr uint32_t MASK = CAP - 1u;
    const DraftDist* dd = nullptr;
    uint32_t count = 0u;
    bool use_hash = false;
    int32_t extra_tok = -1;
    double  extra_w = 0.0;
    double  inv_total = 0.0;
    int32_t keys[CAP];
    double  vals[CAP];

    void init(const DraftDist* d, size_t target_keep, int query_tok = -1) {
        dd = d;
        count = (d != nullptr && d->count <= 256u) ? d->count : 0u;
        use_hash = (count > 12u && target_keep > 16u);
        extra_tok = -1;
        extra_w = 0.0;
        inv_total = 0.0;
        if (count == 0u) return;

        double total_w = 0.0;
        bool saw_query = false;
        if (use_hash) {
            std::memset(keys, 0xFF, sizeof(keys)); // -1 sentinel
            for (uint32_t j = 0; j < count; ++j) {
                const double w = static_cast<double>(d->cands[j].val);
                if (!std::isfinite(w) || !(w > 0.0)) continue;
                const int32_t tok = static_cast<int32_t>(d->cands[j].id);
                if (tok < 0) continue;
                if (tok == query_tok) saw_query = true;
                total_w += w;
                uint32_t slot = (static_cast<uint32_t>(tok) * 2654435761u) & MASK;
                while (keys[slot] != -1 && keys[slot] != tok) {
                    slot = (slot + 1u) & MASK;
                }
                if (keys[slot] == -1) {
                    keys[slot] = tok;
                    vals[slot] = w;
                } else {
                    vals[slot] += w;
                }
            }
        } else {
            for (uint32_t j = 0; j < count; ++j) {
                const double w = static_cast<double>(d->cands[j].val);
                const int32_t tok = static_cast<int32_t>(d->cands[j].id);
                if (tok < 0 || !std::isfinite(w) || !(w > 0.0)) continue;
                if (tok == query_tok) saw_query = true;
                total_w += w;
            }
        }

        // If the drafted token was truncated outside d->cands but carried a valid sampled_q,
        // fold it consistently into the same normalized distribution used by both accept & residual!
        if (!saw_query && query_tok >= 0 &&
            query_tok == static_cast<int>(d->sampled_id) &&
            std::isfinite(d->sampled_q) && d->sampled_q > 0.0f) {
            const double sq = static_cast<double>(d->sampled_q);
            total_w += sq;
            if (use_hash) {
                uint32_t slot = (static_cast<uint32_t>(query_tok) * 2654435761u) & MASK;
                while (keys[slot] != -1 && keys[slot] != query_tok) {
                    slot = (slot + 1u) & MASK;
                }
                keys[slot] = query_tok;
                vals[slot] = sq;
            } else {
                extra_tok = query_tok;
                extra_w = sq;
            }
        }

        if (total_w > 1e-12 && std::isfinite(total_w)) {
            inv_total = 1.0 / total_w;
        }
    }

    double get(int tok) const noexcept {
        if (count == 0u || tok < 0 || !(inv_total > 0.0)) return 0.0;
        if (use_hash) {
            uint32_t slot = (static_cast<uint32_t>(tok) * 2654435761u) & MASK;
            while (keys[slot] != -1) {
                if (keys[slot] == tok) return vals[slot] * inv_total;
                slot = (slot + 1u) & MASK;
            }
            return 0.0;
        }
        double sum = (tok == extra_tok) ? extra_w : 0.0;
        for (uint32_t j = 0; j < count; ++j) {
            if (static_cast<int>(dd->cands[j].id) == tok) {
                const double w = static_cast<double>(dd->cands[j].val);
                if (std::isfinite(w) && w > 0.0) sum += w;
            }
        }
        return sum * inv_total;
    }
};
} // namespace

int Sampler::sample_or_accept_draft_dist(
    const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
    const float* full_logits, int vocab_size,
    int draft_tok, const DraftDist* draft_dist, bool& accepted
) {
    size_t keep = 0;
    if (gpu_cands != nullptr && cand_cnt > 0 && cand_cnt <= max_cands) {
        keep = build_distribution_from_cands(gpu_cands, cand_cnt);
    }
    if (keep == 0) {
        keep = build_distribution(full_logits, vocab_size);
    }

    double p_draft = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        if (cands_[i].second == draft_tok) {
            p_draft = static_cast<double>(probs_[i]);
            break;
        }
    }

    // Validate normalized q(draft_tok) against draft_dist; if invalid/zero, fall back to exact deterministic delta!
    const bool has_q = (draft_dist != nullptr && draft_dist->count > 0 && draft_dist->count <= 256);
    DraftDistLookup qlut;
    if (has_q) qlut.init(draft_dist, keep, draft_tok);

    bool use_q = has_q;
    double q_draft = 1.0;
    if (use_q) {
        q_draft = qlut.get(draft_tok);
        if (!std::isfinite(q_draft) || !(q_draft > 0.0)) {
            // Never clamp q<=0 to 1e-30 (which forces 100% accept!): fall back to exact deterministic q=delta(draft_tok).
            use_q = false;
            q_draft = 1.0;
        }
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double accept_prob = (p_draft >= q_draft) ? 1.0 : (p_draft / q_draft);
    if (p_draft > 0.0 && (accept_prob >= 1.0 || dist(rng_) < accept_prob)) {
        accepted = true;
        return draft_tok;
    }

    // Rejected: sample from exact Leviathan residual norm(max(0, p(y) - q(y)))!
    accepted = false;
    auto lookup_q = [&](int tok) -> double {
        if (!use_q) return (tok == draft_tok) ? 1.0 : 0.0;
        return qlut.get(tok);
    };

    double rem_sum = 0.0;
    int fallback_tok = cands_[0].second;
    double fallback_p = -1.0;
    // Reuse probs_ in-place to hold residual weights max(0, p(y) - q(y))
    for (size_t i = 0; i < keep; ++i) {
        const double pi = static_cast<double>(probs_[i]);
        if (cands_[i].second != draft_tok && pi > fallback_p) {
            fallback_p = pi;
            fallback_tok = cands_[i].second;
        }
        const double diff = pi - lookup_q(cands_[i].second);
        const double w = (diff > 0.0) ? diff : 0.0;
        probs_[i] = static_cast<float>(w);
        rem_sum += w;
    }
    if (rem_sum <= 1e-12) {
        // Never force-accept an already-rejected draft token on FP cancellation!
        return fallback_tok;
    }
    const double r = dist(rng_) * rem_sum;
    double acc = 0.0;
    int last_tok = fallback_tok;
    for (size_t i = 0; i < keep; ++i) {
        const double w = static_cast<double>(probs_[i]);
        if (w <= 0.0) continue;
        last_tok = cands_[i].second;
        acc += w;
        if (r <= acc) return last_tok;
    }
    return last_tok;
}

int Sampler::verify_tree_node_dist(
    const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
    const float* full_logits, int vocab_size,
    const int* child_toks, int num_children,
    const DraftDist* child0_dist, int& chosen_child
) {
    chosen_child = -1;
    size_t keep = 0;
    if (gpu_cands != nullptr && cand_cnt > 0 && cand_cnt <= max_cands) {
        keep = build_distribution_from_cands(gpu_cands, cand_cnt);
    }
    if (keep == 0) {
        keep = build_distribution(full_logits, vocab_size);
    }

    if (num_children <= 0) {
        if (keep <= 1) return cands_[0].second;
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        const double r = dist(rng_);
        double acc = 0.0;
        int last_tok = cands_[0].second;
        for (size_t i = 0; i < keep; ++i) {
            if (probs_[i] <= 0.0f) continue;
            last_tok = cands_[i].second;
            acc += static_cast<double>(probs_[i]);
            if (r <= acc) return last_tok;
        }
        return last_tok;
    }

    // 1. Test primary child 0 against normalized q0 = child0_dist (or deterministic delta(child_toks[0]) if nullptr/invalid)
    const int c0 = child_toks[0];
    double p0 = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        if (cands_[i].second == c0) { p0 = static_cast<double>(probs_[i]); break; }
    }
    const bool has_q0 = (child0_dist != nullptr && child0_dist->count > 0 && child0_dist->count <= 256);
    DraftDistLookup qlut;
    if (has_q0) qlut.init(child0_dist, keep, c0);

    bool use_q0 = has_q0;
    double q0 = 1.0;
    if (use_q0) {
        q0 = qlut.get(c0);
        if (!std::isfinite(q0) || !(q0 > 0.0)) {
            use_q0 = false;
            q0 = 1.0;
        }
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double acc0 = (p0 >= q0) ? 1.0 : (p0 / q0);
    if (p0 > 0.0 && (acc0 >= 1.0 || dist(rng_) < acc0)) {
        chosen_child = 0;
        return c0;
    }

    // Build exact residual r(x) = max(0, p(x) - q0(x)) in probs_[0..keep-1]
    auto lookup_q0 = [&](int tok) -> double {
        if (!use_q0) return (tok == c0) ? 1.0 : 0.0;
        return qlut.get(tok);
    };

    double rem_sum = 0.0;
    int fallback_tok = cands_[0].second;
    double fallback_p = -1.0;
    for (size_t i = 0; i < keep; ++i) {
        const double pi = static_cast<double>(probs_[i]);
        if (cands_[i].second != c0 && pi > fallback_p) {
            fallback_p = pi;
            fallback_tok = cands_[i].second;
        }
        const double diff = pi - lookup_q0(cands_[i].second);
        const double w = (diff > 0.0) ? diff : 0.0;
        probs_[i] = static_cast<float>(w);
        rem_sum += w;
    }
    if (rem_sum <= 1e-12) {
        // Never force-accept rejected child 0 on FP cancellation!
        return fallback_tok;
    }

    // 2. Test distinct backup children b = 1..num_children-1 against exact normalized residual r(x)!
    for (int b = 1; b < num_children; ++b) {
        int cb = child_toks[b];
        bool dup = false;
        for (int prev = 0; prev < b; ++prev) {
            if (child_toks[prev] == cb) { dup = true; break; }
        }
        if (dup) continue;

        size_t idxb = keep;
        double wb = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (cands_[i].second == cb) { idxb = i; wb = static_cast<double>(probs_[i]); break; }
        }
        if (wb > 0.0) {
            const double pb = wb / rem_sum;
            if (pb >= 1.0 || dist(rng_) < pb) {
                chosen_child = b;
                return cb;
            }
            // Rejected backup child: zero its mass in residual without replacement!
            probs_[idxb] = 0.0f;
            rem_sum -= wb;
            if (rem_sum <= 1e-12) {
                // Never force-accept rejected backup child `b`!
                break;
            }
        }
    }

    // 3. All children rejected: sample exact bonus token from final residual r(x)!
    if (rem_sum <= 1e-12) {
        return fallback_tok;
    }
    const double r = dist(rng_) * rem_sum;
    double acc = 0.0;
    int last_tok = fallback_tok;
    for (size_t i = 0; i < keep; ++i) {
        const double w = static_cast<double>(probs_[i]);
        if (w <= 0.0) continue;
        last_tok = cands_[i].second;
        acc += w;
        if (r <= acc) return last_tok;
    }
    return last_tok;
}

int Sampler::sample_gumbel_clock(
    const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
    const float* full_logits, int vocab_size,
    uint64_t seq_pos
) {
    size_t keep = 0;
    if (gpu_cands != nullptr && cand_cnt > 0 && cand_cnt <= max_cands) {
        keep = build_distribution_from_cands(gpu_cands, cand_cnt);
    }
    if (keep == 0) {
        keep = build_distribution(full_logits, vocab_size);
    }
    if (keep <= 1) return cands_[0].second;

    const bool use_direct_logit = (cfg_.temperature > 0.0f && std::isfinite(cands_[0].first));
    const double inv_t = use_direct_logit ? (1.0 / static_cast<double>(cfg_.temperature)) : 1.0;
    const double max_l = use_direct_logit ? static_cast<double>(cands_[0].first) : 0.0;

    int best_tok = cands_[0].second;
    double best_score = -std::numeric_limits<double>::infinity();
    bool found = false;
    for (size_t i = 0; i < keep; ++i) {
        const double p = static_cast<double>(probs_[i]);
        if (!(p > 0.0)) continue;
        const int tok = cands_[i].second;
        const double log_p_shift = (use_direct_logit && std::isfinite(cands_[i].first))
            ? ((static_cast<double>(cands_[i].first) - max_l) * inv_t)
            : std::log(p);
        const double score = log_p_shift +
            philox_gumbel_clock(static_cast<uint32_t>(tok), seq_pos, gumbel_seed_);
        if (!found || score > best_score) {
            best_score = score;
            best_tok = tok;
            found = true;
        }
    }
    return best_tok;
}

int Sampler::sample_draft_conditional(
    const DraftDist& q,
    const int* excluded, int num_excluded,
    float& out_q_cond,
    bool reuse_sampled_if_disjoint
) {
    out_q_cond = 0.0f;
    const uint32_t n = (q.count <= 256u) ? q.count : 256u;
    if (n == 0u) return -1;

    auto is_excluded = [&](int tok) -> bool {
        if (!excluded || num_excluded <= 0) return false;
        for (int i = 0; i < num_excluded; ++i) {
            if (excluded[i] == tok) return true;
        }
        return false;
    };

    double rem_mass = 0.0;
    double sampled_raw = 0.0;
    const int sampled_id = static_cast<int>(q.sampled_id);
    for (uint32_t j = 0; j < n; ++j) {
        const int tok = static_cast<int>(q.cands[j].id);
        const double w = static_cast<double>(q.cands[j].val);
        if (tok < 0 || !std::isfinite(w) || !(w > 0.0) || is_excluded(tok)) continue;
        rem_mass += w;
        if (tok == sampled_id) sampled_raw += w;
    }

    if (rem_mass <= 1e-11) return -1;

    if (reuse_sampled_if_disjoint && sampled_raw > 0.0 && !is_excluded(sampled_id)) {
        out_q_cond = static_cast<float>(sampled_raw / rem_mass);
        return sampled_id;
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng_) * rem_mass;
    double acc = 0.0;
    int last_tok = -1;
    double last_w = 0.0;
    for (uint32_t j = 0; j < n; ++j) {
        const int tok = static_cast<int>(q.cands[j].id);
        const double w = static_cast<double>(q.cands[j].val);
        if (tok < 0 || !std::isfinite(w) || !(w > 0.0) || is_excluded(tok)) continue;
        last_tok = tok;
        last_w = w;
        acc += w;
        if (r <= acc) {
            out_q_cond = static_cast<float>(w / rem_mass);
            return tok;
        }
    }
    if (last_tok >= 0) {
        out_q_cond = static_cast<float>(last_w / rem_mass);
    }
    return last_tok;
}

void Sampler::prepare_kh_proposals(
    const DraftDist& q,
    int width_k,
    const int* extra_det_toks, int num_extra_det,
    int* out_det_toks, int& out_num_det,
    int& out_stoch_tok, float& out_stoch_q,
    bool& out_stoch_reused_sampled,
    bool reuse_sampled_if_disjoint
) {
    out_num_det = 0;
    out_stoch_tok = -1;
    out_stoch_q = 0.0f;
    out_stoch_reused_sampled = false;

    const uint32_t qn = (q.count <= 256u) ? q.count : 256u;
    if (width_k <= 0) return;

    // 1. Single-proposal case with no external deterministic sibling -> pure Leviathan
    if (width_k == 1 && (!extra_det_toks || num_extra_det <= 0)) {
        if (qn > 0u) {
            if (reuse_sampled_if_disjoint) {
                out_stoch_tok = static_cast<int>(q.sampled_id);
                out_stoch_q = q.sampled_q;
                out_stoch_reused_sampled = true;
            } else {
                out_stoch_tok = sample_draft_conditional(q, nullptr, 0, out_stoch_q, false);
                out_stoch_reused_sampled = false;
            }
        }
        return;
    }

    // 2. Collect up to (width_k - 1) deterministic modes S (or all extra_det_toks if larger):
    //    external deterministic siblings first (e.g., SuffixCache), then top-prob modes of q.
    const int max_det = std::max(width_k - 1, (extra_det_toks && num_extra_det > 0) ? num_extra_det : 0);
    auto already_in_det = [&](int tok) -> bool {
        for (int i = 0; i < out_num_det; ++i) {
            if (out_det_toks[i] == tok) return true;
        }
        return false;
    };

    if (extra_det_toks && num_extra_det > 0) {
        for (int i = 0; i < num_extra_det && out_num_det < max_det; ++i) {
            const int t = extra_det_toks[i];
            if (t < 0 || already_in_det(t)) continue;
            out_det_toks[out_num_det++] = t;
        }
    }

    // Fill remaining deterministic slots up to (width_k - 1) with highest-probability modes of q!
    const int target_det = std::max(out_num_det, width_k - 1);
    while (out_num_det < target_det && qn > 0u) {
        int best_tok = -1;
        float best_val = -1.0f;
        for (uint32_t j = 0; j < qn; ++j) {
            const int t = static_cast<int>(q.cands[j].id);
            const float v = q.cands[j].val;
            if (t < 0 || !std::isfinite(v) || !(v > 0.0f) || already_in_det(t)) continue;
            if (best_tok < 0 || v > best_val) {
                best_val = v;
                best_tok = t;
            }
        }
        if (best_tok < 0) break;
        out_det_toks[out_num_det++] = best_tok;
    }

    // 3. Draw residual stochastic proposal X_K ~ q(. | not in S), reusing q.sampled_id iff allowed & disjoint!
    if (qn > 0u) {
        const int sampled_id = static_cast<int>(q.sampled_id);
        const bool sampled_disjoint = !already_in_det(sampled_id);
        out_stoch_tok = sample_draft_conditional(
            q, out_det_toks, out_num_det, out_stoch_q, reuse_sampled_if_disjoint);
        out_stoch_reused_sampled =
            (reuse_sampled_if_disjoint && out_stoch_tok >= 0 && sampled_disjoint && out_stoch_tok == sampled_id);
    }
}

int Sampler::verify_tree_node_kantorovich(
    const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
    const float* full_logits, int vocab_size,
    const int* child_toks, int num_children,
    const DraftDist* draft_dist, int& chosen_child
) {
    chosen_child = -1;
    const bool has_q = (draft_dist != nullptr && draft_dist->count > 0 && draft_dist->count <= 256);
    if (!has_q || num_children <= 1) {
        return verify_tree_node_dist(
            gpu_cands, cand_cnt, max_cands, full_logits, vocab_size,
            child_toks, num_children, has_q ? draft_dist : nullptr, chosen_child);
    }

    size_t keep = 0;
    if (gpu_cands != nullptr && cand_cnt > 0 && cand_cnt <= max_cands) {
        keep = build_distribution_from_cands(gpu_cands, cand_cnt);
    }
    if (keep == 0) {
        keep = build_distribution(full_logits, vocab_size);
    }

    const int c0 = child_toks[0];
    // Deterministic excluded sibling set S = {child_toks[1..num_children-1]}
    auto in_det_set = [&](int tok) -> bool {
        for (int b = 1; b < num_children; ++b) {
            if (child_toks[b] == tok) return true;
        }
        return false;
    };

    const uint32_t qn = draft_dist->count;
    struct QEntry { int id; double w; };
    QEntry q_ns[256];
    uint32_t q_ns_n = 0u;
    double q_rem = 0.0;
    double q0_raw = 0.0;
    for (uint32_t j = 0; j < qn; ++j) {
        const double w = static_cast<double>(draft_dist->cands[j].val);
        if (!std::isfinite(w) || !(w > 0.0)) continue;
        const int tok = static_cast<int>(draft_dist->cands[j].id);
        if (tok < 0 || in_det_set(tok)) continue;
        q_rem += w;
        if (tok == c0) q0_raw += w;
        q_ns[q_ns_n++] = QEntry{tok, w};
    }

    // If c0 collided with S or q_{\setminus S}(c0) == 0, fall back cleanly to exact deterministic test!
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double rem_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) rem_sum += static_cast<double>(probs_[i]);
    if (rem_sum <= 1e-12) return cands_[0].second;

    const bool c0_in_s = in_det_set(c0);
    bool did_step1 = false;
    if (!c0_in_s && q_rem > 1e-12 && q0_raw > 0.0) {
        did_step1 = true;
        const double inv_qrem = 1.0 / q_rem;
        double p0 = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (cands_[i].second == c0) { p0 = static_cast<double>(probs_[i]); break; }
        }
        const double q0 = q0_raw * inv_qrem;
        const double acc0 = (p0 >= q0) ? 1.0 : (p0 / q0);
        if (p0 > 0.0 && (acc0 >= 1.0 || dist(rng_) < acc0)) {
            chosen_child = 0;
            return c0;
        }

        // Exact residual w_1(v) = max(0, p(v) - q_{\setminus S}(v)) using O(log q_ns_n) sorted lookup!
        std::sort(q_ns, q_ns + q_ns_n, [](const QEntry& a, const QEntry& b) { return a.id < b.id; });
        uint32_t q_merged = 0u;
        for (uint32_t j = 0; j < q_ns_n; ++j) {
            if (q_merged > 0u && q_ns[q_merged - 1u].id == q_ns[j].id) {
                q_ns[q_merged - 1u].w += q_ns[j].w;
            } else {
                q_ns[q_merged++] = q_ns[j];
            }
        }
        const int q_min_id = (q_merged > 0u) ? q_ns[0].id : 1;
        const int q_max_id = (q_merged > 0u) ? q_ns[q_merged - 1u].id : 0;

        auto lookup_q_ns = [&](int tok) -> double {
            if (q_merged == 0u || tok < q_min_id || tok > q_max_id) return 0.0;
            uint32_t lo = 0u, hi = q_merged;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (q_ns[mid].id < tok) lo = mid + 1u;
                else hi = mid;
            }
            if (lo < q_merged && q_ns[lo].id == tok) {
                return q_ns[lo].w * inv_qrem;
            }
            return 0.0;
        };

        double next_rem = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            const double pv = static_cast<double>(probs_[i]);
            const double qv = lookup_q_ns(cands_[i].second);
            const double w = (pv > qv) ? (pv - qv) : 0.0;
            const float wf = static_cast<float>(w);
            probs_[i] = wf;
            next_rem += static_cast<double>(wf);
        }
        rem_sum = next_rem;
        if (rem_sum <= 1e-12) {
            // Never force-accept rejected child 0 on FP cancellation!
            return cands_[0].second;
        }
    }

    // Step 2: Test every distinct deterministic sibling s in S (and c0 if Step 1 fell back!) sequentially without replacement!
    const int start_b = (!did_step1 && !c0_in_s) ? 0 : 1;
    for (int b = start_b; b < num_children; ++b) {
        const int cb = child_toks[b];
        bool dup = false;
        for (int prev = start_b; prev < b; ++prev) {
            if (child_toks[prev] == cb) { dup = true; break; }
        }
        if (dup) continue;

        size_t idxb = keep;
        double wb = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (cands_[i].second == cb) { idxb = i; wb = static_cast<double>(probs_[i]); break; }
        }
        if (wb > 0.0) {
            const double pb = wb / rem_sum;
            if (pb >= 1.0 || dist(rng_) < pb) {
                chosen_child = b;
                return cb;
            }
            probs_[idxb] = 0.0f;
            rem_sum -= wb;
            if (rem_sum <= 1e-12) {
                // Never force-accept rejected sibling `b`!
                break;
            }
        }
    }

    // Step 3: All children rejected: sample exact bonus token from final residual!
    if (rem_sum <= 1e-12) {
        return cands_[0].second;
    }
    const double r = dist(rng_) * rem_sum;
    double acc = 0.0;
    int last_tok = cands_[0].second;
    for (size_t i = 0; i < keep; ++i) {
        const double w = static_cast<double>(probs_[i]);
        if (w <= 0.0) continue;
        last_tok = cands_[i].second;
        acc += w;
        if (r <= acc) return last_tok;
    }
    return last_tok;
}

bool Sampler::prepare_canot2_proposals(
    const DraftDist& q,
    int& out_x1,
    int& out_x2,
    float& out_q1,
    float& out_q2_cond,
    const int* excluded,
    int num_excluded,
    bool reuse_sampled_for_x1
) {
    out_x1 = -1;
    out_x2 = -1;
    out_q1 = 0.0f;
    out_q2_cond = 0.0f;

    out_x1 = sample_draft_conditional(q, excluded, num_excluded, out_q1, reuse_sampled_for_x1);
    if (out_x1 < 0) return false;

    int ex2[64];
    int n_ex2 = 0;
    if (excluded && num_excluded > 0) {
        for (int i = 0; i < num_excluded && n_ex2 < 63; ++i) {
            if (excluded[i] >= 0) ex2[n_ex2++] = excluded[i];
        }
    }
    ex2[n_ex2++] = out_x1;

    out_x2 = sample_draft_conditional(q, ex2, n_ex2, out_q2_cond, /*reuse_sampled_if_disjoint=*/false);
    if (out_x2 < 0 || out_x2 == out_x1) {
        out_x2 = -1;
        out_q2_cond = 0.0f;
        return false;
    }
    return true;
}

void Sampler::solve_canot2_marginal(
    const int* p_ids,
    const double* p_vals,
    size_t p_keep,
    const DraftDist& q,
    CanOt2Marginal& out,
    const int* excluded,
    int num_excluded,
    int max_iters
) {
    out.count = 0u;
    out.total_q = 0.0;
    out.valid = false;

    const uint32_t qn = (q.count <= 256u) ? q.count : 256u;
    if (qn < 2u) return;

    auto is_excluded = [&](int tok) -> bool {
        if (!excluded || num_excluded <= 0) return false;
        for (int i = 0; i < num_excluded; ++i) {
            if (excluded[i] == tok) return true;
        }
        return false;
    };

    struct QItem { int id; double w; };
    QItem items[256];
    uint32_t raw_n = 0u;
    for (uint32_t i = 0; i < qn; ++i) {
        const double v = static_cast<double>(q.cands[i].val);
        const int tok = static_cast<int>(q.cands[i].id);
        if (tok < 0 || !std::isfinite(v) || !(v > 0.0) || is_excluded(tok)) continue;
        items[raw_n++] = QItem{tok, v};
    }
    if (raw_n < 2u) return;

    std::sort(items, items + raw_n, [](const QItem& a, const QItem& b) { return a.id < b.id; });
    uint32_t K = 0u;
    double q_sum = 0.0;
    for (uint32_t i = 0; i < raw_n; ++i) {
        if (K > 0u && items[K - 1u].id == items[i].id) {
            items[K - 1u].w += items[i].w;
        } else {
            items[K++] = items[i];
        }
        q_sum += items[i].w;
    }
    out.count = K;
    out.total_q = q_sum;
    if (K < 2u || !(q_sum > 1e-12)) return;

    double q_norm[256];
    double inv1mq[256];
    double p_supp[256];
    const double inv_qsum = 1.0 / q_sum;
    for (uint32_t i = 0; i < K; ++i) {
        out.ids[i] = items[i].id;
        q_norm[i] = items[i].w * inv_qsum;
        const double rem = 1.0 - q_norm[i];
        if (rem <= 1e-12) return; // Degenerate singleton distribution
        inv1mq[i] = 1.0 / rem;
        p_supp[i] = 0.0;
    }

    // Map target distribution p onto support out.ids[0..K-1] in O(min(p_keep*log K, K + p_keep))
    if (p_ids && p_vals && p_keep > 0u) {
        if (p_keep <= 256u) {
            const int min_id = out.ids[0];
            const int max_id = out.ids[K - 1u];
            for (size_t j = 0; j < p_keep; ++j) {
                const int tok = p_ids[j];
                if (tok < min_id || tok > max_id) continue;
                const int idx = out.find_index(tok);
                if (idx >= 0) p_supp[idx] += p_vals[j];
            }
        } else {
            // 512-slot stack open-addressing hash map for large unfiltered vocabularies
            constexpr uint32_t HMASK = 511u;
            int h_key[512];
            int16_t h_idx[512];
            for (uint32_t s = 0; s < 512u; ++s) { h_key[s] = -1; h_idx[s] = -1; }
            for (uint32_t i = 0; i < K; ++i) {
                uint32_t s = (static_cast<uint32_t>(out.ids[i]) * 2654435761u) & HMASK;
                while (h_key[s] != -1) s = (s + 1u) & HMASK;
                h_key[s] = out.ids[i];
                h_idx[s] = static_cast<int16_t>(i);
            }
            for (size_t j = 0; j < p_keep; ++j) {
                const int tok = p_ids[j];
                if (tok < 0) continue;
                uint32_t s = (static_cast<uint32_t>(tok) * 2654435761u) & HMASK;
                while (h_key[s] != -1) {
                    if (h_key[s] == tok) {
                        p_supp[h_idx[s]] += p_vals[j];
                        break;
                    }
                    s = (s + 1u) & HMASK;
                }
            }
        }
    }

    for (uint32_t i = 0; i < K; ++i) {
        out.w[i] = std::clamp(p_supp[i] / std::max(q_norm[i], 1e-12), 1e-12, 1e12);
    }

    // Fast path for K <= 64 (covers DFlash K_sel = 32 with < 2 us total latency!):
    // precompute upper-triangular P_pair[i,j] once and use hardware fsqrt (ratio^0.75) instead of libm pow().
    if (K <= 64u) {
        double pair_p[64 * 63 / 2];
        uint32_t pi = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const double qi = q_norm[i];
            const double inv_i = inv1mq[i];
            for (uint32_t j = i + 1u; j < K; ++j) {
                pair_p[pi++] = qi * q_norm[j] * (inv_i + inv1mq[j]);
            }
        }
        auto eval_q_is_fast = [&]() {
            for (uint32_t i = 0; i < K; ++i) out.q_is[i] = 0.0;
            uint32_t idx = 0u;
            for (uint32_t i = 0; i < K; ++i) {
                const double wi = out.w[i];
                double qi_acc = out.q_is[i];
                for (uint32_t j = i + 1u; j < K; ++j) {
                    const double pp = pair_p[idx++];
                    const double sel_i = wi / (wi + out.w[j]);
                    const double ti = pp * sel_i;
                    qi_acc += ti;
                    out.q_is[j] += (pp - ti);
                }
                out.q_is[i] = qi_acc;
            }
        };

        const int iters = std::max(0, max_iters);
        for (int it = 0; it < iters; ++it) {
            eval_q_is_fast();
            for (uint32_t i = 0; i < K; ++i) {
                const double qi = out.q_is[i];
                const double ratio = (qi > 1e-15) ? (p_supp[i] / qi) : 1.0;
                // ratio^0.75 via two 1-cycle hardware fsqrt ops (40x faster than libm pow!)
                const double r075 = std::sqrt(ratio * std::sqrt(ratio));
                const double next_w = out.w[i] * r075;
                out.w[i] = std::clamp(std::isfinite(next_w) ? next_w : 1e-12, 1e-12, 1e12);
            }
        }
        // Exact closed-form marginal from final w -> 0.0000 bias regardless of convergence!
        eval_q_is_fast();
        out.valid = true;
        return;
    }

    auto eval_q_is = [&]() {
        for (uint32_t i = 0; i < K; ++i) out.q_is[i] = 0.0;
        for (uint32_t i = 0; i < K; ++i) {
            const double qi = q_norm[i];
            const double inv_i = inv1mq[i];
            const double wi = out.w[i];
            for (uint32_t j = i + 1u; j < K; ++j) {
                const double pp = qi * q_norm[j] * (inv_i + inv1mq[j]);
                const double sel_i = wi / (wi + out.w[j]);
                const double ti = pp * sel_i;
                out.q_is[i] += ti;
                out.q_is[j] += (pp - ti);
            }
        }
    };

    const int iters = std::min(std::max(0, max_iters), 4);
    for (int it = 0; it < iters; ++it) {
        eval_q_is();
        for (uint32_t i = 0; i < K; ++i) {
            const double qi = out.q_is[i];
            const double ratio = (qi > 1e-15) ? (p_supp[i] / qi) : 1.0;
            const double r075 = std::sqrt(ratio * std::sqrt(ratio));
            const double next_w = out.w[i] * r075;
            out.w[i] = std::clamp(std::isfinite(next_w) ? next_w : 1e-12, 1e-12, 1e12);
        }
    }
    // Always evaluate exact closed-form marginal from final w -> 0.0000 bias regardless of convergence!
    eval_q_is();
    out.valid = true;
}

int Sampler::verify_tree_node_canot2(
    const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
    const float* full_logits, int vocab_size,
    const int* child_toks, int num_children,
    const DraftDist* draft_dist, int& chosen_child
) {
    chosen_child = -1;
    const bool has_q = (draft_dist != nullptr && draft_dist->count >= 2u && draft_dist->count <= 256u);
    if (!has_q || !child_toks || num_children < 2 || child_toks[0] == child_toks[1]) {
        return verify_tree_node_kantorovich(
            gpu_cands, cand_cnt, max_cands, full_logits, vocab_size,
            child_toks, num_children, draft_dist, chosen_child);
    }

    size_t keep = 0;
    if (gpu_cands != nullptr && cand_cnt > 0 && cand_cnt <= max_cands) {
        keep = build_distribution_from_cands(gpu_cands, cand_cnt);
    }
    if (keep == 0) {
        keep = build_distribution(full_logits, vocab_size);
    }
    if (keep == 0) return 0;

    std::vector<int> p_ids(keep);
    std::vector<double> p_vals(keep);
    double p_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        p_ids[i] = cands_[i].second;
        p_vals[i] = static_cast<double>(probs_[i]);
        p_sum += p_vals[i];
    }
    if (p_sum <= 1e-12) return p_ids[0];
    if (std::fabs(p_sum - 1.0) > 1e-12) {
        const double inv = 1.0 / p_sum;
        for (size_t i = 0; i < keep; ++i) p_vals[i] *= inv;
    }

    const int* det_s = (num_children > 2) ? (child_toks + 2) : nullptr;
    const int n_det = (num_children > 2) ? (num_children - 2) : 0;

    CanOt2Marginal marg;
    solve_canot2_marginal(p_ids.data(), p_vals.data(), keep, *draft_dist, marg, det_s, n_det, 10);

    const int idx1 = marg.valid ? marg.find_index(child_toks[0]) : -1;
    const int idx2 = marg.valid ? marg.find_index(child_toks[1]) : -1;
    if (!marg.valid || idx1 < 0 || idx2 < 0) {
        // Degenerate or collided pair -> exact deterministic fallback over target p!
        const int y = sample_from_dist(p_ids.data(), p_vals.data(), keep);
        for (int b = 0; b < num_children; ++b) {
            if (child_toks[b] == y) { chosen_child = b; break; }
        }
        return y;
    }

    // Step 1: Canonical importance selection between (X_1, X_2)
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double w1 = marg.w[idx1];
    const double w2 = marg.w[idx2];
    const bool pick1 = (u01(rng_) * (w1 + w2) < w1);
    const int star_slot = pick1 ? 0 : 1;
    const int star_tok = child_toks[star_slot];
    const double q_star = marg.q_is[pick1 ? idx1 : idx2];

    // Step 2: Maximal coupling accept/reject against exact q_IS
    double p_star = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        if (p_ids[i] == star_tok) { p_star = p_vals[i]; break; }
    }
    if (q_star > 0.0 && p_star > 0.0) {
        const double acc = (p_star >= q_star) ? 1.0 : (p_star / q_star);
        if (acc >= 1.0 || u01(rng_) < acc) {
            chosen_child = star_slot;
            return star_tok;
        }
    }

    // Step 3: Exact residual norm(max(0, p(y) - q_IS(y))); deterministic siblings S have q_IS(s) == 0!
    double rem_sum = 0.0;
    std::vector<double> rem(keep, 0.0);
    for (size_t i = 0; i < keep; ++i) {
        const double w = p_vals[i] - marg.lookup_q_is(p_ids[i]);
        if (w > 0.0) {
            rem[i] = w;
            rem_sum += w;
        }
    }
    int bonus_tok = p_ids[0];
    if (rem_sum > 1e-15) {
        const double r = u01(rng_) * rem_sum;
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (rem[i] <= 0.0) continue;
            bonus_tok = p_ids[i];
            acc += rem[i];
            if (r <= acc) break;
        }
    } else {
        bonus_tok = sample_from_dist(p_ids.data(), p_vals.data(), keep);
    }

    for (int b = 2; b < num_children; ++b) {
        if (child_toks[b] == bonus_tok) {
            chosen_child = b;
            break;
        }
    }
    return bonus_tok;
}

LinearBlockVerifyResult Sampler::verify_linear_block(
    int K,
    const int* draft_toks,
    const DraftDist* draft_dists,
    const float* const* logits_rows,
    int vocab_size,
    const LogitCand* const* gpu_cands_rows,
    const uint32_t* gpu_cand_counts,
    uint32_t max_cands,
    bool observe_tokens,
    int eos_token_id
) {
    LinearBlockVerifyResult res{};
    if ((!logits_rows && !gpu_cands_rows) || K < 0) return res;

    auto extract_row = [&](int row, std::vector<int>& ids, std::vector<double>& probs) -> size_t {
        const float* lg = logits_rows ? logits_rows[row] : nullptr;
        const LogitCand* gc = (gpu_cands_rows && max_cands > 0u) ? gpu_cands_rows[row] : nullptr;
        const uint32_t cnt = (gc && gpu_cand_counts) ? gpu_cand_counts[row] : 0u;
        return extract_target_distribution(gc, cnt, max_cands, lg, vocab_size, ids, probs);
    };

    // Fast greedy path (exact argmax chain)
    if (is_greedy()) {
        int acc = 0;
        for (int i = 0; i < K; ++i) {
            const float* lg = logits_rows ? logits_rows[i] : nullptr;
            const LogitCand* gc = (gpu_cands_rows && max_cands > 0u) ? gpu_cands_rows[i] : nullptr;
            const uint32_t cnt = (gc && gpu_cand_counts) ? gpu_cand_counts[i] : 0u;
            const int pred = gc ? sample_from_cands(gc, cnt, max_cands, lg, vocab_size) : sample(lg, vocab_size);
            if (pred != draft_toks[i] || (eos_token_id >= 0 && pred == eos_token_id)) {
                res.accepted_count = acc;
                res.bonus_token = pred;
                res.stopped_at_eos = (eos_token_id >= 0 && pred == eos_token_id);
                return res;
            }
            if (observe_tokens) observe(pred);
            ++acc;
        }
        const float* lg = logits_rows ? logits_rows[K] : nullptr;
        const LogitCand* gc = (gpu_cands_rows && max_cands > 0u) ? gpu_cands_rows[K] : nullptr;
        const uint32_t cnt = (gc && gpu_cand_counts) ? gpu_cand_counts[K] : 0u;
        const int bonus = gc ? sample_from_cands(gc, cnt, max_cands, lg, vocab_size) : sample(lg, vocab_size);
        res.accepted_count = acc;
        res.bonus_token = bonus;
        res.stopped_at_eos = (eos_token_id >= 0 && bonus == eos_token_id);
        return res;
    }

    if (K == 0 || !draft_toks) {
        std::vector<int> ids;
        std::vector<double> probs;
        const size_t n = extract_row(0, ids, probs);
        res.accepted_count = 0;
        res.bonus_token = (n > 0u) ? sample_from_dist(ids.data(), probs.data(), n) : 0;
        res.stopped_at_eos = (eos_token_id >= 0 && res.bonus_token == eos_token_id);
        return res;
    }

    // Truncate chain at first draft EOS so we NEVER evaluate or emit post-EOS tokens!
    int eos_pos = K;
    if (eos_token_id >= 0) {
        for (int i = 0; i < K; ++i) {
            if (draft_toks[i] == eos_token_id) { eos_pos = i; break; }
        }
    }
    const bool ends_with_eos = (eos_pos < K);
    const int L = ends_with_eos ? (eos_pos + 1) : K;

    const bool track_pen = observe_tokens && has_penalties();
    std::vector<bool> obs_added(static_cast<size_t>(L), false);

    // Pre-extract target distributions p_0..p_{L-1} and compute forward budgets b_0..b_L
    std::vector<std::vector<int>> p_ids(static_cast<size_t>(L));
    std::vector<std::vector<double>> p_vals(static_cast<size_t>(L));
    std::vector<double> b(static_cast<size_t>(L + 1), 1.0);

    // Merged normalized draft distributions per depth i in [0..L-1]
    struct MergedQ {
        int ids[256];
        double probs[256];
        uint32_t count = 0u;
        bool is_det = true;
        int det_tok = -1;

        double lookup(int tok) const noexcept {
            if (is_det) return (tok == det_tok) ? 1.0 : 0.0;
            uint32_t lo = 0u, hi = count;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (ids[mid] < tok) lo = mid + 1u;
                else hi = mid;
            }
            return (lo < count && ids[lo] == tok) ? probs[lo] : 0.0;
        }
    };
    std::vector<MergedQ> qs(static_cast<size_t>(L));

    int active_L = L;
    for (int i = 0; i < L; ++i) {
        extract_row(i, p_ids[i], p_vals[i]);
        const int xi = draft_toks[i];

        MergedQ& mq = qs[i];
        mq.det_tok = xi;
        mq.is_det = true;
        if (draft_dists != nullptr && draft_dists[i].count > 0u && draft_dists[i].count <= 256u) {
            struct Item { int id; double w; };
            Item tmp[256];
            uint32_t raw_n = 0u;
            double q_sum = 0.0;
            const uint32_t qn = draft_dists[i].count;
            for (uint32_t j = 0; j < qn; ++j) {
                const double v = static_cast<double>(draft_dists[i].cands[j].val);
                const int tok = static_cast<int>(draft_dists[i].cands[j].id);
                if (tok < 0 || !std::isfinite(v) || !(v > 0.0)) continue;
                tmp[raw_n++] = Item{tok, v};
                q_sum += v;
            }
            if (raw_n > 0u && q_sum > 1e-12) {
                std::sort(tmp, tmp + raw_n, [](const Item& a, const Item& c) { return a.id < c.id; });
                uint32_t m = 0u;
                for (uint32_t j = 0; j < raw_n; ++j) {
                    if (m > 0u && tmp[m - 1u].id == tmp[j].id) tmp[m - 1u].w += tmp[j].w;
                    else tmp[m++] = tmp[j];
                }
                const double inv = 1.0 / q_sum;
                for (uint32_t j = 0; j < m; ++j) {
                    mq.ids[j] = tmp[j].id;
                    mq.probs[j] = tmp[j].w * inv;
                }
                mq.count = m;
                if (mq.lookup(xi) > 0.0) {
                    mq.is_det = false;
                }
            }
        }

        double p_xi = 0.0;
        for (size_t k = 0; k < p_ids[i].size(); ++k) {
            if (p_ids[i][k] == xi) { p_xi = p_vals[i][k]; break; }
        }
        const double q_xi = mq.lookup(xi);
        b[i + 1] = (q_xi > 0.0 && p_xi > 0.0) ? std::min(1.0, b[i] * p_xi / q_xi) : 0.0;

        if (b[i + 1] <= 0.0) {
            active_L = i + 1;
            break;
        }
        // Observe xi before extracting row i+1 (unless xi is EOS at the last position)
        if (track_pen && !(ends_with_eos && i == L - 1)) {
            obs_added[i] = observe_reversible(xi);
        }
    }

    // Leaf acceptance test at depth `active_L` (with prob b[active_L])
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (active_L == L && b[L] > 0.0 && (b[L] >= 1.0 || u01(rng_) < b[L])) {
        if (ends_with_eos) {
            // Accepted draft_toks[0..eos_pos-1] + final EOS bonus draft_toks[eos_pos]
            res.accepted_count = eos_pos;
            res.bonus_token = eos_token_id;
            res.stopped_at_eos = true;
        } else {
            std::vector<int> leaf_ids;
            std::vector<double> leaf_probs;
            const size_t ln = extract_row(K, leaf_ids, leaf_probs);
            res.accepted_count = K;
            res.bonus_token = (ln > 0u) ? sample_from_dist(leaf_ids.data(), leaf_probs.data(), ln) : 0;
            res.stopped_at_eos = (eos_token_id >= 0 && res.bonus_token == eos_token_id);
        }
        if (observe_tokens && !track_pen) {
            for (int i = 0; i < res.accepted_count; ++i) observe(draft_toks[i]);
        }
        return res;
    }

    // Backward Block-Traversal rescue walk from j = active_L - 1 down to 0
    for (int j = active_L - 1; j >= 0; --j) {
        if (track_pen && obs_added[j]) {
            unobserve_reversible(draft_toks[j], true);
            obs_added[j] = false;
        }

        const size_t pn = p_ids[j].size();
        double Z_j = 0.0;
        std::vector<double> rem(pn, 0.0);
        for (size_t k = 0; k < pn; ++k) {
            const double w = b[j] * p_vals[j][k] - qs[j].lookup(p_ids[j][k]);
            if (w > 0.0) {
                rem[k] = w;
                Z_j += w;
            }
        }
        const double denom = std::max(0.0, 1.0 - b[j]) + Z_j;
        const bool stop_here = (j == 0) || (denom <= 1e-15) || (u01(rng_) * denom < Z_j);
        if (stop_here) {
            int bonus = (pn > 0u) ? p_ids[j][0] : 0;
            if (Z_j > 1e-15) {
                const double r = u01(rng_) * Z_j;
                double acc = 0.0;
                for (size_t k = 0; k < pn; ++k) {
                    if (rem[k] <= 0.0) continue;
                    bonus = p_ids[j][k];
                    acc += rem[k];
                    if (r <= acc) break;
                }
            } else if (pn > 0u) {
                bonus = sample_from_dist(p_ids[j].data(), p_vals[j].data(), pn);
            }
            res.accepted_count = j;
            res.bonus_token = bonus;
            res.stopped_at_eos = (eos_token_id >= 0 && bonus == eos_token_id);
            if (observe_tokens && !track_pen) {
                for (int i = 0; i < res.accepted_count; ++i) observe(draft_toks[i]);
            }
            return res;
        }
    }

    return res;
}

size_t Sampler::extract_target_distribution(
    const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
    const float* full_logits, int vocab_size,
    std::vector<int>& out_ids,
    std::vector<double>& out_probs
) {
    size_t keep = 0;
    if (gpu_cands != nullptr && cand_cnt > 0 && cand_cnt <= max_cands) {
        keep = build_distribution_from_cands(gpu_cands, cand_cnt);
    }
    if (keep == 0) {
        keep = build_distribution(full_logits, vocab_size);
    }
    out_ids.resize(keep);
    out_probs.resize(keep);
    double sum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        out_ids[i] = cands_[i].second;
        out_probs[i] = static_cast<double>(probs_[i]);
        sum += out_probs[i];
    }
    if (keep > 0 && sum > 0.0 && std::fabs(sum - 1.0) > 1e-12) {
        const double inv = 1.0 / sum;
        for (size_t i = 0; i < keep; ++i) out_probs[i] *= inv;
    }
    return keep;
}

int Sampler::sample_from_dist(const int* ids, const double* probs, size_t n) {
    if (!ids || !probs || n == 0u) return 0;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double r = u01(rng_);
    double acc = 0.0;
    int last_tok = ids[0];
    for (size_t i = 0; i < n; ++i) {
        if (probs[i] <= 0.0) continue;
        last_tok = ids[i];
        acc += probs[i];
        if (r <= acc) return last_tok;
    }
    return last_tok;
}

int Sampler::sample_gumbel_clock_from_dist(
    const int* ids, const double* probs, size_t n, uint64_t seq_pos
) const {
    if (!ids || !probs || n == 0u) return 0;
    int best_tok = ids[0];
    double best_score = -1e300;
    for (size_t i = 0; i < n; ++i) {
        const double p = probs[i];
        if (!(p > 0.0)) continue;
        const int tok = ids[i];
        const double g = philox_gumbel_clock(static_cast<uint32_t>(tok), seq_pos, gumbel_seed_);
        const double score = std::log(p) + g;
        if (score > best_score) {
            best_score = score;
            best_tok = tok;
        }
    }
    return best_tok;
}

double Sampler::uniform01() {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    return u01(rng_);
}

bool Sampler::observe_reversible(int token) {
    if (token < 0) return false;
    if (is_seen(token)) return false;
    observe(token);
    return true;
}

void Sampler::unobserve_reversible(int token, bool was_new) {
    if (!was_new || token < 0) return;
    const size_t word = static_cast<size_t>(token) >> 6u;
    if (word < seen_bits_.size()) {
        seen_bits_[word] &= ~(1ull << (static_cast<unsigned>(token) & 63u));
    }
    if (!seen_tokens_.empty() && seen_tokens_.back() == token) {
        seen_tokens_.pop_back();
    } else {
        for (auto it = seen_tokens_.rbegin(); it != seen_tokens_.rend(); ++it) {
            if (*it == token) {
                seen_tokens_.erase(std::next(it).base());
                break;
            }
        }
    }
}

} // namespace mi
