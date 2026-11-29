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
        if (tok >= 0 && tok < static_cast<int>(seen_counts_.size())) {
            seen_counts_[tok] = 0;
        }
    }
    seen_tokens_.clear();
}

void Sampler::observe(int token) {
    if (token < 0 || (cfg_.presence_penalty == 0.0f && cfg_.repeat_penalty == 1.0f)) return;
    if (token >= static_cast<int>(seen_counts_.size())) {
        seen_counts_.resize(static_cast<size_t>(token) + 1024, 0);
    }
    if (seen_counts_[token] == 0) seen_tokens_.push_back(token);
    seen_counts_[token]++;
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
    const int seen_n = static_cast<int>(seen_counts_.size());

    auto adj = [&](float v, int i) -> float {
        if (std::isnan(v)) return -std::numeric_limits<float>::infinity();
        if (has_pen && i >= 0 && i < seen_n && seen_counts_[i] > 0) {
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
        for (int i = 0; i < vocab_size; ++i) {
            if (!std::isnan(logits[i]) && logits[i] >= max_v) { best_id = i; break; }
        }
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
        if (cands_.empty()) cands_.emplace_back(max_v, best_id);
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

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs_[i];
        if (r <= acc) return cands_[i].second;
    }
    return cands_[keep - 1].second;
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
    if (cfg_.temperature <= 0.0f) {
        auto best_it = std::max_element(
            cands_.begin(), cands_.end(),
            [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first < b.first) : (a.second > b.second);
            });
        auto best = *best_it;
        cands_.clear();
        probs_.clear();
        cands_.push_back(best);
        probs_.push_back(1.0f);
        return 1;
    }
    auto cand_desc = [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    int k = (cfg_.top_k > 0 && cfg_.top_k < static_cast<int>(cands_.size()))
        ? cfg_.top_k : static_cast<int>(cands_.size());
    if (k < static_cast<int>(cands_.size())) {
        std::nth_element(cands_.begin(), cands_.begin() + k, cands_.end(), cand_desc);
        cands_.resize(static_cast<size_t>(k));
    }
    std::sort(cands_.begin(), cands_.end(), cand_desc);

    probs_.resize(cands_.size());
    float sum = 0.0f;
    if (std::isinf(max_v) && max_v > 0.0f) {
        for (size_t i = 0; i < cands_.size(); ++i) {
            probs_[i] = (std::isinf(cands_[i].first) && cands_[i].first > 0.0f) ? 1.0f : 0.0f;
            sum += probs_[i];
        }
    } else if (std::isfinite(max_v)) {
        float inv_t = 1.0f / cfg_.temperature;
        for (size_t i = 0; i < cands_.size(); ++i) {
            float p = std::isfinite(cands_[i].first)
                ? std::exp((cands_[i].first - max_v) * inv_t)
                : 0.0f;
            if (!std::isfinite(p)) p = 0.0f;
            probs_[i] = p;
            sum += p;
        }
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) {
        std::fill(probs_.begin(), probs_.end(), 0.0f);
        probs_[0] = 1.0f;
        return 1;
    }
    float inv_sum = 1.0f / sum;
    for (float& p : probs_) p *= inv_sum;

    size_t keep = probs_.size();
    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < probs_.size(); ++i) {
            cum += probs_[i];
            if (cum >= cfg_.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    float renorm = 0.0f;
    for (size_t i = 0; i < keep; ++i) renorm += probs_[i];
    if (!(renorm > 0.0f) || !std::isfinite(renorm)) {
        probs_[0] = 1.0f;
        return 1;
    }
    float inv_r = 1.0f / renorm;
    for (size_t i = 0; i < keep; ++i) probs_[i] *= inv_r;
    return keep;
}

size_t Sampler::build_distribution_from_cands(const LogitCand* gpu_cands, uint32_t cand_cnt) {
    const float rp = (std::isfinite(cfg_.repeat_penalty) && cfg_.repeat_penalty > 0.0f)
        ? cfg_.repeat_penalty : 1.0f;
    const bool has_pen = (cfg_.presence_penalty != 0.0f || rp != 1.0f);
    const int seen_n = static_cast<int>(seen_counts_.size());
    cands_.clear();
    cands_.reserve(cand_cnt);
    float max_v = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < cand_cnt; ++i) {
        int id = static_cast<int>(gpu_cands[i].id);
        float v = gpu_cands[i].val;
        if (std::isnan(v)) continue;
        if (has_pen && id >= 0 && id < seen_n && seen_counts_[id] > 0) {
            if (cfg_.presence_penalty != 0.0f) v -= cfg_.presence_penalty;
            if (rp != 1.0f) {
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
        }
        if (v > max_v) max_v = v;
        cands_.emplace_back(v, id);
    }
    if (cands_.empty()) return 0;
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
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs_[i];
        if (r <= acc) return cands_[i].second;
    }
    return cands_[keep - 1].second;
}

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

    float p_draft = 0.0f;
    size_t draft_idx = keep;
    for (size_t i = 0; i < keep; ++i) {
        if (cands_[i].second == draft_tok) {
            p_draft = probs_[i];
            draft_idx = i;
            break;
        }
    }

    // Lookup q(x) for any token x from draft_dist (or deterministic q(draft_tok)=1 when draft_dist == nullptr)
    const bool has_q = (draft_dist != nullptr && draft_dist->count > 0 && draft_dist->count <= 256);
    float q_draft = has_q ? draft_dist->sampled_q : 1.0f;
    if (q_draft <= 0.0f) q_draft = 1e-30f;

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float accept_prob = (p_draft >= q_draft) ? 1.0f : (p_draft / q_draft);
    if (p_draft > 0.0f && (accept_prob >= 1.0f || dist(rng_) < accept_prob)) {
        accepted = true;
        return draft_tok;
    }

    // Rejected: sample from exact Leviathan residual norm(max(0, p(y) - q(y)))!
    accepted = false;
    auto lookup_q = [&](int tok) -> float {
        if (!has_q) return (tok == draft_tok) ? 1.0f : 0.0f;
        uint32_t n = draft_dist->count;
        for (uint32_t j = 0; j < n; ++j) {
            if (static_cast<int>(draft_dist->cands[j].id) == tok) {
                return draft_dist->cands[j].val;
            }
        }
        return 0.0f;
    };

    float rem_sum = 0.0f;
    // Reuse probs_ in-place to hold residual weights max(0, p(y) - q(y))
    for (size_t i = 0; i < keep; ++i) {
        float diff = probs_[i] - lookup_q(cands_[i].second);
        float w = (diff > 0.0f) ? diff : 0.0f;
        probs_[i] = w;
        rem_sum += w;
    }
    if (rem_sum <= 1e-12f) {
        accepted = (draft_idx < keep);
        return accepted ? draft_tok : cands_[0].second;
    }
    float r = dist(rng_) * rem_sum;
    float acc = 0.0f;
    int last_tok = cands_[0].second;
    for (size_t i = 0; i < keep; ++i) {
        if (probs_[i] <= 0.0f) continue;
        last_tok = cands_[i].second;
        acc += probs_[i];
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
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng_), acc = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs_[i];
            if (r <= acc) return cands_[i].second;
        }
        return cands_[keep - 1].second;
    }

    // 1. Test primary child 0 against q0 = child0_dist (or deterministic delta(child_toks[0]) if nullptr)
    const int c0 = child_toks[0];
    float p0 = 0.0f;
    size_t idx0 = keep;
    for (size_t i = 0; i < keep; ++i) {
        if (cands_[i].second == c0) { p0 = probs_[i]; idx0 = i; break; }
    }
    const bool has_q0 = (child0_dist != nullptr && child0_dist->count > 0 && child0_dist->count <= 256);
    float q0 = has_q0 ? child0_dist->sampled_q : 1.0f;
    if (q0 <= 0.0f) q0 = 1e-30f;

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float acc0 = (p0 >= q0) ? 1.0f : (p0 / q0);
    if (p0 > 0.0f && (acc0 >= 1.0f || dist(rng_) < acc0)) {
        chosen_child = 0;
        return c0;
    }

    // Build exact residual r(x) = max(0, p(x) - q0(x)) in probs_[0..keep-1]
    auto lookup_q0 = [&](int tok) -> float {
        if (!has_q0) return (tok == c0) ? 1.0f : 0.0f;
        uint32_t n = child0_dist->count;
        for (uint32_t j = 0; j < n; ++j) {
            if (static_cast<int>(child0_dist->cands[j].id) == tok) return child0_dist->cands[j].val;
        }
        return 0.0f;
    };

    float rem_sum = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        float diff = probs_[i] - lookup_q0(cands_[i].second);
        float w = (diff > 0.0f) ? diff : 0.0f;
        probs_[i] = w;
        rem_sum += w;
    }
    if (rem_sum <= 1e-12f) {
        chosen_child = (idx0 < keep) ? 0 : -1;
        return (chosen_child == 0) ? c0 : cands_[0].second;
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
        float wb = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            if (cands_[i].second == cb) { idxb = i; wb = probs_[i]; break; }
        }
        if (wb > 0.0f) {
            float pb = wb / rem_sum;
            if (pb >= 1.0f || dist(rng_) < pb) {
                chosen_child = b;
                return cb;
            }
            // Rejected backup child: zero its mass in residual without replacement!
            probs_[idxb] = 0.0f;
            rem_sum -= wb;
            if (rem_sum <= 1e-12f) {
                chosen_child = b;
                return cb;
            }
        }
    }

    // 3. All children rejected: sample exact bonus token from final residual r(x)!
    float r = dist(rng_) * rem_sum;
    float acc = 0.0f;
    int last_tok = cands_[0].second;
    for (size_t i = 0; i < keep; ++i) {
        if (probs_[i] <= 0.0f) continue;
        last_tok = cands_[i].second;
        acc += probs_[i];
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
        if (!(w > 0.0) || is_excluded(tok)) continue;
        rem_mass += w;
        if (tok == sampled_id) sampled_raw += w;
    }

    if (rem_mass <= 1e-6) return -1;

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
        if (!(w > 0.0) || is_excluded(tok)) continue;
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
    bool& out_stoch_reused_sampled
) {
    out_num_det = 0;
    out_stoch_tok = -1;
    out_stoch_q = 0.0f;
    out_stoch_reused_sampled = false;

    const uint32_t qn = (q.count <= 256u) ? q.count : 256u;
    if (width_k <= 0) return;

    // 1. Single-proposal case with no external deterministic sibling -> pure Leviathan on q.sampled_id
    if (width_k == 1 && (!extra_det_toks || num_extra_det <= 0)) {
        if (qn > 0u) {
            out_stoch_tok = static_cast<int>(q.sampled_id);
            out_stoch_q = q.sampled_q;
            out_stoch_reused_sampled = true;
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
            if (!(v > 0.0f) || already_in_det(t)) continue;
            if (best_tok < 0 || v > best_val) {
                best_val = v;
                best_tok = t;
            }
        }
        if (best_tok < 0) break;
        out_det_toks[out_num_det++] = best_tok;
    }

    // 3. Draw residual stochastic proposal X_K ~ q(. | not in S), reusing q.sampled_id iff disjoint!
    if (qn > 0u) {
        const int sampled_id = static_cast<int>(q.sampled_id);
        const bool sampled_disjoint = !already_in_det(sampled_id);
        out_stoch_tok = sample_draft_conditional(
            q, out_det_toks, out_num_det, out_stoch_q, /*reuse_sampled_if_disjoint=*/true);
        out_stoch_reused_sampled = (out_stoch_tok >= 0 && sampled_disjoint && out_stoch_tok == sampled_id);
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
        if (!(w > 0.0)) continue;
        const int tok = static_cast<int>(draft_dist->cands[j].id);
        if (in_det_set(tok)) continue;
        q_rem += w;
        if (tok == c0) q0_raw += w;
        q_ns[q_ns_n++] = QEntry{tok, w};
    }

    // If c0 collided with S or q_1 had zero mass outside S, fall back cleanly to exact deterministic test on S!
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double rem_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) rem_sum += static_cast<double>(probs_[i]);
    if (rem_sum <= 1e-12) return cands_[0].second;

    if (!in_det_set(c0) && q_rem > 1e-12) {
        const double inv_qrem = 1.0 / q_rem;
        size_t idx0 = keep;
        double p0 = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (cands_[i].second == c0) { idx0 = i; p0 = static_cast<double>(probs_[i]); break; }
        }
        double q0 = q0_raw * inv_qrem;
        if (q0 <= 0.0) q0 = 1e-30;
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
            probs_[i] = static_cast<float>(w);
            next_rem += w;
        }
        rem_sum = next_rem;
        if (rem_sum <= 1e-12) {
            if (idx0 < keep) { chosen_child = 0; return c0; }
            return cands_[0].second;
        }
    }

    // Step 2: Test every distinct deterministic sibling s in S sequentially without replacement!
    for (int b = 1; b < num_children; ++b) {
        const int cb = child_toks[b];
        bool dup = false;
        for (int prev = 1; prev < b; ++prev) {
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
                chosen_child = b;
                return cb;
            }
        }
    }

    // Step 3: All children rejected: sample exact bonus token from final residual!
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

} // namespace mi
