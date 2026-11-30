// src/engine/semantic_sampler.cc
#include "engine/semantic_sampler.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace fish {
namespace {

void apply_repetition_penalty(std::vector<float>* logits,
                              const std::vector<int32_t>& generated_semantics,
                              int semantic_start,
                              int semantic_end,
                              int eos_id,
                              float repetition_penalty) {
    if (!logits || logits->empty()) return;
    if (std::abs(repetition_penalty - 1.0f) < 1e-6f) return;

    std::vector<char> seen(logits->size(), 0);
    for (int32_t token : generated_semantics) {
        int local_idx = -1;
        if (token >= semantic_start && token <= semantic_end) {
            local_idx = token - semantic_start;
        } else if (token == eos_id) {
            local_idx = static_cast<int>(logits->size()) - 1;
        }
        if (local_idx < 0 || local_idx >= static_cast<int>(logits->size()) || seen[local_idx]) {
            continue;
        }
        seen[local_idx] = 1;
        float& logit = (*logits)[local_idx];
        if (logit < 0.0f) logit *= repetition_penalty;
        else logit /= repetition_penalty;
    }
}

}  // namespace

int32_t sample_semantic_with_penalty(const std::vector<float>& raw_logits,
                                     const std::vector<int32_t>& generated_semantics,
                                     int semantic_start,
                                     int semantic_size,
                                     int eos_id,
                                     float temperature,
                                     float top_p,
                                     int top_k,
                                     uint64_t seed,
                                     float repetition_penalty,
                                     bool compact_logits) {
    std::vector<float> logits;
    logits.reserve(static_cast<std::size_t>(semantic_size) + 1);
    if (compact_logits) {
        logits = raw_logits;
    } else {
        for (int i = 0; i < semantic_size; ++i) {
            logits.push_back(raw_logits[semantic_start + i]);
        }
        logits.push_back(raw_logits[eos_id]);
    }

    for (float value : logits) {
        if (!std::isfinite(value))
            throw std::runtime_error(
                "Non-finite semantic logit (numeric overflow in the model)");
    }

    apply_repetition_penalty(&logits, generated_semantics, semantic_start,
                             semantic_start + semantic_size - 1,
                             eos_id, repetition_penalty);

    const int sz = static_cast<int>(logits.size());
    const int actual_k = std::min(std::max(top_k, 1), sz);

    // Probabilities over the whole candidate set; only the top k need ordering.
    const float raw_max = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(sz);
    float sum_e = 0.0f;
    for (int i = 0; i < sz; ++i) {
        probs[i] = std::exp(logits[i] - raw_max);
        sum_e += probs[i];
    }
    const float inv_sum = 1.0f / std::max(sum_e, 1e-20f);

    std::vector<int> order(sz);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + actual_k, order.end(),
                      [&](int a, int b) {
                          return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
                      });

    std::vector<char> keep(sz, 0);
    float cumsum = 0.0f;
    for (int i = 0; i < actual_k; ++i) {
        cumsum += probs[order[i]] * inv_sum;
        if (i > 0 && cumsum > top_p) break;
        keep[order[i]] = 1;
    }

    const float inv_temp = 1.0f / std::max(temperature, 1e-5f);
    float max_l = -1e30f;
    for (int i = 0; i < sz; ++i) {
        logits[i] = keep[i] ? logits[i] * inv_temp : -1e30f;
        max_l = std::max(max_l, logits[i]);
    }

    sum_e = 0.0f;
    for (int i = 0; i < sz; ++i) {
        logits[i] = std::exp(logits[i] - max_l);
        sum_e += logits[i];
    }
    const float inv_final_sum = 1.0f / std::max(sum_e, 1e-20f);
    for (float& value : logits) value *= inv_final_sum;

    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float r = dist(gen);
    float acc = 0.0f;
    for (int i = 0; i < sz; ++i) {
        acc += logits[i];
        if (r < acc) return i == sz - 1 ? eos_id : (semantic_start + i);
    }
    return semantic_start;
}

}  // namespace fish
