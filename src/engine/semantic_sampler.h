// src/engine/semantic_sampler.h — host-side semantic token sampling
#pragma once
#include <cstdint>
#include <vector>

namespace fish {

// Sample one semantic (or EOS) token with a repetition penalty.
//
// raw_logits is either compact ([semantic_size semantic logits, 1 EOS logit])
// or the full vocabulary. Returns an absolute token id.
// Throws std::runtime_error if any candidate logit is NaN or infinite, which
// indicates numeric overflow in the model.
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
                                     bool compact_logits);

}  // namespace fish
