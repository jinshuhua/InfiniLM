#pragma once

#include "runtime/tensor.hpp"

#include <cstdint>
#include <vector>

namespace infinilm::engine {

// One request composition for the rank worker.
void sample_request_token(
    infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor indices,
    infinilm::runtime::Tensor logits, float random_value,
    float top_p, int top_k, float temperature);

// Set the logits of request-scoped banned tokens to -inf before sampling.
void apply_banned_tokens(
    infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor logits,
    const std::vector<std::vector<int64_t>> &banned_tokens);

} // namespace infinilm::engine
