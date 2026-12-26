#include "request_sampling.hpp"

#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include "../execution/submit.hpp"
#include <base/cast.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::engine {

// Request composition for the rank worker. RNG is supplied
// by the caller after forward; sampling remains outside graph recording.
void sample_request_token(
    infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor indices,
    infinilm::runtime::Tensor logits, float random_value,
    float top_p, int top_k, float temperature) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Device;
    using infinilm::runtime::Tensor;
    runtime.assertOwnerThread();
    INFINILM_ASSERT_TENSORS_SAME_DEVICE(indices, logits);
    if (runtime.device() != logits->device()) {
        throw std::invalid_argument("sampling runtime and tensor devices differ");
    }
    if (runtime.isGraphRecording()) {
        throw std::invalid_argument("sampling cannot be recorded before request RNG is explicit");
    }

    const auto dtype = logits->dtype();
    const auto device_type = logits->device().type();
    const bool batched = logits->ndim() == 2;
    const size_t num_rows = batched ? logits->size(0) : 1;
    const bool greedy = random_value == 0.0f || top_p == 0.0f
                     || top_k == 1 || temperature == 0.0f;
    if (greedy) {
        INFINILM_ASSERT((logits->ndim() == 1 || batched) && logits->numel() > 0);
        INFINILM_ASSERT(indices->numel() == num_rows);
        // Provider Argmax supports the common one-dimensional reduction. Keep
        // each result scalar (including B=1), matching a full-row reduction.
        auto flat_indices = indices->view({num_rows});
        static const bool batch_argmax_2d = [] {
            const char* value = std::getenv("INFINILM_BATCH_ARGMAX_2D");
            return value != nullptr && value[0] == '1';
        }();
        if (batch_argmax_2d && batched && num_rows > 1 &&
            logits->is_contiguous() && flat_indices->is_contiguous()) {
            execution::submit<infini::ops::Argmax>(
                runtime, execution::RecordingPolicy::AllowHostReplay,
                infini::ops::Argmax::DefaultConfig(device_type),
                logits, std::optional<int64_t>{1}, false, flat_indices);
            return;
        }
        static const bool batch_cast_argmax = [] {
            const char* value = std::getenv("INFINILM_BATCH_CAST_ARGMAX");
            return value != nullptr && value[0] == '1';
        }();
        if (batch_cast_argmax && batched && num_rows > 1 &&
            dtype == DataType::kBFloat16 && logits->is_contiguous() &&
            flat_indices->is_contiguous()) {
            auto cast_logits = Tensor::empty(runtime, logits->shape(), DataType::kFloat32);
            execution::submit<infini::ops::Cast>(
                runtime, execution::RecordingPolicy::AllowHostReplay,
                infini::ops::Cast::DefaultConfig(device_type), logits, cast_logits);
            for (size_t row = 0; row < num_rows; ++row) {
                auto row_logits = cast_logits->narrow({{0, row, 1}})->view({logits->size(1)});
                auto row_index = flat_indices->narrow({{0, row, 1}})->view({});
                execution::submit<infini::ops::Argmax>(
                    runtime, execution::RecordingPolicy::AllowHostReplay,
                    infini::ops::Argmax::DefaultConfig(device_type),
                    row_logits, std::optional<int64_t>{}, false, row_index);
            }
            return;
        }
        for (size_t row = 0; row < num_rows; ++row) {
            auto row_logits = batched
                                ? logits->narrow({{0, row, 1}})->view({logits->size(1)})
                                : logits;
            auto row_index = flat_indices->narrow({{0, row, 1}})->view({});
            execution::submit<infini::ops::Argmax>(
                runtime, execution::RecordingPolicy::AllowHostReplay,
                infini::ops::Argmax::DefaultConfig(device_type),
                row_logits, std::optional<int64_t>{}, false, row_index);
        }
        return;
    }

    // Validate request scalars and the LM single-row/output-scalar layout.
    INFINILM_ASSERT(logits->ndim() == 1 && logits->numel() > 0 && logits->is_contiguous());
    INFINILM_ASSERT(indices->numel() == 1 && indices->is_contiguous());
    INFINILM_ASSERT(indices->dtype() == DataType::kInt32 || indices->dtype() == DataType::kInt64);
    INFINILM_ASSERT(std::isfinite(random_value));
    INFINILM_ASSERT(std::isfinite(top_p));
    INFINILM_ASSERT(top_k > 0);
    INFINILM_ASSERT(std::isfinite(temperature));
    INFINILM_ASSERT(greedy || temperature > 0.0f);

    const auto fill_config = infini::ops::Fill::DefaultConfig(device_type);
    const auto mul_config = infini::ops::Mul::DefaultConfig(device_type);
    const auto sampling_config = infini::ops::TopKTopPSamplingFromLogits::DefaultConfig(device_type);
    auto logits_2d = logits->view({1, logits->numel()});
    Tensor sampled_logits = logits_2d;
    Tensor scaled_logits;
    Tensor inverse_temperature;
    if (!greedy && temperature != 1.0f) {
        scaled_logits = Tensor::empty(runtime, logits_2d->shape(), dtype);
        inverse_temperature = Tensor::empty(runtime, {1, 1}, dtype);
        execution::submit<infini::ops::Fill>(
            runtime, execution::RecordingPolicy::AllowHostReplay, fill_config,
            inverse_temperature, static_cast<double>(1.0f / temperature), inverse_temperature);
        execution::submit<infini::ops::Mul>(
            runtime, execution::RecordingPolicy::AllowHostReplay, mul_config,
            logits_2d, inverse_temperature, scaled_logits);
        sampled_logits = scaled_logits;
    }

    // Host control views are eagerly copied into provider staging.
    // They are not Runtime-owned operands; the recording rejection above is required.
    int64_t top_k_value = greedy ? 1 : static_cast<int64_t>(top_k);
    float top_p_value = greedy ? 1.0f : top_p;
    const infini::ops::Device cpu{infini::ops::Device::Type::kCpu};
    const infini::ops::Tensor top_k_tensor(
        &top_k_value, infini::ops::Tensor::Shape{1}, infini::ops::DataType::kInt64, cpu);
    const infini::ops::Tensor top_p_tensor(
        &top_p_value, infini::ops::Tensor::Shape{1}, infini::ops::DataType::kFloat32, cpu);
    int64_t row_index = 0;
    std::optional<infini::ops::Tensor> row_indices;
    if (indices->dtype() == DataType::kInt64) {
        row_indices.emplace(
            &row_index, infini::ops::Tensor::Shape{1}, infini::ops::DataType::kInt64, cpu);
    }
    auto output = indices->as_strided({1}, {1});
    uint32_t random_bits;
    static_assert(sizeof(random_bits) == sizeof(random_value));
    std::memcpy(&random_bits, &random_value, sizeof(random_bits));
    const std::optional<int64_t> seed{
        static_cast<int64_t>(uint64_t{0x4c4d5f73616d706cULL} ^ random_bits)};
    const std::optional<int64_t> offset{0};
    execution::submit<infini::ops::TopKTopPSamplingFromLogits>(
        runtime, execution::RecordingPolicy::AllowHostReplay, sampling_config,
        sampled_logits, top_k_tensor, top_p_tensor, row_indices,
        std::string{"joint"}, true, false, seed, offset, output);
}

namespace {
struct RepetitionPenaltyDeviceCache {
    const void *runtime_ptr{nullptr};
    size_t capacity{0};
    size_t vocab{0};
    size_t uploaded_total{0};
    size_t prepared_rows{0};
    bool flat_indices_ready{false};
    bool selected_allocated{false};
    infinilm::runtime::DataType selected_dtype{infinilm::runtime::DataType::kBFloat16};
    infinilm::runtime::DataType allocated_selected_dtype{infinilm::runtime::DataType::kBFloat16};
    infinilm::runtime::Tensor indices;
    infinilm::runtime::Tensor penalties;
    infinilm::runtime::Tensor inverse_penalties;
    infinilm::runtime::Tensor selected;
    infinilm::runtime::Tensor selected_f32;
    infinilm::runtime::Tensor positive;
    infinilm::runtime::Tensor negative;
    infinilm::runtime::Tensor positive_scaled;
    infinilm::runtime::Tensor negative_scaled;
    infinilm::runtime::Tensor penalized;
    infinilm::runtime::Tensor penalized_out;
    std::vector<int64_t> host_indices;
    std::vector<float> host_penalties;
    std::vector<float> host_inverse_penalties;
    std::vector<std::vector<int64_t>> cached_tokens;
    std::vector<float> cached_penalties;
};

RepetitionPenaltyDeviceCache &repetition_penalty_device_cache() {
    static thread_local RepetitionPenaltyDeviceCache cache;
    return cache;
}
} // namespace

size_t prepare_repetition_penalty(
    infinilm::runtime::Runtime &runtime,
    const std::vector<std::vector<int64_t>> &penalty_tokens,
    const std::vector<float> &repetition_penalties) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Tensor;
    auto &cache = repetition_penalty_device_cache();
    if (cache.vocab == 0) {
        return 0;
    }
    const size_t rows = penalty_tokens.size();
    if (rows != repetition_penalties.size()) {
        throw std::invalid_argument(
            "repetition penalty metadata must match sampled rows");
    }
    size_t total = 0;
    for (size_t row = 0; row < rows; ++row) {
        if (repetition_penalties[row] != 1.0f) {
            total += penalty_tokens[row].size();
        }
    }
    if (total == 0) {
        return 0;
    }
    const size_t required_capacity = std::max<size_t>(total, 262144);
    const bool need_alloc = cache.runtime_ptr != &runtime || cache.capacity < total;
    if (need_alloc) {
        cache.runtime_ptr = &runtime;
        cache.capacity = required_capacity;
        cache.uploaded_total = 0;
        cache.flat_indices_ready = false;
        cache.selected_allocated = false;
        cache.cached_tokens.clear();
        cache.cached_penalties.clear();
        cache.host_indices.clear();
        cache.host_penalties.clear();
        cache.host_inverse_penalties.clear();
        cache.indices = Tensor::empty(runtime, {required_capacity}, DataType::kInt64);
        cache.penalties =
            Tensor::empty(runtime, {required_capacity}, DataType::kFloat32);
        cache.inverse_penalties =
            Tensor::empty(runtime, {required_capacity}, DataType::kFloat32);
    }
    if (!cache.selected_allocated
        || cache.allocated_selected_dtype != cache.selected_dtype) {
        auto make_f32 = [&](size_t n) {
            return Tensor::empty(runtime, {n}, DataType::kFloat32);
        };
        cache.allocated_selected_dtype = cache.selected_dtype;
        cache.selected_allocated = true;
        cache.selected =
            Tensor::empty(runtime, {cache.capacity}, cache.selected_dtype);
        cache.selected_f32 = make_f32(cache.capacity);
        cache.positive = make_f32(cache.capacity);
        cache.negative = make_f32(cache.capacity);
        cache.positive_scaled = make_f32(cache.capacity);
        cache.negative_scaled = make_f32(cache.capacity);
        cache.penalized = make_f32(cache.capacity);
        cache.penalized_out =
            Tensor::empty(runtime, {cache.capacity}, cache.selected_dtype);
    }
    cache.host_indices.reserve(required_capacity);
    cache.host_penalties.reserve(required_capacity);
    cache.host_inverse_penalties.reserve(required_capacity);
    bool cache_ok =
        !need_alloc && cache.flat_indices_ready
        && cache.cached_tokens.size() == rows
        && cache.cached_penalties == repetition_penalties
        && cache.uploaded_total == cache.host_indices.size();
    if (cache_ok) {
        for (size_t row = 0; row < rows; ++row) {
            const auto &old_tokens = cache.cached_tokens[row];
            if (repetition_penalties[row] == 1.0f) {
                if (!old_tokens.empty()) {
                    cache_ok = false;
                    break;
                }
                continue;
            }
            const auto &current_tokens = penalty_tokens[row];
            if (old_tokens.size() > current_tokens.size()
                || !std::equal(old_tokens.begin(), old_tokens.end(),
                               current_tokens.begin())) {
                cache_ok = false;
                break;
            }
        }
    }
    if (!cache_ok) {
        cache.host_indices.clear();
        cache.host_penalties.clear();
        cache.host_inverse_penalties.clear();
        cache.cached_tokens.assign(rows, {});
        cache.cached_penalties = repetition_penalties;
        cache.uploaded_total = 0;
        cache.flat_indices_ready = true;
    }
    const size_t upload_start = cache.uploaded_total;
    for (size_t row = 0; row < rows; ++row) {
        const float penalty = repetition_penalties[row];
        if (penalty == 1.0f) {
            continue;
        }
        const size_t old_len = cache.cached_tokens[row].size();
        const auto &current_tokens = penalty_tokens[row];
        for (size_t i = old_len; i < current_tokens.size(); ++i) {
            const auto token = current_tokens[i];
            if (token < 0 || token >= static_cast<int64_t>(cache.vocab)) {
                throw std::out_of_range(
                    "repetition penalty token id is outside vocabulary");
            }
            cache.host_indices.push_back(
                static_cast<int64_t>(row * cache.vocab + static_cast<size_t>(token)));
            cache.host_penalties.push_back(penalty);
            cache.host_inverse_penalties.push_back(1.0f / penalty);
        }
        if (current_tokens.size() != old_len) {
            cache.cached_tokens[row] =
                std::vector<int64_t>(current_tokens.begin(), current_tokens.end());
        }
    }
    cache.uploaded_total = total;
    cache.prepared_rows = rows;
    const size_t upload_count = total - upload_start;
    if (upload_count > 0) {
        runtime.memcpyH2D(
            reinterpret_cast<char *>(cache.indices->data())
                + upload_start * sizeof(int64_t),
            cache.host_indices.data() + upload_start,
            upload_count * sizeof(int64_t), true);
        runtime.memcpyH2D(
            reinterpret_cast<char *>(cache.penalties->data())
                + upload_start * sizeof(float),
            cache.host_penalties.data() + upload_start,
            upload_count * sizeof(float), true);
        runtime.memcpyH2D(
            reinterpret_cast<char *>(cache.inverse_penalties->data())
                + upload_start * sizeof(float),
            cache.host_inverse_penalties.data() + upload_start,
            upload_count * sizeof(float), true);
    }
    return total;
}

void apply_repetition_penalty(
    infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor logits,
    const std::vector<std::vector<int64_t>> &penalty_tokens,
    const std::vector<float> &repetition_penalties) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Device;
    using infinilm::runtime::Tensor;
    runtime.assertOwnerThread();
    if (!logits || logits->ndim() != 2 || !logits->is_contiguous() ||
        logits->numel() == 0) {
        throw std::invalid_argument(
            "repetition penalty requires contiguous 2-D logits");
    }
    if (runtime.device() != logits->device()) {
        throw std::invalid_argument(
            "repetition penalty runtime and tensor devices differ");
    }
    const size_t rows = logits->size(0);
    const int64_t vocab = logits->size(1);
    if (penalty_tokens.size() != rows ||
        repetition_penalties.size() != rows) {
        throw std::invalid_argument(
            "repetition penalty metadata must match logits rows");
    }

    bool any_penalty = false;
    for (size_t row = 0; row < rows; ++row) {
        const float penalty = repetition_penalties[row];
        if (!std::isfinite(penalty) || penalty <= 0.0f) {
            throw std::invalid_argument(
                "repetition penalty must be finite and greater than 0");
        }
        if (penalty != 1.0f && !penalty_tokens[row].empty()) {
            any_penalty = true;
        }
    }
    if (!any_penalty) {
        return;
    }

    const auto dtype = logits->dtype();
    const char *device_penalty_env = std::getenv("INFINILM_DEVICE_REPETITION_PENALTY");
    const bool use_device_penalty =
        runtime.device().type() == Device::Type::kAscend
        && (dtype == DataType::kFloat32 || dtype == DataType::kFloat16
            || dtype == DataType::kBFloat16)
        && !(device_penalty_env != nullptr && std::strcmp(device_penalty_env, "0") == 0);
    if (use_device_penalty) {
        auto &cache = repetition_penalty_device_cache();
        if (cache.vocab != vocab) {
            cache.vocab = vocab;
            cache.flat_indices_ready = false;
            cache.uploaded_total = 0;
            cache.prepared_rows = 0;
            cache.cached_tokens.clear();
            cache.cached_penalties.clear();
            cache.host_indices.clear();
            cache.host_penalties.clear();
            cache.host_inverse_penalties.clear();
        }
        if (cache.selected_dtype != dtype) {
            cache.selected_dtype = dtype;
            cache.selected_allocated = false;
        }
        const size_t total =
            prepare_repetition_penalty(runtime, penalty_tokens, repetition_penalties);
        if (total == 0) {
            return;
        }
        const auto device_type = logits->device().type();
        const auto f32 = DataType::kFloat32;
        auto use = [&](const Tensor &tensor) {
            return tensor->narrow({{0, 0, static_cast<int64_t>(total)}});
        };
        auto indices = use(cache.indices);
        auto penalties = use(cache.penalties);
        auto inverse_penalties = use(cache.inverse_penalties);
        auto selected = use(cache.selected);
        auto selected_f32 = use(cache.selected_f32);
        auto positive = use(cache.positive);
        auto negative = use(cache.negative);
        auto positive_scaled = use(cache.positive_scaled);
        auto negative_scaled = use(cache.negative_scaled);
        auto penalized = use(cache.penalized);
        auto penalized_out = use(cache.penalized_out);
        auto flat_logits = logits->view({rows * static_cast<size_t>(vocab)});
        const auto policy = infinilm::execution::RecordingPolicy::AllowHostReplay;
        infinilm::execution::submit<infini::ops::IndexSelect>(
            runtime, policy, infini::ops::IndexSelect::DefaultConfig(device_type),
            flat_logits, indices, int64_t{0}, selected);
        auto selected_compute = selected;
        if (dtype != f32) {
            infinilm::execution::submit<infini::ops::Cast>(
                runtime, policy, infini::ops::Cast::DefaultConfig(device_type),
                selected, selected_f32);
            selected_compute = selected_f32;
        }
        infinilm::execution::submit<infini::ops::ClampMin>(
            runtime, policy, infini::ops::ClampMin::DefaultConfig(device_type),
            selected_compute, 0.0, positive);
        infinilm::execution::submit<infini::ops::ClampMax>(
            runtime, policy, infini::ops::ClampMax::DefaultConfig(device_type),
            selected_compute, 0.0, negative);
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, policy, infini::ops::Mul::DefaultConfig(device_type),
            positive, inverse_penalties, positive_scaled);
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, policy, infini::ops::Mul::DefaultConfig(device_type),
            negative, penalties, negative_scaled);
        infinilm::execution::submit<infini::ops::Add>(
            runtime, policy, infini::ops::Add::DefaultConfig(device_type),
            positive_scaled, negative_scaled, penalized);
        auto final_penalized = penalized;
        if (dtype != f32) {
            infinilm::execution::submit<infini::ops::Cast>(
                runtime, policy, infini::ops::Cast::DefaultConfig(device_type),
                penalized, penalized_out);
            final_penalized = penalized_out;
        }
        infinilm::execution::submit<infini::ops::IndexCopy>(
            runtime, policy, infini::ops::IndexCopy::DefaultConfig(device_type),
            flat_logits, indices, final_penalized, int64_t{0}, flat_logits);
        return;
    }

    // Device-agnostic path: bring the selected logits row to the host, apply
    // the exact sign-preserving transform, then copy the row back.  For the
    // single-row decode shape this transfers one vocabulary row per step and
    // keeps the framework generic across backends.
    if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16
        && dtype != DataType::kBFloat16) {
        throw std::invalid_argument(
            "repetition penalty requires fp32, fp16, or bf16 logits");
    }
    std::vector<std::byte> host(logits->nbytes());
    runtime.memcpyD2H(host.data(), logits->data(), host.size());
    for (size_t row = 0; row < rows; ++row) {
        const float penalty = repetition_penalties[row];
        if (penalty == 1.0f) {
            continue;
        }
        const auto &tokens = penalty_tokens[row];
        if (dtype == DataType::kFloat32) {
            auto *data = reinterpret_cast<float *>(host.data()) + row * vocab;
            for (const auto token : tokens) {
                if (token < 0 || token >= vocab) {
                    throw std::out_of_range(
                        "repetition penalty token id is outside vocabulary");
                }
                const float value = data[token];
                data[token] = value > 0.0f ? value / penalty : value * penalty;
            }
        } else if (dtype == DataType::kFloat16) {
            auto *data = reinterpret_cast<fp16_t *>(host.data()) + row * vocab;
            for (const auto token : tokens) {
                if (token < 0 || token >= vocab) {
                    throw std::out_of_range(
                        "repetition penalty token id is outside vocabulary");
                }
                const float value = _f16_to_f32(data[token]);
                data[token] =
                    _f32_to_f16(value > 0.0f ? value / penalty : value * penalty);
            }
        } else {
            auto *data = reinterpret_cast<bf16_t *>(host.data()) + row * vocab;
            for (const auto token : tokens) {
                if (token < 0 || token >= vocab) {
                    throw std::out_of_range(
                        "repetition penalty token id is outside vocabulary");
                }
                const float value = _bf16_to_f32(data[token]);
                data[token] =
                    _f32_to_bf16(value > 0.0f ? value / penalty : value * penalty);
            }
        }
    }
    runtime.memcpyH2D(logits->data(), host.data(), host.size(), false);
}

namespace {
struct BannedTokensDeviceCache {
    const void *runtime_ptr{nullptr};
    size_t capacity{0};
    size_t vocab{0};
    infinilm::runtime::DataType dtype{infinilm::runtime::DataType::kBFloat16};
    infinilm::runtime::Tensor indices;
    infinilm::runtime::Tensor values;
    std::vector<std::vector<int64_t>> cached_rows;
};

BannedTokensDeviceCache &banned_tokens_device_cache() {
    static thread_local BannedTokensDeviceCache cache;
    return cache;
}

size_t scalar_bytes(infinilm::runtime::DataType dtype) {
    using infinilm::runtime::DataType;
    if (dtype == DataType::kFloat32) {
        return sizeof(float);
    }
    if (dtype == DataType::kFloat16 || dtype == DataType::kBFloat16) {
        return sizeof(uint16_t);
    }
    throw std::invalid_argument(
        "banned tokens require fp32, fp16, or bf16 logits");
}

void write_negative_infinity(std::byte *dst, infinilm::runtime::DataType dtype) {
    using infinilm::runtime::DataType;
    if (dtype == DataType::kFloat32) {
        const float value = -std::numeric_limits<float>::infinity();
        std::memcpy(dst, &value, sizeof(value));
    } else if (dtype == DataType::kFloat16) {
        const uint16_t value = 0xFC00U;
        std::memcpy(dst, &value, sizeof(value));
    } else if (dtype == DataType::kBFloat16) {
        const uint16_t value = 0xFF80U;
        std::memcpy(dst, &value, sizeof(value));
    }
}
} // namespace

void apply_banned_tokens(
    infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor logits,
    const std::vector<std::vector<int64_t>> &banned_tokens) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Device;
    using infinilm::runtime::Tensor;
    runtime.assertOwnerThread();
    if (!logits || logits->ndim() != 2 || !logits->is_contiguous()
        || logits->numel() == 0) {
        throw std::invalid_argument(
            "banned tokens require contiguous 2-D logits");
    }
    if (runtime.device() != logits->device()) {
        throw std::invalid_argument(
            "banned tokens runtime and tensor devices differ");
    }
    const size_t rows = logits->size(0);
    const int64_t vocab = logits->size(1);
    if (banned_tokens.size() != rows) {
        throw std::invalid_argument(
            "banned token metadata must match logits rows");
    }
    size_t total = 0;
    for (const auto &row : banned_tokens) {
        for (const int64_t token : row) {
            if (token < 0 || token >= vocab) {
                throw std::out_of_range(
                    "banned token id is outside vocabulary");
            }
        }
        total += row.size();
    }
    if (total == 0) {
        return;
    }

    const auto dtype = logits->dtype();
    const size_t bytes_per_value = scalar_bytes(dtype);
    const char *device_mask_env = std::getenv("INFINILM_DEVICE_TOKEN_MASK");
    const bool use_device_mask =
        runtime.device().type() == Device::Type::kAscend
        && !(device_mask_env != nullptr && std::strcmp(device_mask_env, "0") == 0);
    if (!use_device_mask) {
        std::vector<std::byte> host(logits->nbytes());
        runtime.memcpyD2H(host.data(), logits->data(), host.size());
        for (size_t row = 0; row < rows; ++row) {
            for (const int64_t token : banned_tokens[row]) {
                const size_t offset =
                    (row * static_cast<size_t>(vocab) + static_cast<size_t>(token))
                    * bytes_per_value;
                write_negative_infinity(host.data() + offset, dtype);
            }
        }
        runtime.memcpyH2D(logits->data(), host.data(), host.size(), false);
        return;
    }

    auto &cache = banned_tokens_device_cache();
    const bool rebuild =
        cache.runtime_ptr != &runtime || cache.vocab != static_cast<size_t>(vocab)
        || cache.dtype != dtype || cache.capacity < total
        || cache.cached_rows != banned_tokens;
    if (rebuild) {
        cache.capacity = std::max<size_t>(total, 64);
        cache.runtime_ptr = &runtime;
        cache.vocab = static_cast<size_t>(vocab);
        cache.dtype = dtype;
        cache.indices =
            Tensor::empty(runtime, {cache.capacity}, DataType::kInt64);
        cache.values = Tensor::empty(runtime, {cache.capacity}, dtype);
        std::vector<int64_t> host_indices;
        host_indices.reserve(total);
        std::vector<std::byte> host_values(total * bytes_per_value);
        for (size_t row = 0; row < rows; ++row) {
            for (const int64_t token : banned_tokens[row]) {
                host_indices.push_back(
                    static_cast<int64_t>(
                        row * static_cast<size_t>(vocab)
                        + static_cast<size_t>(token)));
                write_negative_infinity(
                    host_values.data()
                        + host_indices.size() * bytes_per_value
                        - bytes_per_value,
                    dtype);
            }
        }
        runtime.memcpyH2D(
            cache.indices->data(), host_indices.data(),
            host_indices.size() * sizeof(int64_t), false);
        runtime.memcpyH2D(
            cache.values->data(), host_values.data(),
            host_values.size(), false);
        cache.cached_rows = banned_tokens;
    }
    const auto device_type = logits->device().type();
    const auto policy =
        infinilm::execution::RecordingPolicy::AllowHostReplay;
    auto indices = cache.indices->narrow(
        {{0, 0, static_cast<int64_t>(total)}});
    auto values = cache.values->narrow(
        {{0, 0, static_cast<int64_t>(total)}});
    auto flat_logits =
        logits->view({rows * static_cast<size_t>(vocab)});
    infinilm::execution::submit<infini::ops::IndexCopy>(
        runtime, policy,
        infini::ops::IndexCopy::DefaultConfig(device_type),
        flat_logits, indices, values, int64_t{0}, flat_logits);
}

} // namespace infinilm::engine
