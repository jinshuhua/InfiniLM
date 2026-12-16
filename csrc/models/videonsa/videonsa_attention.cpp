#include "videonsa_attention.hpp"
#include "../../layers/attention/attention_checks.hpp"
#include "../../execution/paged_cache_checks.hpp"
#include "../../execution/submit.hpp"
#include "../../execution/tensor_expressions.hpp"
#include "../../global_state/global_state.hpp"
#include "../../utils.hpp"
#include "runtime/context.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <algorithm>
#include <atomic>
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <base/gemm.h>
#include <base/flash_attn_varlen_func.h>
#include <base/reshape_and_cache_flash.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
#include "base/internal_softmax.h"
#include "base/causal_softmax.h"
#include "base/mrope.h"
#include "base/rotary_embedding.h"
#include "base/nsa_compress_paged_cache.h"
#include "base/nsa_paged_attention.h"
#include "base/sigmoid.h"
#include "base/mul.h"
#include "base/add.h"
#include "base/embedding.h"
#include "base/fill.h"
#include "base/gelu.h"
#include "base/sum.h"
#include "base/take.h"

namespace infinilm::models::videonsa {

// Official VideoNSA prefill NSA (vision queries):
//   compress: mean-pool KV + block attention + top-k block indices
//   select:   full attention over the selected blocks (causal tokens)
//   window:   causal sliding-window attention
//   out = g_cmp * o_cmp + g_slc * o_slc + g_swa * o_swa
//
// `q`, `k`, `v` are [T, H, D] / [T, G, D] with GQA `H / G` (the model uses
// 28/4). `gates` is [T, 3, H] already sigmoided and vision-masked by the
// caller. The result is [T, H, D]; the caller adds the dense text branch.
infinilm::runtime::Tensor nsa_prefill_aclnn(infinilm::runtime::Runtime &runtime,
                                            const infinilm::runtime::Tensor &q,
                                            const infinilm::runtime::Tensor &k,
                                            const infinilm::runtime::Tensor &v,
                                            const infinilm::runtime::Tensor &gates,
                                            size_t num_heads,
                                            size_t num_kv_heads,
                                            size_t head_dim,
                                            int64_t block_size,
                                            int64_t select_blocks,
                                            int64_t window_size,
                                            float scale);

// Batched all-vision prefill: same arithmetic as `nsa_prefill_aclnn` when the
// block top-k selects every block (segment length <= select_blocks * block_size)
// and every segment carries vision.  `seg_lens` are the request segment lengths
// of the packed prefill step; `q`/`k`/`v`/`gates` cover the concatenated tokens.
infinilm::runtime::Tensor nsa_prefill_vision_batch(infinilm::runtime::Runtime &runtime,
                                                   const infinilm::runtime::Tensor &q,
                                                   const infinilm::runtime::Tensor &k,
                                                   const infinilm::runtime::Tensor &v,
                                                   const infinilm::runtime::Tensor &gates,
                                                   const std::vector<std::int32_t> &seg_lens,
                                                   size_t num_heads,
                                                   size_t num_kv_heads,
                                                   size_t head_dim,
                                                   int64_t block_size,
                                                   int64_t window_size,
                                                   float scale);

// Called by the model after a recoverable failure; all later calls throw so
// the caller can keep using the dense path for the rest of the process.
void nsa_aclnn_disable();

// Clears only a budget-exhaustion disable (not a real operator failure) and
// resets the per-process call counter.  Called at a request boundary when
// VIDEONSA_ACLNN_RESET_BUDGET_PER_REQUEST=1.
void nsa_aclnn_reset_budget();

// Debug helper: dump a tensor as row-major float32 into `dir/name.f32`.
void nsa_dump_tensor_f32(infinilm::runtime::Runtime &runtime,
                         const infinilm::runtime::Tensor &tensor,
                         const std::string &dir, const char *name);


namespace {

constexpr size_t kNsaBlockSize = 64;
constexpr int kNsaSelectBlocks = 32;
// Upper bound for the all-selected batched prefill path (each segment is
// separately capped at kNsaSelectBlocks).  The old 160 forced a legitimate
// c16 x 1280 batch onto the slow per-request ACLNN path.
constexpr size_t kMaxBatchTotalBlocks = 512;

// Batched all-vision prefill (see nsa_prefill_vision_batch).  Enabled by
// default; VIDEONSA_NSA_BATCH=0 restores the per-segment call loop.
bool nsa_batch_prefill_enabled() {
    static const bool enabled = [] {
        const char *env = std::getenv("VIDEONSA_NSA_BATCH");
        return env == nullptr || std::string(env) != "0";
    }();
    return enabled;
}

// Source vectors remain alive through completion or fail-stop in this local upload.
void upload_custom_rope_cache(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor table, const infinilm::runtime::Tensor &host) {
    try {
        table->copy_from(runtime, host);
        runtime.syncStream(); // cache creation only; never forward
    } catch (...) {
        const auto failure = std::current_exception();
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        std::rethrow_exception(failure);
    }
}

// Temporarily creating cache here. Scheduled to be replaced by a revamped mrope module.
std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> build_mrope_cache(infinilm::runtime::Runtime &runtime, size_t max_seq_len,
                                                                                  size_t rotary_dim,
                                                                                  double theta,
                                                                                  const infinilm::runtime::DataType &dtype,
                                                                                  const infinilm::runtime::Device &device) {
    runtime.assertOwnerThread();
    if (runtime.device() != device) {
        throw std::invalid_argument("VideoNSA MRoPE cache Runtime and device must agree");
    }
    if (rotary_dim == 0 || rotary_dim % 2 != 0) {
        throw std::invalid_argument("VideoNSAAttention: invalid mrope rotary_dim");
    }
    const size_t cache_dim = rotary_dim / 2;
    const size_t numel = max_seq_len * cache_dim;
    std::vector<float> sin_data(numel);
    std::vector<float> cos_data(numel);
    for (size_t pos = 0; pos < max_seq_len; ++pos) {
        for (size_t dim_idx = 0; dim_idx < cache_dim; ++dim_idx) {
            const float inv_freq = 1.0f / std::pow(static_cast<float>(theta), 2.0f * static_cast<float>(dim_idx) / static_cast<float>(rotary_dim));
            const float angle = static_cast<float>(pos) * inv_freq;
            const size_t offset = pos * cache_dim + dim_idx;
            sin_data[offset] = std::sin(angle);
            cos_data[offset] = std::cos(angle);
        }
    }

    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    auto sin_cache = infinilm::runtime::Tensor::empty(runtime, {max_seq_len, cache_dim}, dtype);
    auto cos_cache = infinilm::runtime::Tensor::empty(runtime, {max_seq_len, cache_dim}, dtype);
    if (dtype == infinilm::runtime::DataType::kFloat32) {
        auto sin_cpu = infinilm::runtime::Tensor::from_blob(sin_data.data(), {max_seq_len, cache_dim}, infinilm::runtime::DataType::kFloat32, cpu);
        auto cos_cpu = infinilm::runtime::Tensor::from_blob(cos_data.data(), {max_seq_len, cache_dim}, infinilm::runtime::DataType::kFloat32, cpu);
        upload_custom_rope_cache(runtime, sin_cache, sin_cpu);
        upload_custom_rope_cache(runtime, cos_cache, cos_cpu);
        return {sin_cache, cos_cache};
    }
    if (dtype == infinilm::runtime::DataType::kBFloat16) {
        std::vector<uint16_t> sin_bf16(numel);
        std::vector<uint16_t> cos_bf16(numel);
        for (size_t i = 0; i < numel; ++i) {
            sin_bf16[i] = f32_to_bf16(sin_data[i]);
            cos_bf16[i] = f32_to_bf16(cos_data[i]);
        }
        auto sin_cpu = infinilm::runtime::Tensor::from_blob(sin_bf16.data(), {max_seq_len, cache_dim}, infinilm::runtime::DataType::kBFloat16, cpu);
        auto cos_cpu = infinilm::runtime::Tensor::from_blob(cos_bf16.data(), {max_seq_len, cache_dim}, infinilm::runtime::DataType::kBFloat16, cpu);
        upload_custom_rope_cache(runtime, sin_cache, sin_cpu);
        upload_custom_rope_cache(runtime, cos_cache, cos_cpu);
        return {sin_cache, cos_cache};
    }
    if (dtype == infinilm::runtime::DataType::kFloat16) {
        std::vector<uint16_t> sin_f16(numel);
        std::vector<uint16_t> cos_f16(numel);
        for (size_t i = 0; i < numel; ++i) {
            sin_f16[i] = f32_to_f16(sin_data[i]);
            cos_f16[i] = f32_to_f16(cos_data[i]);
        }
        auto sin_cpu = infinilm::runtime::Tensor::from_blob(sin_f16.data(), {max_seq_len, cache_dim}, infinilm::runtime::DataType::kFloat16, cpu);
        auto cos_cpu = infinilm::runtime::Tensor::from_blob(cos_f16.data(), {max_seq_len, cache_dim}, infinilm::runtime::DataType::kFloat16, cpu);
        upload_custom_rope_cache(runtime, sin_cache, sin_cpu);
        upload_custom_rope_cache(runtime, cos_cache, cos_cpu);
        return {sin_cache, cos_cache};
    }
    throw std::runtime_error("VideoNSAAttention: mrope cache dtype is unsupported");
}

// The shared cache is [cos | sin].  Passing the two columns as adjacent views
// lets the Mrope kernel use CANN's fused RopeWithSinCosCache op without
// repacking or copying the table.
std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> packed_mrope_views(
    const infinilm::runtime::Tensor &packed, size_t half) {
    const auto h = static_cast<int64_t>(half);
    return {packed->narrow({{1, 0, h}}), packed->narrow({{1, h, h}})};
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> apply_mrope(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &q,
                                                                            const infinilm::runtime::Tensor &k,
                                                                            const infinilm::runtime::Tensor &positions,
                                                                            const infinilm::runtime::Tensor &cos_cache,
                                                                            const infinilm::runtime::Tensor &sin_cache,
                                                                            size_t head_dim,
                                                                            size_t rotary_dim,
                                                                            const std::array<int, 3> &section,
                                                                            bool interleaved) {
    const size_t num_tokens = q->size(0);
    auto flatten_for_rope = [&](const infinilm::runtime::Tensor &x, size_t heads) {
        // Q/K are slices of the fused QKV projection, so a token row is
        // contiguous but the row stride is the full QKV width.  Keep that
        // strided view instead of copying both tensors every layer.  The fused
        // Mrope kernel accepts non-contiguous rows; the ATen fallback handles
        // them as well.
        if (x->ndim() == 3 && x->stride(1) == head_dim && x->stride(2) == 1 &&
            x->stride(0) >= heads * head_dim) {
            return x->as_strided(
                {(infinilm::runtime::Size)num_tokens,
                 (infinilm::runtime::Size)(heads * head_dim)},
                {x->stride(0), 1});
        }
        return x->contiguous(runtime)->view(
            {num_tokens, heads * head_dim});
    };
    auto q_flat = flatten_for_rope(q, q->size(1));
    auto k_flat = flatten_for_rope(k, k->size(1));
    auto q_out = infinilm::runtime::Tensor::empty(runtime, q_flat->shape(), q_flat->dtype());
    auto k_out = infinilm::runtime::Tensor::empty(runtime, k_flat->shape(), k_flat->dtype());
    execution::submit<infini::ops::Mrope>(
        runtime, execution::RecordingPolicy::HostOnly,
        infini::ops::Mrope::DefaultConfig(runtime.device().type()),
        q_flat, k_flat, cos_cache, sin_cache, positions,
        static_cast<int>(head_dim), static_cast<int>(rotary_dim),
        section[0], section[1], section[2], interleaved, q_out, k_out);
    INFINILM_TRACE_OP(MRoPE, q_out);
    return {q_out->view(q->shape()), k_out->view(k->shape())};
}

infinilm::runtime::Tensor mean_pool_blocks(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &x, size_t block_size) {
    const size_t seq_len = x->size(0);
    std::vector<infinilm::runtime::Tensor> blocks;
    blocks.reserve((seq_len + block_size - 1) / block_size);
    for (size_t start = 0; start < seq_len; start += block_size) {
        const size_t len = std::min(block_size, seq_len - start);
        auto block = x->narrow({{0, start, len}});
        const auto pooling_axes = infinilm::execution::tensor_checks::sum::normalized_dim(block, {0});
        auto pooled = infinilm::runtime::Tensor::empty(runtime, infinilm::execution::tensor_checks::sum::reduced_shape(block, pooling_axes, false), block->dtype());
        infinilm::execution::tensor_checks::sum::validate(runtime, pooled, block, pooling_axes, false);
        infinilm::execution::submit<infini::ops::Sum>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly, infini::ops::Sum::DefaultConfig(runtime.device().type()), block, std::optional<std::vector<int64_t>>{std::vector<int64_t>(pooling_axes.begin(), pooling_axes.end())}, false, std::optional<infini::ops::DataType>{}, pooled);
        blocks.push_back(pooled->unsqueeze(0));
    }
    if (blocks.size() == 1) {
        return blocks.front();
    }
    return infinilm::execution::cat_alloc(runtime, blocks, 0);
}

infinilm::runtime::Tensor repeat_group_tensor(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &x, size_t repeats) {
    std::vector<infinilm::runtime::Tensor> copies;
    copies.reserve(repeats);
    for (size_t i = 0; i < repeats; ++i) {
        copies.push_back(x);
    }
    if (copies.size() == 1) {
        return copies.front();
    }
    return infinilm::execution::cat_alloc(runtime, copies, 0);
}

infinilm::runtime::Tensor grouped_dense_attention(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &q,
                                                  const infinilm::runtime::Tensor &k,
                                                  const infinilm::runtime::Tensor &v,
                                                  size_t num_heads,
                                                  size_t num_kv_heads,
                                                  size_t head_dim,
                                                  float scale,
                                                  bool causal = false,
                                                  const std::vector<int32_t> *cu_seqlens = nullptr) {
    // Stream-safe fused attention via InfiniOps FlashAttnVarlenFunc (one packed
    // sequence per call). GQA is native; mathematically equal to dense attention.
    // `cu_seqlens` (when given) keeps the packed requests independent.
    const size_t seq_len = q->size(0);
    const size_t kv_len = k->size(0);
    (void)num_kv_heads;
    auto q_c = q->contiguous(runtime);  // [seq, heads, dim]
    auto k_c = k->contiguous(runtime);  // [kv,  kv_heads, dim]
    auto v_c = v->contiguous(runtime);
    std::vector<int32_t> cu_host;
    if (cu_seqlens == nullptr) {
        cu_host = {0, static_cast<int32_t>(seq_len)};
    } else {
        cu_host = *cu_seqlens;
    }
    auto cu_q = infinilm::runtime::Tensor::empty(runtime, {cu_host.size()},
                                                infinilm::runtime::DataType::kInt32);
    auto cu_k = infinilm::runtime::Tensor::empty(runtime, {cu_host.size()},
                                                infinilm::runtime::DataType::kInt32);
    runtime.memcpyH2D(cu_q->data(), cu_host.data(), cu_host.size() * sizeof(int32_t), false);
    runtime.memcpyH2D(cu_k->data(), cu_host.data(), cu_host.size() * sizeof(int32_t), false);
    auto out = infinilm::runtime::Tensor::empty(runtime, {seq_len, num_heads, head_dim}, q->dtype());
    const std::vector<int64_t> window{-1, -1};
    // The InfiniOps varlen wrapper expects the PACKED TOTAL here, not the
    // per-sequence maximum (verified against a float32 host reference).
    infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Config::Automatic(), q_c, k_c, v_c, cu_q, cu_k,
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{},
        static_cast<int64_t>(seq_len), static_cast<int64_t>(kv_len), 0.0,
        std::optional<double>{static_cast<double>(scale)}, causal, window, 0.0,
        false, false, out, std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{});
    INFINILM_TRACE_OP(MultiheadAttentionVarlen, out);
    return out;
}

infinilm::runtime::Tensor expand_head_gate(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &gate, size_t head_dim) {
    const size_t seq_len = gate->size(1);
    const size_t num_heads = gate->size(2);
    auto flat_gate = gate->contiguous(runtime)->view({seq_len * num_heads});
    std::vector<int64_t> expand_indices(seq_len * num_heads * head_dim);
    for (size_t row = 0; row < seq_len * num_heads; ++row) {
        for (size_t d = 0; d < head_dim; ++d) {
            expand_indices[row * head_dim + d] = static_cast<int64_t>(row);
        }
    }
    auto indices = infinilm::runtime::Tensor::empty(runtime, {seq_len, num_heads, head_dim}, infinilm::runtime::DataType::kInt64);
    auto host = infinilm::runtime::Tensor::from_blob(expand_indices.data(), indices->shape(), indices->dtype(),
                                                     infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    indices->copy_from(runtime, host); // host vector is consumed before returning
    auto expanded_gate = infinilm::runtime::Tensor::empty(runtime, indices->shape(), flat_gate->dtype());
    infinilm::execution::tensor_checks::take::validate(runtime, expanded_gate, flat_gate, indices);
    infinilm::execution::submit<infini::ops::Take>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly, infini::ops::Take::DefaultConfig(runtime.device().type()), flat_gate, indices, expanded_gate);
    return expanded_gate;
}

std::array<int, 3> read_mrope_section(const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    const auto &config_json = model_config->get_config_json();
    if (!config_json.contains("rope_scaling") || !config_json["rope_scaling"].contains("mrope_section")) {
        throw std::runtime_error("VideoNSAAttention: rope_scaling.mrope_section is required");
    }
    auto section = config_json["rope_scaling"]["mrope_section"].get<std::vector<int>>();
    if (section.size() != 3) {
        throw std::runtime_error("VideoNSAAttention: mrope_section must contain three entries");
    }
    return {section[0], section[1], section[2]};
}

infinilm::runtime::Tensor local_head_gates(const infinilm::runtime::Tensor &gates,
                                           size_t head_dim_index,
                                           size_t total_num_heads,
                                           size_t local_num_heads, size_t tp_rank) {
    if (total_num_heads == local_num_heads) {
        return gates;
    }
    return gates->narrow({{head_dim_index, tp_rank * local_num_heads, local_num_heads}});
}

} // namespace

// The mRoPE table depends only on the model configuration, not on a layer.
// Share one device copy across all layers: besides avoiding per-layer table
// construction, this makes the Ascend RotaryEmbedding operator's cache key
// observe one stable cache pointer for the whole model (otherwise every layer
// switch re-uploads the full [max_position, rotary_dim] table).
struct VideoNSARopeCache {
    std::optional<infinilm::runtime::Tensor> sin_cache;
    std::optional<infinilm::runtime::Tensor> cos_cache;
    std::optional<infinilm::runtime::Tensor> cos_sin_cache;
};

namespace {

using VideoNSARopeCacheKey = std::tuple<const void *, size_t, size_t, double, int, int, int>;

std::shared_ptr<VideoNSARopeCache> get_shared_rope_cache(
    infinilm::runtime::Runtime &runtime,
    size_t max_seq_len, size_t rotary_dim, double theta,
    const infinilm::runtime::DataType &dtype) {
    const auto key = std::make_tuple(
        static_cast<const void *>(&runtime), max_seq_len, rotary_dim, theta,
        static_cast<int>(dtype),
        static_cast<int>(runtime.device().type()),
        static_cast<int>(runtime.device().index()));
    static std::mutex mutex;
    static std::map<VideoNSARopeCacheKey, std::weak_ptr<VideoNSARopeCache>> caches;

    std::lock_guard<std::mutex> lock(mutex);
    auto it = caches.find(key);
    if (it != caches.end()) {
        if (auto existing = it->second.lock()) {
            return existing;
        }
    }

    auto cache = std::make_shared<VideoNSARopeCache>();
    auto mrope_cache = build_mrope_cache(runtime, max_seq_len, rotary_dim, theta,
                                         dtype, runtime.device());
    cache->sin_cache = mrope_cache.first;
    cache->cos_cache = mrope_cache.second;
    cache->cos_sin_cache = infinilm::execution::cat_alloc(
        runtime, {cache->cos_cache.value(), cache->sin_cache.value()}, 1);
    caches[key] = cache;
    return cache;
}

} // namespace

VideoNSAAttention::VideoNSAAttention(infinilm::runtime::Runtime &runtime,
                                     std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                     size_t layer_idx, const engine::distributed::RankInfo &rank,
                                     backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep)
    : infinilm::layers::attention::Attention(runtime, model_config, layer_idx, rank, attention_backend, ep) {
    try {
        const auto &dtype{model_config->get_dtype()};
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        const size_t total_num_heads = model_config->get<size_t>("num_attention_heads");
        total_num_attention_heads_ = total_num_heads;
        tp_rank_ = static_cast<size_t>(rank.tp_rank);
        max_position_embeddings_ = model_config->get<size_t>("max_position_embeddings");

        mrope_section_ = read_mrope_section(model_config);
        mrope_rotary_dim_ = 2 * static_cast<size_t>(mrope_section_[0] + mrope_section_[1] + mrope_section_[2]);
        if (mrope_rotary_dim_ > head_dim_) {
            throw std::runtime_error("VideoNSAAttention: mrope rotary dim exceeds head dim");
        }
        const double rope_theta = model_config->get<double>("rope_theta");
        rope_cache_ = get_shared_rope_cache(runtime, max_position_embeddings_,
                                            mrope_rotary_dim_, rope_theta, dtype);
        mrope_cache_runtime_owner_ = runtime.shared_from_this();
        mrope_sin_cache_ = rope_cache_->sin_cache;
        mrope_cos_cache_ = rope_cache_->cos_cache;
        rope_cos_sin_ = rope_cache_->cos_sin_cache;
        g_proj_1_ = this->bind_child("g_proj_1", std::make_shared<std::remove_reference_t<decltype(*g_proj_1_)>>(runtime, hidden_size, hidden_size, true, dtype));
        g_proj_2_ = this->bind_child("g_proj_2", std::make_shared<std::remove_reference_t<decltype(*g_proj_2_)>>(runtime, hidden_size, 3 * total_num_heads, true, dtype));

    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

#include <execinfo.h>
#include <exception>
#include <unistd.h>

namespace {
inline void install_terminate_bt_if_requested() {
    static const bool installed = []() {
        if (std::getenv("VIDEONSA_NSA_BT") == nullptr) return true;
        std::set_terminate([]() {
            void *bt[64];
            int n = backtrace(bt, 64);
            std::fprintf(stderr, "[NSA_BT] std::terminate, frames=%d\n", n);
            backtrace_symbols_fd(bt, n, 2);
            std::fflush(stderr);
            _exit(134);
        });
        return true;
    }();
    (void)installed;
}
}  // namespace

namespace {
inline std::size_t fa_impl_env() {
    // Read once per process; zero per-step overhead when the env is unset.
    static const std::size_t cached = []() {
        const char *e = std::getenv("INFINILM_FA_KVCACHE_IMPL");
        if (e == nullptr || *e == '\0') return static_cast<std::size_t>(infini::ops::Config::kAutomaticImplementation);
        return static_cast<std::size_t>(std::strtoull(e, nullptr, 10));
    }();
    return cached;
}
}

infinilm::runtime::Tensor VideoNSAAttention::forward(const infinilm::runtime::Tensor &positions,
                                                     const infinilm::runtime::Tensor &hidden_states,
                                                     global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    install_terminate_bt_if_requested();
    if (mrope_cache_runtime_owner_.get() != &runtime) {
        throw std::invalid_argument("VideoNSA MRoPE cache belongs to another Runtime owner");
    }
    const auto &mm_metadata = forward_context.mm_metadata;
    const bool has_visual_ranges = mm_metadata.visual_token_ranges.has_value() && !mm_metadata.visual_token_ranges->empty();
    // Official eval dispatch (lmms-eval modeling_qwen2_5_vl.py `_mixed_attention`):
    //   not any(vis)  -> pure dense;  all(vis) -> pure NSA (no dense); else mixed.
    bool all_vision_prefill = false;
    const auto &attn_metadata = forward_context.attn_metadata;
    const bool is_paged = ::infinilm::backends::AttentionBackend::PAGED_ATTN == attention_backend_
                       || ::infinilm::backends::AttentionBackend::FLASH_ATTN == attention_backend_;
    const bool is_flash_attn = ::infinilm::backends::AttentionBackend::FLASH_ATTN == attention_backend_;
    const bool has_paged_metadata = attn_metadata.total_sequence_lengths.has_value()
                                 && attn_metadata.slot_mapping.has_value()
                                 && attn_metadata.block_tables.has_value();
    const bool is_decode = has_paged_metadata
                        && hidden_states->size(0) == 1
                        && hidden_states->size(1) == attn_metadata.total_sequence_lengths.value()->shape()[0];
    // Paged prefill (mrope + causal dense) and paged decode (native NSA) are
    // both handled below; only non-VideoNSA fallbacks use the base Attention.
    // Release pool-cached temporary blocks left by prefill so long-context
    // decode has enough HBM (pool otherwise retains freed blocks for the session).
    if (!is_decode) {
        nsa_trim_done_ = false;
    } else if (!nsa_trim_done_ && !runtime.isGraphRecording()) {
        // Host-side trim is not graph-capturable; skip during paged graph capture.
        runtime.trimMemory();
        nsa_trim_done_ = true;
    }
    const bool can_use_paged_decode_nsa = is_paged && has_paged_metadata && is_decode;
    const bool can_use_fast_prefill = is_flash_attn
                                   && has_paged_metadata
                                   && hidden_states->size(0) == 1
                                   && !is_decode;
    const bool can_use_paged_prefill_nsa = false && has_visual_ranges
                                        && is_paged
                                        && has_paged_metadata
                                        && hidden_states->size(0) == 1
                                        && hidden_states->size(1) != attn_metadata.total_sequence_lengths.value()->shape()[0];

    const bool can_use_static_scattered_nsa = ::infinilm::backends::AttentionBackend::STATIC_ATTN == attention_backend_;
    if (!can_use_static_scattered_nsa && !can_use_fast_prefill && !can_use_paged_prefill_nsa && !can_use_paged_decode_nsa) {
        return infinilm::layers::attention::Attention::forward(positions, hidden_states, forward_context);
    }

    (void)can_use_fast_prefill;  // paged prefill is handled with mrope below
    (void)can_use_paged_prefill_nsa;

    auto hidden_states_mutable = hidden_states;
    const size_t batch_size = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);
    auto [q, k, v] = qkv_proj_->forward_split(runtime, hidden_states_mutable);

    auto pos_shape = positions->shape();
    infinilm::runtime::Tensor pos_ids_for_rope = positions;
    if (pos_shape.size() != 1 && pos_shape.size() != 2 && pos_shape.size() != 3) {
        throw std::runtime_error("VideoNSAAttention: Unexpected position_ids shape");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    if (can_use_static_scattered_nsa) {
        auto q_static = q->view({batch_size, seq_len, num_attention_heads_, head_dim_});
        auto k_static = k->view({batch_size, seq_len, num_key_value_heads_, head_dim_});
        auto v_static = v->view({batch_size, seq_len, num_key_value_heads_, head_dim_});

        auto q_flat = q_static->contiguous(runtime)->view({batch_size * seq_len, num_attention_heads_, head_dim_});
        auto k_flat = k_static->contiguous(runtime)->view({batch_size * seq_len, num_key_value_heads_, head_dim_});
        auto mrope_cache_views =
            rope_cos_sin_.has_value()
                ? packed_mrope_views(rope_cos_sin_.value(), mrope_rotary_dim_ / 2)
                : std::make_pair(mrope_cos_cache_.value(), mrope_sin_cache_.value());
        auto qk_rope = apply_mrope(forward_context.require_runtime(), q_flat,
                                   k_flat,
                                   pos_ids_for_rope,
                                   mrope_cache_views.first,
                                   mrope_cache_views.second,
                                   head_dim_,
                                   mrope_rotary_dim_,
                                   mrope_section_,
                                   mrope_interleaved_);
        auto q_rope = qk_rope.first->view({batch_size, seq_len, num_attention_heads_, head_dim_});
        k_static = qk_rope.second->view({batch_size, seq_len, num_key_value_heads_, head_dim_});

        auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];
        auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
        auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
        // Use the per-step snapshot taken by the engine (static backend) to avoid
        // a per-layer D2H sync; fall back to one D2H only if no snapshot exists.
        size_t cache_pos = 0;
        if (attn_metadata.first_past_sequence_length.has_value()) {
            cache_pos = *attn_metadata.first_past_sequence_length;
        } else {
            auto past_lengths = attn_metadata.past_sequence_lengths.value()->contiguous(runtime);
            int32_t past_length = 0;
            runtime.memcpyD2H(&past_length, past_lengths->data(), sizeof(past_length));
            cache_pos = static_cast<size_t>(past_length);
        }
        const size_t total_seq_len = cache_pos + seq_len;
        k_cache_layer->narrow({{2, cache_pos, seq_len}})->copy_from(runtime, k_static->permute({0, 2, 1, 3}));
        v_cache_layer->narrow({{2, cache_pos, seq_len}})->copy_from(runtime, v_static->permute({0, 2, 1, 3}));
        auto k_total = k_cache_layer->narrow({{2, 0, total_seq_len}});
        auto v_total = v_cache_layer->narrow({{2, 0, total_seq_len}});

        std::vector<infinilm::runtime::Tensor> batch_outputs;
        batch_outputs.reserve(batch_size);
        for (size_t b = 0; b < batch_size; ++b) {
            auto q_b = q_rope->narrow({{0, b, 1}})->squeeze(0);
            auto k_b = k_total->narrow({{0, b, 1}})->squeeze(0)->permute({1, 0, 2});
            auto v_b = v_total->narrow({{0, b, 1}})->squeeze(0)->permute({1, 0, 2});
            // Dense causal reference attention over the full KV window. The
            // framework's NSA sparse/gated static path (compressed mean-pool +
            // window + reused selection) is an approximation and was not
            // causal-masked; full causal attention is the exact reference.
            auto heads = grouped_dense_attention(
                runtime, q_b, k_b, v_b, num_attention_heads_, num_key_value_heads_,
                head_dim_, scale, /*causal=*/true);
            batch_outputs.push_back(
                heads->view({1, seq_len, num_attention_heads_ * head_dim_}));
        }
        infinilm::runtime::Tensor attn_output;
        if (batch_outputs.size() == 1) {
            attn_output = batch_outputs.front();
        } else {
            attn_output = infinilm::execution::cat_alloc(runtime, batch_outputs, 0);
        }
        return o_proj_->forward(runtime, attn_output);
    }

    auto q_reshaped = q->view({seq_len, num_attention_heads_, head_dim_});
    auto k_reshaped = k->view({seq_len, num_key_value_heads_, head_dim_});
    auto v_reshaped = v->view({seq_len, num_key_value_heads_, head_dim_});
    const char *rope_ops_env = std::getenv("VIDEONSA_ROPE_OPS");
    const bool rope_ops = is_decode && rope_ops_env && std::string(rope_ops_env) == "1"
        && mrope_cos_cache_.has_value() && mrope_sin_cache_.has_value();
    const char *rope_native_env = std::getenv("VIDEONSA_ROPE_NATIVE");
    const bool rope_native = is_decode && rope_native_env && std::string(rope_native_env) == "1"
        && rope_cos_sin_.has_value()
        && positions->dtype() == infinilm::runtime::DataType::kInt64;
    if (rope_ops) {
        // Capture-safe NeoX rope composed from primitive capture-safe ops
        // (embedding gather + mul/add + copy) instead of ATen mrope.
        const size_t half = mrope_rotary_dim_ / 2;
        auto pos1 = positions;
        if (positions->ndim() == 2 && positions->size(0) == 3) {
            pos1 = positions->narrow({{0, 0, 1}})->squeeze(0);
        } else if (positions->ndim() == 3 && positions->size(0) == 3 && positions->size(1) == 1) {
            pos1 = positions->narrow({{0, 0, 1}})->squeeze(0)->squeeze(0);
        }
        pos1 = pos1->contiguous(runtime);
        const auto rdt = q_reshaped->dtype();
        auto cos_t = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)seq_len, (infinilm::runtime::Size)half}, rdt);
        auto sin_t = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)seq_len, (infinilm::runtime::Size)half}, rdt);
        infinilm::execution::submit<infini::ops::Embedding>(runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                                       pos1, mrope_cos_cache_.value(), cos_t);
        infinilm::execution::submit<infini::ops::Embedding>(runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                                       pos1, mrope_sin_cache_.value(), sin_t);
        auto cos_b = cos_t->view({(infinilm::runtime::Size)seq_len, 1, (infinilm::runtime::Size)half});
        auto sin_b = sin_t->view({(infinilm::runtime::Size)seq_len, 1, (infinilm::runtime::Size)half});
        auto neg1 = infinilm::runtime::Tensor::empty(runtime, {1, 1, 1}, rdt);
        infinilm::execution::submit<infini::ops::Fill>(runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                                  infini::ops::Fill::DefaultConfig(runtime.device().type()),
                                  neg1, static_cast<double>(-1.0), neg1);
        auto apply = [&](infinilm::runtime::Tensor flat) {
            auto x1 = flat->narrow({{2, 0, (infinilm::runtime::Size)half}});
            auto x2 = flat->narrow({{2, (infinilm::runtime::Size)half, (infinilm::runtime::Size)half}});
            auto mk = [&](const infinilm::runtime::Tensor &x, const infinilm::runtime::Tensor &y) {
                auto o = infinilm::runtime::Tensor::empty(runtime, x->shape(), rdt);
                infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                         infini::ops::Mul::DefaultConfig(runtime.device().type()), x, y, o);
                return o;
            };
            auto add = [&](const infinilm::runtime::Tensor &x, const infinilm::runtime::Tensor &y) {
                auto o = infinilm::runtime::Tensor::empty(runtime, x->shape(), rdt);
                infinilm::execution::submit<infini::ops::Add>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                         infini::ops::Add::DefaultConfig(runtime.device().type()), x, y, o);
                return o;
            };
            auto a = mk(x1, cos_b);
            auto b = mk(x2, sin_b);
            auto nb = mk(b, neg1);
            auto o1 = add(a, nb);
            auto c = mk(x2, cos_b);
            auto d = mk(x1, sin_b);
            auto o2 = add(c, d);
            x1->copy_from(runtime, o1);
            x2->copy_from(runtime, o2);
        };
        apply(q_reshaped);
        apply(k_reshaped);
    } else if (rope_native) {
        // Decode tokens are text (t==h==w) so mrope == standard (NeoX) rope over
        // rotary_dim. Use capture-safe rotary_embedding instead of ATen mrope.
        auto pos1 = positions;
        if (positions->ndim() == 2 && positions->size(0) == 3) {
            pos1 = positions->narrow({{0, 0, 1}})->squeeze(0);
        } else if (positions->ndim() == 3 && positions->size(0) == 3 && positions->size(1) == 1) {
            pos1 = positions->narrow({{0, 0, 1}})->squeeze(0)->squeeze(0);
        }
        pos1 = pos1->contiguous(runtime);
        auto qc = q_reshaped->contiguous(runtime);
        auto kc = k_reshaped->contiguous(runtime);
        std::optional<infinilm::runtime::Tensor> kopt = kc;
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
            pos1, qc, kopt, rope_cos_sin_.value(),
            static_cast<int64_t>(head_dim_),
            /*is_neox=*/ !mrope_interleaved_,
            static_cast<int64_t>(0), false);
        q_reshaped = qc;
        k_reshaped = kc;
    } else {
        auto mrope_cache_views =
            rope_cos_sin_.has_value()
                ? packed_mrope_views(rope_cos_sin_.value(), mrope_rotary_dim_ / 2)
                : std::make_pair(mrope_cos_cache_.value(), mrope_sin_cache_.value());
        auto qk_rope = apply_mrope(forward_context.require_runtime(), q_reshaped,
                                   k_reshaped,
                                   pos_ids_for_rope,
                                   mrope_cache_views.first,
                                   mrope_cache_views.second,
                                   head_dim_,
                                   mrope_rotary_dim_,
                                   mrope_section_,
                                   mrope_interleaved_);
        q_reshaped = qk_rope.first;
        k_reshaped = qk_rope.second;
    }

    auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];
    auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    const auto &paged_mapping = attn_metadata.slot_mapping.value();
    const auto paged_config = infinilm::execution::paged_cache_checks::validate(
        runtime, k_cache_layer, v_cache_layer, k_reshaped, v_reshaped, paged_mapping);
    if (paged_config) {
        const auto paged_tokens = paged_mapping->size(0);
        const infini::ops::Tensor paged_scale{nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
        const std::string paged_mode{"auto"};
        for (infinilm::runtime::Size paged_start = 0; paged_start < paged_tokens;) {
            const auto paged_count = std::min<infinilm::runtime::Size>(32768, paged_tokens - paged_start);
            auto paged_key = k_reshaped->narrow({{0, paged_start, paged_count}});
            auto paged_value = v_reshaped->narrow({{0, paged_start, paged_count}});
            auto paged_slots = paged_mapping->narrow({{0, paged_start, paged_count}});
            infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
                runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *paged_config,
                paged_key, paged_value, paged_slots, paged_scale, paged_scale, paged_mode, k_cache_layer, v_cache_layer);
            INFINILM_TRACE_OP(PagedCaching, k_cache_layer);
            paged_start += paged_count;
        }
    }

    const char *nsa_decode_env = std::getenv("VIDEONSA_DECODE");
    const bool nsa_faithful = nsa_decode_env && std::string(nsa_decode_env) == "nsa_faithful";
    // Faithful NSA in the *flash* decode path: dense via paged
    // FlashAttnWithKvcache plus the zero-query residual over the vision-only
    // cache. Kept separate from nsa_faithful so the capture-safe dense decode
    // can stay the default. (适配记录.md §25)
    const char *flash_residual_env = std::getenv("VIDEONSA_FLASH_RESIDUAL");
    const bool flash_residual = flash_residual_env && std::string(flash_residual_env) != "0"
                                && std::string(flash_residual_env) != "";
    // Official VideoNSA prefill is mixed: vision rows NSA + text rows dense
    // (text rows also receive the sigmoid(0)=0.5 NSA residual). Official
    // decode is pure dense flash for text queries, so the decode residual is
    // opt-in only. Keep the two switches independent.
    const char *prefill_nsa_env = std::getenv("VIDEONSA_PREFILL_NSA");
    // Opt-in until the official prefill kernel is in place: the current
    // NsaPagedAttention kernel is decode-causal and cannot reproduce the
    // official prefill compression mask.
    const bool prefill_nsa = prefill_nsa_env && std::string(prefill_nsa_env) != "0"
                             && std::string(prefill_nsa_env) != "";
    // Collapsed to the single official device NSA path; the legacy paged
    // prefill_fallback implementation is no longer selectable.
    const bool prefill_fallback = false;
    const bool aclnn_prefill = prefill_nsa && !prefill_fallback;
    const char *prefill_impl_env = std::getenv("VIDEONSA_PREFILL_IMPL");
    const bool device_prefill = prefill_impl_env != nullptr
                             && std::string(prefill_impl_env) == "device";
    // The ACLNN prefill is self-contained (it consumes q/k/v directly), so it
    // does not need the old vision-only / compressed paged caches.
    const bool vis_nsa = nsa_faithful || flash_residual || (prefill_nsa && prefill_fallback);
    // Decode does not consume the vision/text masks unless one of the
    // explicit NSA-residual decode experiments is enabled.  Building and
    // uploading them per layer per token is pure overhead in the default
    // dense decode path.
    const bool need_masks =
        (!is_decode && prefill_nsa) || nsa_faithful || flash_residual;
    infinilm::runtime::Tensor vis_mask_b, txt_mask_b;
    if (need_masks) {
        // Vision-only KV cache. Prefill writes the image tokens; decode writes zeros.: real K/V for vision tokens, zeros for text.
        // Prefill writes the image tokens; decode writes zeros (text tokens).
        const auto vis_dt = k_cache_layer->dtype();
        const size_t vis_esz = (vis_dt == infinilm::runtime::DataType::kFloat32) ? 4u : 2u;
        if (vis_nsa) {
            if (!nsa_vis_k_cache_ || nsa_vis_v_cache_.value()->shape() != k_cache_layer->shape()
                || nsa_vis_k_cache_.value()->dtype() != vis_dt) {
                nsa_vis_k_cache_ = infinilm::runtime::Tensor::empty(runtime, k_cache_layer->shape(), vis_dt);
                nsa_vis_v_cache_ = infinilm::runtime::Tensor::empty(runtime, v_cache_layer->shape(), vis_dt);
            }
        }
        std::vector<uint8_t> mask_bytes(seq_len * vis_esz, 0), text_bytes(seq_len * vis_esz, 0);
        auto put_one = [&](std::vector<uint8_t> &buf, size_t pos) {
            if (vis_dt == infinilm::runtime::DataType::kFloat32) { float one = 1.0f; std::memcpy(&buf[pos*4], &one, 4); }
            else if (vis_dt == infinilm::runtime::DataType::kBFloat16) { uint16_t u = 0x3F80u; std::memcpy(&buf[pos*2], &u, 2); }
            else { uint16_t u = 0x3C00u; std::memcpy(&buf[pos*2], &u, 2); }
        };
        for (size_t pos = 0; pos < seq_len; ++pos) put_one(text_bytes, pos); // default text
        size_t num_vis = 0;
        auto mark_vis = [&](size_t pos) {
            if (pos >= seq_len) return;
            put_one(mask_bytes, pos);
            std::memset(&text_bytes[pos*vis_esz], 0, vis_esz);
            ++num_vis;
        };
        if (!is_decode) {
            nsa_vis_present_ = nsa_vis_present_ || has_visual_ranges;
        }
        if (!is_decode && has_visual_ranges) {
            const auto &ranges = *mm_metadata.visual_token_ranges;
            for (size_t i = 0; i + 1 < ranges.size(); i += 2)
                for (size_t pos = ranges[i]; pos < ranges[i+1]; ++pos) mark_vis(pos);
        }
        // Normally unreachable: real prompts always include text tokens ->
        // mixed. All-vision only for a pure-image chunk under chunked prefill.
        all_vision_prefill = (!is_decode && num_vis > 0 && num_vis == seq_len);
        // Test-only force for this branch.
        if (std::getenv("VIDEONSA_FORCE_ALL_VISION")) all_vision_prefill = true;
        auto mask_t = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)seq_len}, vis_dt);
        runtime.memcpyH2D(mask_t->data(), mask_bytes.data(), mask_bytes.size(), false);
        auto txt_t = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)seq_len}, vis_dt);
        runtime.memcpyH2D(txt_t->data(), text_bytes.data(), text_bytes.size(), false);
        vis_mask_b = mask_t->view({(infinilm::runtime::Size)seq_len, 1, 1});
        txt_mask_b = txt_t->view({(infinilm::runtime::Size)seq_len, 1, 1});
        if (vis_nsa) {
            auto k_masked = infinilm::runtime::Tensor::empty(runtime, k_reshaped->shape(), vis_dt);
            auto v_masked = infinilm::runtime::Tensor::empty(runtime, v_reshaped->shape(), vis_dt);
            infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Mul::DefaultConfig(runtime.device().type()), k_reshaped, vis_mask_b, k_masked);
            infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Mul::DefaultConfig(runtime.device().type()), v_reshaped, vis_mask_b, v_masked);
            auto vis_cfg = infinilm::execution::paged_cache_checks::validate(
                runtime, nsa_vis_k_cache_.value(), nsa_vis_v_cache_.value(), k_masked, v_masked, paged_mapping);
            if (vis_cfg) {
                const auto nt = paged_mapping->size(0);
                const infini::ops::Tensor pscale{nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
                const std::string pmode{"auto"};
                for (infinilm::runtime::Size s0 = 0; s0 < nt;) {
                    const auto cnt = std::min<infinilm::runtime::Size>(32768, nt - s0);
                    auto pk = k_masked->narrow({{0, s0, cnt}});
                    auto pv = v_masked->narrow({{0, s0, cnt}});
                    auto ps = paged_mapping->narrow({{0, s0, cnt}});
                    infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
                        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *vis_cfg,
                        pk, pv, ps, pscale, pscale, pmode, nsa_vis_k_cache_.value(), nsa_vis_v_cache_.value());
                    s0 += cnt;
                }
            }
        }

        }
    // NSA kernels consume BHSD while the shared paged cache is BSHD.
    auto k_cache_for_nsa = k_cache_layer->permute({0, 2, 1, 3}); // [blocks, kvH, page, D]
    auto v_cache_for_nsa = v_cache_layer->permute({0, 2, 1, 3});

    // Compressed block cache, sized from the physical paged cache. Allocated
    // once and shared between prefill initialization and incremental decode.
    const size_t page_block_size = k_cache_for_nsa->size(2);
    const size_t subblocks_per_page = page_block_size / static_cast<size_t>(kNsaBlockSize);
    const size_t cmp_blocks = k_cache_for_nsa->size(0) * subblocks_per_page;
    if (!aclnn_prefill && (!nsa_k_cmp_cache_ || !nsa_v_cmp_cache_
        || nsa_k_cmp_cache_.value()->size(0) != cmp_blocks
        || nsa_k_cmp_cache_.value()->size(1) != num_key_value_heads_
        || nsa_k_cmp_cache_.value()->size(2) != head_dim_
        || nsa_v_cmp_cache_.value()->size(0) != cmp_blocks
        || nsa_v_cmp_cache_.value()->size(1) != num_key_value_heads_
        || nsa_v_cmp_cache_.value()->size(2) != head_dim_
        || nsa_k_cmp_cache_.value()->dtype() != k_cache_for_nsa->dtype())) {
        nsa_k_cmp_cache_ = infinilm::runtime::Tensor::empty(
            runtime, {cmp_blocks, num_key_value_heads_, head_dim_}, k_cache_for_nsa->dtype());
        nsa_v_cmp_cache_ = infinilm::runtime::Tensor::empty(
            runtime, {cmp_blocks, num_key_value_heads_, head_dim_}, v_cache_for_nsa->dtype());
    }

    if (!is_decode) {
        // Paged prefill: causal dense attention over the current (mrope'd)
        // tokens; the K/V written above populate the paged cache for decode.
        // Initialize the compressed NSA cache for every block written so far
        // so decode only needs to refresh the tail block incrementally.
        if (!aclnn_prefill) {
            infinilm::execution::submit<infini::ops::NsaCompressPagedCache>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::NsaCompressPagedCache::DefaultConfig(runtime.device().type()),
                nsa_k_cmp_cache_.value(), nsa_v_cmp_cache_.value(),
                vis_nsa ? nsa_vis_k_cache_.value()->permute({0,2,1,3}) : k_cache_for_nsa,
                vis_nsa ? nsa_vis_v_cache_.value()->permute({0,2,1,3}) : v_cache_for_nsa,
                attn_metadata.block_tables.value(),
                attn_metadata.total_sequence_lengths.value(),
                static_cast<int64_t>(kNsaBlockSize), /*update_last_only=*/false);
        }
        // The aclnn compression kernel is validated up to a configurable
        // length.  Longer prompts use dense prefill; recorded as
        // `prefill_nsa_mode=dense_long` in the docs.
        const char *aclnn_max_seq_env = std::getenv("VIDEONSA_ACLNN_MAX_SEQ");
        const size_t aclnn_max_seq = aclnn_max_seq_env
            ? static_cast<size_t>(std::strtoull(aclnn_max_seq_env, nullptr, 10))
            : static_cast<size_t>(2048);
        const char *segment_env_early = std::getenv("VIDEONSA_PREFILL_SEGMENT");
        // numel() == 2 is a single request: it still benefits from the batched
        // vision prefill (same math, one call per layer instead of the ACLNN
        // per-request path).
        const bool segment_candidate = segment_env_early != nullptr
                                    && std::string(segment_env_early) == "1"
                                    && attn_metadata.input_offsets.has_value()
                                    && attn_metadata.input_offsets.value()->numel() >= 2;
        const char *mode_log_env = std::getenv("VIDEONSA_PREFILL_MODE_LOG");
        // Routine path diagnostics are opt-in; normal benchmark/service runs
        // only emit the one-time nsa_check proof from nsa_aclnn.cpp.
        const bool mode_log = mode_log_env != nullptr && std::string(mode_log_env) != "0";
        if (mode_log && prefill_nsa && has_visual_ranges && layer_idx_ == 0) {
            const bool nsa_shape = (batch_size == 1
                                    && (device_prefill || seq_len <= aclnn_max_seq
                                        || segment_candidate));
            const size_t num_req = (attn_metadata.input_offsets.has_value()
                                    && attn_metadata.input_offsets.value()->numel() > 0)
                ? static_cast<size_t>(attn_metadata.input_offsets.value()->numel() - 1)
                : 0;
            const char *mode = device_prefill
                ? "nsa_device"
                : (nsa_shape ? (seq_len <= aclnn_max_seq ? "nsa" : "nsa_seg")
                             : (batch_size != 1 ? "dense_batch" : "dense_long"));
            std::fprintf(stderr, "[VNSA] prefill_mode=%s branch=%s seq=%zu batch=%zu reqs=%zu\n",
                         mode, all_vision_prefill ? "all_vision(pure_nsa)" : "mixed(nsa+dense)",
                         seq_len, batch_size, num_req);
        }
        const char *reset_budget_env = std::getenv("VIDEONSA_ACLNN_RESET_BUDGET_PER_REQUEST");
        if (layer_idx_ == 0 && reset_budget_env != nullptr
            && std::string(reset_budget_env) == "1") {
            nsa_aclnn_reset_budget();
        }
        if (prefill_nsa && has_visual_ranges && batch_size == 1
            && (device_prefill || seq_len <= aclnn_max_seq || segment_candidate)) {
            // Official mixed prefill: NSA(vision q, vision-only cache) +
            // dense(text q).  Text queries have q=0 in the NSA branch and
            // gates sigmoid(0)=0.5, so they also get the official residual.
            // Reuse the decode kernel by treating each token position as its own
            // "sequence" with kv_lens[t]=t+1 (causal) and a replicated block table.
            auto gate_hidden = g_proj_1_->forward(runtime, hidden_states_mutable);
            {
                auto ops_output = infinilm::runtime::Tensor::empty(runtime, gate_hidden->shape(), gate_hidden->dtype());
                infinilm::execution::submit<infini::ops::Gelu>(
                    runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
                    gate_hidden, std::string{"none"}, ops_output);
                gate_hidden = std::move(ops_output);
            }
            auto gates = g_proj_2_->forward(runtime, gate_hidden);
            {
                auto inv_temp = infinilm::runtime::Tensor::empty(runtime, {1, 1}, gates->dtype());
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                    infini::ops::Fill::DefaultConfig(runtime.device().type()),
                    inv_temp, static_cast<double>(1.0 / 0.3), inv_temp);
                auto scaled = infinilm::runtime::Tensor::empty(runtime, gates->shape(), gates->dtype());
                infinilm::execution::submit<infini::ops::Mul>(
                    runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                    infini::ops::Mul::DefaultConfig(runtime.device().type()), gates, inv_temp, scaled);
                gates = std::move(scaled);
            }
            // g_proj_2 follows PyTorch's `[..., head, 3]` layout (official
            // code views `[B,N,H,3]`).  Convert to `[1,N,3,H]` for the
            // existing head slicing / gate-major ACLNN interface.
            if (std::getenv("VIDEONSA_GATE_GATE_MAJOR")) {
                // A/B: checkpoint rows ordered [g0 heads..., g1 heads..., ...]
                gates = gates->view({1, (infinilm::runtime::Size)seq_len, 3,
                                     total_num_attention_heads_});
            } else {
                gates = gates->view({1, (infinilm::runtime::Size)seq_len,
                                     total_num_attention_heads_, 3});
                gates = gates->permute({0, 1, 3, 2});
            }
            gates = local_head_gates(gates, 3, total_num_attention_heads_, num_attention_heads_, tp_rank_);
            // mask gates to vision tokens before sigmoid (text -> 0 -> 0.5)
            auto gmask = vis_mask_b->view({1, (infinilm::runtime::Size)seq_len, 1, 1});
            auto gm = infinilm::runtime::Tensor::empty(runtime, gates->shape(), gates->dtype());
            infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Mul::DefaultConfig(runtime.device().type()), gates, gmask, gm);
            auto gs = infinilm::runtime::Tensor::empty(runtime, gm->shape(), gm->dtype());
            infinilm::execution::submit<infini::ops::Sigmoid>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Sigmoid::DefaultConfig(runtime.device().type()), gm, gs);
            auto gates_sig = gs->view({(infinilm::runtime::Size)seq_len, 3, num_attention_heads_});
            if (std::getenv("VIDEONSA_ACLNN_NO_TEXT_RESIDUAL")) {
                auto gtxt = infinilm::runtime::Tensor::empty(runtime, gates_sig->shape(), gates_sig->dtype());
                infinilm::execution::submit<infini::ops::Mul>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Mul::DefaultConfig(runtime.device().type()),
                    gates_sig, txt_mask_b, gtxt);
                gates_sig = gtxt;
            }

            if (const char *dd = std::getenv("VIDEONSA_LAYER0_DUMP_DIR")) {
                static std::atomic<int> dump_count{0};
                if (layer_idx_ == 0 && dump_count.fetch_add(1) == 0) {
                    nsa_dump_tensor_f32(runtime, q_reshaped, dd, "full_q");
                    nsa_dump_tensor_f32(runtime, k_reshaped, dd, "full_k");
                    nsa_dump_tensor_f32(runtime, v_reshaped, dd, "full_v");
                    nsa_dump_tensor_f32(runtime, gates_sig, dd, "gates_full");
                    nsa_dump_tensor_f32(runtime, vis_mask_b, dd, "vis_mask");
                }
            }

            // Optional per-request segmented prefill.  The packed scheduler
            // input concatenates prompts into [1, sum_tokens]; a single causal
            // mask would leak across request boundaries.  Segment on
            // input_offsets (full prefill only) and run dense/ACLNN per request.
            const char *segment_env = std::getenv("VIDEONSA_PREFILL_SEGMENT");
            bool segment_prefill = segment_env != nullptr
                                && std::string(segment_env) == "1"
                                && !prefill_fallback
                                && attn_metadata.input_offsets.has_value()
                                && attn_metadata.input_offsets.value()->numel() >= 2;
            std::vector<int32_t> req_offsets;
            if (segment_prefill) {
                auto off_t = attn_metadata.input_offsets.value();
                if (off_t->device().type() != runtime.device().type()) {
                    segment_prefill = false;
                } else {
                    auto off = off_t->contiguous(runtime);
                    req_offsets.resize(off->numel());
                    runtime.memcpyD2H(req_offsets.data(), off->data(),
                                      req_offsets.size() * sizeof(int32_t));
                }
                if (req_offsets.empty() || req_offsets.front() != 0
                    || req_offsets.back() != static_cast<int32_t>(seq_len)) {
                    segment_prefill = false;
                }
                for (size_t r = 0; segment_prefill && r + 1 < req_offsets.size(); ++r) {
                    const int32_t span = req_offsets[r + 1] - req_offsets[r];
                    if (span <= 1 || static_cast<size_t>(span) > aclnn_max_seq) {
                        segment_prefill = false;
                    }
                }
                // ACLNN compression assumes a full prompt (no cached prefix).
                if (segment_prefill && attn_metadata.past_sequence_lengths.has_value()) {
                    auto past_t = attn_metadata.past_sequence_lengths.value();
                    if (past_t->device().type() != runtime.device().type()) {
                        segment_prefill = false;
                    } else {
                        auto past = past_t->contiguous(runtime);
                        std::vector<int32_t> past_host(past->numel());
                        runtime.memcpyD2H(past_host.data(), past->data(),
                                          past_host.size() * sizeof(int32_t));
                        for (auto v : past_host) {
                            if (v != 0) { segment_prefill = false; break; }
                        }
                    }
                }
            }
            if (segment_prefill) {
                // Fast path: when every segment carries vision and every
                // segment fits the "all blocks selected" regime, the sparse
                // branch is a dense causal attention, so the whole packed step
                // runs as ONE NSA call plus one varlen dense call instead of
                // one call per segment.  Arithmetic per head is unchanged.
                if (nsa_batch_prefill_enabled()) {
                    std::vector<int32_t> seg_lens;
                    seg_lens.reserve(req_offsets.size() - 1);
                    size_t blocks_total = 0;
                    bool batch_ok = true;
                    for (size_t r = 0; r + 1 < req_offsets.size(); ++r) {
                        const int32_t len = req_offsets[r + 1] - req_offsets[r];
                        const size_t b = (static_cast<size_t>(len) + kNsaBlockSize - 1) / kNsaBlockSize;
                        if (b > static_cast<size_t>(kNsaSelectBlocks)) {
                            batch_ok = false;
                            break;
                        }
                        blocks_total += b;
                        seg_lens.push_back(len);
                    }
                    if (batch_ok && all_vision_prefill) batch_ok = false;
                    if (batch_ok && blocks_total > kMaxBatchTotalBlocks) batch_ok = false;
                    if (batch_ok && seq_len > 32768) batch_ok = false;
                    if (batch_ok) {
                        if (!mm_metadata.visual_token_ranges.has_value()) {
                            batch_ok = false;
                        } else {
                            const auto &ranges = *mm_metadata.visual_token_ranges;
                            for (size_t r = 0; batch_ok && r + 1 < req_offsets.size(); ++r) {
                                bool has_vis = false;
                                for (size_t i = 0; i + 1 < ranges.size(); i += 2) {
                                    if (ranges[i] < req_offsets[r + 1] && ranges[i + 1] > req_offsets[r]) {
                                        has_vis = true;
                                        break;
                                    }
                                }
                                if (!has_vis) batch_ok = false;
                            }
                        }
                    }
                    if (batch_ok) {
                        if (mode_log && layer_idx_ == 0) {
                            std::fprintf(stderr,
                                         "[VNSA] batch_prefill segs=%zu T=%zu blocks=%zu\n",
                                         seg_lens.size(), static_cast<size_t>(seq_len), blocks_total);
                        }
                        try {
                            auto mask_mul = [&](const infinilm::runtime::Tensor &x,
                                                const infinilm::runtime::Tensor &mask) {
                                auto y = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
                                infinilm::execution::submit<infini::ops::Mul>(
                                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                    infini::ops::Mul::DefaultConfig(runtime.device().type()),
                                    x, mask, y);
                                return y;
                            };
                            auto q_vis = mask_mul(q_reshaped, vis_mask_b);
                            auto k_vis = mask_mul(k_reshaped, vis_mask_b);
                            auto v_vis = mask_mul(v_reshaped, vis_mask_b);
                            auto q_text = mask_mul(q_reshaped, txt_mask_b);
                            auto nsa_b = nsa_prefill_vision_batch(
                                runtime, q_vis, k_vis, v_vis, gates_sig, seg_lens,
                                num_attention_heads_, num_key_value_heads_, head_dim_,
                                kNsaBlockSize, /*window_size=*/256, static_cast<float>(scale));
                            auto dense_b = grouped_dense_attention(
                                runtime, q_text, k_reshaped, v_reshaped,
                                num_attention_heads_, num_key_value_heads_, head_dim_, scale,
                                /*causal=*/true, &req_offsets);
                            auto sum_b = infinilm::runtime::Tensor::empty(
                                runtime, nsa_b->shape(), nsa_b->dtype());
                            infinilm::execution::submit<infini::ops::Add>(
                                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                infini::ops::Add::DefaultConfig(runtime.device().type()),
                                nsa_b, dense_b, sum_b);
                            auto sum3 = sum_b->view(
                                {1, (infinilm::runtime::Size)seq_len,
                                 (infinilm::runtime::Size)(num_attention_heads_ * head_dim_)});
                            if (std::getenv("VIDEONSA_BATCH_PARITY") && layer_idx_ == 0
                                && req_offsets.size() > 1) {
                                const size_t L0 = static_cast<size_t>(req_offsets[1]);
                                auto d0 = dense_b->narrow({{0, 0, L0}});
                                auto ref = grouped_dense_attention(
                                    runtime, q_text->narrow({{0, 0, L0}}),
                                    k_reshaped->narrow({{0, 0, L0}}),
                                    v_reshaped->narrow({{0, 0, L0}}),
                                    num_attention_heads_, num_key_value_heads_, head_dim_,
                                    scale, /*causal=*/true);
                                runtime.syncStream();
                                std::vector<std::uint8_t> rb(ref->nbytes()), gb(d0->nbytes());
                                runtime.memcpyD2H(rb.data(), ref->data(), rb.size());
                                runtime.memcpyD2H(gb.data(), d0->data(), gb.size());
                                double maxd = 0.0, sum = 0.0, rmax = 0.0;
                                auto bf = [](const std::uint8_t *p) {
                                    const std::uint16_t h = static_cast<std::uint16_t>(p[0])
                                                          | (static_cast<std::uint16_t>(p[1]) << 8);
                                    const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
                                    float f;
                                    std::memcpy(&f, &u, 4);
                                    return f;
                                };
                                const size_t n = rb.size() / 2;
                                for (size_t i = 0; i < n; ++i) {
                                    const float a = bf(&rb[i * 2]);
                                    const float b = bf(&gb[i * 2]);
                                    maxd = std::max(maxd, static_cast<double>(std::fabs(a - b)));
                                    sum += std::fabs(a - b);
                                    rmax = std::max(rmax, static_cast<double>(std::fabs(a)));
                                }
                                std::fprintf(stderr,
                                             "[PARITY] dense L=%zu maxdiff=%.5f meandiff=%.6f ref_absmax=%.3f\n",
                                             L0, maxd, sum / static_cast<double>(n), rmax);
                                std::fflush(stderr);
                            }
                            return o_proj_->forward(runtime, sum3);
                        } catch (const std::exception &e) {
                            std::fprintf(stderr,
                                         "[VNSA] batched vision prefill failed: %s; per-segment path\n",
                                         e.what());
                        }
                    } else if (layer_idx_ == 0) {
                        std::fprintf(stderr,
                                     "[VNSA] batch_prefill skipped segs=%zu T=%zu blocks=%zu vis=%d\n",
                                     seg_lens.size(), static_cast<size_t>(seq_len), blocks_total,
                                     mm_metadata.visual_token_ranges.has_value() ? 1 : 0);
                    }
                }
                try {
                    const size_t hidden_dim = num_attention_heads_ * head_dim_;
                    auto attn_output = infinilm::runtime::Tensor::empty(
                        runtime, {1, (infinilm::runtime::Size)seq_len,
                                  (infinilm::runtime::Size)hidden_dim},
                        q_reshaped->dtype());
                    for (size_t r = 0; r + 1 < req_offsets.size(); ++r) {
                        const size_t s0 = static_cast<size_t>(req_offsets[r]);
                        const size_t s1 = static_cast<size_t>(req_offsets[r + 1]);
                        if (s1 <= s0) continue;
                        const size_t len = s1 - s0;
                        bool seg_has_vision = false;
                        if (mm_metadata.visual_token_ranges.has_value()) {
                            const auto &ranges = *mm_metadata.visual_token_ranges;
                            for (size_t i = 0; i + 1 < ranges.size(); i += 2) {
                                if (ranges[i] < s1 && ranges[i + 1] > s0) {
                                    seg_has_vision = true;
                                    break;
                                }
                            }
                        }
                        auto q_seg = q_reshaped->narrow({{0, s0, len}});
                        auto k_seg = k_reshaped->narrow({{0, s0, len}});
                        auto v_seg = v_reshaped->narrow({{0, s0, len}});
                        auto vis_seg = vis_mask_b->narrow({{0, s0, len}});
                        auto txt_seg = txt_mask_b->narrow({{0, s0, len}});
                        auto gates_seg = gates_sig->narrow({{0, s0, len}});
                        auto q_text = infinilm::runtime::Tensor::empty(
                            runtime, q_seg->shape(), q_seg->dtype());
                        infinilm::execution::submit<infini::ops::Mul>(
                            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                            infini::ops::Mul::DefaultConfig(runtime.device().type()),
                            q_seg, txt_seg, q_text);
                        auto dense_seg = grouped_dense_attention(
                            runtime, q_text, k_seg, v_seg,
                            num_attention_heads_, num_key_value_heads_, head_dim_, scale,
                            /*causal=*/true);
                        infinilm::runtime::Tensor seg_out;
                        if (seg_has_vision) {
                            auto q_vis = infinilm::runtime::Tensor::empty(
                                runtime, q_seg->shape(), q_seg->dtype());
                            infinilm::execution::submit<infini::ops::Mul>(
                                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                infini::ops::Mul::DefaultConfig(runtime.device().type()),
                                q_seg, vis_seg, q_vis);
                            auto k_vis = infinilm::runtime::Tensor::empty(
                                runtime, k_seg->shape(), k_seg->dtype());
                            infinilm::execution::submit<infini::ops::Mul>(
                                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                infini::ops::Mul::DefaultConfig(runtime.device().type()),
                                k_seg, vis_seg, k_vis);
                            auto v_vis = infinilm::runtime::Tensor::empty(
                                runtime, v_seg->shape(), v_seg->dtype());
                            infinilm::execution::submit<infini::ops::Mul>(
                                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                infini::ops::Mul::DefaultConfig(runtime.device().type()),
                                v_seg, vis_seg, v_vis);
                            auto nsa_seg = nsa_prefill_aclnn(
                                runtime, q_vis, k_vis, v_vis, gates_seg,
                                num_attention_heads_, num_key_value_heads_, head_dim_,
                                kNsaBlockSize, kNsaSelectBlocks, 256,
                                static_cast<float>(scale));
                            // Official VideoNSA mixed attention:
                            //   attn = nsa(vision_only_q/k/v) + dense(text_q, full_k/v)
                            // for every row, including vision rows (text_q=0
                            // makes the dense term uniform, not zero).
                            seg_out = infinilm::runtime::Tensor::empty(
                                runtime, dense_seg->shape(), dense_seg->dtype());
                            infinilm::execution::submit<infini::ops::Add>(
                                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                infini::ops::Add::DefaultConfig(runtime.device().type()),
                                nsa_seg, dense_seg, seg_out);
                        } else {
                            seg_out = dense_seg;
                        }
                        attn_output->narrow({{1, s0, len}})->copy_from(
                            runtime, seg_out->view({1, (infinilm::runtime::Size)len,
                                                    (infinilm::runtime::Size)hidden_dim}));
                    }
                    return o_proj_->forward(runtime, attn_output);
                } catch (const std::exception &e) {
                    // Recoverable: fall back to dense for this call only.
                    // Do not disable ACLNN globally; the next request/layer
                    // retries under VIDEONSA_ACLNN_RESET_BUDGET_PER_REQUEST.
                    std::fprintf(stderr,
                                 "[VNSA] segmented prefill failed: %s; dense fallback (retry next request)\n",
                                 e.what());
                    auto heads = grouped_dense_attention(
                        runtime, q_reshaped, k_reshaped, v_reshaped,
                        num_attention_heads_, num_key_value_heads_, head_dim_, scale,
                        /*causal=*/true);
                    auto attn_output = heads->view({1, (infinilm::runtime::Size)seq_len,
                                                    num_attention_heads_ * head_dim_});
                    return o_proj_->forward(runtime, attn_output);
                }
            }
            if (!device_prefill && seq_len > aclnn_max_seq) {
                // Segmentation was requested but not usable for every request
                // (e.g. one prompt exceeds ACLNN_MAX_SEQ).  Keep the previous
                // dense behaviour instead of feeding the whole packed T to
                // the compression kernel.
                auto heads = grouped_dense_attention(
                    runtime, q_reshaped, k_reshaped, v_reshaped,
                    num_attention_heads_, num_key_value_heads_, head_dim_, scale,
                    /*causal=*/true);
                auto attn_output = heads->view({1, (infinilm::runtime::Size)seq_len,
                                                num_attention_heads_ * head_dim_});
                return o_proj_->forward(runtime, attn_output);
            }
            infinilm::runtime::Tensor nsa_t;
            if (prefill_fallback) {
                auto q_vis = infinilm::runtime::Tensor::empty(runtime, q_reshaped->shape(), q_reshaped->dtype());
                infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Mul::DefaultConfig(runtime.device().type()), q_reshaped, vis_mask_b, q_vis);

                const auto &bt = attn_metadata.block_tables.value();
                const size_t width = static_cast<size_t>(bt->size(1));
                std::vector<int32_t> row(width);
                runtime.memcpyD2H(row.data(), bt->data(), width * sizeof(int32_t));
                std::vector<int32_t> rep(static_cast<size_t>(seq_len) * width);
                for (size_t t = 0; t < seq_len; ++t) std::memcpy(&rep[t * width], row.data(), width * sizeof(int32_t));
                std::vector<int32_t> kvl(seq_len);
                for (size_t t = 0; t < seq_len; ++t) kvl[t] = static_cast<int32_t>(t + 1);
                auto btT = infinilm::runtime::Tensor::empty(runtime,
                    {(infinilm::runtime::Size)seq_len, (infinilm::runtime::Size)width}, infinilm::runtime::DataType::kInt32);
                auto kvT = infinilm::runtime::Tensor::empty(runtime,
                    {(infinilm::runtime::Size)seq_len}, infinilm::runtime::DataType::kInt32);
                runtime.memcpyH2D(btT->data(), rep.data(), rep.size() * sizeof(int32_t), false);
                runtime.memcpyH2D(kvT->data(), kvl.data(), kvl.size() * sizeof(int32_t), false);

                nsa_t = infinilm::runtime::Tensor::empty(runtime,
                    {(infinilm::runtime::Size)seq_len, num_attention_heads_, head_dim_}, q_reshaped->dtype());
                infinilm::execution::submit<infini::ops::NsaPagedAttention>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::NsaPagedAttention::DefaultConfig(runtime.device().type()),
                    nsa_t, q_vis, nsa_k_cmp_cache_.value(), nsa_v_cmp_cache_.value(),
                    nsa_vis_k_cache_.value()->permute({0, 2, 1, 3}),
                    nsa_vis_v_cache_.value()->permute({0, 2, 1, 3}),
                    btT, kvT, gates_sig, static_cast<double>(scale),
                    static_cast<int64_t>(kNsaBlockSize), /*window_size=*/256,
                    static_cast<int64_t>(kNsaSelectBlocks));

            } else {
                auto q_vis = infinilm::runtime::Tensor::empty(runtime, q_reshaped->shape(), q_reshaped->dtype());
                infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Mul::DefaultConfig(runtime.device().type()), q_reshaped, vis_mask_b, q_vis);
                auto k_vis = infinilm::runtime::Tensor::empty(runtime, k_reshaped->shape(), k_reshaped->dtype());
                infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Mul::DefaultConfig(runtime.device().type()), k_reshaped, vis_mask_b, k_vis);
                auto v_vis = infinilm::runtime::Tensor::empty(runtime, v_reshaped->shape(), v_reshaped->dtype());
                infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Mul::DefaultConfig(runtime.device().type()), v_reshaped, vis_mask_b, v_vis);
                try {
                    nsa_t = nsa_prefill_aclnn(runtime, q_vis, k_vis, v_vis, gates_sig,
                                              num_attention_heads_, num_key_value_heads_, head_dim_,
                                              kNsaBlockSize, kNsaSelectBlocks, 256,
                                              static_cast<float>(scale));
                } catch (const std::exception &e) {
                    // Single NSA path: no dense fallback. Fail loud.
                    std::fprintf(stderr, "[VNSA] aclnn prefill failed: %s (no dense fallback)\n", e.what());
                    throw;
                }
            }
            const bool aclnn_dbg = std::getenv("VIDEONSA_ACLNN_DBG") != nullptr;
            infinilm::runtime::Tensor sum;
            if (all_vision_prefill) {
                // Official eval dispatch `_pure_nsa_attention`: every query token
                // is vision -> pure NSA, no text/dense branch at all.
                sum = nsa_t;
            } else {
            if (aclnn_dbg) std::fprintf(stderr, "[ACLNN] dense q_text start\n");
            auto q_text = infinilm::runtime::Tensor::empty(runtime, q_reshaped->shape(), q_reshaped->dtype());
            infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Mul::DefaultConfig(runtime.device().type()), q_reshaped, txt_mask_b, q_text);
            if (aclnn_dbg) std::fprintf(stderr, "[ACLNN] dense q_text ok\n");
            auto dense = grouped_dense_attention(
                runtime, q_text, k_reshaped, v_reshaped,
                num_attention_heads_, num_key_value_heads_, head_dim_, scale, /*causal=*/true);
            if (aclnn_dbg) std::fprintf(stderr, "[ACLNN] dense attention ok\n");
            // Official VideoNSA mixed attention:
            //   attn = nsa(vision_only_q/k/v) + dense(text_q, full_k/v)
            // The dense term is added for all rows; for vision rows text_q=0
            // so it is the official uniform residual.
            sum = infinilm::runtime::Tensor::empty(runtime, dense->shape(), dense->dtype());
            infinilm::execution::submit<infini::ops::Add>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Add::DefaultConfig(runtime.device().type()), nsa_t, dense, sum);
            if (aclnn_dbg) std::fprintf(stderr, "[ACLNN] add ok\n");
            if (const char *dd = std::getenv("VIDEONSA_LAYER0_DUMP_DIR")) {
                static std::atomic<int> dump_count{0};
                if (layer_idx_ == 0 && dump_count.fetch_add(1) == 0) {
                    nsa_dump_tensor_f32(runtime, nsa_t, dd, "nsa_t");
                    nsa_dump_tensor_f32(runtime, dense, dd, "dense");
                    nsa_dump_tensor_f32(runtime, sum, dd, "sum");
                }
            }
            }
            auto attn_output = sum->view({1, (infinilm::runtime::Size)seq_len, num_attention_heads_ * head_dim_});
            return o_proj_->forward(runtime, attn_output);
        }
        // A text-only (no visual ranges) packed prefill can hold several
        // requests in one [1, sum_tokens] sequence.  Do not run a single
        // causal attention across the concatenated requests; supply the
        // per-request offsets so the packed requests stay independent.  This
        // is the same contract already used by the vision batch path.
        std::vector<int32_t> packed_offsets;
        const std::vector<int32_t>* packed_cu_seqlens = nullptr;
        if (!is_decode && batch_size == 1 &&
            attn_metadata.input_offsets.has_value() &&
            attn_metadata.input_offsets.value()->numel() > 2) {
            auto off_t = attn_metadata.input_offsets.value();
            if (off_t->device().type() == runtime.device().type()) {
                auto off = off_t->contiguous(runtime);
                packed_offsets.resize(off->numel());
                runtime.memcpyD2H(packed_offsets.data(), off->data(),
                                  packed_offsets.size() * sizeof(int32_t));
                bool offsets_valid = !packed_offsets.empty() &&
                                     packed_offsets.front() == 0 &&
                                     packed_offsets.back() ==
                                         static_cast<int32_t>(seq_len);
                for (size_t r = 0; offsets_valid && r + 1 < packed_offsets.size();
                     ++r) {
                    if (packed_offsets[r + 1] <= packed_offsets[r]) {
                        offsets_valid = false;
                    }
                }
                if (offsets_valid && attn_metadata.past_sequence_lengths.has_value()) {
                    auto past_t = attn_metadata.past_sequence_lengths.value();
                    if (past_t->device().type() == runtime.device().type()) {
                        auto past = past_t->contiguous(runtime);
                        std::vector<int32_t> past_host(past->numel());
                        runtime.memcpyD2H(past_host.data(), past->data(),
                                          past_host.size() * sizeof(int32_t));
                        for (auto v : past_host) {
                            if (v != 0) {
                                offsets_valid = false;
                                break;
                            }
                        }
                    } else {
                        offsets_valid = false;
                    }
                }
                if (offsets_valid) packed_cu_seqlens = &packed_offsets;
            }
        }
        auto heads = grouped_dense_attention(
            runtime, q_reshaped, k_reshaped, v_reshaped,
            num_attention_heads_, num_key_value_heads_, head_dim_, scale,
            /*causal=*/true, packed_cu_seqlens);
        auto attn_output = heads->view({1, seq_len, num_attention_heads_ * head_dim_});
        return o_proj_->forward(runtime, attn_output);
    }


    // --- DEBUG (env VIDEONSA_FLASHDBG): compare paged FlashAttnWithKvcache vs
    // materialized-KV FlashAttnVarlenFunc on the SAME cache, batch==1 only. ---
    if (is_decode && seq_len == 1 && layer_idx_ == 0 && std::getenv("VIDEONSA_FLASHDBG")) {
        try {
            const auto &tot = attn_metadata.total_sequence_lengths.value();
            int32_t total0 = 0;
            runtime.memcpyD2H(&total0, tot->data(), sizeof(int32_t));
            const auto &bt = attn_metadata.block_tables.value();
            const size_t width = bt->size(1);
            std::vector<int32_t> bt_host(width);
            runtime.memcpyD2H(bt_host.data(), bt->data(), width * sizeof(int32_t));
            const size_t page = static_cast<size_t>(k_cache_layer->size(1));
            std::vector<infinilm::runtime::Tensor> kp, vp;
            size_t remain = static_cast<size_t>(total0);
            for (size_t pi = 0; pi < width && remain > 0; ++pi) {
                if (bt_host[pi] < 0) continue;
                const size_t rows = std::min(page, remain);
                kp.push_back(k_cache_layer->narrow({{0,(infinilm::runtime::Size)bt_host[pi],1},{1,0,rows}})->squeeze(0));
                vp.push_back(v_cache_layer->narrow({{0,(infinilm::runtime::Size)bt_host[pi],1},{1,0,rows}})->squeeze(0));
                remain -= rows;
            }
            auto kmat = kp.size() == 1 ? kp.front() : infinilm::execution::cat_alloc(runtime, kp, 0);
            auto vmat = vp.size() == 1 ? vp.front() : infinilm::execution::cat_alloc(runtime, vp, 0);
            auto ref = grouped_dense_attention(runtime, q_reshaped, kmat, vmat,
                                               num_attention_heads_, num_key_value_heads_,
                                               head_dim_, scale, /*causal=*/false);
            auto q_for_fa = q_reshaped->contiguous(runtime)->view({1, 1, num_attention_heads_, head_dim_});
            auto flash4 = infinilm::runtime::Tensor::empty(runtime, {1, 1, num_attention_heads_, head_dim_}, q_reshaped->dtype());
            const auto kvb = infinilm::layers::attention::detail::check_kvcache(
                runtime, flash4, q_for_fa, k_cache_layer, v_cache_layer,
                tot, bt, std::nullopt, attn_metadata.logical_kv_upper_bound);
            infini::ops::FlashAttnWithKvcacheConfig cfgb(kvb);
            cfgb.set_implementation_index(fa_impl_env());
            const std::optional<infinilm::runtime::Tensor> kn;
            infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly, cfgb,
                q_for_fa, k_cache_layer, v_cache_layer, kn, kn, kn, kn,
                std::optional<infinilm::runtime::Tensor>{tot}, kn, kn,
                std::optional<infinilm::runtime::Tensor>{bt}, kn,
                std::optional<double>{static_cast<double>(scale)}, true,
                std::vector<int64_t>{-1,-1}, double{0.0}, true, int64_t{0}, false, flash4, kn);
            const size_t n = static_cast<size_t>(num_attention_heads_) * head_dim_;
            std::vector<uint16_t> hr(n), hf(n);
            runtime.memcpyD2H(hr.data(), ref->data(), n*sizeof(uint16_t));
            runtime.memcpyD2H(hf.data(), flash4->data(), n*sizeof(uint16_t));
            auto b2f=[](uint16_t b){ uint32_t x=uint32_t(b)<<16; float f; std::memcpy(&f,&x,4); return f; };
            double maxd=0, ref2=0, fl2=0;
            for (size_t i=0;i<n;++i){ double r=b2f(hr[i]), f=b2f(hf[i]); double d=std::fabs(r-f); if(d>maxd)maxd=d; ref2+=r*r; fl2+=f*f; }
            std::fprintf(stderr, "[FLASHDBG] total=%d n=%zu maxabsdiff=%.6f ref_norm=%.4f flash_norm=%.4f ref0=%.4f flash0=%.4f\n",
                         total0, n, maxd, std::sqrt(ref2), std::sqrt(fl2), b2f(hr[0]), b2f(hf[0]));
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[FLASHDBG] exception: %s\n", e.what());
        }
    }

    // --- A2 (env VIDEONSA_DECODE=flash): dense decode via paged
    // FlashAttnWithKvcache directly on the paged cache. Device-only (reads
    // block_tables/total_sequence_lengths from metadata; no host D2H, no
    // materialize) -> also the capture-safe path needed for paged graph.
    const bool flash_env = std::getenv("VIDEONSA_DECODE") &&
        std::string(std::getenv("VIDEONSA_DECODE")) == "flash";
    if (is_decode && layer_idx_ == 0) {
        static bool decode_logged = false;
        if (!decode_logged) { decode_logged = true;
            std::fprintf(stderr, "[VNSA] branch=decode(dense_flash) seq=%zu\n", seq_len); }
    }
    if (is_decode && (flash_env || runtime.isGraphRecording())) {
        const int64_t batch = static_cast<int64_t>(seq_len);
        auto q4 = q_reshaped->contiguous(runtime)->view(
            {(infinilm::runtime::Size)batch, 1, num_attention_heads_, head_dim_});
        auto out4 = infinilm::runtime::Tensor::empty(runtime,
            {(infinilm::runtime::Size)batch, 1, num_attention_heads_, head_dim_}, q_reshaped->dtype());
        const auto &tot = attn_metadata.total_sequence_lengths.value();
        const auto &bt = attn_metadata.block_tables.value();
        const auto kvb = infinilm::layers::attention::detail::check_kvcache(
            runtime, out4, q4, k_cache_layer, v_cache_layer,
            tot, bt, std::nullopt, attn_metadata.logical_kv_upper_bound);
        infini::ops::FlashAttnWithKvcacheConfig cfgb(kvb);
        cfgb.set_implementation_index(fa_impl_env());
        const std::optional<infinilm::runtime::Tensor> kn;
        infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly, cfgb,
            q4, k_cache_layer, v_cache_layer, kn, kn, kn, kn,
            std::optional<infinilm::runtime::Tensor>{tot}, kn, kn,
            std::optional<infinilm::runtime::Tensor>{bt}, kn,
            std::optional<double>{static_cast<double>(scale)}, true,
            std::vector<int64_t>{-1,-1}, double{0.0}, true, int64_t{0}, false, out4, kn);

        // Faithful residual (env VIDEONSA_FLASH_RESIDUAL=1): the dense flash
        // decode above ignores the NSA branch, but the official model always
        // adds NSA(q=0, gates=sigmoid(0)=0.5, vision-only KV) - which for a
        // decode step is a pure mean over the vision cache. Keep the flash
        // path capture-safe by only adding it when the context has vision.
        auto out_flat = out4->view({(infinilm::runtime::Size)batch, num_attention_heads_, head_dim_});
        infinilm::runtime::Tensor final_out = out_flat;
        if (flash_residual && nsa_vis_present_) {
            auto k_vis_for_nsa = nsa_vis_k_cache_.value()->permute({0, 2, 1, 3});
            auto v_vis_for_nsa = nsa_vis_v_cache_.value()->permute({0, 2, 1, 3});
            infinilm::execution::submit<infini::ops::NsaCompressPagedCache>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::NsaCompressPagedCache::DefaultConfig(runtime.device().type()),
                nsa_k_cmp_cache_.value(), nsa_v_cmp_cache_.value(),
                k_vis_for_nsa, v_vis_for_nsa,
                attn_metadata.block_tables.value(),
                attn_metadata.total_sequence_lengths.value(),
                static_cast<int64_t>(kNsaBlockSize), /*update_last_only=*/true);
            auto qz = infinilm::runtime::Tensor::empty(runtime, q_reshaped->shape(), q_reshaped->dtype());
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                infini::ops::Fill::DefaultConfig(runtime.device().type()),
                qz, static_cast<double>(0.0), qz);
            auto gz = infinilm::runtime::Tensor::empty(runtime,
                {(infinilm::runtime::Size)batch, 3, num_attention_heads_}, q_reshaped->dtype());
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                infini::ops::Fill::DefaultConfig(runtime.device().type()),
                gz, static_cast<double>(0.5), gz);
            auto nsa_t = infinilm::runtime::Tensor::empty(runtime,
                {(infinilm::runtime::Size)batch, num_attention_heads_, head_dim_}, q_reshaped->dtype());
            infinilm::execution::submit<infini::ops::NsaPagedAttention>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::NsaPagedAttention::DefaultConfig(runtime.device().type()),
                nsa_t, qz, nsa_k_cmp_cache_.value(), nsa_v_cmp_cache_.value(),
                k_vis_for_nsa, v_vis_for_nsa,
                attn_metadata.block_tables.value(),
                attn_metadata.total_sequence_lengths.value(),
                gz, static_cast<double>(scale),
                static_cast<int64_t>(kNsaBlockSize), /*window_size=*/256,
                static_cast<int64_t>(kNsaSelectBlocks));
            auto sumv = infinilm::runtime::Tensor::empty(runtime, out_flat->shape(), out_flat->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Add::DefaultConfig(runtime.device().type()), out_flat, nsa_t, sumv);
            final_out = sumv;
        }
        auto attn_output = final_out->view({1, (infinilm::runtime::Size)batch, num_attention_heads_ * head_dim_});
        return o_proj_->forward(runtime, attn_output);
    }

    // --- A0 (env VIDEONSA_DECODE=varlen_paged): dense decode through the
    // paged FIA kernel (FlashAttnVarlenFunc with block_table). Same kernel as
    // the materialize path but reads the paged cache directly, so the per-layer
    // K/V gather and its temporary buffers disappear. Requires block_size to be
    // a multiple of 256 (TND paged constraint).
    const bool varlen_paged_env = is_decode && std::getenv("VIDEONSA_DECODE") &&
        std::string(std::getenv("VIDEONSA_DECODE")) == "varlen_paged";
    if (varlen_paged_env) {
        if (!attn_metadata.block_tables.has_value()) {
            throw std::runtime_error("varlen_paged decode requires block_tables");
        }
        if (!forward_context.videonsa_cu_q.has_value() ||
            !forward_context.videonsa_cu_k.has_value()) {
            throw std::runtime_error(
                "varlen_paged decode requires the per-step host snapshot");
        }
        const int64_t batch = static_cast<int64_t>(seq_len);
        const size_t page = static_cast<size_t>(k_cache_layer->size(1));
        if (page % 128 != 0) {
            throw std::runtime_error(
                "varlen_paged decode requires block_size % 128 == 0");
        }
        // block_tables may be padded to the scheduler capacity; the paged
        // attention contract wants exactly one row per active sequence.
        const auto &block_tables_all = *attn_metadata.block_tables;
        if (block_tables_all->size(0) < batch) {
            throw std::runtime_error(
                "varlen_paged decode: block_tables rows < batch");
        }
        auto block_tables_active =
            block_tables_all->size(0) == batch
                ? block_tables_all
                : block_tables_all->narrow(
                      {{0, 0, (infinilm::runtime::Size)batch}});
        auto q3 = q_reshaped->contiguous(runtime);
        auto out3 = infinilm::runtime::Tensor::empty(
            runtime,
            {(infinilm::runtime::Size)batch, num_attention_heads_, head_dim_},
            q_reshaped->dtype());
        infini::ops::FlashAttnVarlenFuncConfig cfg;
        if (forward_context.videonsa_host_totals.has_value()) {
            std::vector<int64_t> host_lengths(
                forward_context.videonsa_host_totals->begin(),
                forward_context.videonsa_host_totals->end());
            cfg.set_host_kv_lengths(std::move(host_lengths));
        }
        const std::vector<int64_t> win{-1, -1};
        // Equivalent for a single decode query: causal selects CANN
        // sparse_mode=3, the mode vLLM-ascend uses for decode.
        const char *causal_env = std::getenv("VIDEONSA_VARLEN_CAUSAL");
        const bool varlen_causal = causal_env != nullptr
            && std::string(causal_env) != "0"
            && std::string(causal_env) != "";
        infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly, cfg,
            q3, k_cache_layer, v_cache_layer,
            forward_context.videonsa_cu_q.value(),
            forward_context.videonsa_cu_k.value(),
            std::optional<infinilm::runtime::Tensor>{},
            std::optional<infinilm::runtime::Tensor>{block_tables_active},
            static_cast<int64_t>(1),
            static_cast<int64_t>(forward_context.videonsa_maxk), 0.0,
            std::optional<double>{static_cast<double>(scale)}, varlen_causal,
            win, 0.0, false, false, out3,
            std::optional<infinilm::runtime::Tensor>{},
            std::optional<infinilm::runtime::Tensor>{});
        auto attn_output = out3->view(
            {1, (infinilm::runtime::Size)batch,
             num_attention_heads_ * head_dim_});
        return o_proj_->forward(runtime, attn_output);
    }

    // --- A1 (env VIDEONSA_DECODE=materialize): batched dense flash decode by
    // materializing the paged KV into packed [Σtotal, kv, dim] and a single
    // FlashAttnVarlenFunc with cu_seqlens. Correctness-first; uses only proven ops.
    if (is_decode && std::getenv("VIDEONSA_DECODE") &&
        (std::string(std::getenv("VIDEONSA_DECODE")) == "materialize"
         || std::string(std::getenv("VIDEONSA_DECODE")) == "nsa_faithful")) {
        const int64_t batch = static_cast<int64_t>(seq_len);
        const size_t page = static_cast<size_t>(k_cache_layer->size(1));
        std::vector<int32_t> tot_h, bt_h;
        size_t width = 0;
        if (forward_context.videonsa_host_totals && forward_context.videonsa_host_bt) {
            tot_h = *forward_context.videonsa_host_totals;
            bt_h = *forward_context.videonsa_host_bt;
            width = forward_context.videonsa_host_bt_width;
        } else {
            const auto &tot = attn_metadata.total_sequence_lengths.value();
            const auto &bt = attn_metadata.block_tables.value();
            width = static_cast<size_t>(bt->size(1));
            tot_h.resize(static_cast<size_t>(batch));
            bt_h.resize(static_cast<size_t>(batch) * width);
            runtime.memcpyD2H(tot_h.data(), tot->data(), static_cast<size_t>(batch) * sizeof(int32_t));
            runtime.memcpyD2H(bt_h.data(), bt->data(), static_cast<size_t>(batch) * width * sizeof(int32_t));
        }
        std::vector<int32_t> cu_k(static_cast<size_t>(batch) + 1, 0), cu_q(static_cast<size_t>(batch) + 1);
        int64_t maxk = 0;
        for (int64_t s = 0; s < batch; ++s) {
            cu_k[static_cast<size_t>(s)+1] = cu_k[static_cast<size_t>(s)] + tot_h[s];
            cu_q[static_cast<size_t>(s)] = static_cast<int32_t>(s);
            if (tot_h[s] > maxk) maxk = tot_h[s];
        }
        cu_q[static_cast<size_t>(batch)] = static_cast<int32_t>(batch);
        const int64_t total_sel = cu_k[static_cast<size_t>(batch)];
        infinilm::runtime::Tensor kpacked, vpacked;
        if (forward_context.videonsa_gather_idx
            && forward_context.videonsa_gather_idx.value()->size(0) == total_sel) {
            // Device-side row gather (one Embedding per layer) instead of the
            // per-layer host narrow+cat loop. Flatten [blocks,page,K,D] -> 2D.
            const size_t blocks = static_cast<size_t>(k_cache_layer->size(0));
            const size_t row_w = static_cast<size_t>(num_key_value_heads_) * head_dim_;
            auto kflat = k_cache_layer->view({(infinilm::runtime::Size)(blocks * page), (infinilm::runtime::Size)row_w});
            auto vflat = v_cache_layer->view({(infinilm::runtime::Size)(blocks * page), (infinilm::runtime::Size)row_w});
            auto kout = infinilm::runtime::Tensor::empty(runtime,
                {(infinilm::runtime::Size)total_sel, (infinilm::runtime::Size)row_w}, k_cache_layer->dtype());
            auto vout = infinilm::runtime::Tensor::empty(runtime,
                {(infinilm::runtime::Size)total_sel, (infinilm::runtime::Size)row_w}, v_cache_layer->dtype());
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                forward_context.videonsa_gather_idx.value(), kflat, kout);
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                forward_context.videonsa_gather_idx.value(), vflat, vout);
            kpacked = kout->view({(infinilm::runtime::Size)total_sel, (infinilm::runtime::Size)num_key_value_heads_, (infinilm::runtime::Size)head_dim_});
            vpacked = vout->view({(infinilm::runtime::Size)total_sel, (infinilm::runtime::Size)num_key_value_heads_, (infinilm::runtime::Size)head_dim_});
        } else {
            std::vector<infinilm::runtime::Tensor> kps, vps;
            for (int64_t s = 0; s < batch; ++s) {
                size_t remain = static_cast<size_t>(tot_h[s]);
                for (size_t p = 0; p < width && remain > 0; ++p) {
                    const int32_t ph = bt_h[static_cast<size_t>(s) * width + p];
                    if (ph < 0) continue;
                    const size_t rows = remain < page ? remain : page;
                    kps.push_back(k_cache_layer->narrow({{0,(infinilm::runtime::Size)ph,1},{1,0,rows}})->squeeze(0));
                    vps.push_back(v_cache_layer->narrow({{0,(infinilm::runtime::Size)ph,1},{1,0,rows}})->squeeze(0));
                    remain -= rows;
                }
            }
            kpacked = kps.size() == 1 ? kps.front() : infinilm::execution::cat_alloc(runtime, kps, 0);
            vpacked = vps.size() == 1 ? vps.front() : infinilm::execution::cat_alloc(runtime, vps, 0);
        }
        infinilm::runtime::Tensor cuqT, cukT;
        int64_t use_maxk = maxk;
        if (forward_context.videonsa_cu_q && forward_context.videonsa_cu_k) {
            cuqT = *forward_context.videonsa_cu_q;
            cukT = *forward_context.videonsa_cu_k;
            use_maxk = forward_context.videonsa_maxk;
        } else {
            cuqT = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)(batch+1)}, infinilm::runtime::DataType::kInt32);
            cukT = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)(batch+1)}, infinilm::runtime::DataType::kInt32);
            runtime.memcpyH2D(cuqT->data(), cu_q.data(), cu_q.size() * sizeof(int32_t), false);
            runtime.memcpyH2D(cukT->data(), cu_k.data(), cu_k.size() * sizeof(int32_t), false);
        }
        auto qc = q_reshaped->contiguous(runtime);
        auto outv = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)batch, num_attention_heads_, head_dim_}, q_reshaped->dtype());
        const std::vector<int64_t> win{-1, -1};
        // Hand the per-request lengths to the provider when the per-step host
        // snapshot is available; dense TND expects cumulative endpoints.
        infini::ops::FlashAttnVarlenFuncConfig varlen_cfg;
        // Opt-in until on-card parity is verified: without the env the provider
        // keeps its original per-layer D2H path.
        const char *host_len_env = std::getenv("VIDEONSA_HOST_KV_LEN");
        const bool use_host_len = host_len_env != nullptr
            && std::string(host_len_env) != "0"
            && std::string(host_len_env) != "";
        if (use_host_len && forward_context.videonsa_host_totals.has_value()) {
            std::vector<int64_t> host_endpoints(
                forward_context.videonsa_host_totals->size());
            int64_t running = 0;
            for (size_t i = 0; i < host_endpoints.size(); ++i) {
                running += (*forward_context.videonsa_host_totals)[i];
                host_endpoints[i] = running;
            }
            varlen_cfg.set_host_kv_lengths(std::move(host_endpoints));
        }
        infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            varlen_cfg, qc, kpacked, vpacked, cuqT, cukT,
            std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{},
            static_cast<int64_t>(1), static_cast<int64_t>(use_maxk), 0.0,
            std::optional<double>{static_cast<double>(scale)}, false, win, 0.0, false, false,
            outv, std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{});
        if (nsa_faithful && nsa_vis_present_) {
            // NSA residual branch: zero query, gates=0.5, vision-only cache.
            // (skipped exactly when the context has no vision tokens: residual == 0)
            auto k_vis_for_nsa = nsa_vis_k_cache_.value()->permute({0, 2, 1, 3});
            auto v_vis_for_nsa = nsa_vis_v_cache_.value()->permute({0, 2, 1, 3});
            infinilm::execution::submit<infini::ops::NsaCompressPagedCache>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::NsaCompressPagedCache::DefaultConfig(runtime.device().type()),
                nsa_k_cmp_cache_.value(), nsa_v_cmp_cache_.value(),
                k_vis_for_nsa, v_vis_for_nsa,
                attn_metadata.block_tables.value(),
                attn_metadata.total_sequence_lengths.value(),
                static_cast<int64_t>(kNsaBlockSize), /*update_last_only=*/true);
            auto qz = infinilm::runtime::Tensor::empty(runtime, q_reshaped->shape(), q_reshaped->dtype());
            infinilm::execution::submit<infini::ops::Fill>(runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                infini::ops::Fill::DefaultConfig(runtime.device().type()), qz, static_cast<double>(0.0), qz);
            auto gz = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)seq_len, 3, num_attention_heads_}, q_reshaped->dtype());
            infinilm::execution::submit<infini::ops::Fill>(runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                infini::ops::Fill::DefaultConfig(runtime.device().type()), gz, static_cast<double>(0.5), gz);
            auto nsa_t = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)seq_len, num_attention_heads_, head_dim_}, q_reshaped->dtype());
            infinilm::execution::submit<infini::ops::NsaPagedAttention>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::NsaPagedAttention::DefaultConfig(runtime.device().type()),
                nsa_t, qz, nsa_k_cmp_cache_.value(), nsa_v_cmp_cache_.value(),
                k_vis_for_nsa, v_vis_for_nsa,
                attn_metadata.block_tables.value(),
                attn_metadata.total_sequence_lengths.value(),
                gz, static_cast<double>(scale),
                static_cast<int64_t>(kNsaBlockSize), /*window_size=*/256,
                static_cast<int64_t>(kNsaSelectBlocks));
            auto nsa_flat = nsa_t->view({(infinilm::runtime::Size)batch, num_attention_heads_, head_dim_});
            auto sumv = infinilm::runtime::Tensor::empty(runtime, outv->shape(), outv->dtype());
            infinilm::execution::submit<infini::ops::Add>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Add::DefaultConfig(runtime.device().type()), outv, nsa_flat, sumv);
            outv = sumv;
        }
        auto attn_output = outv->view({1, (infinilm::runtime::Size)batch, num_attention_heads_ * head_dim_});
        return o_proj_->forward(runtime, attn_output);
    }
    // Gates: [num_seqs, 3, local_heads]
    auto gate_hidden = g_proj_1_->forward(runtime, hidden_states_mutable);
    {
        auto ops_output = infinilm::runtime::Tensor::empty(runtime, gate_hidden->shape(), gate_hidden->dtype());
        infinilm::execution::submit<infini::ops::Gelu>(
            runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()), gate_hidden, std::string{"none"}, ops_output);
        gate_hidden = std::move(ops_output);
    }
    auto gates = g_proj_2_->forward(runtime, gate_hidden);
    {
        // Original model: gates = g_proj_2(...) / gate_temperature (0.3)
        auto inv_temp = infinilm::runtime::Tensor::empty(runtime, {1, 1}, gates->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::Fill::DefaultConfig(runtime.device().type()),
            inv_temp, static_cast<double>(1.0 / 0.3), inv_temp);
        auto scaled = infinilm::runtime::Tensor::empty(runtime, gates->shape(), gates->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::Mul::DefaultConfig(runtime.device().type()), gates, inv_temp, scaled);
        gates = std::move(scaled);
    }
    gates = gates->view({1, seq_len, 3, total_num_attention_heads_});
    gates = local_head_gates(gates, 3, total_num_attention_heads_, num_attention_heads_, tp_rank_);
    {
        auto ops_output = infinilm::runtime::Tensor::empty(runtime, gates->shape(), gates->dtype());
        infinilm::execution::submit<infini::ops::Sigmoid>(
            runtime, infini::ops::Sigmoid::DefaultConfig(runtime.device().type()), gates, ops_output);
        INFINILM_TRACE_OP(Sigmoid, ops_output);
        gates = std::move(ops_output);
    }
    gates = gates->view({seq_len, 3, num_attention_heads_});

    // Decode: full blocks were finalized earlier / during prefill, so only the
    // tail NSA block per sequence changes each step; refresh just that block
    // instead of recomputing the entire compressed cache.
    infinilm::execution::submit<infini::ops::NsaCompressPagedCache>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::NsaCompressPagedCache::DefaultConfig(runtime.device().type()),
        nsa_k_cmp_cache_.value(), nsa_v_cmp_cache_.value(),
        k_cache_for_nsa, v_cache_for_nsa,
        attn_metadata.block_tables.value(),
        attn_metadata.total_sequence_lengths.value(),
        static_cast<int64_t>(kNsaBlockSize), /*update_last_only=*/true);

    auto nsa_heads = infinilm::runtime::Tensor::empty(
        runtime, {seq_len, num_attention_heads_, head_dim_}, q_reshaped->dtype());
    infinilm::execution::submit<infini::ops::NsaPagedAttention>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::NsaPagedAttention::DefaultConfig(runtime.device().type()),
        nsa_heads, q_reshaped,
        nsa_k_cmp_cache_.value(), nsa_v_cmp_cache_.value(),
        k_cache_for_nsa, v_cache_for_nsa,
        attn_metadata.block_tables.value(),
        attn_metadata.total_sequence_lengths.value(),
        gates, static_cast<double>(scale),
        static_cast<int64_t>(kNsaBlockSize), /*window_size=*/256,
        static_cast<int64_t>(kNsaSelectBlocks));

    auto attn_output = nsa_heads->view({1, seq_len, num_attention_heads_ * head_dim_});
    return o_proj_->forward(runtime, attn_output);
}

void VideoNSAAttention::prepare_paged_owner(global_state::ForwardContext &context) const {
    if (!context.runtime || !context.nsa_owner || context.nsa_owner->runtime != context.runtime) {
        throw std::invalid_argument("VideoNSA requires worker-scoped owner proof");
    }
    auto &runtime = *context.runtime;
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()
        || (attention_backend_ != backends::AttentionBackend::PAGED_ATTN
            && attention_backend_ != backends::AttentionBackend::FLASH_ATTN)) {
        throw std::invalid_argument("VideoNSA owner requires eager paged attention");
    }
    const auto &proof = *context.nsa_owner;
    const auto &s = proof.owner;
    if (!num_key_value_heads_ || !num_attention_heads_ || num_attention_heads_ % num_key_value_heads_) {
        throw std::invalid_argument("VideoNSA local attention heads must be divisible by KV heads");
    }
    if (layer_idx_ >= context.kv_cache_vec.size() || !context.kv_cache_vec[layer_idx_]) {
        throw std::invalid_argument("VideoNSA raw backing absent");
    }
    const auto &raw = context.kv_cache_vec[layer_idx_];
    if (raw->device() != runtime.device() || raw->ndim() != 5 || !raw->is_contiguous() || raw->size(0) != 2
        || raw->size(1) != s.page_count || raw->size(2) != s.page_size
        || raw->size(3) != num_key_value_heads_ || raw->size(4) != head_dim_) {
        throw std::invalid_argument("VideoNSA raw backing/view does not match owner geometry");
    }
    if (nsa_backing_epoch_ == s.pool_epoch && nsa_raw_lease_) {
        const auto &old = nsa_raw_lease_.value();
        if (old->data() != raw->data() || old->shape() != raw->shape() || old->strides() != raw->strides()
            || old->dtype() != raw->dtype() || old->device() != raw->device()) {
            throw std::invalid_argument("VideoNSA raw view changed without pool rebind");
        }
    } else {
        // A new worker-bound epoch is published only AFTER actual old-owner drain.
        // Strong old references survive revoke and are released only at this point.
        nsa_lane_.revoke();
        nsa_k_cmp_cache_.reset();
        nsa_v_cmp_cache_.reset();
        nsa_vis_present_ = false;
        nsa_raw_lease_.reset();
        nsa_backing_epoch_ = s.pool_epoch;
    }
    nsa_raw_lease_ = raw;
    nsa_prepared_invocation_ = proof.invocation;
    nsa_prepared_tail_ = false;
    if (!proof.one_tail) {
        nsa_lane_.revoke();
        return;
    } // prefill writes invalidate, never seed
    const auto cmp_blocks = s.page_count * (s.page_size / 64);
    const bool need = !nsa_k_cmp_cache_ || !nsa_v_cmp_cache_
                   || nsa_k_cmp_cache_.value()->shape() != infinilm::runtime::Shape{cmp_blocks, num_key_value_heads_, head_dim_}
                   || nsa_k_cmp_cache_.value()->dtype() != raw->dtype()
                   || nsa_v_cmp_cache_.value()->shape() != infinilm::runtime::Shape{cmp_blocks, num_key_value_heads_, head_dim_}
                   || nsa_v_cmp_cache_.value()->dtype() != raw->dtype()
                   || nsa_k_cmp_cache_.value()->device() != runtime.device()
                   || nsa_v_cmp_cache_.value()->device() != runtime.device();
    if (need) {
        if (nsa_lane_.status() == nsa_serial::Status::QueuedOnOwnerStream) {
            throw std::logic_error("VideoNSA compressed replacement requires actual owner drain");
        }
        if (nsa_compressed_generation_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("VideoNSA compressed generation exhausted");
        }
        ++nsa_compressed_generation_;
        nsa_k_cmp_cache_ = infinilm::runtime::Tensor::empty(runtime, {cmp_blocks, num_key_value_heads_, head_dim_}, raw->dtype());
        nsa_v_cmp_cache_ = infinilm::runtime::Tensor::empty(runtime, {cmp_blocks, num_key_value_heads_, head_dim_}, raw->dtype());
    }
    nsa_serial::Evidence evidence;
    evidence.binding = {s.pool_epoch, proof.worker, proof.worker, s.pool_epoch,
                        nsa_compressed_generation_, s.page_count, s.page_size, 64};
    for (const auto &r : s.rows) {
        nsa_serial::Row row{r.incarnation, r.revision, r.past, r.total, static_cast<std::uint64_t>(r.slots.front()), {}};
        for (const auto &p : r.pages) {
            row.pages.push_back({p.first, p.second});
        }
        evidence.rows.push_back(std::move(row));
    }
    nsa_update_last_only_ = nsa_lane_.begin(std::move(evidence)); // BEFORE ANY layer raw write
    nsa_prepared_tail_ = true;
}

void VideoNSAAttention::finish_paged_owner(bool completed) const {
    if (nsa_prepared_tail_) {
        nsa_lane_.finish(completed ? nsa_serial::Boundary::ExistingOwnerStreamSync
                                   : nsa_serial::Boundary::HostSubmissionOnly);
    }
    nsa_prepared_tail_ = false;
    nsa_prepared_invocation_ = 0;
}

void VideoNSAAttention::invalidate_paged_owner() const noexcept {
    try {
        nsa_lane_.revoke();
    } catch (...) {
        // A rejected foreign mutation never releases/promotes storage. Worker
        // failure remains terminal and performs the actual Runtime drain.
    }
    nsa_prepared_tail_ = false;
    nsa_prepared_invocation_ = 0;
    // Keep raw/compressed Tensor leases even when CPU validity is absent.
}

} // namespace infinilm::models::videonsa
