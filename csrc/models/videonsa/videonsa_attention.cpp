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
#include <cstring>
#include <string>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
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
#include "base/cast.h"
#include "base/gelu.h"
#include "base/sum.h"
#include "base/take.h"

namespace infinilm::models::videonsa {

void log_decode_branch_once(const char *branch, size_t seq_len) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        std::fprintf(stderr, "[VNSA] branch=decode(%s) seq=%zu\n", branch, seq_len);
    }
}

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
                                            float scale,
                                            const std::vector<std::pair<size_t, size_t>>
                                                *vision_spans = nullptr);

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
                                                   float scale,
                                                   global_state::ForwardContext &forward_context);

namespace {

constexpr size_t kNsaBlockSize = 64;
constexpr int kNsaSelectBlocks = 32;
// Upper bound for the all-selected batched prefill path (each segment is
// separately capped at kNsaSelectBlocks).  The old 160 forced a legitimate
// c16 x 1280 batch onto the slow per-request ACLNN path.
constexpr size_t kMaxBatchTotalBlocks = 512;

// Batched all-vision prefill is the supported prefill path.
constexpr bool nsa_batch_prefill_enabled() { return true; }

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


// Deterministic fp32 T-axis prefix sum for a [T, H, D] tensor.
//
// aclnnCumsum on [T, H, D] dim=0 uses a parallel prefix scan whose reduction
// order is not stable across runs/restarts.  Transpose to [H, T, D], run the
// fp32 Cumsum on dim=1, then transpose back.  This matches the T-axis cumsum
// shape used by torch/vLLM and gives stable token ids on repeated restarts.
infinilm::runtime::Tensor causal_cumsum_t_fp32(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &x) {
    const auto dev = runtime.device().type();
    auto xf = infinilm::runtime::Tensor::empty(runtime, x->shape(), infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Cast::DefaultConfig(dev), x, xf);
    auto xh = xf->permute({1, 0, 2})->contiguous(runtime);
    auto outh = infinilm::runtime::Tensor::empty(runtime, xh->shape(), infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Cumsum>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Cumsum::DefaultConfig(dev), xh, static_cast<int64_t>(1),
        std::optional<infinilm::runtime::DataType>{}, outh);
    return outh->permute({1, 0, 2})->contiguous(runtime);
}

// Official full-K/V uniform causal residual for vision query rows.
//
// For vision rows the dense term has q=0, so its exact value is the causal
// mean of the full value tensor (including any text/template tokens before the
// vision span).  The explicit residual is computed in fp32 rather than relying
// on q=0 dense attention/FlashAttnVarlenFunc to materialize that mean.
// Return [T, kv_heads, D] masked to vision rows (zero elsewhere); text rows
// continue to use the full-K/V dense attention path.
infinilm::runtime::Tensor official_full_uniform_residual(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &v_full,
    const infinilm::runtime::Tensor &vis_mask,
    size_t /*num_heads*/, size_t /*num_kv_heads*/) {
    const size_t T = v_full->size(0);
    const auto dev = runtime.device().type();
    auto prefix = causal_cumsum_t_fp32(runtime, v_full);

    // Causal count over all tokens: 1, 2, ..., T.  Keep it in fp32 and use the
    // same [1,T,1] layout as the prefix scan.
    auto ones = infinilm::runtime::Tensor::empty(
        runtime, {1, (infinilm::runtime::Size)T, 1},
        infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(dev), ones, 1.0, ones);
    auto count_h = infinilm::runtime::Tensor::empty(
        runtime, ones->shape(), infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Cumsum>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Cumsum::DefaultConfig(dev), ones, static_cast<int64_t>(1),
        std::optional<infinilm::runtime::DataType>{}, count_h);
    auto count = count_h->permute({1, 0, 2})->contiguous(runtime);
    auto denom = infinilm::runtime::Tensor::empty(
        runtime, {(infinilm::runtime::Size)T, 1, 1},
        infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::ClampMin>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::ClampMin::DefaultConfig(dev), count, 1.0, denom);

    auto uniform = infinilm::runtime::Tensor::empty(
        runtime, v_full->shape(), infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Div>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Div::DefaultConfig(dev), prefix, denom, uniform);
    auto uniform_out = infinilm::runtime::Tensor::empty(
        runtime, v_full->shape(), v_full->dtype());
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Cast::DefaultConfig(dev), uniform, uniform_out);
    auto masked = infinilm::runtime::Tensor::empty(runtime, v_full->shape(), v_full->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), uniform_out, vis_mask, masked);
    return masked;
}

namespace {
struct DenseCuKey {
    const void *runtime{nullptr};
    int dev_type{0};
    int dev_index{0};
    std::vector<int32_t> cu;
    bool operator<(const DenseCuKey &o) const {
        return std::tie(runtime, dev_type, dev_index, cu)
            < std::tie(o.runtime, o.dev_type, o.dev_index, o.cu);
    }
};

infinilm::runtime::Tensor cached_dense_cu(infinilm::runtime::Runtime &runtime,
                                          const std::vector<int32_t> &cu) {
    static thread_local std::map<DenseCuKey, infinilm::runtime::Tensor> cache;
    DenseCuKey key{&runtime, static_cast<int>(runtime.device().type()),
                   static_cast<int>(runtime.device().index()), cu};
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    auto tensor = infinilm::runtime::Tensor::empty(
        runtime, {cu.size()}, infinilm::runtime::DataType::kInt32);
    runtime.memcpyH2D(tensor->data(), cu.data(), cu.size() * sizeof(int32_t), false);
    cache.emplace(std::move(key), tensor);
    return tensor;
}

struct VisMaskKey {
    const void *runtime{nullptr};
    int dev_type{0};
    int dev_index{0};
    size_t seq_len{0};
    int dtype{0};
    std::vector<size_t> ranges;
    bool operator<(const VisMaskKey &o) const {
        return std::tie(runtime, dev_type, dev_index, seq_len, dtype, ranges)
            < std::tie(o.runtime, o.dev_type, o.dev_index, o.seq_len, o.dtype,
                       o.ranges);
    }
};

struct VisMaskEntry {
    infinilm::runtime::Tensor vis_mask;
    infinilm::runtime::Tensor txt_mask;
    size_t num_vis{0};
};

const VisMaskEntry &cached_vis_masks(infinilm::runtime::Runtime &runtime,
                                     size_t seq_len,
                                     infinilm::runtime::DataType vis_dt,
                                     const std::vector<size_t> *ranges) {
    static thread_local std::map<VisMaskKey, VisMaskEntry> cache;
    VisMaskKey key{&runtime, static_cast<int>(runtime.device().type()),
                   static_cast<int>(runtime.device().index()), seq_len,
                   static_cast<int>(vis_dt), ranges ? *ranges : std::vector<size_t>{}};
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    const size_t vis_esz = (vis_dt == infinilm::runtime::DataType::kFloat32) ? 4u : 2u;
    std::vector<uint8_t> mask_bytes(seq_len * vis_esz, 0);
    std::vector<uint8_t> text_bytes(seq_len * vis_esz, 0);
    auto put_one = [&](std::vector<uint8_t> &buf, size_t pos) {
        if (vis_dt == infinilm::runtime::DataType::kFloat32) {
            float one = 1.0f;
            std::memcpy(&buf[pos * 4], &one, 4);
        } else if (vis_dt == infinilm::runtime::DataType::kBFloat16) {
            uint16_t u = 0x3F80u;
            std::memcpy(&buf[pos * 2], &u, 2);
        } else {
            uint16_t u = 0x3C00u;
            std::memcpy(&buf[pos * 2], &u, 2);
        }
    };
    for (size_t pos = 0; pos < seq_len; ++pos) put_one(text_bytes, pos);
    size_t num_vis = 0;
    if (ranges != nullptr) {
        for (size_t i = 0; i + 1 < ranges->size(); i += 2) {
            for (size_t pos = (*ranges)[i]; pos < (*ranges)[i + 1] && pos < seq_len; ++pos) {
                put_one(mask_bytes, pos);
                std::memset(&text_bytes[pos * vis_esz], 0, vis_esz);
                ++num_vis;
            }
        }
    }
    VisMaskEntry entry;
    auto mask_t = infinilm::runtime::Tensor::empty(
        runtime, {(infinilm::runtime::Size)seq_len}, vis_dt);
    runtime.memcpyH2D(mask_t->data(), mask_bytes.data(), mask_bytes.size(), false);
    auto txt_t = infinilm::runtime::Tensor::empty(
        runtime, {(infinilm::runtime::Size)seq_len}, vis_dt);
    runtime.memcpyH2D(txt_t->data(), text_bytes.data(), text_bytes.size(), false);
    entry.vis_mask = mask_t->view({(infinilm::runtime::Size)seq_len, 1, 1});
    entry.txt_mask = txt_t->view({(infinilm::runtime::Size)seq_len, 1, 1});
    entry.num_vis = num_vis;
    auto result = cache.emplace(std::move(key), std::move(entry));
    return result.first->second;
}
}  // namespace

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
    auto cu_q = cached_dense_cu(runtime, cu_host);
    auto cu_k = cu_q;
    auto out = infinilm::runtime::Tensor::empty(runtime, {seq_len, num_heads, head_dim}, q->dtype());
    const std::vector<int64_t> window{-1, -1};
    // The packed endpoints are already known on the host; handing them to the
    // provider avoids a per-layer D2H copy plus stream synchronisation.
    std::vector<int64_t> host_lengths;
    host_lengths.reserve(cu_host.size() > 0 ? cu_host.size() - 1 : 0);
    for (size_t i = 1; i < cu_host.size(); ++i) {
        host_lengths.push_back(static_cast<int64_t>(cu_host[i]));
    }
    infini::ops::FlashAttnVarlenFuncConfig varlen_cfg;
    varlen_cfg.set_host_q_lengths(host_lengths);
    varlen_cfg.set_host_kv_lengths(host_lengths);
    // The InfiniOps varlen wrapper expects the PACKED TOTAL here, not the
    // per-sequence maximum (verified against a float32 host reference).
    infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        varlen_cfg, q_c, k_c, v_c, cu_q, cu_k,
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


infinilm::runtime::Tensor VideoNSAAttention::forward(const infinilm::runtime::Tensor &positions,
                                                     const infinilm::runtime::Tensor &hidden_states,
                                                     global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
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
    const bool can_use_static_scattered_nsa = ::infinilm::backends::AttentionBackend::STATIC_ATTN == attention_backend_;
    if (!can_use_static_scattered_nsa && !can_use_fast_prefill && !can_use_paged_decode_nsa) {
        return infinilm::layers::attention::Attention::forward(positions, hidden_states, forward_context);
    }

    (void)can_use_fast_prefill;  // paged prefill is handled with mrope below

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
        // rotary_dim. Prefer the fused RopeWithSinCosCache path: it rotates Q and
        // K in one launch, consumes strided QKV slices directly, and writes
        // contiguous Q/K for the attention/cache consumers. The primitive
        // RotaryEmbedding path remains available via VIDEONSA_ROPE_FUSED=0.
        const char *rope_fused_env = std::getenv("VIDEONSA_ROPE_FUSED");
        const bool rope_fused = rope_fused_env == nullptr
                                || std::string(rope_fused_env) != "0";
        auto pos1 = positions;
        if (positions->ndim() == 2 && positions->size(0) == 3) {
            pos1 = positions->narrow({{0, 0, 1}})->squeeze(0);
        } else if (positions->ndim() == 3 && positions->size(0) == 3 && positions->size(1) == 1) {
            pos1 = positions->narrow({{0, 0, 1}})->squeeze(0)->squeeze(0);
        }
        pos1 = pos1->contiguous(runtime);
        bool used_fused = false;
        if (rope_fused) {
            auto mrope_cache_views = packed_mrope_views(
                rope_cos_sin_.value(), mrope_rotary_dim_ / 2);
            auto qk_rope = apply_mrope(runtime, q_reshaped, k_reshaped, pos1,
                                       mrope_cache_views.first,
                                       mrope_cache_views.second,
                                       head_dim_, mrope_rotary_dim_,
                                       mrope_section_, mrope_interleaved_);
            q_reshaped = qk_rope.first;
            k_reshaped = qk_rope.second;
            used_fused = true;
        }
        if (!used_fused) {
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
        }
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
    // Official VideoNSA prefill is mixed: vision rows use three-branch NSA,
    // text rows use dense attention. Every vision prefill request uses NSA.
    const bool prefill_nsa = !is_decode && has_visual_ranges;
    // The ACLNN prefill path is self-contained (it consumes q/k/v directly).
    const bool aclnn_prefill = prefill_nsa;
    const bool need_masks = !is_decode && prefill_nsa;
    infinilm::runtime::Tensor vis_mask_b, txt_mask_b;
    if (need_masks) {
        // Vision-only KV cache. Prefill writes the image tokens; decode writes zeros.: real K/V for vision tokens, zeros for text.
        // Prefill writes the image tokens; decode writes zeros (text tokens).
        const auto vis_dt = k_cache_layer->dtype();

        const auto &vis_mask_entry = cached_vis_masks(
            runtime, seq_len, vis_dt,
            (!is_decode && has_visual_ranges) ? &(*mm_metadata.visual_token_ranges) : nullptr);
        const size_t num_vis = vis_mask_entry.num_vis;
        // Normally unreachable: real prompts always include text tokens ->
        // mixed. All-vision only for a pure-image chunk under chunked prefill.
        all_vision_prefill = (!is_decode && num_vis > 0 && num_vis == seq_len);
        vis_mask_b = vis_mask_entry.vis_mask;
        txt_mask_b = vis_mask_entry.txt_mask;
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
                k_cache_for_nsa,
                v_cache_for_nsa,
                attn_metadata.block_tables.value(),
                attn_metadata.total_sequence_lengths.value(),
                static_cast<int64_t>(kNsaBlockSize), /*update_last_only=*/false);
        }
        // The ACLNN NSA prefill path is used up to a configurable length.
        // Requests beyond it must not silently fall back to dense attention.
        const char *aclnn_max_seq_env = std::getenv("VIDEONSA_ACLNN_MAX_SEQ");
        const size_t aclnn_max_seq = aclnn_max_seq_env
            ? static_cast<size_t>(std::strtoull(aclnn_max_seq_env, nullptr, 10))
            : static_cast<size_t>(81920);
        const char *segment_env_early = std::getenv("VIDEONSA_PREFILL_SEGMENT");
        // numel() == 2 is a single request: it still benefits from the batched
        // vision prefill (same math, one call per layer instead of the ACLNN
        // per-request path).
        const bool segment_candidate = segment_env_early != nullptr
                                    && std::string(segment_env_early) == "1"
                                    && attn_metadata.input_offsets.has_value()
                                    && attn_metadata.input_offsets.value()->numel() >= 2;
        if (prefill_nsa && has_visual_ranges && batch_size == 1
            && (seq_len <= aclnn_max_seq || segment_candidate)) {
            // Mixed prefill: NSA(vision q, vision-only cache) +
            // dense(text q).  Text queries have q=0 in the NSA branch and
            // gates sigmoid(0)=0.5, so they also get the official residual.
            // Reuse the decode kernel by treating each token position as its own
            // "sequence" with kv_lens[t]=t+1 (causal) and a replicated block table.
            infinilm::runtime::Tensor gates_sig;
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
                gates = gates->view({1, (infinilm::runtime::Size)seq_len,
                                     total_num_attention_heads_, 3});
                gates = gates->permute({0, 1, 3, 2});
                gates = local_head_gates(gates, 3, total_num_attention_heads_, num_attention_heads_, tp_rank_);
                // mask gates to vision tokens before sigmoid (text -> 0 -> 0.5)
                auto gmask = vis_mask_b->view({1, (infinilm::runtime::Size)seq_len, 1, 1});
                auto gm = infinilm::runtime::Tensor::empty(runtime, gates->shape(), gates->dtype());
                infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Mul::DefaultConfig(runtime.device().type()), gates, gmask, gm);
                auto gs = infinilm::runtime::Tensor::empty(runtime, gm->shape(), gm->dtype());
                infinilm::execution::submit<infini::ops::Sigmoid>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Sigmoid::DefaultConfig(runtime.device().type()), gm, gs);
                gates_sig = gs->view({(infinilm::runtime::Size)seq_len, 3, num_attention_heads_});
            // Optional per-request segmented prefill.  The packed scheduler
            // input concatenates prompts into [1, sum_tokens]; a single causal
            // mask would leak across request boundaries.  Segment on
            // input_offsets (full prefill only) and run dense/ACLNN per request.
            const char *segment_env = std::getenv("VIDEONSA_PREFILL_SEGMENT");
            bool segment_prefill = segment_env != nullptr
                                && std::string(segment_env) == "1"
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
                                kNsaBlockSize, /*window_size=*/256, static_cast<float>(scale),
                                forward_context);
                            auto dense_b = grouped_dense_attention(
                                runtime, q_text, k_reshaped, v_reshaped,
                                num_attention_heads_, num_key_value_heads_, head_dim_, scale,
                                /*causal=*/true, &req_offsets);
                            auto dense_b_text = infinilm::runtime::Tensor::empty(
                                runtime, dense_b->shape(), dense_b->dtype());
                            infinilm::execution::submit<infini::ops::Mul>(
                                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                infini::ops::Mul::DefaultConfig(runtime.device().type()),
                                dense_b, txt_mask_b, dense_b_text);
                            auto vis_uniform_b = [&]() {
                                std::vector<infinilm::runtime::Tensor> parts;
                                parts.reserve(req_offsets.size() > 1 ? req_offsets.size() - 1 : 0);
                                for (size_t pr = 0; pr + 1 < req_offsets.size(); ++pr) {
                                    const size_t ps0 = static_cast<size_t>(req_offsets[pr]);
                                    const size_t ps1 = static_cast<size_t>(req_offsets[pr + 1]);
                                    const size_t plen = ps1 > ps0 ? ps1 - ps0 : 0;
                                    if (plen == 0) continue;
                                    auto pv = v_reshaped->narrow({{0, ps0, plen}});
                                    auto pm = vis_mask_b->narrow({{0, ps0, plen}});
                                    parts.push_back(official_full_uniform_residual(
                                        runtime, pv, pm,
                                        num_attention_heads_, num_key_value_heads_));
                                }
                                if (parts.empty()) {
                                    throw std::runtime_error("empty packed batch residual");
                                }
                                if (parts.size() == 1) {
                                    return parts.front();
                                }
                                return infinilm::execution::cat_alloc(runtime, parts, 0);
                            }();
                            const size_t gqa_group_b = num_attention_heads_ / num_key_value_heads_;
                            auto vis_uniform_b4 = vis_uniform_b->view(
                                {(infinilm::runtime::Size)seq_len,
                                 (infinilm::runtime::Size)num_key_value_heads_, 1,
                                 (infinilm::runtime::Size)head_dim_});
                            auto dense_b_text4 = dense_b_text->view(
                                {(infinilm::runtime::Size)seq_len,
                                 (infinilm::runtime::Size)num_key_value_heads_,
                                 (infinilm::runtime::Size)gqa_group_b,
                                 (infinilm::runtime::Size)head_dim_});
                            auto dense_b_mix4 = infinilm::runtime::Tensor::empty(
                                runtime, dense_b_text4->shape(), dense_b_text4->dtype());
                            infinilm::execution::submit<infini::ops::Add>(
                                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                infini::ops::Add::DefaultConfig(runtime.device().type()),
                                dense_b_text4, vis_uniform_b4, dense_b_mix4);
                            auto dense_b_mix = dense_b_mix4->view(
                                {(infinilm::runtime::Size)seq_len,
                                 (infinilm::runtime::Size)num_attention_heads_,
                                 (infinilm::runtime::Size)head_dim_});
                            auto sum_b = infinilm::runtime::Tensor::empty(
                                runtime, nsa_b->shape(), nsa_b->dtype());
                            infinilm::execution::submit<infini::ops::Add>(
                                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                infini::ops::Add::DefaultConfig(runtime.device().type()),
                                nsa_b, dense_b_mix, sum_b);
                            auto sum3 = sum_b->view(
                                {1, (infinilm::runtime::Size)seq_len,
                                 (infinilm::runtime::Size)(num_attention_heads_ * head_dim_)});
                            return o_proj_->forward(runtime, sum3);
                        } catch (const std::exception &e) {
                            std::fprintf(stderr,
                                         "[VNSA] batched vision prefill failed: %s; per-segment path\n",
                                         e.what());
                        }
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
                                auto vis_seg = vis_mask_b->narrow({{0, s0, len}});
                                infinilm::runtime::Tensor q_vis = infinilm::runtime::Tensor::empty(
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
                                auto dense_seg_text = infinilm::runtime::Tensor::empty(
                                    runtime, dense_seg->shape(), dense_seg->dtype());
                                infinilm::execution::submit<infini::ops::Mul>(
                                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                    infini::ops::Mul::DefaultConfig(runtime.device().type()),
                                    dense_seg, txt_seg, dense_seg_text);
                                auto vis_uniform_seg = official_full_uniform_residual(
                                    runtime, v_seg, vis_seg,
                                    num_attention_heads_, num_key_value_heads_);
                                const size_t gqa_group_seg = num_attention_heads_ / num_key_value_heads_;
                                auto vis_uniform_seg4 = vis_uniform_seg->view(
                                    {len,
                                     (infinilm::runtime::Size)num_key_value_heads_, 1,
                                     (infinilm::runtime::Size)head_dim_});
                                auto dense_seg_text4 = dense_seg_text->view(
                                    {len,
                                     (infinilm::runtime::Size)num_key_value_heads_,
                                     (infinilm::runtime::Size)gqa_group_seg,
                                     (infinilm::runtime::Size)head_dim_});
                                auto dense_seg_mix4 = infinilm::runtime::Tensor::empty(
                                    runtime, dense_seg_text4->shape(), dense_seg_text4->dtype());
                                infinilm::execution::submit<infini::ops::Add>(
                                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                    infini::ops::Add::DefaultConfig(runtime.device().type()),
                                    dense_seg_text4, vis_uniform_seg4, dense_seg_mix4);
                                auto dense_seg_mix = dense_seg_mix4->view(
                                    {len,
                                     (infinilm::runtime::Size)num_attention_heads_,
                                     (infinilm::runtime::Size)head_dim_});
                                seg_out = infinilm::runtime::Tensor::empty(
                                    runtime, dense_seg_mix->shape(), dense_seg_mix->dtype());
                                infinilm::execution::submit<infini::ops::Add>(
                                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                                    infini::ops::Add::DefaultConfig(runtime.device().type()),
                                    nsa_seg, dense_seg_mix, seg_out);
                        } else {
                            seg_out = dense_seg;
                        }
                        attn_output->narrow({{1, s0, len}})->copy_from(
                            runtime, seg_out->view({1, (infinilm::runtime::Size)len,
                                                    (infinilm::runtime::Size)hidden_dim}));
                    }
                    return o_proj_->forward(runtime, attn_output);
                } catch (const std::exception &e) {
                    std::fprintf(stderr,
                                 "[VNSA] segmented prefill failed: %s\n", e.what());
                    throw;
                }
            }
            if (seq_len > aclnn_max_seq) {
                throw std::runtime_error(
                    "VideoNSA vision prefill exceeds supported NSA length");
            }
            infinilm::runtime::Tensor nsa_t;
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

            infinilm::runtime::Tensor sum;
            if (all_vision_prefill) {
                // Official eval dispatch `_pure_nsa_attention`: every query token
                // is vision -> pure NSA, no text/dense branch at all.
                sum = nsa_t;
            } else {
            auto q_text = infinilm::runtime::Tensor::empty(runtime, q_reshaped->shape(), q_reshaped->dtype());
            infinilm::execution::submit<infini::ops::Mul>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Mul::DefaultConfig(runtime.device().type()), q_reshaped, txt_mask_b, q_text);
            auto dense = grouped_dense_attention(
                runtime, q_text, k_reshaped, v_reshaped,
                num_attention_heads_, num_key_value_heads_, head_dim_, scale, /*causal=*/true);
            auto dense_text = infinilm::runtime::Tensor::empty(runtime, dense->shape(), dense->dtype());
            infinilm::execution::submit<infini::ops::Mul>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Mul::DefaultConfig(runtime.device().type()), dense, txt_mask_b, dense_text);
            auto vis_uniform = official_full_uniform_residual(
                runtime, v_reshaped, vis_mask_b, num_attention_heads_, num_key_value_heads_);
            const size_t gqa_group = num_attention_heads_ / num_key_value_heads_;
            auto vis_uniform4 = vis_uniform->view(
                {(infinilm::runtime::Size)seq_len,
                 (infinilm::runtime::Size)num_key_value_heads_, 1,
                 (infinilm::runtime::Size)head_dim_});
            auto dense_text4 = dense_text->view(
                {(infinilm::runtime::Size)seq_len,
                 (infinilm::runtime::Size)num_key_value_heads_,
                 (infinilm::runtime::Size)gqa_group,
                 (infinilm::runtime::Size)head_dim_});
            auto dense_mix4 = infinilm::runtime::Tensor::empty(
                runtime, dense_text4->shape(), dense_text4->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Add::DefaultConfig(runtime.device().type()),
                dense_text4, vis_uniform4, dense_mix4);
            auto dense_mix = dense_mix4->view(
                {(infinilm::runtime::Size)seq_len,
                 (infinilm::runtime::Size)num_attention_heads_,
                 (infinilm::runtime::Size)head_dim_});
            sum = infinilm::runtime::Tensor::empty(runtime, dense_mix->shape(), dense_mix->dtype());
            infinilm::execution::submit<infini::ops::Add>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Add::DefaultConfig(runtime.device().type()), nsa_t, dense_mix, sum);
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


    // Decode through the paged FIA kernel (FlashAttnVarlenFunc with
    // block_table). Requires block_size to be a multiple of 128.
    // Official VideoNSA decode: dense paged attention for text queries.
    if (is_decode) {
        log_decode_branch_once("dense_varlen_paged", seq_len);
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
