// VideoNSA prefill NSA implementation.
//
// Active prefill paths:
//   * Short / all-blocks-selected packed batches:
//       nsa_prefill_vision_batch -> FlashAttnVarlenFunc for the selection and
//       window branches (equivalent to dense causal attention because every
//       block is selected).
//   * Long / per-segment path:
//       nsa_prefill_aclnn -> nsa_prefill_device_official, using the official
//       global-64 head layout and the InfiniOps NsaSelectedAttention operator.
//
// The historical host / per-group dispatch was
// removed; its legacy entry functions are no longer reachable.

#include "../../runtime/runtime.hpp"
#include "../../execution/submit.hpp"
#include "../../execution/tensor_expressions.hpp"
#include "../../global_state/forward_context.hpp"
#include "videonsa_attention.hpp"
#include <base/nsa_selected_attention.h>
#include <base/argsort.h>
#include <base/softmax.h>
#include <base/nan_to_num.h>
#include <infini/ops.h>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>

#if defined(INFINILM_HAVE_ASCEND)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <fstream>
#include <mutex>
#include <atomic>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unordered_map>
#include <optional>
#include <map>
#include <memory>

namespace infinilm::models::videonsa {
namespace {

using infinilm::runtime::DataType;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Tensor;

constexpr int64_t kCompressHeadDim = 192;
std::atomic<bool> g_nsa_batch_logged{false};
std::atomic<bool> g_nsa_global_logged{false};

size_t dtype_size(DataType dtype) {
    switch (dtype) {
    case DataType::kFloat32: return 4;
    case DataType::kFloat16:
    case DataType::kBFloat16: return 2;
    case DataType::kInt32: return 4;
    case DataType::kUInt8: return 1;
    default: throw std::runtime_error("nsa_prefill_aclnn: unsupported dtype size");
    }
}

float read_scalar(const std::uint8_t *p, DataType dtype) {
    if (dtype == DataType::kFloat32) {
        float v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
    std::uint16_t bits;
    std::memcpy(&bits, p, sizeof(bits));
    if (dtype == DataType::kBFloat16) {
        std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
        float v;
        std::memcpy(&v, &widened, sizeof(v));
        return v;
    }
    // IEEE binary16 -> float
    const std::uint32_t sign = (bits >> 15) & 1u;
    const std::uint32_t exp = (bits >> 10) & 0x1fu;
    const std::uint32_t mant = bits & 0x3ffu;
    std::uint32_t fbits = sign << 31;
    if (exp == 0) {
        if (mant != 0) {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
        return sign ? -0.0f : 0.0f;
    }
    if (exp == 0x1f) {
        fbits |= 0x7f800000u | (mant << 13);
    } else {
        fbits |= ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float v;
    std::memcpy(&v, &fbits, sizeof(v));
    return v;
}

void write_scalar(std::uint8_t *p, DataType dtype, float value) {
    if (dtype == DataType::kFloat32) {
        std::memcpy(p, &value, sizeof(value));
        return;
    }
    if (dtype == DataType::kBFloat16) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        bits += 0x8000u; // round-to-nearest-even approximation
        std::uint16_t bf = static_cast<std::uint16_t>(bits >> 16);
        std::memcpy(p, &bf, sizeof(bf));
        return;
    }
    // float -> IEEE binary16 (round to nearest)
    std::uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xffu) - 127 + 15;
    std::uint32_t mant = x & 0x7fffffu;
    std::uint16_t out;
    if (exp <= 0) {
        if (exp < -10) {
            out = static_cast<std::uint16_t>(sign);
        } else {
            mant |= 0x800000u;
            const int shift = 14 - exp;
            std::uint32_t rounded = mant >> shift;
            if ((mant >> (shift - 1)) & 1u) ++rounded;
            out = static_cast<std::uint16_t>(sign | rounded);
        }
    } else if (exp >= 0x1f) {
        out = static_cast<std::uint16_t>(sign | 0x7c00u);
    } else {
        std::uint32_t rounded = mant >> 13;
        if ((mant >> 12) & 1u) ++rounded;
        if (rounded & 0x400u) {
            rounded = 0;
            ++exp;
        }
        out = static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | rounded);
    }
    std::memcpy(p, &out, sizeof(out));
}


Tensor make_device_tensor(Runtime &runtime, const Shape &shape, DataType dtype,
                          const std::vector<std::uint8_t> &host) {
    auto tensor = Tensor::empty(runtime, shape, dtype);
    if (!host.empty()) {
        runtime.memcpyH2D(tensor->data(), host.data(), host.size(), false);
    }
    return tensor;
}


// Persistent ACL resources were moved into the InfiniOps NsaSelectedAttention
// provider; InfiniLM no longer owns ACL streams or operator workspaces.

void fill_zero(Runtime &runtime, const Tensor &tensor) {
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        tensor, static_cast<double>(0.0), tensor);
}



// Official VideoNSA head padding: q 28 -> 64 via cat([q, q, zeros(8)]),
// gates duplicated twice + 8 zeros, two 28-head outputs averaged.
Tensor pad_nsa_query_heads(Runtime &runtime, const Tensor &q, size_t num_heads,
                           size_t /*num_kv_heads*/) {
    const size_t T = q->size(0);
    const size_t D = q->size(2);
    auto zeros = Tensor::empty(runtime, {T, 64 - 2 * num_heads, D}, q->dtype());
    fill_zero(runtime, zeros);
    return infinilm::execution::cat_alloc(runtime, {q, q, zeros}, 1);
}

Tensor average_nsa_paired_heads(Runtime &runtime, const Tensor &x64,
                                size_t num_heads, size_t /*num_kv_heads*/) {
    auto half = Tensor::empty(runtime, {1}, x64->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Fill::DefaultConfig(runtime.device().type()), half, 0.5, half);
    const auto out_shape = x64->shape();
    auto add = Tensor::empty(runtime, {out_shape[0], num_heads, out_shape[2]}, x64->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()),
        x64->narrow({{1, 0, num_heads}}),
        x64->narrow({{1, num_heads, num_heads}}), add);
    auto out = Tensor::empty(runtime, {out_shape[0], num_heads, out_shape[2]}, x64->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(runtime.device().type()), add, half, out);
    return out;
}

struct NsaPrefillMaskHosts {
    std::vector<std::uint8_t> mask_bidir;
    std::vector<std::uint8_t> mask_past;
    std::vector<std::uint8_t> cur01;
};

struct NsaPrefillMaskCacheEntry {
    size_t seq;
    size_t blocks;
    size_t block_size;
    DataType dtype;
    std::shared_ptr<const NsaPrefillMaskHosts> hosts;
};

std::mutex &nsa_mask_cache_mutex() {
    static std::mutex *mutex = new std::mutex();
    return *mutex;
}

std::vector<NsaPrefillMaskCacheEntry> &nsa_mask_cache() {
    static std::vector<NsaPrefillMaskCacheEntry> *cache =
        new std::vector<NsaPrefillMaskCacheEntry>();
    return *cache;
}

// The four block masks depend only on (seq, blocks, block_size, dtype), not
// on the layer or the request contents.  Building them on the host inside
// every layer is a per-token CPU loop (seq * blocks * 4 writes); reuse the
// host bytes instead.  Device tensors are still materialised per call so the
// lifetime stays owned by the Runtime stream that consumes them.
std::shared_ptr<const NsaPrefillMaskHosts> nsa_mask_hosts(
    size_t seq, size_t blocks, size_t block_size, DataType dtype) {
    std::lock_guard<std::mutex> lock(nsa_mask_cache_mutex());
    auto &cache = nsa_mask_cache();
    for (const auto &entry : cache) {
        if (entry.seq == seq && entry.blocks == blocks &&
            entry.block_size == block_size && entry.dtype == dtype) {
            return entry.hosts;
        }
    }
    auto hosts = std::make_shared<NsaPrefillMaskHosts>();
    const size_t es = dtype_size(dtype);
    const size_t elements = seq * blocks;
    hosts->mask_bidir.resize(elements * es);
    hosts->mask_past.resize(elements * es);
    hosts->cur01.resize(elements * es);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t t = 0; t < seq; ++t) {
        const size_t qb = t / block_size;
        for (size_t c = 0; c < blocks; ++c) {
            const size_t i = t * blocks + c;
            write_scalar(&hosts->mask_bidir[i * es], dtype,
                         c >= qb ? 0.0f : neg_inf);
            write_scalar(&hosts->mask_past[i * es], dtype,
                         c < qb ? 0.0f : neg_inf);
            write_scalar(&hosts->cur01[i * es], dtype,
                         c == qb ? 1.0f : 0.0f);
        }
    }
    if (cache.size() >= 4) cache.erase(cache.begin());
    cache.push_back({seq, blocks, block_size, dtype, hosts});
    return hosts;
}

// Gate combine on device: g0*o_cmp + g1*o_slc + g2*o_swa.
// The host scalar loop is O(seq*heads*head_dim) per layer and was the largest
// ACLNN prefill CPU cost.







// Official NSA block top-k computed on the host from q/k.  The monolithic
// aclnnNsaCompressAttention returns *token* indices for token-level KV, which
// cannot be used as block indices by the selection mask.  This reproduces the
// official `parallel_nsa_topk` importance (probability of past blocks + 1 for
// the current block, summed over the GQA group) and is intended as a
// correctness oracle / bridge until the CANN op returns block indices.


// Official NSA compression branch on the host (correctness oracle).
//   k_cmp/v_cmp = mean-pooled K/V per block (partial block divides by its
//   actual length); scores = q . k_cmp * scale with the official bidirectional
//   compression mask (block b visible iff q <= (b+1)*BS-1), softmax over visible
//   blocks, output = sum p * v_cmp.  Returns [S1, padded_heads, D] on device.




// ---------------------------------------------------------------------------
// Device-side official NSA prefill (compression + block top-k + selection +
// window + gate).  No host round-trips, no dense fallback.
// ---------------------------------------------------------------------------

Tensor mean_pool_blocks_partial(Runtime &runtime, const Tensor &x, size_t seq,
                                 size_t block_size, size_t blocks, size_t heads,
                                 size_t head_dim) {
    const size_t padded_len = blocks * block_size;
    auto padded = Tensor::empty(runtime, {padded_len, heads, head_dim}, x->dtype());
    fill_zero(runtime, padded);
    padded->narrow({{0, 0, seq}})->copy_from(runtime, x);
    auto view = padded->view({blocks, block_size, heads, head_dim});
    auto summed = Tensor::empty(runtime, {blocks, heads, head_dim}, x->dtype());
    infinilm::execution::submit<infini::ops::Sum>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Sum::DefaultConfig(runtime.device().type()), view,
        std::optional<std::vector<int64_t>>{std::vector<int64_t>{1}}, false,
        std::optional<infini::ops::DataType>{}, summed);
    // Official mean_pooling divides each block by min(BT, T - c*BT).
    const size_t es = dtype_size(x->dtype());
    std::vector<std::uint8_t> sh(blocks * es, 0);
    for (size_t c = 0; c < blocks; ++c) {
        const size_t len = std::min(block_size, seq - c * block_size);
        write_scalar(&sh[c * es], x->dtype(),
                     len > 0 ? 1.0f / static_cast<float>(len) : 0.0f);
    }
    auto scale = make_device_tensor(runtime, {blocks, 1, 1}, x->dtype(), sh);
    auto out = Tensor::empty(runtime, {blocks, heads, head_dim}, x->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(runtime.device().type()), summed, scale, out);
    return out;
}
// Causal sliding-window attention via InfiniOps flash (built-in window, no
// custom mask).  q: [T,H,D], k/v: [T,G,D].
Tensor window_attention_device(Runtime &runtime, const Tensor &q, const Tensor &k,
                               const Tensor &v, size_t seq, size_t num_heads,
                               size_t num_kv_heads, size_t head_dim,
                               int64_t window_size, float scale) {
    (void)num_kv_heads;
    auto q_c = q->contiguous(runtime);
    auto k_c = k->contiguous(runtime);
    auto v_c = v->contiguous(runtime);
    auto cu_q = Tensor::empty(runtime, {2}, DataType::kInt32);
    auto cu_k = Tensor::empty(runtime, {2}, DataType::kInt32);
    int32_t hq[2] = {0, static_cast<int32_t>(seq)};
    int32_t hk[2] = {0, static_cast<int32_t>(seq)};
    runtime.memcpyH2D(cu_q->data(), hq, sizeof(hq), false);
    runtime.memcpyH2D(cu_k->data(), hk, sizeof(hk), false);
    auto out = Tensor::empty(runtime, {seq, num_heads, head_dim}, q->dtype());
    const std::vector<int64_t> win{std::max<int64_t>(0, window_size - 1), 0};
    infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Config::Automatic(), q_c, k_c, v_c, cu_q, cu_k,
        std::optional<Tensor>{}, std::optional<Tensor>{},
        static_cast<int64_t>(seq), static_cast<int64_t>(seq), 0.0,
        std::optional<double>{static_cast<double>(scale)}, true, win, 0.0,
        false, false, out, std::optional<Tensor>{}, std::optional<Tensor>{});
    return out;
}



// Official VideoNSA head padding: q 28 -> 64 via cat([q, q, zeros(8)]),
// gates duplicated twice + 8 zeros, two 28-head outputs averaged.
// This is the literal official layout (global pad), not per-KV-group padding.
Tensor nsa_prefill_device_official(
    Runtime &runtime, const Tensor &q, const Tensor &k, const Tensor &v,
    const Tensor &gates, size_t num_heads, size_t num_kv_heads, size_t head_dim,
    int64_t block_size, int64_t select_blocks, int64_t window_size, float scale,
    const std::vector<std::pair<size_t, size_t>> *vision_spans) {
    const size_t T = q->size(0);
    const size_t BS = static_cast<size_t>(block_size);
    const size_t blocks = (T + BS - 1) / BS;
    const size_t sel = std::min<size_t>(static_cast<size_t>(select_blocks),
                                        std::min<size_t>(32, blocks));
    const size_t kD = 192;
    const size_t pad_heads = 64;
    const size_t pad_group = 16;  // 64 / 4
    const auto dev = runtime.device().type();
    auto q192 = Tensor::empty(runtime, {T, num_heads, kD}, q->dtype());
    fill_zero(runtime, q192);
    q192->narrow({{2, 0, head_dim}})->copy_from(runtime, q);
    auto q64 = pad_nsa_query_heads(runtime, q192, num_heads, num_kv_heads);

    auto k192 = Tensor::empty(runtime, {T, num_kv_heads, kD}, k->dtype());
    fill_zero(runtime, k192);
    k192->narrow({{2, 0, head_dim}})->copy_from(runtime, k);

    auto k_cmp = mean_pool_blocks_partial(runtime, k192, T, BS, blocks,
                                          num_kv_heads, kD);
    auto v_cmp = mean_pool_blocks_partial(runtime, v, T, BS, blocks,
                                          num_kv_heads, head_dim);

    auto mask_hosts = nsa_mask_hosts(T, blocks, BS, q->dtype());
    auto mask_bidir_t =
        make_device_tensor(runtime, {T, 1, blocks}, q->dtype(), mask_hosts->mask_bidir);
    auto mask_past_t =
        make_device_tensor(runtime, {T, 1, blocks}, q->dtype(), mask_hosts->mask_past);
    auto cur01_t =
        make_device_tensor(runtime, {T, blocks}, q->dtype(), mask_hosts->cur01);

    // Flat index of the current compressed block for every (t, head) pair.
    // The official top-k formula needs only the score/mass at block t/BS;
    // Take reads those values directly instead of multiplying the full
    // [T, pad_group, blocks] tensors by a one-hot mask and reducing them.
    std::vector<int64_t> cur_idx_host(T * pad_group);
    for (size_t t = 0; t < T; ++t) {
        const size_t qb = t / BS;
        for (size_t h = 0; h < pad_group; ++h) {
            cur_idx_host[t * pad_group + h] =
                static_cast<int64_t>((t * pad_group + h) * blocks + qb);
        }
    }
    std::vector<std::uint8_t> cur_idx_bytes(
        cur_idx_host.size() * sizeof(int64_t));
    std::memcpy(cur_idx_bytes.data(), cur_idx_host.data(),
                cur_idx_bytes.size());
    auto cur_idx_t = make_device_tensor(
        runtime, {T * pad_group}, DataType::kInt64, cur_idx_bytes);

    auto scale_t = Tensor::empty(runtime, {1}, q->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Fill::DefaultConfig(dev), scale_t,
        static_cast<double>(scale), scale_t);

    std::vector<Tensor> o_cmp_groups;
    std::vector<Tensor> imp_groups;
    for (size_t g = 0; g < num_kv_heads; ++g) {
        auto qg = q64->narrow({{1, g * pad_group, pad_group}})
                      ->contiguous(runtime)->view({T * pad_group, kD});
        auto kg = k_cmp->narrow({{1, g, 1}})->contiguous(runtime)
                      ->view({blocks, kD})->permute({1, 0})->contiguous(runtime);
        auto scores = Tensor::empty(runtime, {T * pad_group, blocks}, q->dtype());
        infinilm::execution::submit<infini::ops::Matmul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Matmul::DefaultConfig(dev), qg, kg, scores);
        auto s3 = scores->view({T, pad_group, blocks});
        auto scaled = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Mul::DefaultConfig(dev), s3, scale_t, scaled);
        auto masked = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(dev), scaled, mask_bidir_t, masked);
        auto p_cmp = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Softmax::DefaultConfig(dev), masked, -1, std::optional<infini::ops::DataType>{}, p_cmp);
        auto vg = v_cmp->narrow({{1, g, 1}})->contiguous(runtime)
                      ->view({blocks, head_dim});
        auto p2 = p_cmp->view({T * pad_group, blocks});
        auto og = Tensor::empty(runtime, {T * pad_group, head_dim}, q->dtype());
        infinilm::execution::submit<infini::ops::Matmul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Matmul::DefaultConfig(dev), p2, vg, og);
        o_cmp_groups.push_back(og->view({T, pad_group, head_dim}));

        // Official parallel_nsa_topk: past block weights are
        // exp(raw_score - lse_of_bidirectional_compression), current block is
        // 1, future blocks are 0, summed over the G query heads of this KV head.
        // Recover exp(raw - lse) as exp(raw - s_current) * p_current to avoid
        // materialising an extra LSE reduce; p_current is the softmax mass of
        // the current (always-visible) compressed block.
        auto s_flat = scaled->view({T * pad_group * blocks});
        auto p_flat = p_cmp->view({T * pad_group * blocks});
        auto s_cur_flat = Tensor::empty(runtime, {T * pad_group}, q->dtype());
        auto p_cur_flat = Tensor::empty(runtime, {T * pad_group}, q->dtype());
        infinilm::execution::submit<infini::ops::Take>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Take::DefaultConfig(dev), s_flat, cur_idx_t, s_cur_flat);
        infinilm::execution::submit<infini::ops::Take>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Take::DefaultConfig(dev), p_flat, cur_idx_t, p_cur_flat);
        auto s_cur = s_cur_flat->view({T, pad_group, 1});
        auto p_cur = p_cur_flat->view({T, pad_group, 1});

        auto diff = Tensor::empty(runtime, s3->shape(), q->dtype());
        infinilm::execution::submit<infini::ops::Sub>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Sub::DefaultConfig(dev), scaled, s_cur, 1.0, diff);
        auto diff_masked = Tensor::empty(runtime, s3->shape(), q->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(dev), diff, mask_past_t, diff_masked);
        auto rel = Tensor::empty(runtime, s3->shape(), q->dtype());
        infinilm::execution::submit<infini::ops::Exp>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Exp::DefaultConfig(dev), diff_masked, rel);
        auto past_weight = Tensor::empty(runtime, s3->shape(), q->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Mul::DefaultConfig(dev), rel, p_cur, past_weight);
        auto imp_g = Tensor::empty(runtime, {T, blocks}, q->dtype());
        infinilm::execution::submit<infini::ops::Sum>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Sum::DefaultConfig(dev), past_weight,
            std::optional<std::vector<int64_t>>{std::vector<int64_t>{1}},
            false, std::optional<infini::ops::DataType>{}, imp_g);
        auto imp_with_cur = Tensor::empty(runtime, {T, blocks}, q->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(dev), imp_g, cur01_t, imp_with_cur);
        imp_groups.push_back(imp_with_cur);
    }
    auto o_cmp = infinilm::execution::cat_alloc(runtime, o_cmp_groups, 1);
    auto imp = infinilm::execution::cat_alloc(runtime, imp_groups, 1);
    auto imp2 = imp->view({T * num_kv_heads, blocks});
    Tensor topk_idx;
    auto topk_idx64 = Tensor::empty(runtime, {T * num_kv_heads, sel}, DataType::kInt64);
    auto topk_val = Tensor::empty(runtime, {T * num_kv_heads, sel}, q->dtype());
    infinilm::execution::submit<infini::ops::Topk>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Topk::DefaultConfig(dev), imp2, static_cast<int64_t>(sel), 1,
        true, true, topk_val, topk_idx64);
    topk_idx = Tensor::empty(runtime, {T * num_kv_heads, sel}, DataType::kInt32);
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Cast::DefaultConfig(dev), topk_idx64, topk_idx);
    auto topk = topk_idx->view({T, num_kv_heads, sel});  // official-accepted [S1,n2,k]

    // CANN 9.2.1 NsaSelectedAttention hangs when the Q/KV length is an exact
    // multiple of the selected block size.  Append one zero token to Q (and
    // its K/V/topk/output rows) when that happens, so real query rows keep
    // their original causal positions and the extra token is always masked.
    const bool pad_tail = (blocks * BS == T);
    const size_t T_acl = T + (pad_tail ? 1 : 0);
    auto smax = Tensor::empty(runtime, {T_acl, pad_heads, 8}, DataType::kFloat32);
    auto ssum = Tensor::empty(runtime, {T_acl, pad_heads, 8}, DataType::kFloat32);
    auto o_slc = Tensor::empty(runtime, {T_acl, pad_heads, head_dim}, v->dtype());
    // Pad K/V to a multiple of block_size so the ACLNN selection kernel does
    // not read past T when the last (partial) block is selected.
    const size_t P = pad_tail ? T_acl : blocks * BS;
    Tensor k192_acl_src = k192, v_acl_src = v;
    Tensor q64_acl_src = q64, topk_acl_src = topk;
    if (P != T) {
        auto kp = Tensor::empty(runtime, {P, num_kv_heads, kD}, k192->dtype());
        fill_zero(runtime, kp);
        kp->narrow({{0, 0, T}})->copy_from(runtime, k192);
        auto vp = Tensor::empty(runtime, {P, num_kv_heads, head_dim}, v->dtype());
        fill_zero(runtime, vp);
        vp->narrow({{0, 0, T}})->copy_from(runtime, v);
        k192_acl_src = std::move(kp);
        v_acl_src = std::move(vp);
    }
    if (T_acl != T) {
        auto qp = Tensor::empty(runtime, {T_acl, pad_heads, kD}, q64->dtype());
        fill_zero(runtime, qp);
        qp->narrow({{0, 0, T}})->copy_from(runtime, q64);
        q64_acl_src = std::move(qp);
        auto tp = Tensor::empty(runtime, {T_acl, num_kv_heads, sel}, DataType::kInt32);
        tp->narrow({{0, 0, T}})->copy_from(runtime, topk);
        tp->narrow({{0, T, 1}})->copy_from(runtime, topk->narrow({{0, 0, 1}}));
        topk_acl_src = std::move(tp);
    }
    // A non-null 2-D attenMask enables the official token-level causal path;
    // the kernel generates mask values internally.  Keep the tiny descriptor
    // instead of materializing a T x T matrix.
    auto atten_mask = Tensor::empty(runtime, {1, 1}, DataType::kUInt8);
    {
        std::uint8_t one = 1;
        runtime.memcpyH2D(atten_mask->data(), &one, sizeof(one), false);
    }
    const int64_t sparse_mode = 2;
    infinilm::execution::submit<infini::ops::NsaSelectedAttention>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Config::Automatic(), o_slc, q64_acl_src, k192_acl_src, v_acl_src,
        topk_acl_src, atten_mask, smax, ssum, static_cast<double>(scale), sparse_mode,
        static_cast<int64_t>(block_size), static_cast<int64_t>(sel));

    // Match the vLLM official path: a fully masked query row can leave
    // NaN/Inf in the selected-attention output.  Sanitize it before the
    // branch gates/output projection.
    auto o_slc_finite = Tensor::empty(runtime, o_slc->shape(), o_slc->dtype());
    infinilm::execution::submit<infini::ops::NanToNum>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::NanToNum::DefaultConfig(runtime.device().type()),
        o_slc, std::optional<double>{0.0}, std::optional<double>{0.0},
        std::optional<double>{0.0}, o_slc_finite);
    o_slc = std::move(o_slc_finite);

    if (T_acl != T) {
        o_slc = o_slc->narrow({{0, 0, T}});
    }
    auto q64w = q64->narrow({{2, 0, head_dim}})->contiguous(runtime);
    auto o_swa = window_attention_device(runtime, q64w, k, v, T, pad_heads,
                                         num_kv_heads, head_dim, window_size, scale);

    // Gates are identical for the two duplicated 28-head halves and zero for
    // the 8 padding heads, so average each branch first and gate the 28 real
    // heads.  This is algebraically identical to gating all 64 heads and
    // averaging afterwards, while avoiding pad_nsa_gates and 64-head work.
    auto cmp28 = average_nsa_paired_heads(runtime, o_cmp, num_heads, num_kv_heads);
    auto slc28 = average_nsa_paired_heads(runtime, o_slc, num_heads, num_kv_heads);
    auto swa28 = average_nsa_paired_heads(runtime, o_swa, num_heads, num_kv_heads);
    auto g0 = gates->narrow({{1, 0, 1}})->view({T, num_heads, 1});
    auto g1 = gates->narrow({{1, 1, 1}})->view({T, num_heads, 1});
    auto g2 = gates->narrow({{1, 2, 1}})->view({T, num_heads, 1});
    auto t0 = Tensor::empty(runtime, {T, num_heads, head_dim}, o_cmp->dtype());
    auto t1 = Tensor::empty(runtime, {T, num_heads, head_dim}, o_slc->dtype());
    auto t2 = Tensor::empty(runtime, {T, num_heads, head_dim}, o_swa->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), cmp28, g0, t0);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), slc28, g1, t1);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), swa28, g2, t2);
    auto s01 = Tensor::empty(runtime, {T, num_heads, head_dim}, o_cmp->dtype());
    auto out = Tensor::empty(runtime, {T, num_heads, head_dim}, o_cmp->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), t0, t1, s01);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), s01, t2, out);
    return out;
}

} // namespace

// Fully host-side official NSA prefill (compression + selection + window +
// gate).  Correctness-first path used to validate/repair the ACLNN branches.

// ---------------------------------------------------------------------------
// Batched all-vision prefill (one call per layer instead of one per segment).
//
// Preconditions checked by the caller:
//   * every request segment in the packed step carries vision tokens
//   * every segment fits the "all blocks selected" regime
//     (blocks <= select_blocks, i.e. the block top-k selects every block)
//   * full prefill (no cached prefix)
//
// With all blocks selected the sparse selection branch is exactly a dense
// causal attention over the segment, and the block top-k is the identity, so
// the per-segment loop can be replaced by one pass over the concatenated
// tokens:
//   * mean pooling      -> a per-block averaging matrix A [C, T]
//   * block masks       -> foreign blocks are -inf, so softmax stays local
//   * selection branch  -> dense causal flash (varlen over segments)
//   * window branch     -> windowed flash (varlen over segments)
// The per-head arithmetic (64-head official padding, 4 KV groups, gate mix)
// is unchanged; only the number of kernel launches changes.
Tensor nsa_prefill_vision_batch(Runtime &runtime, const Tensor &q, const Tensor &k,
                                const Tensor &v, const Tensor &gates,
                                const std::vector<std::int32_t> &seg_lens,
                                size_t num_heads, size_t num_kv_heads, size_t head_dim,
                                int64_t block_size, int64_t window_size, float scale,
                                global_state::ForwardContext &forward_context) {
    const size_t T = q->size(0);
    const size_t S = seg_lens.size();
    const size_t BS = static_cast<size_t>(block_size);
    const size_t pad_heads = 64;  // official global head padding
    const size_t pad_group = 16;  // 64 / 4 KV groups (official layout)
    const auto dev = runtime.device().type();
    const size_t es = dtype_size(q->dtype());
    if (S == 0) {
        throw std::runtime_error("nsa_prefill_vision_batch: empty segment list");
    }
    if (!g_nsa_batch_logged.exchange(true)) {
        std::fprintf(stderr, "[VNSA] nsa_check executed=1 path=official_batch\n");
    }
    std::vector<std::int32_t> offs(S + 1, 0), bases(S + 1, 0);
    size_t max_seg = 0;
    for (size_t s = 0; s < S; ++s) {
        if (seg_lens[s] <= 1) {
            throw std::runtime_error("nsa_prefill_vision_batch: degenerate segment");
        }
        offs[s + 1] = offs[s] + seg_lens[s];
        bases[s + 1] = bases[s] + static_cast<std::int32_t>(
            (static_cast<size_t>(seg_lens[s]) + BS - 1) / BS);
        max_seg = std::max(max_seg, static_cast<size_t>(seg_lens[s]));
    }
    if (static_cast<size_t>(offs[S]) != T) {
        throw std::runtime_error("nsa_prefill_vision_batch: segment lengths do not cover T");
    }
    (void)max_seg;
    const size_t C = static_cast<size_t>(bases[S]);

    // Per-shape cache: A and the compression mask only depend on the segment
    // geometry, which is constant across layers within a prefill step.  The
    // cache lives on ForwardContext, not in process-global state.
    auto &batch_cache = forward_context.videonsa_batch_cache;
    if (batch_cache.lens != seg_lens || batch_cache.T != T || !batch_cache.avg) {
        std::vector<std::uint8_t> av(static_cast<size_t>(C) * T * es, 0);
        std::vector<std::uint8_t> mv(static_cast<size_t>(T) * C * es, 0);
        const float neg_inf = -std::numeric_limits<float>::infinity();
        // Compression mask: visible only for the token's own segment and
        // for blocks >= the token's own block (official bidirectional mask).
        for (size_t i = 0; i < T * C; ++i) {
            write_scalar(&mv[i * es], q->dtype(), neg_inf);
        }
        for (size_t s = 0; s < S; ++s) {
            const size_t o = static_cast<size_t>(offs[s]);
            const size_t L = static_cast<size_t>(seg_lens[s]);
            const size_t Bs = (L + BS - 1) / BS;
            for (size_t cb = 0; cb < Bs; ++cb) {
                const size_t lo = o + cb * BS;
                const size_t hi = std::min(o + L, lo + BS);
                const size_t len = hi - lo;
                if (len == 0) continue;
                const size_t c = static_cast<size_t>(bases[s]) + cb;
                const float inv = 1.0f / static_cast<float>(len);
                for (size_t t = lo; t < hi; ++t) {
                    write_scalar(&av[(c * T + t) * es], q->dtype(), inv);
                }
            }
            for (size_t t = o; t < o + L; ++t) {
                const size_t qb = (t - o) / BS;
                for (size_t cb = qb; cb < Bs; ++cb) {
                    const size_t c = static_cast<size_t>(bases[s]) + cb;
                    write_scalar(&mv[(t * C + c) * es], q->dtype(), 0.0f);
                }
            }
        }
        batch_cache.avg = make_device_tensor(runtime, {C, T}, q->dtype(), av);
        batch_cache.mask = make_device_tensor(runtime, {T, 1, C}, q->dtype(), mv);
        batch_cache.lens = seg_lens;
        batch_cache.T = T;
        batch_cache.C = C;
    }
    const Tensor avg = batch_cache.avg.value();
    const Tensor mask = batch_cache.mask.value();

    // q/k are used at their native head_dim: the 192-wide padding only exists
    // for the ACLNN descriptors and its extra columns are all zero, so the
    // compression scores are identical either way.
    auto q64 = pad_nsa_query_heads(runtime, q, num_heads, num_kv_heads);

    auto k2 = k->contiguous(runtime)->view({T, num_kv_heads * head_dim});
    auto v2 = v->contiguous(runtime)->view({T, num_kv_heads * head_dim});
    auto k_cmp = Tensor::empty(runtime, {C, num_kv_heads * head_dim}, q->dtype());
    auto v_cmp = Tensor::empty(runtime, {C, num_kv_heads * head_dim}, q->dtype());
    infinilm::execution::submit<infini::ops::Matmul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Matmul::DefaultConfig(dev), avg, k2, k_cmp);
    infinilm::execution::submit<infini::ops::Matmul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Matmul::DefaultConfig(dev), avg, v2, v_cmp);

    auto k_cmp3 = k_cmp->view({C, num_kv_heads, head_dim});
    auto v_cmp3 = v_cmp->view({C, num_kv_heads, head_dim});

    auto scale_t = Tensor::empty(runtime, {1}, q->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Fill::DefaultConfig(dev), scale_t,
        static_cast<double>(scale), scale_t);

    std::vector<Tensor> o_cmp_groups;
    o_cmp_groups.reserve(num_kv_heads);
    for (size_t g = 0; g < num_kv_heads; ++g) {
        auto qg = q64->narrow({{1, g * pad_group, pad_group}})
                      ->contiguous(runtime)->view({T * pad_group, head_dim});
        auto kg = k_cmp3->narrow({{1, g, 1}})->contiguous(runtime)
                      ->view({C, head_dim})->permute({1, 0})->contiguous(runtime);
        auto scores = Tensor::empty(runtime, {T * pad_group, C}, q->dtype());
        infinilm::execution::submit<infini::ops::Matmul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Matmul::DefaultConfig(dev), qg, kg, scores);
        auto s3 = scores->view({T, pad_group, C});
        auto scaled = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Mul::DefaultConfig(dev), s3, scale_t, scaled);
        auto masked = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(dev), scaled, mask, masked);
        auto p_cmp = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Softmax::DefaultConfig(dev), masked, -1, std::optional<infini::ops::DataType>{}, p_cmp);
        auto vg = v_cmp3->narrow({{1, g, 1}})->contiguous(runtime)
                      ->view({C, head_dim});
        auto og = Tensor::empty(runtime, {T * pad_group, head_dim}, q->dtype());
        infinilm::execution::submit<infini::ops::Matmul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Matmul::DefaultConfig(dev),
            p_cmp->view({T * pad_group, C}), vg, og);
        o_cmp_groups.push_back(og->view({T, pad_group, head_dim}));
    }
    auto o_cmp = infinilm::execution::cat_alloc(runtime, o_cmp_groups, 1);  // [T,64,D]

    // Selection and window branches run on the 64-head official layout: the
    // ACLNN kernels map q head h to KV head h/(64/4) = h/16, so the padding is
    // part of the operator semantics, not a layout detail.
    // NOTE: the InfiniOps varlen wrapper wants the PACKED TOTAL in
    // max_seqlen_q/k (not the per-sequence maximum); per-sequence maxima make
    // the kernel read the wrong causal offsets.
    auto cu_q = Tensor::empty(runtime, {S + 1}, DataType::kInt32);
    auto cu_k = Tensor::empty(runtime, {S + 1}, DataType::kInt32);
    runtime.memcpyH2D(cu_q->data(), offs.data(), offs.size() * sizeof(std::int32_t), false);
    runtime.memcpyH2D(cu_k->data(), offs.data(), offs.size() * sizeof(std::int32_t), false);
    const auto q64_c = q64->contiguous(runtime);
    const auto k_c = k->contiguous(runtime);
    const auto v_c = v->contiguous(runtime);
    auto o_slc64 = Tensor::empty(runtime, {T, pad_heads, head_dim}, q->dtype());
    std::vector<int64_t> host_lengths;
    host_lengths.reserve(S);
    for (size_t s = 0; s < S; ++s) {
        host_lengths.push_back(static_cast<int64_t>(offs[s + 1]));
    }
    infini::ops::FlashAttnVarlenFuncConfig varlen_cfg;
    varlen_cfg.set_host_q_lengths(host_lengths);
    varlen_cfg.set_host_kv_lengths(host_lengths);
    {
        const std::vector<int64_t> full{-1, -1};
        infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            varlen_cfg, q64_c, k_c, v_c, cu_q, cu_k,
            std::optional<Tensor>{}, std::optional<Tensor>{},
            static_cast<int64_t>(T), static_cast<int64_t>(T), 0.0,
            std::optional<double>{static_cast<double>(scale)}, true, full, 0.0,
            false, false, o_slc64, std::optional<Tensor>{}, std::optional<Tensor>{});
    }
    auto o_swa64 = Tensor::empty(runtime, {T, pad_heads, head_dim}, q->dtype());
    {
        const std::vector<int64_t> win{std::max<int64_t>(0, window_size - 1), 0};
        infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            varlen_cfg, q64_c, k_c, v_c, cu_q, cu_k,
            std::optional<Tensor>{}, std::optional<Tensor>{},
            static_cast<int64_t>(T), static_cast<int64_t>(T), 0.0,
            std::optional<double>{static_cast<double>(scale)}, true, win, 0.0,
            false, false, o_swa64, std::optional<Tensor>{}, std::optional<Tensor>{});
    }

    // Official head pairing: average the two copies of every real head (per
    // KV group in accuracy-fix mode, global otherwise).
    auto c28 = average_nsa_paired_heads(runtime, o_cmp, num_heads, num_kv_heads);
    auto o_slc = average_nsa_paired_heads(runtime, o_slc64, num_heads, num_kv_heads);
    auto o_swa = average_nsa_paired_heads(runtime, o_swa64, num_heads, num_kv_heads);
    auto g0 = gates->narrow({{1, 0, 1}})->view({T, num_heads, 1});
    auto g1 = gates->narrow({{1, 1, 1}})->view({T, num_heads, 1});
    auto g2 = gates->narrow({{1, 2, 1}})->view({T, num_heads, 1});
    auto t0 = Tensor::empty(runtime, {T, num_heads, head_dim}, q->dtype());
    auto t1 = Tensor::empty(runtime, {T, num_heads, head_dim}, q->dtype());
    auto t2 = Tensor::empty(runtime, {T, num_heads, head_dim}, q->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), c28, g0, t0);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), o_slc, g1, t1);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), o_swa, g2, t2);
    auto s01 = Tensor::empty(runtime, {T, num_heads, head_dim}, q->dtype());
    auto out = Tensor::empty(runtime, {T, num_heads, head_dim}, q->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), t0, t1, s01);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), s01, t2, out);
    return out;
}

Tensor nsa_prefill_aclnn(
    Runtime &runtime, const Tensor &q, const Tensor &k, const Tensor &v,
    const Tensor &gates, size_t num_heads, size_t num_kv_heads, size_t head_dim,
    int64_t block_size, int64_t select_blocks, int64_t window_size, float scale,
    const std::vector<std::pair<size_t, size_t>> *vision_spans) {
    // Single NSA implementation: the official device path (global-64).
    // host / per-group device / default-fused dispatch is intentionally dropped.
    if (!g_nsa_global_logged.exchange(true)) {
        std::fprintf(stderr, "[VNSA] nsa_check executed=1 path=official_global64\n");
    }
    auto dev_out = nsa_prefill_device_official(
        runtime, q, k, v, gates, num_heads, num_kv_heads, head_dim, block_size,
        select_blocks, window_size, scale, vision_spans);
    return dev_out;
}

} // namespace infinilm::models::videonsa


#else

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::videonsa {

infinilm::runtime::Tensor nsa_prefill_aclnn(
    infinilm::runtime::Runtime &, const infinilm::runtime::Tensor &,
    const infinilm::runtime::Tensor &, const infinilm::runtime::Tensor &,
    const infinilm::runtime::Tensor &, size_t, size_t, size_t, int64_t,
    int64_t, int64_t, float,
    const std::vector<std::pair<size_t, size_t>> *) {
    throw std::runtime_error("VideoNSA ACLNN requires an Ascend build");
}

infinilm::runtime::Tensor nsa_prefill_vision_batch(
    infinilm::runtime::Runtime &, const infinilm::runtime::Tensor &,
    const infinilm::runtime::Tensor &, const infinilm::runtime::Tensor &,
    const infinilm::runtime::Tensor &, const std::vector<std::int32_t> &,
    size_t, size_t, size_t, int64_t, int64_t, float,
    global_state::ForwardContext &) {
    throw std::runtime_error("VideoNSA ACLNN requires an Ascend build");
}

}  // namespace infinilm::models::videonsa

#endif
