// VideoNSA prefill NSA paths / environment matrix
// ================================================
// Default (no env): aclnnNsaCompressAttention (compression+topk) +
//   aclnnFlashAttentionScore (selection/window, 128-row query chunks).
//   Known limitation: this CANN op returns *token* top-k indices and its
//   compression does not exactly match the official reference; use the host
//   path below for correctness.
// VIDEONSA_PREFILL_IMPL=device  device-side official NSA: compression +
//   block top-k + NsaSelectedAttention + flash window + gate.  Target
//   unified path (precision + performance + full NSA, no dense fallback).
// VIDEONSA_PREFILL_IMPL=host     host oracle (correctness reference, slow).
// VIDEONSA_PREFILL_STRICT=1      fail loudly instead of dense fallback.
// VIDEONSA_ACLNN_HOST_ALL=1      alias for the host oracle.
// VIDEONSA_ACLNN_HOST_TOPK=1  host official block top-k + ACLNN flash.
// A/B / diagnostics:
//   VIDEONSA_ACLNN_SEL=<n>              override selectBlockCount
//   VIDEONSA_ACLNN_TOPK_N2S1=1          reproduce the 561103 descriptor bug
//   VIDEONSA_ACLNN_TOPK_S1_READ=1       s1-major topk read
//   VIDEONSA_ACLNN_CMP_TRANSPOSE=1      o_cmp n2-major transpose (worse)
//   VIDEONSA_ACLNN_MASK_MODE=0/1/2      official/builtin/causal compression mask
//   VIDEONSA_ACLNN_TOPK_MASK_INVALID=1  old topkMask invalid=1 behaviour
//   VIDEONSA_ACLNN_PRECOMPRESS=1        EXPERIMENTAL, returns 561103
//   VIDEONSA_ACLNN_DBG=1, _WS_LOG=1, _DUMP_DIR=<dir>, VIDEONSA_LAYER0_DUMP_DIR=<dir>
// Official VideoNSA prefill NSA via CANN aclnn operators.
//
// This is a correctness-first reconstruction of the implementation described
// in 适配记录.md §29 / 方案-1208 §2.  It runs one request (batch=1) and uses:
//   * aclnnNsaCompressAttention: compressed attention + top-k block indices
//   * aclnnFlashAttentionScore : selected-block attention and sliding window
// The gate combination and the text dense branch stay in the model file.

#include "../../runtime/runtime.hpp"
#include "../../execution/submit.hpp"
#include "../../execution/tensor_expressions.hpp"
#include <infini/ops.h>

#if defined(INFINILM_HAVE_ASCEND)
#include <acl/acl.h>
#include <aclnnop/aclnn_flash_attention_score.h>
#include <aclnnop/aclnn_nsa_compress_attention.h>
#include <aclnnop/aclnn_nsa_selected_attention.h>

#include <algorithm>
#include <chrono>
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
constexpr int64_t kPadGroup = 8;
std::atomic<bool> g_aclnn_disabled{false};
std::atomic<bool> g_aclnn_budget_exhausted{false};
std::atomic<std::uint64_t> g_aclnn_calls{0};
std::atomic<bool> g_nsa_executed_logged{false};

aclDataType to_acl_dtype(DataType dtype) {
    switch (dtype) {
    case DataType::kFloat32: return ACL_FLOAT;
    case DataType::kFloat16: return ACL_FLOAT16;
    case DataType::kBFloat16: return ACL_BF16;
    case DataType::kInt32: return ACL_INT32;
    case DataType::kUInt8: return ACL_UINT8;
    default: throw std::runtime_error("nsa_prefill_aclnn: unsupported dtype");
    }
}

struct AclTensor {
    aclTensor *value = nullptr;
    AclTensor() = default;
    AclTensor(const AclTensor &) = delete;
    AclTensor &operator=(const AclTensor &) = delete;
    AclTensor(AclTensor &&other) noexcept : value(other.value) { other.value = nullptr; }
    AclTensor &operator=(AclTensor &&other) noexcept {
        if (this != &other) {
            if (value != nullptr) aclDestroyTensor(value);
            value = other.value;
            other.value = nullptr;
        }
        return *this;
    }
    ~AclTensor() {
        if (value != nullptr) {
            aclDestroyTensor(value);
        }
    }
};

AclTensor make_acl_tensor(const Tensor &tensor) {
    const auto &shape = tensor->shape();
    const auto &strides = tensor->strides();
    std::vector<int64_t> acl_shape(shape.begin(), shape.end());
    std::vector<int64_t> acl_strides(strides.begin(), strides.end());
    AclTensor out;
    out.value = aclCreateTensor(acl_shape.data(), acl_shape.size(), to_acl_dtype(tensor->dtype()),
                                acl_strides.data(), 0, ACL_FORMAT_ND, acl_shape.data(),
                                acl_shape.size(), const_cast<void *>(static_cast<const void *>(tensor->data())));
    if (out.value == nullptr) {
        throw std::runtime_error("nsa_prefill_aclnn: aclCreateTensor failed");
    }
    return out;
}

void check_aclnn(int status, const char *what) {
    if (status != 0) {
        throw std::runtime_error(std::string("nsa_prefill_aclnn: ") + what
                                 + " failed with " + std::to_string(status));
    }
}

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

bool env_flag(const char *name) {
    const char *value = std::getenv(name);
    return value != nullptr && std::string(value) != "0";
}

// Debug dump (env VIDEONSA_ACLNN_DUMP_DIR): write row-major float32 so the
// branches can be compared with the CPU reference outside the runtime.
void dump_tensor_f32(Runtime &runtime, const Tensor &tensor, const std::string &dir,
                     const char *name) {
    std::vector<std::uint8_t> host(tensor->nbytes());
    runtime.memcpyD2H(host.data(), tensor->data(), host.size());
    const size_t es = dtype_size(tensor->dtype());
    const size_t count = tensor->numel();
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = read_scalar(&host[i * es], tensor->dtype());
    }
    std::FILE *fp = std::fopen((dir + "/" + name + ".f32").c_str(), "wb");
    if (fp == nullptr) return;
    std::fwrite(values.data(), sizeof(float), values.size(), fp);
    std::fclose(fp);
}

void dump_i32(const std::string &dir, const char *name,
              const std::vector<std::int32_t> &values) {
    std::FILE *fp = std::fopen((dir + "/" + name + ".i32").c_str(), "wb");
    if (fp == nullptr) return;
    std::fwrite(values.data(), sizeof(std::int32_t), values.size(), fp);
    std::fclose(fp);
}

void dump_u8(const std::string &dir, const char *name,
             const std::vector<std::uint8_t> &values) {
    std::FILE *fp = std::fopen((dir + "/" + name + ".u8").c_str(), "wb");
    if (fp == nullptr) return;
    std::fwrite(values.data(), sizeof(std::uint8_t), values.size(), fp);
    std::fclose(fp);
}

Tensor make_device_tensor(Runtime &runtime, const Shape &shape, DataType dtype,
                          const std::vector<std::uint8_t> &host) {
    auto tensor = Tensor::empty(runtime, shape, dtype);
    if (!host.empty()) {
        runtime.memcpyH2D(tensor->data(), host.data(), host.size(), false);
    }
    return tensor;
}

bool use_device_gate() {
    const char *env = std::getenv("VIDEONSA_ACLNN_DEVICE_GATE");
    return env == nullptr || std::string(env) != "0";
}

// Persistent ACL resources.  The ACLNN operators are serialized by
// `aclnn_mutex`; a single stream per (device, context) and one workspace per
// (device, size) avoids creating/destroying a stream and allocating a
// workspace on every layer.  They are intentionally never destroyed: the
// process-lifetime cache is small compared with the per-step savings.
struct AclnResources {
    std::map<std::pair<int, void *>, aclrtStream> streams;
    std::map<std::pair<int, size_t>, Tensor> workspaces;
};

AclnResources &acln_resources() {
    // Intentionally leaked: avoids static-destruction-order issues with the
    // runtime-owned tensors and ACL streams at process exit.
    static AclnResources *resources = new AclnResources();
    return *resources;
}

aclrtStream get_acl_stream(Runtime &runtime) {
    int device = runtime.device().index();
    if (device < 0) device = 0;
    aclrtContext context = nullptr;
    aclrtGetCurrentContext(&context);
    const auto key = std::make_pair(device, static_cast<void *>(context));
    auto &resources = acln_resources();
    auto it = resources.streams.find(key);
    if (it != resources.streams.end()) return it->second;
    aclrtStream stream = nullptr;
    check_aclnn(static_cast<int>(aclrtCreateStream(&stream)), "aclrtCreateStream");
    resources.streams.emplace(key, stream);
    return stream;
}

Tensor get_workspace(Runtime &runtime, uint64_t bytes) {
    if (bytes == 0) return Tensor();
    int device = runtime.device().index();
    if (device < 0) device = 0;
    const auto key = std::make_pair(device, static_cast<size_t>(bytes));
    auto &resources = acln_resources();
    auto it = resources.workspaces.find(key);
    if (it != resources.workspaces.end()) return it->second;
    auto tensor = Tensor::empty(runtime, {static_cast<size_t>(bytes)}, DataType::kUInt8);
    resources.workspaces.emplace(key, tensor);
    return tensor;
}

void fill_zero(Runtime &runtime, const Tensor &tensor) {
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        tensor, static_cast<double>(0.0), tensor);
}

Tensor make_zeros(Runtime &runtime, const Shape &shape, DataType dtype) {
    auto tensor = Tensor::empty(runtime, shape, dtype);
    fill_zero(runtime, tensor);
    return tensor;
}

struct NsaPrefillMaskHosts {
    std::vector<std::uint8_t> mask_bidir;
    std::vector<std::uint8_t> mask_past;
    std::vector<std::uint8_t> past01;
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
    hosts->past01.resize(elements * es);
    hosts->cur01.resize(elements * es);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t t = 0; t < seq; ++t) {
        const size_t qb = t / block_size;
        const size_t nc = (t + 1) / block_size;
        for (size_t c = 0; c < blocks; ++c) {
            const size_t i = t * blocks + c;
            write_scalar(&hosts->mask_bidir[i * es], dtype,
                         c >= qb ? 0.0f : neg_inf);
            write_scalar(&hosts->mask_past[i * es], dtype,
                         (nc == 0 || c < nc) ? 0.0f : neg_inf);
            write_scalar(&hosts->past01[i * es], dtype,
                         c < qb ? 1.0f : 0.0f);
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
Tensor gate_combine_device(Runtime &runtime, const Tensor &o_cmp, const Tensor &o_slc,
                           const Tensor &o_swa, const Tensor &gates, size_t seq,
                           size_t num_heads, size_t num_kv_heads, size_t group,
                           size_t head_dim) {
    auto cmp_slice = Tensor::empty(runtime, {seq, num_heads, head_dim}, o_cmp->dtype());
    for (size_t g = 0; g < num_kv_heads; ++g) {
        cmp_slice->narrow({{1, g * group, group}})
            ->copy_from(runtime, o_cmp->narrow({{1, g * kPadGroup, group}}));
    }
    auto g0 = gates->narrow({{1, 0, 1}})->contiguous(runtime)->view({seq, num_heads, 1});
    auto g1 = gates->narrow({{1, 1, 1}})->contiguous(runtime)->view({seq, num_heads, 1});
    auto g2 = gates->narrow({{1, 2, 1}})->contiguous(runtime)->view({seq, num_heads, 1});
    const auto dev = runtime.device().type();
    auto t0 = Tensor::empty(runtime, {seq, num_heads, head_dim}, o_cmp->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), cmp_slice, g0, t0);
    auto t1 = Tensor::empty(runtime, {seq, num_heads, head_dim}, o_slc->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), o_slc, g1, t1);
    auto t2 = Tensor::empty(runtime, {seq, num_heads, head_dim}, o_swa->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), o_swa, g2, t2);
    auto sum = Tensor::empty(runtime, {seq, num_heads, head_dim}, o_cmp->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), t0, t1, sum);
    auto out = Tensor::empty(runtime, {seq, num_heads, head_dim}, o_cmp->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), sum, t2, out);
    return out;
}

bool use_device_repack() {
    const char *env = std::getenv("VIDEONSA_ACLNN_DEVICE_REPACK");
    return env != nullptr && std::string(env) == "1";
}

void fill_group_inputs_device(Runtime &runtime, const Tensor &q4, const Tensor &k4,
                              const Tensor &v4, size_t g, size_t group, size_t sel_group,
                              const Tensor &qg, const Tensor &kg, const Tensor &vg) {
    for (size_t j = 0; j < group; ++j) {
        qg->narrow({{2, j, 1}})->copy_from(runtime, q4->narrow({{2, g * group + j, 1}}));
    }
    for (size_t j = 0; j < sel_group; ++j) {
        kg->narrow({{2, j, 1}})->copy_from(runtime, k4->narrow({{2, g, 1}}));
        vg->narrow({{2, j, 1}})->copy_from(runtime, v4->narrow({{2, g, 1}}));
    }
}

void copy_group_output_device(Runtime &runtime, const Tensor &out, const Tensor &dst4,
                              size_t g, size_t group) {
    for (size_t j = 0; j < group; ++j) {
        dst4->narrow({{2, g * group + j, 1}})->copy_from(runtime, out->narrow({{2, j, 1}}));
    }
}

struct NsaInputs {
    Tensor q_pad;   // [T, G*8, 192]
    Tensor k_pad;   // [T, G,   192]
    Tensor v;       // [T, G,   D]
    std::vector<std::uint8_t> q_pad_host;
    std::vector<std::uint8_t> k_pad_host;
};

NsaInputs build_padded_inputs(Runtime &runtime, const Tensor &q, const Tensor &k, const Tensor &v,
                              size_t num_heads, size_t num_kv_heads, size_t head_dim,
                              bool device_path) {
    const size_t seq = q->size(0);
    const size_t group = num_heads / num_kv_heads;
    if (group != 7) {
        throw std::runtime_error("nsa_prefill_aclnn: expected 7 query heads per KV head");
    }
    const size_t padded_heads = num_kv_heads * kPadGroup;
    const size_t es = dtype_size(q->dtype());

    NsaInputs out;
    out.v = v;
    if (device_path) {
        // Build the D1=192 compression inputs on device: zero-fill and copy the
        // real 128-dim q/k rows into each 8-head group.  Avoids the per-layer
        // q/k D2H + host repack + H2D round trip.
        out.q_pad = make_zeros(runtime, {seq, padded_heads, static_cast<size_t>(kCompressHeadDim)}, q->dtype());
        out.k_pad = make_zeros(runtime, {seq, num_kv_heads, static_cast<size_t>(kCompressHeadDim)}, k->dtype());
        for (size_t g = 0; g < num_kv_heads; ++g) {
            out.q_pad->narrow({{1, g * kPadGroup, group}, {2, 0, static_cast<size_t>(head_dim)}})
                ->copy_from(runtime, q->narrow({{1, g * group, group}}));
            out.k_pad->narrow({{1, g, 1}, {2, 0, static_cast<size_t>(head_dim)}})
                ->copy_from(runtime, k->narrow({{1, g, 1}}));
        }
        return out;
    }

    std::vector<std::uint8_t> q_host(q->nbytes());
    std::vector<std::uint8_t> k_host(k->nbytes());
    runtime.memcpyD2H(q_host.data(), q->data(), q_host.size());
    runtime.memcpyD2H(k_host.data(), k->data(), k_host.size());

    out.q_pad_host.assign(seq * padded_heads * kCompressHeadDim * es, 0);
    out.k_pad_host.assign(seq * num_kv_heads * kCompressHeadDim * es, 0);
    for (size_t t = 0; t < seq; ++t) {
        for (size_t g = 0; g < num_kv_heads; ++g) {
            for (size_t j = 0; j < group; ++j) {
                const size_t src_head = g * group + j;
                const size_t dst_head = g * kPadGroup + j;
                std::memcpy(&out.q_pad_host[(t * padded_heads + dst_head) * kCompressHeadDim * es],
                            &q_host[(t * num_heads + src_head) * head_dim * es],
                            head_dim * es);
            }
            std::memcpy(&out.k_pad_host[(t * num_kv_heads + g) * kCompressHeadDim * es],
                        &k_host[(t * num_kv_heads + g) * head_dim * es],
                        head_dim * es);
        }
    }
    out.q_pad = make_device_tensor(runtime, {seq, padded_heads, kCompressHeadDim}, q->dtype(), out.q_pad_host);
    out.k_pad = make_device_tensor(runtime, {seq, num_kv_heads, kCompressHeadDim}, k->dtype(), out.k_pad_host);
    return out;
}


// Official NSA block top-k computed on the host from q/k.  The monolithic
// aclnnNsaCompressAttention returns *token* indices for token-level KV, which
// cannot be used as block indices by the selection mask.  This reproduces the
// official `parallel_nsa_topk` importance (probability of past blocks + 1 for
// the current block, summed over the GQA group) and is intended as a
// correctness oracle / bridge until the CANN op returns block indices.
void host_block_topk(Runtime &runtime, const NsaInputs &inputs, size_t seq,
                     size_t num_heads, size_t num_kv_heads, size_t head_dim,
                     int64_t block_size, int64_t effective_select,
                     std::vector<std::int32_t> &topk_host) {
    const size_t C = (seq + static_cast<size_t>(block_size) - 1) /
                     static_cast<size_t>(block_size);
    const size_t kD = inputs.k_pad->size(2);
    const size_t es = dtype_size(inputs.k_pad->dtype());
    const size_t padded_heads = num_kv_heads * kPadGroup;
    const size_t G = num_heads / num_kv_heads;
    if (G == 0 || effective_select <= 0 || C == 0) return;
    std::vector<std::uint8_t> qh(inputs.q_pad->nbytes());
    std::vector<std::uint8_t> kh(inputs.k_pad->nbytes());
    runtime.memcpyD2H(qh.data(), inputs.q_pad->data(), qh.size());
    runtime.memcpyD2H(kh.data(), inputs.k_pad->data(), kh.size());

    std::vector<float> kc(C * num_kv_heads * kD, 0.0f);
    for (size_t c = 0; c < C; ++c) {
        const size_t lo = c * static_cast<size_t>(block_size);
        const size_t hi = std::min(seq, lo + static_cast<size_t>(block_size));
        // Official fla.ops.utils.pooling.mean_pooling divides the last
        // partial block by its ACTUAL length (not block_size).
        const float inv = (hi > lo) ? 1.0f / static_cast<float>(hi - lo) : 0.0f;
        for (size_t g = 0; g < num_kv_heads; ++g) {
            for (size_t d = 0; d < kD; ++d) {
                float acc = 0.0f;
                for (size_t t = lo; t < hi; ++t) {
                    acc += read_scalar(&kh[(t * num_kv_heads + g) * kD * es + d * es],
                                       inputs.k_pad->dtype());
                }
                kc[(c * num_kv_heads + g) * kD + d] = acc * inv;
            }
        }
    }

    topk_host.assign(num_kv_heads * seq * static_cast<size_t>(effective_select), -1);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (size_t t = 0; t < seq; ++t) {
        const size_t qb = t / static_cast<size_t>(block_size);
        const size_t nc = (t + 1) / static_cast<size_t>(block_size);
        for (size_t g = 0; g < num_kv_heads; ++g) {
            std::vector<float> imp(C, 0.0f);
            for (size_t gi = 0; gi < G; ++gi) {
                const size_t h = g * kPadGroup + gi;
                std::vector<float> score(C, 0.0f);
                for (size_t c = 0; c < C; ++c) {
                    float acc = 0.0f;
                    for (size_t d = 0; d < kD; ++d) {
                        acc += read_scalar(&qh[(t * padded_heads + h) * kD * es + d * es],
                                           inputs.q_pad->dtype()) *
                               kc[(c * num_kv_heads + g) * kD + d];
                    }
                    score[c] = acc * scale;
                }
                float m = -std::numeric_limits<float>::infinity();
                bool any = false;
                for (size_t c = 0; c < nc && c < C; ++c) {
                    m = std::max(m, score[c]);
                    any = true;
                }
                float lse = 0.0f;
                if (any) {
                    float sum = 0.0f;
                    for (size_t c = 0; c < nc && c < C; ++c) {
                        sum += std::exp(score[c] - m);
                    }
                    lse = m + std::log(sum);
                }
                for (size_t c = 0; c < C; ++c) {
                    float p = 0.0f;
                    if (c < qb) {
                        p = any ? std::exp(score[c] - lse) : 0.0f;
                    } else if (c == qb) {
                        p = 1.0f;
                    }
                    imp[c] += p;
                }
            }
            std::vector<std::int32_t> idx(C);
            for (size_t c = 0; c < C; ++c) idx[c] = static_cast<std::int32_t>(c);
            std::stable_sort(idx.begin(), idx.end(),
                             [&](std::int32_t a, std::int32_t b) {
                                 if (imp[a] != imp[b]) return imp[a] > imp[b];
                                 return a < b;
                             });
            for (int64_t j = 0; j < effective_select; ++j) {
                const size_t jj = static_cast<size_t>(j);
                topk_host[(g * seq + t) * static_cast<size_t>(effective_select) + jj] =
                    jj < C ? idx[jj] : -1;
            }
        }
    }
}


// Official NSA compression branch on the host (correctness oracle).
//   k_cmp/v_cmp = mean-pooled K/V per block (partial block divides by its
//   actual length); scores = q . k_cmp * scale with the official bidirectional
//   compression mask (block b visible iff q <= (b+1)*BS-1), softmax over visible
//   blocks, output = sum p * v_cmp.  Returns [S1, padded_heads, D] on device.
Tensor compress_and_topk(Runtime &runtime, const NsaInputs &inputs, size_t seq,
                         size_t num_heads, size_t num_kv_heads, size_t head_dim,
                         int64_t block_size, int64_t select_blocks, float scale,
                         std::vector<std::int32_t> &topk_host, int64_t &effective_select) {
    const size_t padded_heads = num_kv_heads * kPadGroup;
    const int64_t compress_blocks = static_cast<int64_t>((seq + block_size - 1) / block_size);
    int64_t sel_override = 0;
    if (const char *sel_env = std::getenv("VIDEONSA_ACLNN_SEL")) {
        sel_override = std::strtoll(sel_env, nullptr, 10);
    }
    if (sel_override > 0) {
        effective_select = std::min<int64_t>(select_blocks, sel_override);
    } else {
        effective_select = std::min<int64_t>(select_blocks,
                                             std::min<int64_t>(32, compress_blocks));
    }
    // EXPERIMENTAL / KNOWN BROKEN: feeding pre-compressed KV makes the ACLNN
    // execution return 561103 on this CANN version.  Kept only for A/B; do not
    // enable in production.  The supported paths are the ACLNN fused call
    // (default) and the fully-host official implementation
    // (VIDEONSA_ACLNN_HOST_ALL=1).
    const bool precompress = std::getenv("VIDEONSA_ACLNN_PRECOMPRESS") != nullptr;
    const size_t cmp_blocks = static_cast<size_t>(compress_blocks);
    size_t cmp_len_val = seq;
    Tensor k_use = inputs.k_pad;
    Tensor v_use = inputs.v;
    if (precompress) {
        const size_t es = dtype_size(inputs.k_pad->dtype());
        const size_t kD = inputs.k_pad->size(2);
        const size_t vD = inputs.v->size(2);
        std::vector<std::uint8_t> kh(inputs.k_pad->nbytes());
        std::vector<std::uint8_t> vh(inputs.v->nbytes());
        runtime.memcpyD2H(kh.data(), inputs.k_pad->data(), kh.size());
        runtime.memcpyD2H(vh.data(), inputs.v->data(), vh.size());
        std::vector<std::uint8_t> kcmp(cmp_blocks * num_kv_heads * kD * es, 0);
        std::vector<std::uint8_t> vcmp(cmp_blocks * num_kv_heads * vD * es, 0);
        for (size_t c = 0; c < cmp_blocks; ++c) {
            const size_t lo = c * static_cast<size_t>(block_size);
            const size_t hi = std::min(seq, lo + static_cast<size_t>(block_size));
            // Official fla.ops.utils.pooling.mean_pooling divides the last
        // partial block by its ACTUAL length (not block_size).
        const float inv = (hi > lo) ? 1.0f / static_cast<float>(hi - lo) : 0.0f;
            for (size_t g = 0; g < num_kv_heads; ++g) {
                for (size_t d = 0; d < kD; ++d) {
                    float s = 0.0f;
                    for (size_t t = lo; t < hi; ++t) {
                        s += read_scalar(&kh[(t * num_kv_heads + g) * kD * es + d * es],
                                         inputs.k_pad->dtype());
                    }
                    write_scalar(&kcmp[(c * num_kv_heads + g) * kD * es + d * es],
                                 inputs.k_pad->dtype(), s * inv);
                }
                for (size_t d = 0; d < vD; ++d) {
                    float s = 0.0f;
                    for (size_t t = lo; t < hi; ++t) {
                        s += read_scalar(&vh[(t * num_kv_heads + g) * vD * es + d * es],
                                         inputs.v->dtype());
                    }
                    write_scalar(&vcmp[(c * num_kv_heads + g) * vD * es + d * es],
                                 inputs.v->dtype(), s * inv);
                }
            }
        }
        k_use = make_device_tensor(runtime, {cmp_blocks, num_kv_heads, kD},
                                   inputs.k_pad->dtype(), kcmp);
        v_use = make_device_tensor(runtime, {cmp_blocks, num_kv_heads, vD},
                                   inputs.v->dtype(), vcmp);
        cmp_len_val = cmp_blocks;
    }
    const char *mask_mode_env = std::getenv("VIDEONSA_ACLNN_MASK_MODE");
    // 0 = official bidirectional mask (q <= (b+1)*BS-1);
    // 1 = operator built-in mask (speed comparison);
    // 2 = causal compression mask (blocks j*BS <= q, docs 29.3 variant).
    const std::string mask_mode = mask_mode_env ? mask_mode_env : "0";
    const bool custom_mask = mask_mode != "1";
    const bool causal_mask = mask_mode == "2";
    const size_t mask_kv = precompress ? cmp_blocks : seq;
    std::vector<std::uint8_t> mask(seq * mask_kv, 0);
    if (custom_mask) {
        if (precompress) {
            // Block-level mask: 1 = excluded.  Official bidirectional keeps
            // blocks b >= q//BS visible; causal keeps b <= q//BS.
            for (size_t q_idx = 0; q_idx < seq; ++q_idx) {
                const size_t q_block = q_idx / static_cast<size_t>(block_size);
                for (size_t b = 0; b < cmp_blocks; ++b) {
                    const bool exclude = causal_mask ? (b > q_block) : (b < q_block);
                    if (exclude) mask[q_idx * mask_kv + b] = 1;
                }
            }
        } else if (causal_mask) {
            // Causal compression: only blocks <= q//BS are visible; future
            // blocks are excluded (mask=1).
            for (size_t q_idx = 0; q_idx < seq; ++q_idx) {
                const size_t q_block = q_idx / static_cast<size_t>(block_size);
                const size_t first_future = (q_block + 1) * static_cast<size_t>(block_size);
                if (first_future < seq) {
                    std::memset(&mask[q_idx * seq + first_future], 1, seq - first_future);
                }
            }
        } else {
            // Official mask: block b is visible while q <= (b+1)*BS-1.
            // Rows are a prefix of masked (1) entries followed by zeros, so use
            // one memset per row instead of seq*seq scalar writes.
            for (size_t q_idx = 0; q_idx < seq; ++q_idx) {
                const size_t visible_start =
                    (q_idx / static_cast<size_t>(block_size)) * static_cast<size_t>(block_size);
                if (visible_start > 0) {
                    std::memset(&mask[q_idx * seq], 1, visible_start);
                }
            }
        }
    }
    auto atten_mask = make_device_tensor(runtime, {seq, mask_kv}, DataType::kUInt8, mask);
    // CANN's nsa_compress_attention uses SelectWithBytesMask(..., 
    // positiveFloatScalar, topkMask): mask=1 selects +max, i.e. it BOOSTS the
    // slot.  Invalid select slots must therefore stay 0 (docs 29.3: topkMask
    // all zero).  The previous invalid=1 made short sequences (images,
    // compress_blocks < select) rank padding slots first and lose real blocks.
    std::vector<std::uint8_t> topk_mask(seq * effective_select, 0);
    const char *topk_invalid_env = std::getenv("VIDEONSA_ACLNN_TOPK_MASK_INVALID");
    if (topk_invalid_env != nullptr && std::string(topk_invalid_env) == "1") {
        for (size_t q_idx = 0; q_idx < seq; ++q_idx) {
            for (int64_t b = compress_blocks; b < effective_select; ++b) {
                topk_mask[q_idx * effective_select + static_cast<size_t>(b)] = 1;
            }
        }
    }
    auto topk_mask_t = make_device_tensor(runtime, {seq, static_cast<size_t>(effective_select)},
                                          DataType::kUInt8, topk_mask);
    auto softmax_max = Tensor::empty(runtime, {seq, padded_heads, 8}, DataType::kFloat32);
    auto softmax_sum = Tensor::empty(runtime, {seq, padded_heads, 8}, DataType::kFloat32);
    auto o_cmp = Tensor::empty(runtime, {seq, padded_heads, head_dim}, inputs.q_pad->dtype());
    // The ACLNN host accepts topk_indices_out described as [S1, n2, k]; the
    // [n2, S1, k] descriptor makes GetWorkspaceSize return 561103.  Keep the
    // host-compatible descriptor by default, with an A/B switch for the
    // kernel-major layout.
    const bool topk_n2s1 = std::getenv("VIDEONSA_ACLNN_TOPK_N2S1") != nullptr;
    auto topk = Tensor::empty(runtime,
                              topk_n2s1
                                  ? std::vector<size_t>{num_kv_heads, seq,
                                                        static_cast<size_t>(effective_select)}
                                  : std::vector<size_t>{seq, num_kv_heads,
                                                        static_cast<size_t>(effective_select)},
                              DataType::kInt32);
    auto q_acl = make_acl_tensor(inputs.q_pad);
    auto k_acl = make_acl_tensor(k_use);
    auto v_acl = make_acl_tensor(v_use);
    auto mask_acl = make_acl_tensor(atten_mask);
    auto topk_mask_acl = make_acl_tensor(topk_mask_t);
    auto smax_acl = make_acl_tensor(softmax_max);
    auto ssum_acl = make_acl_tensor(softmax_sum);
    auto ocmp_acl = make_acl_tensor(o_cmp);
    auto topk_acl = make_acl_tensor(topk);
    std::vector<int64_t> q_len{static_cast<int64_t>(seq)};
    if (precompress && std::getenv("VIDEONSA_ACLNN_PRECOMPRESS_CMP_LEN")) {
        cmp_len_val = cmp_blocks * static_cast<size_t>(block_size);
    }
    int64_t sel_len_val = effective_select;
    if (precompress && std::getenv("VIDEONSA_ACLNN_PRECOMPRESS_SEL_LEN")) {
        sel_len_val = effective_select * block_size;
    }
    int64_t select_block_attr = block_size;
    if (precompress && std::getenv("VIDEONSA_ACLNN_PRECOMPRESS_SEL_BLOCK")) {
        select_block_attr = 1;
    }
    std::vector<int64_t> cmp_len{static_cast<int64_t>(cmp_len_val)};
    std::vector<int64_t> sel_len{sel_len_val};
    aclIntArray *actual_q = aclCreateIntArray(q_len.data(), q_len.size());
    aclIntArray *actual_cmp = aclCreateIntArray(cmp_len.data(), cmp_len.size());
    aclIntArray *actual_sel = aclCreateIntArray(sel_len.data(), sel_len.size());
    char layout[4] = {'T', 'N', 'D', 0};
    runtime.syncStream();
    aclrtStream acl_stream = get_acl_stream(runtime);
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    auto status = aclnnNsaCompressAttentionGetWorkspaceSize(
        q_acl.value, k_acl.value, v_acl.value, mask_acl.value, topk_mask_acl.value,
        actual_q, actual_cmp, actual_sel, static_cast<double>(scale),
        static_cast<int64_t>(padded_heads), layout, custom_mask ? 0 : 1,
        precompress ? 1 : block_size, precompress ? 1 : block_size,
        select_block_attr, effective_select,
        smax_acl.value, ssum_acl.value, ocmp_acl.value, topk_acl.value,
        &workspace_size, &executor);
    if (std::getenv("VIDEONSA_ACLNN_DBG") || std::getenv("VIDEONSA_ACLNN_WS_LOG")) {
        std::fprintf(stderr,
                     "[ACLNN] compress seq=%zu C=%lld sel=%lld heads=%zu ws=%llu status=%d\n",
                     seq, static_cast<long long>(compress_blocks),
                     static_cast<long long>(effective_select), padded_heads,
                     static_cast<unsigned long long>(workspace_size),
                     static_cast<int>(status));
    }
    aclDestroyIntArray(actual_q);
    aclDestroyIntArray(actual_cmp);
    aclDestroyIntArray(actual_sel);
    check_aclnn(status, "aclnnNsaCompressAttentionGetWorkspaceSize");
    auto workspace = get_workspace(runtime, workspace_size);
    status = aclnnNsaCompressAttention(workspace_size > 0 ? workspace->data() : nullptr,
                                       workspace_size, executor, acl_stream);
    check_aclnn(status, "aclnnNsaCompressAttention");
    aclrtSynchronizeStream(acl_stream);
    runtime.syncStream();
    // NOTE: do not destroy the NsaCompressAttention executor; it double-frees.
    // topkIndicesOut layout is [n2 (kv head), S1, selectBlockCount] (see
    // nsa_compress_attention_s1s2_bn2gs1_sab.h TopkCompute: the offset is
    // n2Offset + s1Offset * k), NOT [S1, n2, k].
    topk_host.assign(num_kv_heads * seq * effective_select, -1);
    runtime.memcpyD2H(topk_host.data(), topk->data(), topk->nbytes());
    if (std::getenv("VIDEONSA_ACLNN_HOST_TOPK")) {
        host_block_topk(runtime, inputs, seq, num_heads, num_kv_heads, head_dim,
                        block_size, effective_select, topk_host);
    }
    return o_cmp;
}

Tensor flash_masked(Runtime &runtime, const Tensor &q_bnsd_host_src, const Tensor &k_bnsd,
                    const Tensor &v_bnsd, const Tensor &mask, int64_t heads, float scale) {
    const size_t q_seq = q_bnsd_host_src->size(1);
    const size_t head_dim = q_bnsd_host_src->size(3);
    auto out = Tensor::empty(runtime, {1, q_seq, static_cast<size_t>(heads), head_dim},
                             q_bnsd_host_src->dtype());
    // aclnnFlashAttentionScore misreads attenMask rows for query rows >= 128
    // (observed: rows 64-127 match exactly, rows 128+ diverge).  Process the
    // query sequence in 128-row chunks; every call then stays in the verified
    // row range.  KV/mask columns are already padded to a multiple of 128.
    const size_t q_chunk = 128;
    runtime.syncStream();
    aclrtStream acl_stream = get_acl_stream(runtime);
    char layout[5] = {'B', 'S', 'N', 'D', 0};
    for (size_t q0 = 0; q0 < q_seq; q0 += q_chunk) {
        const size_t len = std::min(q_chunk, q_seq - q0);
        auto q_c = q_bnsd_host_src->narrow({{1, q0, len}})->contiguous(runtime);
        auto mask_c = mask->narrow({{2, q0, len}})->contiguous(runtime);
        auto softmax_max = Tensor::empty(runtime,
                                         {1, static_cast<size_t>(heads), len, 8},
                                         DataType::kFloat32);
        auto softmax_sum = Tensor::empty(runtime,
                                         {1, static_cast<size_t>(heads), len, 8},
                                         DataType::kFloat32);
        auto out_c = Tensor::empty(runtime,
                                   {1, len, static_cast<size_t>(heads), head_dim},
                                   q_bnsd_host_src->dtype());
        auto q_acl = make_acl_tensor(q_c);
        auto k_acl = make_acl_tensor(k_bnsd);
        auto v_acl = make_acl_tensor(v_bnsd);
        auto mask_acl = make_acl_tensor(mask_c);
        auto smax_acl = make_acl_tensor(softmax_max);
        auto ssum_acl = make_acl_tensor(softmax_sum);
        auto out_acl = make_acl_tensor(out_c);
        uint64_t workspace_size = 0;
        aclOpExecutor *executor = nullptr;
        auto status = aclnnFlashAttentionScoreGetWorkspaceSize(
            q_acl.value, k_acl.value, v_acl.value, nullptr, nullptr, nullptr, mask_acl.value,
            nullptr, static_cast<double>(scale), 1.0, 0, 0, heads, layout, 0, /*sparseMode=*/0,
            smax_acl.value, ssum_acl.value, nullptr, out_acl.value, &workspace_size, &executor);
        check_aclnn(status, "aclnnFlashAttentionScoreGetWorkspaceSize");
        auto workspace = get_workspace(runtime, workspace_size);
        status = aclnnFlashAttentionScore(workspace_size > 0 ? workspace->data() : nullptr,
                                          workspace_size, executor, acl_stream);
        check_aclnn(status, "aclnnFlashAttentionScore");
        aclrtSynchronizeStream(acl_stream);
        runtime.syncStream();
        // Do not destroy the executor (same reason as NsaCompressAttention).
        out->narrow({{1, q0, len}})->copy_from(runtime, out_c);
    }
    return out;
}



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

Tensor nsa_prefill_device(Runtime &runtime, const Tensor &q, const Tensor &k,
                          const Tensor &v, const Tensor &gates, size_t num_heads,
                          size_t num_kv_heads, size_t head_dim, int64_t block_size,
                          int64_t select_blocks, int64_t window_size, float scale) {
    const size_t T = q->size(0);
    const size_t BS = static_cast<size_t>(block_size);
    const size_t blocks = (T + BS - 1) / BS;
    const size_t G = num_heads / num_kv_heads;
    const size_t sel = std::min<size_t>(static_cast<size_t>(select_blocks),
                                        std::min<size_t>(32, blocks));
    const size_t padded_heads = num_kv_heads * kPadGroup;
    const auto dev = runtime.device().type();
    const size_t es = dtype_size(q->dtype());
    auto inputs = build_padded_inputs(runtime, q, k, v, num_heads, num_kv_heads,
                                      head_dim, use_device_repack());
    auto k_cmp = mean_pool_blocks_partial(runtime, inputs.k_pad, T, BS, blocks,
                                    num_kv_heads, inputs.k_pad->size(2));
    auto v_cmp = mean_pool_blocks_partial(runtime, inputs.v, T, BS, blocks,
                                    num_kv_heads, head_dim);

    const size_t kD = inputs.k_pad->size(2);
    std::vector<std::uint8_t> mask_bidir(T * blocks * es, 0);
    std::vector<std::uint8_t> mask_past(T * blocks * es, 0);
    std::vector<std::uint8_t> past01(T * blocks * es, 0);
    std::vector<std::uint8_t> cur01(T * blocks * es, 0);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t t = 0; t < T; ++t) {
        const size_t qb = t / BS;
        const size_t nc = (t + 1) / BS;
        for (size_t c = 0; c < blocks; ++c) {
            const size_t i = t * blocks + c;
            write_scalar(&mask_bidir[i * es], q->dtype(), c >= qb ? 0.0f : neg_inf);
            // nc==0 means there is no past block.  A fully -inf row would
            // make softmax NaN; keep it visible and let past01 zero it out.
            write_scalar(&mask_past[i * es], q->dtype(),
                         (nc == 0 || c < nc) ? 0.0f : neg_inf);
            write_scalar(&past01[i * es], q->dtype(), c < qb ? 1.0f : 0.0f);
            write_scalar(&cur01[i * es], q->dtype(), c == qb ? 1.0f : 0.0f);
        }
    }
    auto mk = [&](const std::vector<std::uint8_t> &h, const std::vector<size_t> &shape) {
        return make_device_tensor(runtime, shape, q->dtype(), h);
    };
    auto mask_bidir_t = mk(mask_bidir, {T, 1, blocks});
    auto mask_past_t = mk(mask_past, {T, 1, blocks});
    auto past01_t = mk(past01, {T, 1, blocks});
    auto cur01_t = mk(cur01, {T, blocks});

    auto scale_t = Tensor::empty(runtime, {1}, q->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Fill::DefaultConfig(dev), scale_t,
        static_cast<double>(scale), scale_t);

    std::vector<Tensor> o_cmp_groups;
    std::vector<Tensor> imp_groups;
    for (size_t g = 0; g < num_kv_heads; ++g) {
        auto qg = inputs.q_pad->narrow({{1, g * kPadGroup, kPadGroup}})
                      ->contiguous(runtime)->view({T * kPadGroup, kD});
        auto kg = k_cmp->narrow({{1, g, 1}})->contiguous(runtime)
                      ->view({blocks, kD})->permute({1, 0})->contiguous(runtime);
        auto scores = Tensor::empty(runtime, {T * kPadGroup, blocks}, q->dtype());
        infinilm::execution::submit<infini::ops::Matmul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Matmul::DefaultConfig(dev), qg, kg, scores);
        auto s3 = scores->view({T, kPadGroup, blocks});
        auto scaled = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Mul::DefaultConfig(dev), s3, scale_t, scaled);
        auto masked = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(dev), scaled, mask_bidir_t, masked);
        auto p_cmp = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::internal::Softmax>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::internal::Softmax::DefaultConfig(dev), masked, -1, false, p_cmp);
        auto vg = v_cmp->narrow({{1, g, 1}})->contiguous(runtime)
                      ->view({blocks, head_dim});
        auto p2 = p_cmp->view({T * kPadGroup, blocks});
        auto og = Tensor::empty(runtime, {T * kPadGroup, head_dim}, q->dtype());
        infinilm::execution::submit<infini::ops::Matmul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Matmul::DefaultConfig(dev), p2, vg, og);
        o_cmp_groups.push_back(og->view({T, kPadGroup, head_dim}));

        auto masked_past = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(dev), scaled, mask_past_t, masked_past);
        auto p_past = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::internal::Softmax>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::internal::Softmax::DefaultConfig(dev), masked_past, -1, false, p_past);
        auto past_only = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Mul::DefaultConfig(dev), p_past, past01_t, past_only);
        // Sum over the G real GQA heads; the padded 8th head has q=0 and
        // contributes a uniform softmax that must not enter the importance.
        auto past_real = past_only->narrow({{1, 0, G}});
        auto imp_g = Tensor::empty(runtime, {T, blocks}, q->dtype());
        infinilm::execution::submit<infini::ops::Sum>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Sum::DefaultConfig(dev), past_real,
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
    // infini::ops::Topk follows torch.topk semantics: indices are int64 (Long).
    // aclnnNsaSelectedAttention.topkIndices expects int32, so cast after Topk.
    auto topk_idx64 = Tensor::empty(runtime, {T * num_kv_heads, sel}, DataType::kInt64);
    auto topk_val = Tensor::empty(runtime, {T * num_kv_heads, sel}, q->dtype());
    infinilm::execution::submit<infini::ops::Topk>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Topk::DefaultConfig(dev), imp2, static_cast<int64_t>(sel), 1,
        true, true, topk_val, topk_idx64);
    auto topk_idx = Tensor::empty(runtime, {T * num_kv_heads, sel}, DataType::kInt32);
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Cast::DefaultConfig(dev), topk_idx64, topk_idx);
    if (const char *dd = std::getenv("VIDEONSA_NSA_DUMP_DIR")) {
        static std::atomic<int> dump_cnt{0};
        if (dump_cnt.fetch_add(1) == 0) {
            runtime.syncStream();
            std::vector<std::int32_t> tv(T * num_kv_heads * sel);
            runtime.memcpyD2H(tv.data(), topk_idx->data(), tv.size() * sizeof(std::int32_t));
            dump_i32(dd, "topk_dev", tv);
        }
    }
    if (const char *dd2 = std::getenv("VIDEONSA_NSA_DUMP_DIR")) {
        static std::atomic<int> dump_cnt2{0};
        if (dump_cnt2.fetch_add(1) == 0) {
            runtime.syncStream();
            std::vector<std::int32_t> tv2(T * num_kv_heads * sel);
            runtime.memcpyD2H(tv2.data(), topk_idx->data(), tv2.size() * sizeof(std::int32_t));
            dump_i32(dd2, "topk_dev", tv2);
        }
    }
    // aclnnNsaSelectedAttention.topkIndices layout is [n2 (kv head), S1, k]
    // (same as the fused topkIndicesOut); Topk rows are t-major, so transpose.
    if (std::getenv("VIDEONSA_NSA_TOPK_TOKEN")) {
        runtime.syncStream();
        std::vector<std::int32_t> tv(T * num_kv_heads * sel);
        runtime.memcpyD2H(tv.data(), topk_idx->data(), tv.size() * sizeof(std::int32_t));
        for (auto &x : tv) x = static_cast<std::int32_t>(x * static_cast<std::int32_t>(BS));
        runtime.memcpyH2D(topk_idx->data(), tv.data(), tv.size() * sizeof(std::int32_t), false);
    }
    auto topk = topk_idx->view({T, num_kv_heads, sel});  // official-accepted [S1,n2,k]

    auto smax = Tensor::empty(runtime, {T, padded_heads, 8}, DataType::kFloat32);
    auto ssum = Tensor::empty(runtime, {T, padded_heads, 8}, DataType::kFloat32);
    auto o_slc = Tensor::empty(runtime, {T, padded_heads, head_dim}, v->dtype());
    auto q_acl = make_acl_tensor(inputs.q_pad);
    auto k_acl = make_acl_tensor(inputs.k_pad);
    auto v_acl = make_acl_tensor(inputs.v);
    auto topk_acl = make_acl_tensor(topk);
    auto smax_acl = make_acl_tensor(smax);
    auto ssum_acl = make_acl_tensor(ssum);
    auto oslc_acl = make_acl_tensor(o_slc);
    std::vector<int64_t> q_len{static_cast<int64_t>(T)};
    std::vector<int64_t> kv_len{static_cast<int64_t>(T)};
    aclIntArray *actual_q = aclCreateIntArray(q_len.data(), q_len.size());
    aclIntArray *actual_kv = aclCreateIntArray(kv_len.data(), kv_len.size());
    char layout[4] = {'T', 'N', 'D', 0};
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    // Non-null attenMask enables the kernel's ATTEN_ENABLE/HandleMask, which
    // applies the official token-level causal (token<=q). Mask content is
    // computed internally, so all-ones uint8 is fine.
    auto atten_mask = Tensor::empty(runtime, {static_cast<size_t>(T), static_cast<size_t>(T)}, DataType::kUInt8);
    {
        std::vector<std::uint8_t> ones(static_cast<size_t>(T) * static_cast<size_t>(T), 1);
        runtime.memcpyH2D(atten_mask->data(), ones.data(), ones.size(), false);
    }
    auto atten_mask_acl = make_acl_tensor(atten_mask);
    auto st = aclnnNsaSelectedAttentionGetWorkspaceSize(
        q_acl.value, k_acl.value, v_acl.value, topk_acl.value, atten_mask_acl.value,
        actual_q, actual_kv, static_cast<double>(scale),
        static_cast<int64_t>(padded_heads), layout, (std::getenv("VIDEONSA_NSA_SPARSE_MODE") ? std::atoll(std::getenv("VIDEONSA_NSA_SPARSE_MODE")) : 2),
        block_size, static_cast<int64_t>(sel), smax_acl.value, ssum_acl.value,
        oslc_acl.value, &ws, &exec);
    aclDestroyIntArray(actual_q);
    aclDestroyIntArray(actual_kv);
    check_aclnn(st, "aclnnNsaSelectedAttentionGetWorkspaceSize");
    auto workspace = get_workspace(runtime, ws);
    st = aclnnNsaSelectedAttention(ws > 0 ? workspace->data() : nullptr, ws, exec,
                                   get_acl_stream(runtime));
    check_aclnn(st, "aclnnNsaSelectedAttention");
    aclrtSynchronizeStream(get_acl_stream(runtime));
    runtime.syncStream();

    auto o_swa = window_attention_device(runtime, q, k, v, T, num_heads,
                                         num_kv_heads, head_dim, window_size, scale);
    // Selected attention returns the 8-head padded groups; keep the 7 real
    // heads per KV group for the gate combine (same layout as o_cmp).
    auto o_slc_real = Tensor::empty(runtime, {T, num_heads, head_dim}, v->dtype());
    for (size_t g = 0; g < num_kv_heads; ++g) {
        o_slc_real->narrow({{1, g * G, G}})
            ->copy_from(runtime, o_slc->narrow({{1, g * kPadGroup, G}}));
    }
    return gate_combine_device(runtime, o_cmp, o_slc_real, o_swa, gates, T,
                               num_heads, num_kv_heads, G, head_dim);
}


// Official VideoNSA head padding: q 28 -> 64 via cat([q, q, zeros(8)]),
// gates duplicated twice + 8 zeros, two 28-head outputs averaged.
// This is the literal official layout (global pad), not per-KV-group padding.
Tensor nsa_prefill_device_official(Runtime &runtime, const Tensor &q, const Tensor &k,
                                    const Tensor &v, const Tensor &gates, size_t num_heads,
                                    size_t num_kv_heads, size_t head_dim, int64_t block_size,
                                    int64_t select_blocks, int64_t window_size, float scale) {
    const size_t T = q->size(0);
    const size_t BS = static_cast<size_t>(block_size);
    const size_t blocks = (T + BS - 1) / BS;
    const size_t sel = std::min<size_t>(static_cast<size_t>(select_blocks),
                                        std::min<size_t>(32, blocks));
    const size_t kD = 192;
    const size_t pad_heads = 64;
    const size_t pad_group = 16;  // 64 / 4
    const auto dev = runtime.device().type();
    const bool nsa_dbg = std::getenv("VIDEONSA_NSA_DBG") != nullptr;
    auto DBG = [&](const char *s) {
        if (nsa_dbg) std::fprintf(stderr, "[NSA_DBG] %s T=%zu blocks=%zu sel=%zu\n", s, T, blocks, sel);
    };
    DBG("enter");

    // Diagnostics (default off, zero cost): VIDEONSA_NSA_TIME=1 reports the
    // device-time split of one NSA prefill call.  Each mark() syncs the stream,
    // so the run is serialized; only use it for profiling.
    const bool nsa_time = [] {
        static const bool v = std::getenv("VIDEONSA_NSA_TIME") != nullptr;
        return v;
    }();
    using nsa_clock = std::chrono::steady_clock;
    double t_prep = 0.0, t_cmp = 0.0, t_aclnn = 0.0, t_win = 0.0, t_gate = 0.0;
    nsa_clock::time_point t_last = nsa_clock::now();
    auto mark = [&](double &slot) {
        if (!nsa_time) return;
        runtime.syncStream();
        const auto now = nsa_clock::now();
        slot += std::chrono::duration<double, std::milli>(now - t_last).count();
        t_last = now;
    };

    auto q192 = Tensor::empty(runtime, {T, num_heads, kD}, q->dtype());
    fill_zero(runtime, q192);
    q192->narrow({{2, 0, head_dim}})->copy_from(runtime, q);
    auto zeros8 = Tensor::empty(runtime, {T, 8, kD}, q->dtype());
    fill_zero(runtime, zeros8);
    auto q64 = infinilm::execution::cat_alloc(runtime, {q192, q192, zeros8}, 1);

    auto k192 = Tensor::empty(runtime, {T, num_kv_heads, kD}, k->dtype());
    fill_zero(runtime, k192);
    k192->narrow({{2, 0, head_dim}})->copy_from(runtime, k);

    auto k_cmp = mean_pool_blocks_partial(runtime, k192, T, BS, blocks,
                                          num_kv_heads, kD);
    auto v_cmp = mean_pool_blocks_partial(runtime, v, T, BS, blocks,
                                          num_kv_heads, head_dim);
    DBG("after_pool");

    auto mask_hosts = nsa_mask_hosts(T, blocks, BS, q->dtype());
    auto mask_bidir_t =
        make_device_tensor(runtime, {T, 1, blocks}, q->dtype(), mask_hosts->mask_bidir);
    auto mask_past_t =
        make_device_tensor(runtime, {T, 1, blocks}, q->dtype(), mask_hosts->mask_past);
    auto past01_t =
        make_device_tensor(runtime, {T, 1, blocks}, q->dtype(), mask_hosts->past01);
    auto cur01_t =
        make_device_tensor(runtime, {T, blocks}, q->dtype(), mask_hosts->cur01);

    auto scale_t = Tensor::empty(runtime, {1}, q->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Fill::DefaultConfig(dev), scale_t,
        static_cast<double>(scale), scale_t);
    mark(t_prep);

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
        infinilm::execution::submit<infini::ops::internal::Softmax>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::internal::Softmax::DefaultConfig(dev), masked, -1, false, p_cmp);
        auto vg = v_cmp->narrow({{1, g, 1}})->contiguous(runtime)
                      ->view({blocks, head_dim});
        auto p2 = p_cmp->view({T * pad_group, blocks});
        auto og = Tensor::empty(runtime, {T * pad_group, head_dim}, q->dtype());
        infinilm::execution::submit<infini::ops::Matmul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Matmul::DefaultConfig(dev), p2, vg, og);
        o_cmp_groups.push_back(og->view({T, pad_group, head_dim}));

        auto masked_past = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(dev), scaled, mask_past_t, masked_past);
        auto p_past = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::internal::Softmax>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::internal::Softmax::DefaultConfig(dev), masked_past, -1, false, p_past);
        auto past_only = Tensor::empty(runtime, s3->shape(), s3->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Mul::DefaultConfig(dev), p_past, past01_t, past_only);
        auto imp_g = Tensor::empty(runtime, {T, blocks}, q->dtype());
        infinilm::execution::submit<infini::ops::Sum>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Sum::DefaultConfig(dev), past_only,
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
    // infini::ops::Topk follows torch.topk semantics: indices are int64 (Long).
    // aclnnNsaSelectedAttention.topkIndices expects int32, so cast after Topk.
    auto topk_idx64 = Tensor::empty(runtime, {T * num_kv_heads, sel}, DataType::kInt64);
    auto topk_val = Tensor::empty(runtime, {T * num_kv_heads, sel}, q->dtype());
    infinilm::execution::submit<infini::ops::Topk>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Topk::DefaultConfig(dev), imp2, static_cast<int64_t>(sel), 1,
        true, true, topk_val, topk_idx64);
    auto topk_idx = Tensor::empty(runtime, {T * num_kv_heads, sel}, DataType::kInt32);
    infinilm::execution::submit<infini::ops::Cast>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Cast::DefaultConfig(dev), topk_idx64, topk_idx);
    if (const char *dd2 = std::getenv("VIDEONSA_NSA_DUMP_DIR")) {
        static std::atomic<int> dump_cnt2{0};
        if (dump_cnt2.fetch_add(1) == 0) {
            runtime.syncStream();
            std::vector<std::int32_t> tv2(T * num_kv_heads * sel);
            runtime.memcpyD2H(tv2.data(), topk_idx->data(), tv2.size() * sizeof(std::int32_t));
            dump_i32(dd2, "topk_dev", tv2);
        }
    }
    // aclnnNsaSelectedAttention.topkIndices layout is [n2 (kv head), S1, k]
    // (same as the fused topkIndicesOut); Topk rows are t-major, so transpose.
    if (std::getenv("VIDEONSA_NSA_TOPK_TOKEN")) {
        runtime.syncStream();
        std::vector<std::int32_t> tv(T * num_kv_heads * sel);
        runtime.memcpyD2H(tv.data(), topk_idx->data(), tv.size() * sizeof(std::int32_t));
        for (auto &x : tv) x = static_cast<std::int32_t>(x * static_cast<std::int32_t>(BS));
        runtime.memcpyH2D(topk_idx->data(), tv.data(), tv.size() * sizeof(std::int32_t), false);
    }
    auto topk = topk_idx->view({T, num_kv_heads, sel});  // official-accepted [S1,n2,k]

    auto smax = Tensor::empty(runtime, {T, pad_heads, 8}, DataType::kFloat32);
    auto ssum = Tensor::empty(runtime, {T, pad_heads, 8}, DataType::kFloat32);
    auto o_slc = Tensor::empty(runtime, {T, pad_heads, head_dim}, v->dtype());
    mark(t_cmp);
    DBG("before_aclnn_setup");
    // Pad K/V to a multiple of block_size so the ACLNN selection kernel does
    // not read past T when the last (partial) block is selected.
    const size_t P = blocks * BS;
    Tensor k192_acl_src = k192, v_acl_src = v;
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
    auto q_acl = make_acl_tensor(q64);
    auto k_acl = make_acl_tensor(k192_acl_src);
    auto v_acl = make_acl_tensor(v_acl_src);
    auto topk_acl = make_acl_tensor(topk);
    auto smax_acl = make_acl_tensor(smax);
    auto ssum_acl = make_acl_tensor(ssum);
    auto oslc_acl = make_acl_tensor(o_slc);
    std::vector<int64_t> q_len{static_cast<int64_t>(T)};
    std::vector<int64_t> kv_len{static_cast<int64_t>(T)};
    aclIntArray *actual_q = aclCreateIntArray(q_len.data(), q_len.size());
    aclIntArray *actual_kv = aclCreateIntArray(kv_len.data(), kv_len.size());
    char layout[4] = {'T', 'N', 'D', 0};
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    // Non-null attenMask enables the kernel's ATTEN_ENABLE/HandleMask, which
    // applies the official token-level causal (token<=q). Mask content is
    // computed internally, so all-ones uint8 is fine.
    // The NsaSelectedAttention kernel uses a non-null 2-D mask only to
    // enable its token-level causal path; the mask values are generated
    // internally (vendor tiling does not read the buffer).  Avoid allocating
    // and uploading a T x T all-ones matrix on every layer.
    auto atten_mask = Tensor::empty(runtime, {1, 1}, DataType::kUInt8);
    {
        std::uint8_t one = 1;
        runtime.memcpyH2D(atten_mask->data(), &one, sizeof(one), false);
    }
    auto atten_mask_acl = make_acl_tensor(atten_mask);
    auto st = aclnnNsaSelectedAttentionGetWorkspaceSize(
        q_acl.value, k_acl.value, v_acl.value, topk_acl.value, atten_mask_acl.value,
        actual_q, actual_kv, static_cast<double>(scale),
        static_cast<int64_t>(pad_heads), layout, (std::getenv("VIDEONSA_NSA_SPARSE_MODE") ? std::atoll(std::getenv("VIDEONSA_NSA_SPARSE_MODE")) : 2),
        block_size, static_cast<int64_t>(sel), smax_acl.value, ssum_acl.value,
        oslc_acl.value, &ws, &exec);
    aclDestroyIntArray(actual_q);
    aclDestroyIntArray(actual_kv);
    check_aclnn(st, "aclnnNsaSelectedAttentionGetWorkspaceSize");
    auto workspace = get_workspace(runtime, ws);
    st = aclnnNsaSelectedAttention(ws > 0 ? workspace->data() : nullptr, ws, exec,
                                   get_acl_stream(runtime));
    check_aclnn(st, "aclnnNsaSelectedAttention");
    aclrtSynchronizeStream(get_acl_stream(runtime));
    runtime.syncStream();

    DBG("after_aclnn");
    mark(t_aclnn);
    auto q64w = q64->narrow({{2, 0, head_dim}})->contiguous(runtime);
    auto o_swa = window_attention_device(runtime, q64w, k, v, T, pad_heads,
                                         num_kv_heads, head_dim, window_size, scale);
    mark(t_win);
    DBG("after_window");
    if (const char *dd3 = std::getenv("VIDEONSA_NSA_DUMP_DIR")) {
        static std::atomic<int> dump_cnt3{0};
        if (dump_cnt3.fetch_add(1) == 0) {
            runtime.syncStream();
            dump_tensor_f32(runtime, o_cmp, dd3, "br_cmp");
            dump_tensor_f32(runtime, o_slc, dd3, "br_slc");
            dump_tensor_f32(runtime, o_swa, dd3, "br_swa");
        }
    }

    auto gates64 = infinilm::execution::cat_alloc(
        runtime, {gates, gates,
                  [&]() {
                      auto z = Tensor::empty(runtime, {T, 3, 8}, gates->dtype());
                      fill_zero(runtime, z);
                      return z;
                  }()},
        2);
    auto g0 = gates64->narrow({{1, 0, 1}})->view({T, pad_heads, 1});
    auto g1 = gates64->narrow({{1, 1, 1}})->view({T, pad_heads, 1});
    auto g2 = gates64->narrow({{1, 2, 1}})->view({T, pad_heads, 1});
    auto t0 = Tensor::empty(runtime, {T, pad_heads, head_dim}, o_cmp->dtype());
    auto t1 = Tensor::empty(runtime, {T, pad_heads, head_dim}, o_slc->dtype());
    auto t2 = Tensor::empty(runtime, {T, pad_heads, head_dim}, o_swa->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), o_cmp, g0, t0);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), o_slc, g1, t1);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), o_swa, g2, t2);
    auto s01 = Tensor::empty(runtime, {T, pad_heads, head_dim}, o_cmp->dtype());
    auto sall = Tensor::empty(runtime, {T, pad_heads, head_dim}, o_cmp->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), t0, t1, s01);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), s01, t2, sall);
    auto front = sall->narrow({{1, 0, num_heads}});
    auto copied = sall->narrow({{1, num_heads, num_heads}});
    auto pair = Tensor::empty(runtime, {T, num_heads, head_dim}, sall->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), front, copied, pair);
    auto half = Tensor::empty(runtime, {1}, sall->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Fill::DefaultConfig(dev), half, 0.5, half);
    auto out = Tensor::empty(runtime, {T, num_heads, head_dim}, sall->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), pair, half, out);
    mark(t_gate);
    if (nsa_time) {
        std::fprintf(stderr,
                     "[NSA_T] T=%zu blocks=%zu sel=%zu prep=%.2f cmp=%.2f aclnn=%.2f "
                     "win=%.2f gate=%.2f sum=%.2f\n",
                     T, blocks, sel, t_prep, t_cmp, t_aclnn, t_win, t_gate,
                     t_prep + t_cmp + t_aclnn + t_win + t_gate);
        std::fflush(stderr);
    }
    return out;
}

} // namespace

void nsa_dump_tensor_f32(Runtime &runtime, const Tensor &tensor,
                         const std::string &dir, const char *name) {
    dump_tensor_f32(runtime, tensor, dir, name);
}

void nsa_aclnn_disable() { g_aclnn_disabled.store(true); }

void nsa_aclnn_reset_budget() {
    g_aclnn_calls.store(0);
    if (g_aclnn_budget_exhausted.exchange(false)) {
        g_aclnn_disabled.store(false);
    }
}


// Fully host-side official NSA prefill (compression + selection + window +
// gate).  Correctness-first path used to validate/repair the ACLNN branches.
Tensor host_nsa_forward(Runtime &runtime, const Tensor &q, const Tensor &k,
                        const Tensor &v, const Tensor &gates, size_t num_heads,
                        size_t num_kv_heads, size_t head_dim, int64_t block_size,
                        int64_t select_blocks, int64_t window_size, float scale) {
    const size_t T = q->size(0);
    const size_t G = num_heads / num_kv_heads;
    const size_t BS = static_cast<size_t>(block_size);
    const size_t C = (T + BS - 1) / BS;
    const size_t sel = std::min<size_t>(static_cast<size_t>(select_blocks),
                                        std::min<size_t>(32, C));
    const size_t win = static_cast<size_t>(window_size);
    const size_t esq = dtype_size(q->dtype());
    const size_t esv = dtype_size(v->dtype());
    const size_t esg = dtype_size(gates->dtype());
    std::vector<std::uint8_t> qh(q->nbytes()), kh(k->nbytes()), vh(v->nbytes()),
        gh(gates->nbytes());
    runtime.memcpyD2H(qh.data(), q->data(), qh.size());
    runtime.memcpyD2H(kh.data(), k->data(), kh.size());
    runtime.memcpyD2H(vh.data(), v->data(), vh.size());
    runtime.memcpyD2H(gh.data(), gates->data(), gh.size());

    std::vector<float> kc(C * num_kv_heads * head_dim, 0.0f);
    std::vector<float> vc(C * num_kv_heads * head_dim, 0.0f);
    for (size_t c = 0; c < C; ++c) {
        const size_t lo = c * BS;
        const size_t hi = std::min(T, lo + BS);
        const float inv = 1.0f / static_cast<float>(BS);  // zero-pad mean
        for (size_t g = 0; g < num_kv_heads; ++g) {
            for (size_t d = 0; d < head_dim; ++d) {
                float a = 0.0f, b = 0.0f;
                for (size_t t = lo; t < hi; ++t) {
                    a += read_scalar(&kh[(t * num_kv_heads + g) * head_dim * esv + d * esv],
                                     k->dtype());
                    b += read_scalar(&vh[(t * num_kv_heads + g) * head_dim * esv + d * esv],
                                     v->dtype());
                }
                kc[(c * num_kv_heads + g) * head_dim + d] = a * inv;
                vc[(c * num_kv_heads + g) * head_dim + d] = b * inv;
            }
        }
    }

    std::vector<std::uint8_t> oh(T * num_heads * head_dim * esv, 0);
    std::vector<int32_t> topk(T * num_kv_heads * sel, -1);
    std::vector<float> scores(C, 0.0f);
    std::vector<size_t> idx(C);
    for (size_t t = 0; t < T; ++t) {
        const size_t qb = t / BS;
        // topk per kv head
        for (size_t g = 0; g < num_kv_heads; ++g) {
            std::vector<float> imp(C, 0.0f);
            for (size_t gi = 0; gi < G; ++gi) {
                const size_t h = g * G + gi;
                for (size_t c = 0; c < C; ++c) {
                    float a = 0.0f;
                    for (size_t d = 0; d < head_dim; ++d) {
                        a += read_scalar(&qh[(t * num_heads + h) * head_dim * esq + d * esq],
                                         q->dtype()) *
                             kc[(c * num_kv_heads + g) * head_dim + d];
                    }
                    scores[c] = a * scale;
                }
                const size_t nc = (t + 1) / BS;
                float m = -std::numeric_limits<float>::infinity();
                bool any = false;
                for (size_t c = 0; c < nc && c < C; ++c) { m = std::max(m, scores[c]); any = true; }
                float lse = 0.0f;
                if (any) {
                    float sum = 0.0f;
                    for (size_t c = 0; c < nc && c < C; ++c) sum += std::exp(scores[c] - m);
                    lse = m + std::log(sum);
                }
                for (size_t c = 0; c < C; ++c) {
                    if (c < qb) imp[c] += any ? std::exp(scores[c] - lse) : 0.0f;
                    else if (c == qb) imp[c] += 1.0f;
                }
            }
            for (size_t c = 0; c < C; ++c) idx[c] = c;
            std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                if (imp[a] != imp[b]) return imp[a] > imp[b];
                return a < b;
            });
            for (size_t j = 0; j < sel; ++j) {
                topk[(t * num_kv_heads + g) * sel + j] =
                    static_cast<int32_t>(idx[j]);
            }
        }
        // per head branches
        for (size_t h = 0; h < num_heads; ++h) {
            const size_t g = h / G;
            // compression
            float m = -std::numeric_limits<float>::infinity();
            for (size_t c = qb; c < C; ++c) {
                float a = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    a += read_scalar(&qh[(t * num_heads + h) * head_dim * esq + d * esq],
                                     q->dtype()) *
                         kc[(c * num_kv_heads + g) * head_dim + d];
                }
                scores[c] = a * scale;
                m = std::max(m, scores[c]);
            }
            float sum = 0.0f;
            for (size_t c = qb; c < C; ++c) sum += std::exp(scores[c] - m);
            const float invs = sum > 0.0f ? 1.0f / sum : 0.0f;
            std::vector<float> ocmp(head_dim, 0.0f);
            for (size_t c = qb; c < C; ++c) {
                const float p = std::exp(scores[c] - m) * invs;
                for (size_t d = 0; d < head_dim; ++d) {
                    ocmp[d] += p * vc[(c * num_kv_heads + g) * head_dim + d];
                }
            }
            auto attn = [&](bool selection) {
                std::vector<float> out(head_dim, 0.0f);
                float mx = -std::numeric_limits<float>::infinity();
                std::vector<std::pair<size_t, size_t>> ranges;
                if (selection) {
                    for (size_t j = 0; j < sel; ++j) {
                        const int32_t b = topk[(t * num_kv_heads + g) * sel + j];
                        if (b < 0) continue;
                        const size_t lo = static_cast<size_t>(b) * BS;
                        const size_t hi = std::min(lo + BS, t + 1);
                        if (hi > lo) ranges.emplace_back(lo, hi);
                    }
                } else {
                    const size_t lo = t >= win ? t - win + 1 : 0;
                    ranges.emplace_back(lo, t + 1);
                }
                for (auto &r : ranges) {
                    for (size_t tt = r.first; tt < r.second; ++tt) {
                        float a = 0.0f;
                        for (size_t d = 0; d < head_dim; ++d) {
                            a += read_scalar(&qh[(t * num_heads + h) * head_dim * esq + d * esq],
                                             q->dtype()) *
                                 read_scalar(&kh[(tt * num_kv_heads + g) * head_dim * esv + d * esv],
                                             k->dtype());
                        }
                        mx = std::max(mx, a * scale);
                    }
                }
                float ssum = 0.0f;
                for (auto &r : ranges) {
                    for (size_t tt = r.first; tt < r.second; ++tt) {
                        float a = 0.0f;
                        for (size_t d = 0; d < head_dim; ++d) {
                            a += read_scalar(&qh[(t * num_heads + h) * head_dim * esq + d * esq],
                                             q->dtype()) *
                                 read_scalar(&kh[(tt * num_kv_heads + g) * head_dim * esv + d * esv],
                                             k->dtype());
                        }
                        ssum += std::exp(a * scale - mx);
                    }
                }
                const float isum = ssum > 0.0f ? 1.0f / ssum : 0.0f;
                for (auto &r : ranges) {
                    for (size_t tt = r.first; tt < r.second; ++tt) {
                        float a = 0.0f;
                        for (size_t d = 0; d < head_dim; ++d) {
                            a += read_scalar(&qh[(t * num_heads + h) * head_dim * esq + d * esq],
                                             q->dtype()) *
                                 read_scalar(&kh[(tt * num_kv_heads + g) * head_dim * esv + d * esv],
                                             k->dtype());
                        }
                        const float p = std::exp(a * scale - mx) * isum;
                        for (size_t d = 0; d < head_dim; ++d) {
                            out[d] += p * read_scalar(&vh[(tt * num_kv_heads + g) * head_dim * esv + d * esv],
                                                      v->dtype());
                        }
                    }
                }
                return out;
            };
            std::vector<float> oslc = attn(true);
            std::vector<float> oswa = attn(false);
            const float g0 = read_scalar(&gh[(t * 3 + 0) * num_heads * esg + h * esg], gates->dtype());
            const float g1 = read_scalar(&gh[(t * 3 + 1) * num_heads * esg + h * esg], gates->dtype());
            const float g2 = read_scalar(&gh[(t * 3 + 2) * num_heads * esg + h * esg], gates->dtype());
            for (size_t d = 0; d < head_dim; ++d) {
                const float val = g0 * ocmp[d] + g1 * oslc[d] + g2 * oswa[d];
                write_scalar(&oh[((t * num_heads + h) * head_dim + d) * esv],
                             v->dtype(), val);
            }
        }
    }
    auto out = make_device_tensor(runtime, {T, num_heads, head_dim}, v->dtype(), oh);
    static std::atomic<int> host_calls{0};
    if (std::getenv("VIDEONSA_ACLNN_DUMP_DIR") && host_calls.fetch_add(1) == 0) {
        dump_tensor_f32(runtime, out, std::string(std::getenv("VIDEONSA_ACLNN_DUMP_DIR")),
                        "o_nsa_host");
    }
    return out;
}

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
                                int64_t block_size, int64_t window_size, float scale) {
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
    if (!g_nsa_executed_logged.exchange(true)) {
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

    // Diagnostics (default off): phase split of the batched path.
    const bool bt_on = std::getenv("VIDEONSA_BATCH_TIME") != nullptr;
    static std::atomic<int> bt_calls{0};
    const bool bt_print = bt_on && bt_calls.fetch_add(1) < 4;
    std::chrono::steady_clock::time_point bt_last = std::chrono::steady_clock::now();
    double bt_prep = 0.0, bt_cmp = 0.0, bt_flash = 0.0, bt_tail = 0.0;
    auto bt_mark = [&](double &slot) {
        if (!bt_on) return;
        runtime.syncStream();
        const auto now = std::chrono::steady_clock::now();
        slot += std::chrono::duration<double, std::milli>(now - bt_last).count();
        bt_last = now;
    };

    // Per-shape cache: A and the compression mask only depend on the segment
    // geometry, which is constant across layers within a prefill step.
    struct BatchCache {
        std::vector<std::int32_t> lens;
        size_t T = 0;
        size_t C = 0;
        Tensor avg;   // [C, T]
        Tensor mask;  // [T, 1, C]
    };
    static BatchCache batch_cache;
    static std::mutex batch_cache_mutex;
    {
        std::lock_guard<std::mutex> lock(batch_cache_mutex);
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
    }
    const Tensor avg = batch_cache.avg;
    const Tensor mask = batch_cache.mask;

    // q/k are used at their native head_dim: the 192-wide padding only exists
    // for the ACLNN descriptors and its extra columns are all zero, so the
    // compression scores are identical either way.
    auto zeros8 = Tensor::empty(runtime, {T, 8, head_dim}, q->dtype());
    fill_zero(runtime, zeros8);
    auto q64 = infinilm::execution::cat_alloc(runtime, {q, q, zeros8}, 1);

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
    bt_mark(bt_prep);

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
        infinilm::execution::submit<infini::ops::internal::Softmax>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::internal::Softmax::DefaultConfig(dev), masked, -1, false, p_cmp);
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
    bt_mark(bt_cmp);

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
    {
        const std::vector<int64_t> full{-1, -1};
        infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Config::Automatic(), q64_c, k_c, v_c, cu_q, cu_k,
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
            infini::ops::Config::Automatic(), q64_c, k_c, v_c, cu_q, cu_k,
            std::optional<Tensor>{}, std::optional<Tensor>{},
            static_cast<int64_t>(T), static_cast<int64_t>(T), 0.0,
            std::optional<double>{static_cast<double>(scale)}, true, win, 0.0,
            false, false, o_swa64, std::optional<Tensor>{}, std::optional<Tensor>{});
    }

    bt_mark(bt_flash);
    // Official head pairing: the 64-head layout duplicates the 28 real heads,
    // and the reference averages the two copies of every branch.
    auto half = Tensor::empty(runtime, {1}, q->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Fill::DefaultConfig(dev), half, 0.5, half);
    auto pair_avg = [&](const Tensor &t64) {
        auto f = t64->narrow({{1, 0, num_heads}});
        auto c = t64->narrow({{1, num_heads, num_heads}});
        auto s = Tensor::empty(runtime, {T, num_heads, head_dim}, q->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(dev), f, c, s);
        auto o = Tensor::empty(runtime, {T, num_heads, head_dim}, q->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Mul::DefaultConfig(dev), s, half, o);
        return o;
    };
    auto c28 = pair_avg(o_cmp);
    auto o_slc = pair_avg(o_slc64);
    auto o_swa = pair_avg(o_swa64);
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
    bt_mark(bt_tail);
    if (bt_print) {
        std::fprintf(stderr, "[NSAB_T] T=%zu C=%zu prep=%.2f kcmp=%.2f cmp=%.2f flash=%.2f tail=%.2f sum=%.2f\n",
                     T, C, bt_prep, 0.0, bt_cmp, bt_flash, bt_tail,
                     bt_prep + bt_cmp + bt_flash + bt_tail);
        std::fflush(stderr);
    }
    static std::atomic<int> parity_calls{0};
    if (parity_calls.fetch_add(1) < 3 && std::getenv("VIDEONSA_BATCH_PARITY")) {
        runtime.syncStream();
        // Per-branch parity: isolate compression / selection / window by
        // feeding one-hot gates to the per-segment reference and comparing it
        // with the corresponding batched branch.
        // Decompose branch 1: does per-segment dense match the ACLNN sparse
        // kernel, and does the multi-sequence varlen call match per-segment?
        {
            auto cu1 = Tensor::empty(runtime, {2}, DataType::kInt32);
            int32_t h1[2] = {0, static_cast<int32_t>(seg_lens[0])};
            runtime.memcpyH2D(cu1->data(), h1, sizeof(h1), false);
            auto flash_seg = [&](const Tensor &qq, const Tensor &kk, const Tensor &vv,
                                 int64_t L, const std::vector<int64_t> &win) {
                auto o = Tensor::empty(runtime, {L, num_heads, head_dim}, qq->dtype());
                infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Config::Automatic(), qq->contiguous(runtime),
                    kk->contiguous(runtime), vv->contiguous(runtime), cu1, cu1,
                    std::optional<Tensor>{}, std::optional<Tensor>{}, L, L, 0.0,
                    std::optional<double>{static_cast<double>(scale)}, true, win, 0.0,
                    false, false, o, std::optional<Tensor>{}, std::optional<Tensor>{});
                return o;
            };
            auto diff = [&](const Tensor &a, const Tensor &b, const char *tag) {
                runtime.syncStream();
                std::vector<std::uint8_t> ab(a->nbytes()), bb(b->nbytes());
                runtime.memcpyD2H(ab.data(), a->data(), ab.size());
                runtime.memcpyD2H(bb.data(), b->data(), bb.size());
                double maxd = 0.0, sum = 0.0;
                const size_t n = std::min(ab.size(), bb.size()) / es;
                for (size_t i = 0; i < n; ++i) {
                    const float x = read_scalar(&ab[i * es], q->dtype());
                    const float y = read_scalar(&bb[i * es], q->dtype());
                    maxd = std::max(maxd, static_cast<double>(std::fabs(x - y)));
                    sum += std::fabs(x - y);
                }
                std::fprintf(stderr, "[PARITY2] %s maxdiff=%.5f meandiff=%.6f\n",
                             tag, maxd, sum / static_cast<double>(n));
                std::fflush(stderr);
            };
            const size_t L0 = static_cast<size_t>(seg_lens[0]);
            std::vector<std::uint8_t> gv1(static_cast<size_t>(T) * 3 * num_heads * es, 0);
            for (size_t t = 0; t < T; ++t)
                for (size_t h = 0; h < num_heads; ++h)
                    write_scalar(&gv1[((t * 3 + 1) * num_heads + h) * es], q->dtype(), 1.0f);
            auto gates1 = make_device_tensor(runtime, {T, 3, num_heads}, q->dtype(), gv1);
            auto ref1 = nsa_prefill_device_official(
                runtime, q->narrow({{0, 0, L0}}), k->narrow({{0, 0, L0}}),
                v->narrow({{0, 0, L0}}), gates1->narrow({{0, 0, L0}}),
                num_heads, num_kv_heads, head_dim, block_size,
                static_cast<int64_t>(32), window_size, scale);
            auto dense_seg = flash_seg(q->narrow({{0, 0, L0}}), k->narrow({{0, 0, L0}}),
                                       v->narrow({{0, 0, L0}}), static_cast<int64_t>(L0),
                                       std::vector<int64_t>{-1, -1});
            diff(ref1, dense_seg, "aclnn_vs_dense_per_seg");
            diff(o_slc->narrow({{0, 0, L0}}), dense_seg, "varlen_vs_perseg");

            // Exact float32 host reference on a window of query rows, to see
            // which device path is faithful.
            {
                const size_t G = num_heads / num_kv_heads;
                const size_t r0 = 128, rn = 32;
                auto q0 = q->narrow({{0, 0, L0}})->contiguous(runtime);
                auto k0 = k->narrow({{0, 0, L0}})->contiguous(runtime);
                auto v0 = v->narrow({{0, 0, L0}})->contiguous(runtime);
                runtime.syncStream();
                std::vector<std::uint8_t> qh(q0->nbytes()), kh(k0->nbytes()), vh(v0->nbytes());
                runtime.memcpyD2H(qh.data(), q0->data(), qh.size());
                runtime.memcpyD2H(kh.data(), k0->data(), kh.size());
                runtime.memcpyD2H(vh.data(), v0->data(), vh.size());
                auto at = [&](const std::vector<std::uint8_t> &buf, size_t idx) {
                    return read_scalar(&buf[idx * es], q->dtype());
                };
                std::vector<float> href(rn * num_heads * head_dim, 0.0f);
                std::vector<float> sc(L0, 0.0f);
                for (size_t ri = 0; ri < rn; ++ri) {
                    const size_t t = r0 + ri;
                    for (size_t h = 0; h < num_heads; ++h) {
                        const size_t g = h / G;
                        float mx = -std::numeric_limits<float>::infinity();
                        for (size_t tt = 0; tt <= t; ++tt) {
                            float a = 0.0f;
                            for (size_t d = 0; d < head_dim; ++d) {
                                a += at(qh, (t * num_heads + h) * head_dim + d) *
                                     at(kh, (tt * num_kv_heads + g) * head_dim + d);
                            }
                            sc[tt] = a * scale;
                            mx = std::max(mx, sc[tt]);
                        }
                        float sum = 0.0f;
                        for (size_t tt = 0; tt <= t; ++tt) sum += std::exp(sc[tt] - mx);
                        const float inv = 1.0f / sum;
                        for (size_t d = 0; d < head_dim; ++d) {
                            float acc = 0.0f;
                            for (size_t tt = 0; tt <= t; ++tt) {
                                acc += std::exp(sc[tt] - mx) * inv *
                                       at(vh, (tt * num_kv_heads + g) * head_dim + d);
                            }
                            href[(ri * num_heads + h) * head_dim + d] = acc;
                        }
                    }
                }
                auto cmp_host = [&](const Tensor &dev, const char *tag) {
                    runtime.syncStream();
                    std::vector<std::uint8_t> db(dev->nbytes());
                    runtime.memcpyD2H(db.data(), dev->data(), db.size());
                    double maxd = 0.0, sum = 0.0;
                    for (size_t ri = 0; ri < rn; ++ri) {
                        for (size_t h = 0; h < num_heads; ++h) {
                            for (size_t d = 0; d < head_dim; ++d) {
                                const float x = at(db, ((r0 + ri) * num_heads + h) * head_dim + d);
                                const float y = href[(ri * num_heads + h) * head_dim + d];
                                maxd = std::max(maxd, static_cast<double>(std::fabs(x - y)));
                                sum += std::fabs(x - y);
                            }
                        }
                    }
                    const size_t n = rn * num_heads * head_dim;
                    std::fprintf(stderr, "[PARITY3] %s maxdiff=%.5f meandiff=%.6f\n",
                                 tag, maxd, sum / static_cast<double>(n));
                    std::fflush(stderr);
                };
                cmp_host(nsa_prefill_device_official(
                             runtime, q0, k0, v0, gates1->narrow({{0, 0, L0}}),
                             num_heads, num_kv_heads, head_dim, block_size,
                             static_cast<int64_t>(32), window_size, scale),
                         "host_vs_aclnn");
                cmp_host(dense_seg, "host_vs_flash_perseg");
                cmp_host(o_slc, "host_vs_flash_varlen");
                // Same varlen call but with max_seqlen set to the packed total.
                auto o_tot = Tensor::empty(runtime, {T, num_heads, head_dim}, q->dtype());
                infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Config::Automatic(), q->contiguous(runtime),
                    k->contiguous(runtime), v->contiguous(runtime), cu_q, cu_k,
                    std::optional<Tensor>{}, std::optional<Tensor>{},
                    static_cast<int64_t>(T), static_cast<int64_t>(T), 0.0,
                    std::optional<double>{static_cast<double>(scale)}, true,
                    std::vector<int64_t>{-1, -1}, 0.0, false, false, o_tot,
                    std::optional<Tensor>{}, std::optional<Tensor>{});
                cmp_host(o_tot, "host_vs_flash_varlen_maxtot");
            }
        }
        std::vector<std::uint8_t> gv(static_cast<size_t>(T) * 3 * num_heads * es, 0);
        for (size_t b = 0; b < 3; ++b) {
            std::fill(gv.begin(), gv.end(), 0);
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < num_heads; ++h) {
                    write_scalar(&gv[((t * 3 + b) * num_heads + h) * es], q->dtype(), 1.0f);
                }
            }
            auto gates_b = make_device_tensor(runtime, {T, 3, num_heads}, q->dtype(), gv);
            const Tensor got_full = (b == 0) ? c28 : (b == 1 ? o_slc : o_swa);
            for (size_t s = 0; s < S && s < 2; ++s) {
                const size_t o = static_cast<size_t>(offs[s]);
                const size_t L = static_cast<size_t>(seg_lens[s]);
                auto ref = nsa_prefill_device_official(
                    runtime, q->narrow({{0, o, L}}), k->narrow({{0, o, L}}),
                    v->narrow({{0, o, L}}), gates_b->narrow({{0, o, L}}),
                    num_heads, num_kv_heads, head_dim, block_size,
                    static_cast<int64_t>(32), window_size, scale);
                auto got = got_full->narrow({{0, o, L}});
                runtime.syncStream();
                std::vector<std::uint8_t> rb(ref->nbytes()), gb(got->nbytes());
                runtime.memcpyD2H(rb.data(), ref->data(), rb.size());
                runtime.memcpyD2H(gb.data(), got->data(), gb.size());
                double maxd = 0.0, sum = 0.0, refmax = 0.0;
                const size_t n = rb.size() / es;
                for (size_t i = 0; i < n; ++i) {
                    const float a = read_scalar(&rb[i * es], q->dtype());
                    const float bb = read_scalar(&gb[i * es], q->dtype());
                    maxd = std::max(maxd, static_cast<double>(std::fabs(a - bb)));
                    sum += std::fabs(a - bb);
                    refmax = std::max(refmax, static_cast<double>(std::fabs(a)));
                }
                std::fprintf(stderr,
                             "[PARITY] branch=%zu seg=%zu L=%zu maxdiff=%.5f meandiff=%.6f ref_absmax=%.3f\n",
                             b, s, L, maxd, sum / static_cast<double>(n), refmax);
                std::fflush(stderr);
            }
        }
    }
    return out;
}

Tensor nsa_prefill_aclnn(Runtime &runtime, const Tensor &q, const Tensor &k, const Tensor &v,
                         const Tensor &gates, size_t num_heads, size_t num_kv_heads,
                         size_t head_dim, int64_t block_size, int64_t select_blocks,
                         int64_t window_size, float scale) {
    // Single NSA implementation: the official device path (global-64).
    // host / per-group device / default-fused dispatch is intentionally dropped.
    if (!g_nsa_executed_logged.exchange(true)) {
        std::fprintf(stderr, "[VNSA] nsa_check executed=1 path=official_global64\n");
    }
    auto dev_out = nsa_prefill_device_official(runtime, q, k, v, gates, num_heads,
                                               num_kv_heads, head_dim, block_size,
                                               select_blocks, window_size, scale);
    if (const char *dd = std::getenv("VIDEONSA_NSA_DUMP_DIR")) {
        runtime.syncStream();
        static std::atomic<int> dump_cnt{0};
        if (dump_cnt.fetch_add(1) == 0) {
            dump_tensor_f32(runtime, q, dd, "in_q");
            dump_tensor_f32(runtime, k, dd, "in_k");
            dump_tensor_f32(runtime, v, dd, "in_v");
            dump_tensor_f32(runtime, gates, dd, "in_gates");
            dump_tensor_f32(runtime, dev_out, dd, "out_dev");
        }
    }
    return dev_out;
    // ---- unreachable legacy dispatch kept temporarily for reference ----
    // Correctness-first fully host NSA path (compression + topk + selection +
    // window + gate).  Used to validate/repair the fused ACLNN branches.
    if (const char *impl = std::getenv("VIDEONSA_PREFILL_IMPL")) {
        if (std::string(impl) == "official") {
            return nsa_prefill_device_official(runtime, q, k, v, gates, num_heads,
                                               num_kv_heads, head_dim, block_size,
                                               select_blocks, window_size, scale);
        }
        if (std::string(impl) == "device") {
            return nsa_prefill_device(runtime, q, k, v, gates, num_heads,
                                      num_kv_heads, head_dim, block_size,
                                      select_blocks, window_size, scale);
        }
        if (std::string(impl) == "host") {
            return host_nsa_forward(runtime, q, k, v, gates, num_heads,
                                    num_kv_heads, head_dim, block_size,
                                    select_blocks, window_size, scale);
        }
    }
    if (std::getenv("VIDEONSA_ACLNN_HOST_ALL")) {
        return host_nsa_forward(runtime, q, k, v, gates, num_heads, num_kv_heads,
                                head_dim, block_size, select_blocks, window_size, scale);
    }
    // The aclnn operators hold process-level state and are not re-entrant on
    // the same device context; serialize them.  The caller falls back to its
    // dense path if this throws.
    if (g_aclnn_disabled.load()) {
        throw std::runtime_error("nsa_prefill_aclnn disabled after a previous failure");
    }
    const char *max_calls_env = std::getenv("VIDEONSA_ACLNN_MAX_CALLS");
    const std::uint64_t max_calls = max_calls_env ? std::strtoull(max_calls_env, nullptr, 10) : 4000;
    const std::uint64_t call_index = g_aclnn_calls.fetch_add(1);
    if (call_index >= max_calls) {
        g_aclnn_budget_exhausted.store(true);
        g_aclnn_disabled.store(true);
        throw std::runtime_error("nsa_prefill_aclnn call budget exhausted");
    }
    static std::mutex aclnn_mutex;
    std::lock_guard<std::mutex> lock(aclnn_mutex);
    aclrtContext previous_context = nullptr;
    aclrtGetCurrentContext(&previous_context);
    int32_t current_device = -1;
    bool switched_device = false;
    if (aclrtGetDevice(&current_device) != ACL_SUCCESS || current_device < 0) {
        int32_t device_index = static_cast<int32_t>(runtime.device().index());
        if (device_index < 0) device_index = 0;
        if (aclrtSetDevice(device_index) == ACL_SUCCESS) switched_device = true;
    }
    struct ContextRestore {
        aclrtContext ctx = nullptr;
        ~ContextRestore() {
            if (ctx != nullptr) aclrtSetCurrentContext(ctx);
        }
    } context_restore{previous_context};
    (void)switched_device;
    const size_t seq = q->size(0);
    const size_t group = num_heads / num_kv_heads;
    const size_t es = dtype_size(q->dtype());
    // aclnnFlashAttentionScore's attenMask is read in 128-column tiles: with an
    // unaligned S2 the mask is misinterpreted beyond column 128 (verified: the
    // selection/window branches matched the CPU reference exactly for rows
    // <128 and diverged afterwards).  Pad the flash inputs/mask to a multiple
    // of 128 rows/columns; padded entries are zero q/k/v and mask=1 (excluded).
    const size_t flash_seq = ((seq + 127) / 128) * 128;
    const bool pad_flash = flash_seq != seq;
    const bool device_repack = use_device_repack() && !pad_flash;
    if (std::getenv("VIDEONSA_ACLNN_DBG")) {
        std::fprintf(stderr, "[ACLNN] prefill seq=%zu H=%zu G=%zu D=%zu bs=%lld sel=%lld win=%lld\n",
                     seq, num_heads, num_kv_heads, head_dim,
                     static_cast<long long>(block_size), static_cast<long long>(select_blocks),
                     static_cast<long long>(window_size));
    }

    auto inputs = build_padded_inputs(runtime, q, k, v, num_heads, num_kv_heads, head_dim,
                                      device_repack);
    std::vector<std::int32_t> topk_host;
    int64_t effective_select = 0;
    auto o_cmp = compress_and_topk(runtime, inputs, seq, num_heads, num_kv_heads, head_dim,
                                   block_size, select_blocks, scale, topk_host, effective_select);
    // The ACLNN kernel writes attention_out with raw N-major offsets:
    //   out[(n2*S1 + s1)*gSize + g] * D
    // even though the aclTensor descriptor is [S1, N, D].  Reorder to the
    // [S1, N, D] layout expected by the gate combine.  Without this the
    // compression branch is applied to the wrong heads (images hallucinate).
    if (std::getenv("VIDEONSA_ACLNN_CMP_TRANSPOSE") != nullptr) {
        const size_t padded_heads = num_kv_heads * kPadGroup;
        o_cmp = o_cmp->view({(infinilm::runtime::Size)num_kv_heads,
                             (infinilm::runtime::Size)seq,
                             (infinilm::runtime::Size)kPadGroup,
                             (infinilm::runtime::Size)head_dim})
                     ->permute({1, 0, 2, 3})
                     ->contiguous(runtime)
                     ->view({(infinilm::runtime::Size)seq,
                             (infinilm::runtime::Size)padded_heads,
                             (infinilm::runtime::Size)head_dim});
    }
    if (std::getenv("VIDEONSA_ACLNN_DBG")) {
        std::fprintf(stderr, "[ACLNN] compress ok C=%lld sel=%lld\n",
                     static_cast<long long>((seq + block_size - 1) / block_size),
                     static_cast<long long>(effective_select));
    }

    const int64_t compress_blocks = static_cast<int64_t>((seq + block_size - 1) / block_size);

    // Selected-block attention, per KV group (group=7 heads, no GQA in aclnn).
    const size_t sel_group = 8;
    auto q4 = q->view({1, seq, num_heads, head_dim});
    auto k4 = k->view({1, seq, num_kv_heads, head_dim});
    auto v4 = v->view({1, seq, num_kv_heads, head_dim});
    Tensor qg_dev, kg_dev, vg_dev, o_slc, o_slc4;
    std::vector<std::uint8_t> slc_host;
    std::vector<std::uint8_t> q_host, k_host, v_host;
    if (device_repack) {
        q4 = q->view({1, seq, num_heads, head_dim});
        k4 = k->view({1, seq, num_kv_heads, head_dim});
        v4 = v->view({1, seq, num_kv_heads, head_dim});
        // Head 7 of each 8-head group must be zero; qg_dev is reused.
        qg_dev = make_zeros(runtime, {1, seq, sel_group, head_dim}, q->dtype());
        kg_dev = Tensor::empty(runtime, {1, seq, sel_group, head_dim}, k->dtype());
        vg_dev = Tensor::empty(runtime, {1, seq, sel_group, head_dim}, v->dtype());
        o_slc = Tensor::empty(runtime, {seq, num_heads, head_dim}, q->dtype());
        o_slc4 = o_slc->view({1, seq, num_heads, head_dim});
    } else {
        slc_host.assign(1 * seq * num_heads * head_dim * es, 0);
        q_host.resize(q->nbytes());
        k_host.resize(k->nbytes());
        v_host.resize(v->nbytes());
        runtime.memcpyD2H(q_host.data(), q->data(), q_host.size());
        runtime.memcpyD2H(k_host.data(), k->data(), k_host.size());
        runtime.memcpyD2H(v_host.data(), v->data(), v_host.size());
    }
    for (size_t g = 0; g < num_kv_heads; ++g) {
        Tensor q_t, k_t, v_t;
        if (device_repack) {
            fill_group_inputs_device(runtime, q4, k4, v4, g, group, sel_group,
                                     qg_dev, kg_dev, vg_dev);
            q_t = qg_dev;
            k_t = kg_dev;
            v_t = vg_dev;
        } else {
            std::vector<std::uint8_t> qg(flash_seq * sel_group * head_dim * es, 0);
            std::vector<std::uint8_t> kg(flash_seq * sel_group * head_dim * es, 0);
            std::vector<std::uint8_t> vg(flash_seq * sel_group * head_dim * es, 0);
            for (size_t t = 0; t < seq; ++t) {
                for (size_t j = 0; j < sel_group; ++j) {
                    if (j < group) {
                        std::memcpy(&qg[(t * sel_group + j) * head_dim * es],
                                    &q_host[(t * num_heads + g * group + j) * head_dim * es],
                                    head_dim * es);
                    }
                    std::memcpy(&kg[(t * sel_group + j) * head_dim * es],
                                &k_host[(t * num_kv_heads + g) * head_dim * es],
                                head_dim * es);
                    std::memcpy(&vg[(t * sel_group + j) * head_dim * es],
                                &v_host[(t * num_kv_heads + g) * head_dim * es],
                                head_dim * es);
                }
            }
            q_t = make_device_tensor(runtime, {1, flash_seq, sel_group, head_dim}, q->dtype(), qg);
            k_t = make_device_tensor(runtime, {1, flash_seq, sel_group, head_dim}, q->dtype(), kg);
            v_t = make_device_tensor(runtime, {1, flash_seq, sel_group, head_dim}, q->dtype(), vg);
        }

        std::vector<std::uint8_t> mask(flash_seq * flash_seq, 1);
        for (size_t t = 0; t < seq; ++t) {
            bool any = false;
            for (int64_t j = 0; j < effective_select; ++j) {
                // The ACLNN kernel writes topk_indices_out using its raw GM
                // offsets.  Which major order that is depends on the external
                // descriptor the host accepted; expose both layouts for A/B.
                const bool topk_s1_read = std::getenv("VIDEONSA_ACLNN_TOPK_S1_READ") != nullptr;
                const int32_t b = topk_s1_read
                    ? topk_host[(t * num_kv_heads + g) * effective_select + j]
                    : topk_host[(g * seq + t) * effective_select + j];
                if (b < 0 || b >= compress_blocks) continue;
                const int64_t lo = static_cast<int64_t>(b) * block_size;
                const int64_t hi = std::min<int64_t>(lo + block_size, static_cast<int64_t>(seq));
                // Selected tokens are causal; the valid range is [lo, min(hi,t+1)).
                const int64_t end = std::min<int64_t>(hi, static_cast<int64_t>(t) + 1);
                if (end > lo) {
                    std::memset(&mask[t * flash_seq + static_cast<size_t>(lo)], 0,
                                static_cast<size_t>(end - lo));
                    any = true;
                }
            }
            if (!any) {
                mask[t * flash_seq + t] = 0;
            }
        }
        auto mask_t = make_device_tensor(runtime, {1, 1, flash_seq, flash_seq}, DataType::kUInt8, mask);
        if (call_index == 0 && g == 0) {
            if (const char *d = std::getenv("VIDEONSA_ACLNN_DUMP_DIR")) {
                dump_u8(d, "mask_slc", mask);
            }
        }
        auto out = flash_masked(runtime, q_t, k_t, v_t, mask_t, static_cast<int64_t>(sel_group), scale);

        if (device_repack) {
            copy_group_output_device(runtime, out, o_slc4, g, group);
        } else {
            std::vector<std::uint8_t> out_host(out->nbytes());
            runtime.memcpyD2H(out_host.data(), out->data(), out_host.size());
            for (size_t t = 0; t < seq; ++t) {
                for (size_t j = 0; j < group; ++j) {
                    std::memcpy(&slc_host[(t * num_heads + g * group + j) * head_dim * es],
                                &out_host[(t * sel_group + j) * head_dim * es], head_dim * es);
                }
            }
        }
    }
    if (std::getenv("VIDEONSA_ACLNN_DBG")) std::fprintf(stderr, "[ACLNN] selection ok\n");
    if (!device_repack) {
        o_slc = make_device_tensor(runtime, {seq, num_heads, head_dim}, q->dtype(), slc_host);
    }

    // Sliding-window branch: causal, last `window_size` tokens (native GQA).
    if (std::getenv("VIDEONSA_ACLNN_DBG")) std::fprintf(stderr, "[ACLNN] window start\n");
    // Window branch also uses aclnnFlashAttentionScore (8-head groups) with a
    // causal sliding-window mask.  FlashAttnVarlenFunc's window path has no
    // provider for some seq lengths on this stack.
    std::vector<std::uint8_t> swa_host;
    Tensor o_swa, o_swa4;
    if (device_repack) {
        o_swa = Tensor::empty(runtime, {seq, num_heads, head_dim}, q->dtype());
        o_swa4 = o_swa->view({1, seq, num_heads, head_dim});
    } else {
        swa_host.assign(1 * seq * num_heads * head_dim * es, 0);
    }
    for (size_t g = 0; g < num_kv_heads; ++g) {
        Tensor q_t, k_t, v_t;
        if (device_repack) {
            fill_group_inputs_device(runtime, q4, k4, v4, g, group, sel_group,
                                     qg_dev, kg_dev, vg_dev);
            q_t = qg_dev;
            k_t = kg_dev;
            v_t = vg_dev;
        } else {
            std::vector<std::uint8_t> qg(flash_seq * sel_group * head_dim * es, 0);
            std::vector<std::uint8_t> kg(flash_seq * sel_group * head_dim * es, 0);
            std::vector<std::uint8_t> vg(flash_seq * sel_group * head_dim * es, 0);
            for (size_t t = 0; t < seq; ++t) {
                for (size_t j = 0; j < sel_group; ++j) {
                    if (j < group) {
                        std::memcpy(&qg[(t * sel_group + j) * head_dim * es],
                                    &q_host[(t * num_heads + g * group + j) * head_dim * es],
                                    head_dim * es);
                    }
                    std::memcpy(&kg[(t * sel_group + j) * head_dim * es],
                                &k_host[(t * num_kv_heads + g) * head_dim * es], head_dim * es);
                    std::memcpy(&vg[(t * sel_group + j) * head_dim * es],
                                &v_host[(t * num_kv_heads + g) * head_dim * es], head_dim * es);
                }
            }
            q_t = make_device_tensor(runtime, {1, flash_seq, sel_group, head_dim}, q->dtype(), qg);
            k_t = make_device_tensor(runtime, {1, flash_seq, sel_group, head_dim}, q->dtype(), kg);
            v_t = make_device_tensor(runtime, {1, flash_seq, sel_group, head_dim}, q->dtype(), vg);
        }
        std::vector<std::uint8_t> wmask(flash_seq * flash_seq, 1);
        for (size_t t = 0; t < seq; ++t) {
            const int64_t begin = std::max<int64_t>(0, static_cast<int64_t>(t) - window_size + 1);
            std::memset(&wmask[t * flash_seq + static_cast<size_t>(begin)], 0,
                        static_cast<size_t>(static_cast<int64_t>(t) - begin + 1));
        }
        auto m_t = make_device_tensor(runtime, {1, 1, flash_seq, flash_seq}, DataType::kUInt8, wmask);
        if (call_index == 0 && g == 0) {
            if (const char *d = std::getenv("VIDEONSA_ACLNN_DUMP_DIR")) {
                dump_u8(d, "mask_swa", wmask);
            }
        }
        auto out = flash_masked(runtime, q_t, k_t, v_t, m_t, static_cast<int64_t>(sel_group), scale);
        if (device_repack) {
            copy_group_output_device(runtime, out, o_swa4, g, group);
        } else {
            std::vector<std::uint8_t> out_host(out->nbytes());
            runtime.memcpyD2H(out_host.data(), out->data(), out_host.size());
            for (size_t t = 0; t < seq; ++t) {
                for (size_t j = 0; j < group; ++j) {
                    std::memcpy(&swa_host[(t * num_heads + g * group + j) * head_dim * es],
                                &out_host[(t * sel_group + j) * head_dim * es], head_dim * es);
                }
            }
        }
    }
    if (!device_repack) {
        o_swa = make_device_tensor(runtime, {seq, num_heads, head_dim}, q->dtype(), swa_host);
    }
    if (std::getenv("VIDEONSA_ACLNN_DBG")) std::fprintf(stderr, "[ACLNN] window ok\n");

    // Optional debug zeroing of single branches (locate a bad branch quickly).
    if (env_flag("VIDEONSA_ACLNN_ZERO_CMP")) fill_zero(runtime, o_cmp);
    if (env_flag("VIDEONSA_ACLNN_ZERO_SLC")) fill_zero(runtime, o_slc);
    if (env_flag("VIDEONSA_ACLNN_ZERO_SWA")) fill_zero(runtime, o_swa);

    const char *dump_dir_env = std::getenv("VIDEONSA_ACLNN_DUMP_DIR");
    if (dump_dir_env != nullptr && call_index == 0) {
        const std::string dir(dump_dir_env);
        dump_tensor_f32(runtime, gates, dir, "gates");
        dump_tensor_f32(runtime, q, dir, "q");
        dump_tensor_f32(runtime, k, dir, "k");
        dump_tensor_f32(runtime, v, dir, "v");
        dump_tensor_f32(runtime, o_cmp, dir, "o_cmp");
        dump_tensor_f32(runtime, o_slc, dir, "o_slc");
        dump_tensor_f32(runtime, o_swa, dir, "o_swa");
        dump_i32(dir, "topk", topk_host);
        std::fprintf(stderr, "[ACLNN] dumped tensors seq=%zu H=%zu C=%lld sel=%lld dir=%s\n",
                     seq, num_heads,
                     static_cast<long long>((seq + block_size - 1) / block_size),
                     static_cast<long long>(effective_select), dump_dir_env);
    }

    // Gate combine: default device path; host scalar loop kept as fallback.
    if (use_device_gate()) {
        try {
            auto out = gate_combine_device(runtime, o_cmp, o_slc, o_swa, gates, seq,
                                           num_heads, num_kv_heads, group, head_dim);
            if (dump_dir_env != nullptr && call_index == 0) {
                dump_tensor_f32(runtime, out, std::string(dump_dir_env), "o_nsa");
            }
            if (std::getenv("VIDEONSA_ACLNN_DBG")) {
                std::fprintf(stderr, "[ACLNN] gate device ok\n");
            }
            return out;
        } catch (const std::exception &e) {
            if (std::getenv("VIDEONSA_ACLNN_DBG")) {
                std::fprintf(stderr, "[ACLNN] gate device failed: %s; host fallback\n", e.what());
            }
        }
    }

    // Gate combine on host (correctness-first; the caller adds dense text).
    std::vector<std::uint8_t> cmp_host(o_cmp->nbytes());
    std::vector<std::uint8_t> gate_host(gates->nbytes());
    runtime.memcpyD2H(cmp_host.data(), o_cmp->data(), cmp_host.size());
    runtime.memcpyD2H(swa_host.data(), o_swa->data(), swa_host.size());
    runtime.memcpyD2H(gate_host.data(), gates->data(), gate_host.size());

    std::vector<std::uint8_t> out_host(seq * num_heads * head_dim * es, 0);
    const size_t padded_heads = num_kv_heads * kPadGroup;
    for (size_t t = 0; t < seq; ++t) {
        for (size_t h = 0; h < num_heads; ++h) {
            const size_t g = h / group;
            const size_t j = h % group;
            const size_t cmp_head = g * kPadGroup + j;
            const float g0 = read_scalar(&gate_host[((t * 3 + 0) * num_heads + h) * es], gates->dtype());
            const float g1 = read_scalar(&gate_host[((t * 3 + 1) * num_heads + h) * es], gates->dtype());
            const float g2 = read_scalar(&gate_host[((t * 3 + 2) * num_heads + h) * es], gates->dtype());
            for (size_t d = 0; d < head_dim; ++d) {
                const float c = read_scalar(&cmp_host[(t * padded_heads + cmp_head) * head_dim * es + d * es],
                                            o_cmp->dtype());
                const float s = read_scalar(&slc_host[(t * num_heads + h) * head_dim * es + d * es],
                                            o_slc->dtype());
                const float w = read_scalar(&swa_host[(t * num_heads + h) * head_dim * es + d * es],
                                            o_swa->dtype());
                write_scalar(&out_host[(t * num_heads + h) * head_dim * es + d * es],
                             q->dtype(), g0 * c + g1 * s + g2 * w);
            }
        }
    }
    auto host_out = make_device_tensor(runtime, {seq, num_heads, head_dim}, q->dtype(), out_host);
    if (dump_dir_env != nullptr && call_index == 0) {
        dump_tensor_f32(runtime, host_out, std::string(dump_dir_env), "o_nsa");
    }
    return host_out;
}

} // namespace infinilm::models::videonsa


#else

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::videonsa {

infinilm::runtime::Tensor nsa_prefill_aclnn(
    infinilm::runtime::Runtime &, const infinilm::runtime::Tensor &,
    const infinilm::runtime::Tensor &, const infinilm::runtime::Tensor &,
    const infinilm::runtime::Tensor &, size_t, size_t, size_t, int64_t,
    int64_t, int64_t, float) {
    throw std::runtime_error("VideoNSA ACLNN requires an Ascend build");
}

infinilm::runtime::Tensor nsa_prefill_vision_batch(
    infinilm::runtime::Runtime &, const infinilm::runtime::Tensor &,
    const infinilm::runtime::Tensor &, const infinilm::runtime::Tensor &,
    const infinilm::runtime::Tensor &, const std::vector<std::int32_t> &,
    size_t, size_t, size_t, int64_t, int64_t, float) {
    throw std::runtime_error("VideoNSA ACLNN requires an Ascend build");
}

void nsa_aclnn_disable() {}
void nsa_aclnn_reset_budget() {}
void nsa_dump_tensor_f32(infinilm::runtime::Runtime &,
                         const infinilm::runtime::Tensor &,
                         const std::string &, const char *) {}

}  // namespace infinilm::models::videonsa

#endif
