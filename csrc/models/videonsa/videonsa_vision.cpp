#include "videonsa_vision.hpp"
#include "../../execution/tensor_expressions.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../layers/mlp/fused_activation.hpp"
#include "../../weights/weights.hpp"
#include "execution/submit.hpp"

#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>
#include "base/gelu.h"
#include "base/internal_softmax.h"
#include "base/rotary_embedding.h"
#include "base/take.h"
#include "base/flash_attn_varlen_func.h"
#include <atomic>

namespace infinilm::models::videonsa {

VideoNSAPatchEmbed::VideoNSAPatchEmbed(infinilm::runtime::Runtime &runtime, const nlohmann::json &config,
                                       const infinilm::runtime::DataType &dtype)
    : out_hidden_size_(config.value("hidden_size", 1280)),
      patch_dim_(config.value("in_channels", 3)
                 * config.value("temporal_patch_size", 2)
                 * config.value("patch_size", 14)
                 * config.value("patch_size", 14)) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("VideoNSAPatchEmbed construction requires eager Runtime");
    }
    try {
        proj_weight_ = infinilm::weights::Weight(runtime, {out_hidden_size_, patch_dim_}, dtype);
        this->bind_weight("proj_weight", proj_weight_);
        this->bind_weight("proj.weight", proj_weight_);

    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor VideoNSAPatchEmbed::forward(infinilm::runtime::Runtime &runtime,
                                                      const infinilm::runtime::Tensor &pixel_values) const {
    auto input = pixel_values->view({pixel_values->size(0), patch_dim_});
    return infinilm::layers::linear::dense_projection(runtime, input, proj_weight_.tensor(), std::nullopt);
}

VideoNSAVisionAttention::VideoNSAVisionAttention(infinilm::runtime::Runtime &runtime, const nlohmann::json &config,
                                                 const infinilm::runtime::DataType &dtype)
    : hidden_size_(config.value("hidden_size", 1280)),
      num_heads_(config.value("num_heads", 16)),
      head_dim_(num_heads_ ? hidden_size_ / num_heads_ : 0),
      scale_(1.0f / std::sqrt(static_cast<float>(head_dim_))) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("VideoNSAVisionAttention construction requires eager Runtime");
    }
    if (hidden_size_ == 0 || num_heads_ == 0 || hidden_size_ % num_heads_ != 0) {
        throw std::invalid_argument("VideoNSAVisionAttention requires valid head geometry");
    }
    try {
        qkv_ = this->bind_child("qkv", std::make_shared<std::remove_reference_t<decltype(*qkv_)>>(runtime, hidden_size_, 3 * hidden_size_, true, dtype));
        proj_ = this->bind_child("proj", std::make_shared<std::remove_reference_t<decltype(*proj_)>>(runtime, hidden_size_, hidden_size_, true, dtype));

    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor VideoNSAVisionAttention::forward(infinilm::runtime::Runtime &runtime,
                                                           const infinilm::runtime::Tensor &hidden_states,
                                                           const std::vector<int64_t> *cu_window_seqlens,
                                                           const infinilm::runtime::Tensor *rotary_cache,
                                                           const infinilm::runtime::Tensor *rotary_positions) const {
    const size_t seq_len = hidden_states->size(0);
    auto hidden = const_cast<infinilm::runtime::Tensor &>(hidden_states);
    auto qkv = qkv_->forward(runtime, hidden)->view({seq_len, 3, num_heads_, head_dim_});

    // Official Qwen2.5-VL vision blocks rotate q/k with a 2D (h,w) RoPE before
    // attention. Apply it once on the full [seq, heads, head_dim] q/k.
    auto q_all = qkv->narrow({{1, 0, 1}})->squeeze(1)->contiguous(runtime);
    auto k_all = qkv->narrow({{1, 1, 1}})->squeeze(1)->contiguous(runtime);
    if (rotary_cache != nullptr && rotary_positions != nullptr) {
        std::optional<infinilm::runtime::Tensor> k_opt = k_all;
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
            *rotary_positions, q_all, k_opt, *rotary_cache,
            static_cast<int64_t>(head_dim_), /*is_neox=*/true,
            static_cast<int64_t>(0), false);
        INFINILM_TRACE_OP(RotaryEmbedding, q_all);
    }

    auto run_dense = [&](size_t start, size_t len) -> infinilm::runtime::Tensor {
        auto q = q_all->narrow({{0, start, len}})->permute({1, 0, 2})->contiguous(runtime);
        auto k = k_all->narrow({{0, start, len}})->permute({1, 0, 2})->contiguous(runtime);
        auto v = qkv->narrow({{0, start, len}, {1, 2, 1}})->squeeze(1)->permute({1, 0, 2})->contiguous(runtime);

        auto q_flat = q->view({num_heads_, len, head_dim_});
        auto k_flat = k->view({num_heads_, len, head_dim_});
        auto v_flat = v->view({num_heads_, len, head_dim_});
        const auto key_transposed = k_flat->permute({0, 2, 1});
        auto attn_shape = q_flat->shape();
        attn_shape.back() = key_transposed->size(q_flat->ndim() - 1);
        auto attn = infinilm::runtime::Tensor::empty(runtime, attn_shape, q_flat->dtype());
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(runtime.device().type()), q_flat, key_transposed,
            std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{scale_},
            std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, attn);
        INFINILM_TRACE_OP(Gemm, attn);
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, infini::ops::Softmax::DefaultConfig(runtime.device().type()), attn, std::int64_t{-1}, std::optional<infini::ops::DataType>{}, attn);
        auto attention_output_shape = attn->shape();
        attention_output_shape.back() = v_flat->size(attn->ndim() - 1);
        auto attention_output = infinilm::runtime::Tensor::empty(runtime, attention_output_shape, attn->dtype());
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(runtime.device().type()), attn, v_flat,
            std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0f},
            std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, attention_output);
        INFINILM_TRACE_OP(Gemm, attention_output);
        return attention_output
            ->view({num_heads_, len, head_dim_})
            ->permute({1, 0, 2})
            ->contiguous(runtime)
            ->view({len, hidden_size_});
    };

    // Fast path: one varlen flash call covers every window (and every image for
    // the full-attention blocks).  The materialized-score path below issues one
    // GEMM chain per window, which dominates ViT time on Ascend (~20ms/block).
    // A single full-attention image has cu_seqlens == [0, N] (size 2).  Route it
    // through flash when materializing [heads, N, N] would exceed the score
    // budget; small images retain the validated dense path.
    static std::atomic<bool> flash_varlen_ok{true};
    const bool single_attention_segment =
        cu_window_seqlens != nullptr && cu_window_seqlens->size() == 2;
    const size_t dtype_bytes =
        (q_all->dtype() == infinilm::runtime::DataType::kFloat16
         || q_all->dtype() == infinilm::runtime::DataType::kBFloat16)
            ? 2u : 4u;
    const double dense_score_bytes =
        static_cast<double>(num_heads_) * static_cast<double>(seq_len)
        * static_cast<double>(seq_len) * static_cast<double>(dtype_bytes);
    constexpr double kDenseScoreBudgetBytes = 4.0 * 1024.0 * 1024.0 * 1024.0;
    const bool use_flash_for_dense_budget =
        single_attention_segment && dense_score_bytes > kDenseScoreBudgetBytes;
    if (use_flash_for_dense_budget && !flash_varlen_ok.load()) {
        throw std::runtime_error(
            "VideoNSA: large single-image vision attention requires varlen flash, "
            "but the flash path was disabled after an earlier failure; refusing "
            "dense fallback");
    }
    if (flash_varlen_ok.load() && cu_window_seqlens != nullptr
        && (cu_window_seqlens->size() > 2 || use_flash_for_dense_budget)) {
        try {
            std::vector<int32_t> cu_host;
            cu_host.reserve(cu_window_seqlens->size());
            for (auto v : *cu_window_seqlens) cu_host.push_back(static_cast<int32_t>(v));
            auto cu = infinilm::runtime::Tensor::empty(
                runtime, {cu_host.size()}, infinilm::runtime::DataType::kInt32);
            runtime.memcpyH2D(cu->data(), cu_host.data(), cu_host.size() * sizeof(int32_t), false);
            auto v_all = qkv->narrow({{1, 2, 1}})->squeeze(1)->contiguous(runtime);
            auto attn_out = infinilm::runtime::Tensor::empty(
                runtime, {seq_len, num_heads_, head_dim_}, hidden->dtype());
            // The InfiniOps varlen wrapper expects the PACKED TOTAL in
            // max_seqlen_q/k (per-sequence maxima mis-place the causal offsets).
            infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Config::Automatic(), q_all, k_all, v_all, cu, cu,
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{},
                static_cast<int64_t>(seq_len), static_cast<int64_t>(seq_len), 0.0,
                std::optional<double>{static_cast<double>(scale_)}, /*causal=*/false,
                std::vector<int64_t>{-1, -1}, 0.0, false, false, attn_out,
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{});
            auto flat = attn_out->view({seq_len, hidden_size_});
            return proj_->forward(runtime, flat);
        } catch (const std::exception &e) {
            if (use_flash_for_dense_budget) {
                throw std::runtime_error(
                    "VideoNSA: large single-image vision attention requires varlen "
                    "flash to avoid the dense score budget; flash failed: "
                    + std::string(e.what()));
            }
            flash_varlen_ok.store(false);
            std::fprintf(stderr, "[VNSA] vision varlen flash failed: %s; per-window path\n", e.what());
        }
    }

    infinilm::runtime::Tensor out;
    if (cu_window_seqlens == nullptr || cu_window_seqlens->size() <= 2) {
        out = run_dense(0, seq_len);
    } else {
        const size_t num_segments = cu_window_seqlens->size() - 1;
        const size_t first_len = static_cast<size_t>((*cu_window_seqlens)[1] - (*cu_window_seqlens)[0]);
        auto window_start = [&](size_t i) {
            return static_cast<size_t>((*cu_window_seqlens)[i]);
        };
        auto window_len = [&](size_t i) {
            return static_cast<size_t>((*cu_window_seqlens)[i + 1] - (*cu_window_seqlens)[i]);
        };
        bool prefix_uniform = first_len > 0;
        for (size_t i = 1; i + 1 < num_segments; ++i) {
            prefix_uniform = prefix_uniform && window_len(i) == first_len;
        }

        // Batched window attention: all full windows go through one GEMM chain
        // instead of one chain per window.  A trailing partial window is the
        // only segment that still needs the per-window path.
        auto run_batch = [&](size_t windows) -> infinilm::runtime::Tensor {
            const size_t rows = windows * first_len;
            auto q_all_pref = q_all->narrow({{0, 0, rows}});
            auto k_all_pref = k_all->narrow({{0, 0, rows}});
            auto qkv_pref = qkv->narrow({{0, 0, rows}});
            auto q = q_all_pref->view({windows, first_len, num_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);
            auto k = k_all_pref->view({windows, first_len, num_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);
            auto qkv_windows = qkv_pref->view({windows, first_len, 3, num_heads_, head_dim_});
            auto v = qkv_windows->narrow({{2, 2, 1}})->squeeze(2)->permute({0, 2, 1, 3})->contiguous(runtime);
            auto q_flat = q->view({windows * num_heads_, first_len, head_dim_});
            auto k_flat = k->view({windows * num_heads_, first_len, head_dim_});
            auto v_flat = v->view({windows * num_heads_, first_len, head_dim_});
            const auto key_transposed = k_flat->permute({0, 2, 1});
            auto attn_shape = q_flat->shape();
            attn_shape.back() = key_transposed->size(q_flat->ndim() - 1);
            auto attn = infinilm::runtime::Tensor::empty(runtime, attn_shape, q_flat->dtype());
            infinilm::execution::submit<infini::ops::Gemm>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Gemm::DefaultConfig(runtime.device().type()), q_flat, key_transposed,
                std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{scale_},
                std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, attn);
            INFINILM_TRACE_OP(Gemm, attn);
            infinilm::execution::submit<infini::ops::Softmax>(
                runtime, infini::ops::Softmax::DefaultConfig(runtime.device().type()), attn, std::int64_t{-1}, std::optional<infini::ops::DataType>{}, attn);
            auto attention_output_shape = attn->shape();
            attention_output_shape.back() = v_flat->size(attn->ndim() - 1);
            auto attention_output = infinilm::runtime::Tensor::empty(runtime, attention_output_shape, attn->dtype());
            infinilm::execution::submit<infini::ops::Gemm>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Gemm::DefaultConfig(runtime.device().type()), attn, v_flat,
                std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0f},
                std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, attention_output);
            INFINILM_TRACE_OP(Gemm, attention_output);
            return attention_output
                ->view({windows, num_heads_, first_len, head_dim_})
                ->permute({0, 2, 1, 3})
                ->contiguous(runtime)
                ->view({windows * first_len, hidden_size_});
        };

        if (prefix_uniform) {
            const size_t batch_windows = num_segments - 1;
            auto head = batch_windows == 0 ? infinilm::runtime::Tensor{} : run_batch(batch_windows);
            const size_t tail_len = window_len(num_segments - 1);
            if (tail_len == 0) {
                out = head;
            } else if (batch_windows == 0) {
                out = run_dense(window_start(num_segments - 1), tail_len);
            } else {
                std::vector<infinilm::runtime::Tensor> chunks;
                chunks.push_back(head);
                chunks.push_back(run_dense(window_start(num_segments - 1), tail_len));
                out = infinilm::execution::cat_alloc(runtime, chunks, 0);
            }
        } else {
            std::vector<infinilm::runtime::Tensor> chunks;
            chunks.reserve(num_segments);
            for (size_t i = 0; i < num_segments; ++i) {
                const size_t len = window_len(i);
                if (len > 0) {
                    chunks.push_back(run_dense(window_start(i), len));
                }
            }
            if (chunks.size() == 1) {
                out = chunks.front();
            } else {
                out = infinilm::execution::cat_alloc(runtime, chunks, 0);
            }
        }
    }
    return proj_->forward(runtime, out);
}

VideoNSAVisionMLP::VideoNSAVisionMLP(infinilm::runtime::Runtime &runtime, const nlohmann::json &config,
                                     const infinilm::runtime::DataType &dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("VideoNSAVisionMLP construction requires eager Runtime");
    }
    try {
        const size_t hidden_size = config.value("hidden_size", 1280);
        const size_t intermediate_size = config.value("intermediate_size", 3420);
        gate_proj_ = this->bind_child("gate_proj", std::make_shared<std::remove_reference_t<decltype(*gate_proj_)>>(runtime, hidden_size, intermediate_size, true, dtype));
        up_proj_ = this->bind_child("up_proj", std::make_shared<std::remove_reference_t<decltype(*up_proj_)>>(runtime, hidden_size, intermediate_size, true, dtype));
        down_proj_ = this->bind_child("down_proj", std::make_shared<std::remove_reference_t<decltype(*down_proj_)>>(runtime, intermediate_size, hidden_size, true, dtype));

    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor VideoNSAVisionMLP::forward(infinilm::runtime::Runtime &runtime,
                                                     const infinilm::runtime::Tensor &hidden_states) const {
    auto hidden = const_cast<infinilm::runtime::Tensor &>(hidden_states);
    auto gate = gate_proj_->forward(runtime, hidden);
    auto up = up_proj_->forward(runtime, hidden);
    auto x = infinilm::runtime::Tensor::empty(runtime, up->shape(), up->dtype());
    infinilm::layers::mlp::branch_activation_into(runtime, x, up, gate);
    return down_proj_->forward(runtime, x);
}

VideoNSAVisionBlock::VideoNSAVisionBlock(infinilm::runtime::Runtime &runtime, const nlohmann::json &config,
                                         const infinilm::runtime::DataType &dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("VideoNSAVisionBlock construction requires eager Runtime");
    }
    try {
        const size_t hidden_size = config.value("hidden_size", 1280);
        norm1_ = this->bind_child("norm1", std::make_shared<std::remove_reference_t<decltype(*norm1_)>>(runtime, hidden_size, 1e-6, dtype));
        attn_ = this->bind_child("attn", std::make_shared<std::remove_reference_t<decltype(*attn_)>>(runtime, config, dtype));
        norm2_ = this->bind_child("norm2", std::make_shared<std::remove_reference_t<decltype(*norm2_)>>(runtime, hidden_size, 1e-6, dtype));
        mlp_ = this->bind_child("mlp", std::make_shared<std::remove_reference_t<decltype(*mlp_)>>(runtime, config, dtype));

    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor VideoNSAVisionBlock::forward(infinilm::runtime::Runtime &runtime,
                                                       const infinilm::runtime::Tensor &hidden_states,
                                                       const std::vector<int64_t> *cu_window_seqlens,
                                                       const infinilm::runtime::Tensor *rotary_cache,
                                                       const infinilm::runtime::Tensor *rotary_positions) const {
    auto residual = hidden_states;
    auto x = norm1_->forward(runtime, hidden_states);
    x = attn_->forward(runtime, x, cu_window_seqlens, rotary_cache, rotary_positions);
    {
        auto ops_output = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), x, residual, ops_output);
        INFINILM_TRACE_OP(Add, ops_output);
        x = std::move(ops_output);
    }

    residual = x;
    x = norm2_->forward(runtime, x);
    x = mlp_->forward(runtime, x);
    auto ops_output = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), x, residual, ops_output);
    INFINILM_TRACE_OP(Add, ops_output);
    return ops_output;
}

VideoNSAPatchMerger::VideoNSAPatchMerger(infinilm::runtime::Runtime &runtime, const nlohmann::json &config,
                                         const infinilm::runtime::DataType &dtype)
    : hidden_size_(config.value("hidden_size", 1280)),
      spatial_merge_unit_(config.value("spatial_merge_size", 2) * config.value("spatial_merge_size", 2)),
      merged_size_(hidden_size_ * spatial_merge_unit_) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("VideoNSAPatchMerger construction requires eager Runtime");
    }
    try {
        const size_t out_hidden_size = config.value("out_hidden_size", 3584);
        ln_q_ = this->bind_child("ln_q", std::make_shared<std::remove_reference_t<decltype(*ln_q_)>>(runtime, hidden_size_, 1e-6, dtype));
        mlp_0_ = this->bind_child("mlp.0", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, merged_size_, merged_size_, true, dtype));
        mlp_2_ = this->bind_child("mlp.2", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, merged_size_, out_hidden_size, true, dtype));

    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor VideoNSAPatchMerger::forward(infinilm::runtime::Runtime &runtime,
                                                       const infinilm::runtime::Tensor &hidden_states) const {
    auto x = ln_q_->forward(runtime, hidden_states)->view({hidden_states->size(0) / spatial_merge_unit_, merged_size_});
    x = mlp_0_->forward(runtime, x);
    {
        auto ops_output = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
        infinilm::execution::submit<infini::ops::Gelu>(
            runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()), x, std::string{"none"}, ops_output);
        x = std::move(ops_output);
    }
    return mlp_2_->forward(runtime, x);
}

VideoNSAVisionModel::VideoNSAVisionModel(infinilm::runtime::Runtime &runtime, const nlohmann::json &config,
                                         const infinilm::runtime::DataType &dtype)
    : depth_(config.value("depth", 32)),
      hidden_size_(config.value("hidden_size", 1280)),
      patch_size_(config.value("patch_size", 14)),
      spatial_merge_size_(config.value("spatial_merge_size", 2)),
      spatial_merge_unit_(spatial_merge_size_ * spatial_merge_size_),
      window_size_(config.value("window_size", 112)),
      num_heads_(config.value("num_heads", 16)),
      head_dim_(num_heads_ ? hidden_size_ / num_heads_ : 0),
      dtype_(dtype) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("VideoNSAVisionModel construction requires eager Runtime");
    }
    // Official Qwen2_5_VisionRotaryEmbedding(dim = head_dim / 2):
    //   inv_freq = 1 / (10000 ** (arange(0, dim, 2) / dim)), dim = head_dim / 2
    // so the table has head_dim / 4 frequencies per (h, w) axis; the 2D rotary
    // vector is concat(h_freqs, w_freqs) of length head_dim / 2, then mirrored
    // (emb = cat(rot, rot)) to fill head_dim before cos/sin.
    if (head_dim_ % 4 == 0) {
        const size_t dim = head_dim_ / 2;
        const size_t nfreq = dim / 2;
        rotary_inv_freq_.resize(nfreq);
        const double theta = 10000.0;
        for (size_t k = 0; k < nfreq; ++k) {
            rotary_inv_freq_[k] = static_cast<float>(1.0 / std::pow(theta, static_cast<double>(2 * k) / static_cast<double>(dim)));
        }
    }
    try {
        if (config.contains("fullatt_block_indexes")) {
            for (const auto &idx : config["fullatt_block_indexes"]) {
                fullatt_block_indexes_.insert(idx.get<size_t>());
            }
        }
        patch_embed_ = this->bind_child("patch_embed", std::make_shared<std::remove_reference_t<decltype(*patch_embed_)>>(runtime, config, dtype));
        blocks_.reserve(depth_);
        for (size_t i = 0; i < depth_; ++i) {
            blocks_.push_back(this->bind_child("blocks." + std::to_string(i), std::make_shared<VideoNSAVisionBlock>(runtime, config, dtype)));
        }
        merger_ = this->bind_child("merger", std::make_shared<std::remove_reference_t<decltype(*merger_)>>(runtime, config, dtype));

    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

VideoNSAVisionModel::WindowMetadata VideoNSAVisionModel::build_window_metadata_(infinilm::runtime::Runtime &runtime,
                                                                                const infinilm::runtime::Tensor &grid_thw) const {
    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    auto grid_cpu = grid_thw->device() == cpu ? grid_thw : grid_thw->to(runtime, cpu);
    const int64_t *grid = reinterpret_cast<const int64_t *>(grid_cpu->data());
    const size_t n = grid_cpu->size(0);
    const int64_t vit_window = static_cast<int64_t>(window_size_ / spatial_merge_size_ / patch_size_);
    if (vit_window <= 0) {
        throw std::runtime_error("VideoNSAVisionModel: invalid vision window size");
    }

    WindowMetadata meta;
    meta.cu_window_seqlens.push_back(0);
    meta.cu_full_seqlens.push_back(0);
    int64_t merged_offset = 0;
    for (size_t item = 0; item < n; ++item) {
        const int64_t grid_t = grid[item * 3];
        const int64_t grid_h = grid[item * 3 + 1];
        const int64_t grid_w = grid[item * 3 + 2];
        const int64_t llm_h = grid_h / static_cast<int64_t>(spatial_merge_size_);
        const int64_t llm_w = grid_w / static_cast<int64_t>(spatial_merge_size_);
        const int64_t pad_h = (vit_window - llm_h % vit_window) % vit_window;
        const int64_t pad_w = (vit_window - llm_w % vit_window) % vit_window;
        const int64_t num_win_h = (llm_h + pad_h) / vit_window;
        const int64_t num_win_w = (llm_w + pad_w) / vit_window;

        for (int64_t t = 0; t < grid_t; ++t) {
            meta.cu_full_seqlens.push_back(meta.cu_full_seqlens.back() + llm_h * llm_w * static_cast<int64_t>(spatial_merge_unit_));
            for (int64_t wh = 0; wh < num_win_h; ++wh) {
                for (int64_t ww = 0; ww < num_win_w; ++ww) {
                    int64_t merged_in_window = 0;
                    for (int64_t ih = 0; ih < vit_window; ++ih) {
                        const int64_t h = wh * vit_window + ih;
                        if (h >= llm_h) {
                            continue;
                        }
                        for (int64_t iw = 0; iw < vit_window; ++iw) {
                            const int64_t w = ww * vit_window + iw;
                            if (w >= llm_w) {
                                continue;
                            }
                            const int64_t merged_idx = merged_offset + t * llm_h * llm_w + h * llm_w + w;
                            for (size_t u = 0; u < spatial_merge_unit_; ++u) {
                                meta.patch_order.push_back(merged_idx * static_cast<int64_t>(spatial_merge_unit_) + static_cast<int64_t>(u));
                            }
                            ++merged_in_window;
                        }
                    }
                    meta.cu_window_seqlens.push_back(meta.cu_window_seqlens.back() + merged_in_window * static_cast<int64_t>(spatial_merge_unit_));
                }
            }
        }
        merged_offset += grid_t * llm_h * llm_w;
    }

    std::vector<int64_t> window_merged_order;
    window_merged_order.reserve(meta.patch_order.size() / spatial_merge_unit_);
    for (size_t i = 0; i < meta.patch_order.size(); i += spatial_merge_unit_) {
        window_merged_order.push_back(meta.patch_order[i] / static_cast<int64_t>(spatial_merge_unit_));
    }
    meta.reverse_order.resize(window_merged_order.size());
    std::iota(meta.reverse_order.begin(), meta.reverse_order.end(), 0);
    std::sort(meta.reverse_order.begin(), meta.reverse_order.end(), [&](int64_t a, int64_t b) {
        return window_merged_order[a] < window_merged_order[b];
    });
    return meta;
}

void VideoNSAVisionModel::build_vision_rotary_(infinilm::runtime::Runtime &runtime,
                                               const infinilm::runtime::Tensor &grid_thw,
                                               const std::vector<int64_t> &patch_order,
                                               infinilm::runtime::Tensor *cache,
                                               infinilm::runtime::Tensor *positions) const {
    const size_t rows = patch_order.size();
    if (rows == 0 || head_dim_ == 0 || rotary_inv_freq_.empty() || cache == nullptr || positions == nullptr) {
        throw std::runtime_error("VideoNSAVisionModel: invalid vision rotary request");
    }

    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    auto grid_cpu = grid_thw->device() == cpu ? grid_thw : grid_thw->to(runtime, cpu);
    const int64_t *grid = reinterpret_cast<const int64_t *>(grid_cpu->data());
    // grid_thw is either flat [3n] or [n, 3]; numel/3 covers both.
    const size_t n = static_cast<size_t>(grid_cpu->numel() / 3);

    // Per grid item: merged-unit layout, mirroring build_window_metadata_().
    struct Item {
        int64_t merged_base;
        int64_t llm_h;
        int64_t llm_w;
        int64_t merged_per_frame;
        int64_t merged_count;
    };
    std::vector<Item> items;
    items.reserve(n);
    int64_t merged_cursor = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t grid_t = grid[i * 3];
        const int64_t llm_h = grid[i * 3 + 1] / static_cast<int64_t>(spatial_merge_size_);
        const int64_t llm_w = grid[i * 3 + 2] / static_cast<int64_t>(spatial_merge_size_);
        const int64_t per_frame = llm_h * llm_w;
        items.push_back(Item{merged_cursor, llm_h, llm_w, per_frame, grid_t * per_frame});
        merged_cursor += grid_t * per_frame;
    }

    const size_t nfreq = rotary_inv_freq_.size();
    const size_t half_dim = head_dim_ / 2; // h_freqs | w_freqs
    const size_t unit = spatial_merge_unit_;
    const int64_t merge = static_cast<int64_t>(spatial_merge_size_);

    // The Ascend RotaryEmbedding operator packs the table as
    // [cos(rotary_dim / 2) | sin(rotary_dim / 2)] and requires the table dtype
    // to match q/k, so store the host table directly in the model dtype.
    const size_t elem = (dtype_ == infinilm::runtime::DataType::kFloat32) ? 4 : 2;
    std::vector<uint8_t> cache_bytes(rows * head_dim_ * elem, 0);
    auto store = [&](size_t row, size_t col, float value) {
        auto *dst = cache_bytes.data() + (row * head_dim_ + col) * elem;
        if (dtype_ == infinilm::runtime::DataType::kFloat32) {
            std::memcpy(dst, &value, 4);
            return;
        }
        uint32_t bits = 0;
        std::memcpy(&bits, &value, 4);
        uint16_t half = 0;
        if (dtype_ == infinilm::runtime::DataType::kBFloat16) {
            if ((bits & 0x7f800000u) != 0x7f800000u) {
                bits += 0x7fffu + ((bits >> 16) & 1u);
            }
            half = static_cast<uint16_t>(bits >> 16);
        } else { // float16
            const uint32_t sign = (bits >> 16) & 0x8000u;
            const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
            const uint32_t mant = bits & 0x007fffffu;
            if (exp <= 0) {
                half = static_cast<uint16_t>(sign);
            } else if (exp >= 31) {
                half = static_cast<uint16_t>(sign | 0x7c00u);
            } else {
                half = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
            }
        }
        std::memcpy(dst, &half, 2);
    };

    for (size_t r = 0; r < rows; ++r) {
        const int64_t p = patch_order[r];
        const int64_t merged = p / static_cast<int64_t>(unit);
        const int64_t u = p % static_cast<int64_t>(unit);
        const Item *item = nullptr;
        for (const auto &cand : items) {
            if (merged >= cand.merged_base && merged < cand.merged_base + cand.merged_count) {
                item = &cand;
                break;
            }
        }
        if (item == nullptr) {
            throw std::runtime_error("VideoNSAVisionModel: rotary patch order out of range");
        }
        const int64_t local = merged - item->merged_base;
        const int64_t rem = local % item->merged_per_frame;
        const int64_t h0 = rem / item->llm_w;
        const int64_t w0 = rem % item->llm_w;
        const int64_t i = u / merge;
        const int64_t j = u % merge;
        const int64_t hpos = h0 * merge + i;
        const int64_t wpos = w0 * merge + j;

        for (size_t k = 0; k < nfreq; ++k) {
            const float hf = static_cast<float>(hpos) * rotary_inv_freq_[k];
            const float wf = static_cast<float>(wpos) * rotary_inv_freq_[k];
            store(r, k, std::cos(hf));
            store(r, nfreq + k, std::cos(wf));
            store(r, half_dim + k, std::sin(hf));
            store(r, half_dim + nfreq + k, std::sin(wf));
        }
    }

    auto cache_tensor = infinilm::runtime::Tensor::empty(runtime, {rows, head_dim_}, dtype_);
    runtime.memcpyH2D(cache_tensor->data(), cache_bytes.data(), cache_bytes.size(), false);

    std::vector<int64_t> pos(rows);
    std::iota(pos.begin(), pos.end(), 0);
    auto pos_tensor = infinilm::runtime::Tensor::empty(runtime, {rows}, infinilm::runtime::DataType::kInt64);
    runtime.memcpyH2D(pos_tensor->data(), pos.data(), pos.size() * sizeof(int64_t), false);

    *cache = std::move(cache_tensor);
    *positions = std::move(pos_tensor);
}

infinilm::runtime::Tensor VideoNSAVisionModel::gather_rows_(infinilm::runtime::Runtime &runtime,
                                                            const infinilm::runtime::Tensor &hidden_states,
                                                            const std::vector<int64_t> &row_order) const {
    const size_t rows = row_order.size();
    const size_t width = hidden_states->size(1);
    // The reorder index only depends on (geometry -> row_order, width).  Cache
    // the device tensor: rebuilding it costs an 88MB host buffer + H2D upload
    // on every prefill (measured ~20ms of the vision forward).
    std::uint64_t hash = 1469598103934665603ull;
    for (auto v : row_order) {
        hash = (hash ^ static_cast<std::uint64_t>(v)) * 1099511628211ull;
    }
    hash = (hash ^ static_cast<std::uint64_t>(width)) * 1099511628211ull;
    struct GatherCacheSlot {
        std::uint64_t hash = 0;
        size_t rows = 0;
        size_t width = 0;
        infinilm::runtime::Tensor indices;
    };
    static GatherCacheSlot slots[4];
    static size_t next_slot = 0;
    GatherCacheSlot *slot = nullptr;
    for (auto &candidate : slots) {
        if (candidate.indices && candidate.hash == hash && candidate.rows == rows
            && candidate.width == width) {
            slot = &candidate;
            break;
        }
    }
    if (slot == nullptr) {
        std::vector<int64_t> flat_indices(rows * width);
        for (size_t r = 0; r < rows; ++r) {
            const int64_t base = row_order[r] * static_cast<int64_t>(width);
            for (size_t c = 0; c < width; ++c) {
                flat_indices[r * width + c] = base + static_cast<int64_t>(c);
            }
        }
        auto &target = slots[next_slot];
        next_slot = (next_slot + 1) % 4;
        target.indices = infinilm::runtime::Tensor::empty(
            runtime, {rows, width}, infinilm::runtime::DataType::kInt64);
        runtime.memcpyH2D(target.indices->data(), flat_indices.data(),
                          flat_indices.size() * sizeof(int64_t), false);
        target.hash = hash;
        target.rows = rows;
        target.width = width;
        slot = &target;
    }
    const auto &indices = slot->indices;
    auto contiguous_hidden_states = hidden_states->contiguous(runtime);
    auto gathered_hidden_states = infinilm::runtime::Tensor::empty(runtime, indices->shape(), contiguous_hidden_states->dtype());
    infinilm::execution::tensor_checks::take::validate(runtime, gathered_hidden_states, contiguous_hidden_states, indices);
    infinilm::execution::submit<infini::ops::Take>(runtime, infinilm::execution::RecordingPolicy::DeviceOnly, infini::ops::Take::DefaultConfig(runtime.device().type()), contiguous_hidden_states, indices, gathered_hidden_states);
    return gathered_hidden_states;
}

infinilm::runtime::Tensor VideoNSAVisionModel::forward(infinilm::runtime::Runtime &runtime,
                                                       const infinilm::runtime::Tensor &pixel_values,
                                                       const infinilm::runtime::Tensor &grid_thw) const {
    auto hidden_states = patch_embed_->forward(runtime, pixel_values);
    auto window_meta = build_window_metadata_(runtime, grid_thw);
    if (window_meta.patch_order.size() != hidden_states->size(0)) {
        throw std::runtime_error("VideoNSAVisionModel: window metadata does not match patch sequence length");
    }
    hidden_states = gather_rows_(runtime, hidden_states, window_meta.patch_order);
    infinilm::runtime::Tensor rotary_cache;
    infinilm::runtime::Tensor rotary_positions;
    const bool use_rotary = (head_dim_ % 4 == 0) && !rotary_inv_freq_.empty();
    if (use_rotary) {
        build_vision_rotary_(runtime, grid_thw, window_meta.patch_order, &rotary_cache, &rotary_positions);
    }
    for (size_t i = 0; i < blocks_.size(); ++i) {
        const auto *cu_segments = fullatt_block_indexes_.count(i) > 0 ? &window_meta.cu_full_seqlens : &window_meta.cu_window_seqlens;
        hidden_states = blocks_[i]->forward(runtime, hidden_states, cu_segments,
                                            use_rotary ? &rotary_cache : nullptr,
                                            use_rotary ? &rotary_positions : nullptr);
    }
    auto merged = merger_->forward(runtime, hidden_states);
    return gather_rows_(runtime, merged, window_meta.reverse_order);
}

} // namespace infinilm::models::videonsa
