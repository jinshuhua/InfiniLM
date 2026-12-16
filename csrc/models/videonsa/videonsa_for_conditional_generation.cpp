#include "videonsa_for_conditional_generation.hpp"
#include "../../execution/submit.hpp"
#include "../../execution/tensor_expressions.hpp"
#include <infini/ops.h>
#include "../../global_state/global_state.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::videonsa {

namespace {

std::shared_ptr<infinilm::config::ModelConfig> text_config_from(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    nlohmann::json &config_json = model_config->get_config_json();
    nlohmann::json text_config_json = config_json.contains("text_config") ? config_json["text_config"] : config_json;
    text_config_json["model_type"] = "videonsa";
    if (!text_config_json.contains("torch_dtype") && config_json.contains("torch_dtype")) {
        text_config_json["torch_dtype"] = config_json["torch_dtype"];
    }
    if (text_config_json["num_attention_heads"].get<int64_t>() <= 0) {
        throw std::invalid_argument("VideoNSA requires positive attention heads");
    }
    if (!text_config_json.contains("head_dim")) {
        text_config_json["head_dim"] = text_config_json["hidden_size"].get<size_t>() / text_config_json["num_attention_heads"].get<size_t>();
    }
    if (!text_config_json.contains("attention_bias")) {
        text_config_json["attention_bias"] = true;
    }
    return std::make_shared<infinilm::config::ModelConfig>(text_config_json);
}

// Metadata downloads use the execution owner, never the caller's TLS stream.
infinilm::runtime::Tensor host_metadata(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input) {
    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    if (input->device() == cpu) {
        return input;
    }
    if (input->device() != runtime.device()) {
        throw std::invalid_argument("VideoNSA metadata belongs to another device");
    }
    auto dense = input->contiguous(runtime);
    auto storage = std::make_shared<std::vector<std::byte>>(dense->nbytes());
    runtime.memcpyD2H(storage->data(), dense->data(), storage->size());
    return infinilm::runtime::Tensor::from_blob(storage->data(), dense->shape(), dense->dtype(), cpu, storage);
}

} // namespace

VideoNSAForConditionalGeneration::VideoNSAForConditionalGeneration(infinilm::runtime::Runtime &runtime,
                                                                   std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                                                   const engine::distributed::RankInfo &rank,
                                                                   backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep) {
    models::validate_runtime_construction(model_config, runtime, rank);
    try {
        model_config_ = model_config;
        auto text_config = text_config_from(model_config);
        const size_t hidden_size = text_config->get<size_t>("hidden_size");
        const size_t vocab_size = text_config->get<size_t>("vocab_size");
        const auto &dtype{text_config->get_dtype()};

        model_ = this->bind_child("model", std::make_shared<std::remove_reference_t<decltype(*model_)>>(runtime, text_config, rank, attention_backend, ep));
        visual_ = this->bind_child("visual", std::make_shared<std::remove_reference_t<decltype(*visual_)>>(runtime, model_config->get_config_json()["vision_config"], dtype));
        lm_head_ = this->bind_child("lm_head", std::make_shared<std::remove_reference_t<decltype(*lm_head_)>>(runtime, hidden_size, vocab_size, false, dtype));
        int32_t shift_value = -1;
        auto shift_host = infinilm::runtime::Tensor::from_blob(
            &shift_value, {1}, infinilm::runtime::DataType::kInt32,
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        last_token_shift_ = infinilm::runtime::Tensor::empty(
            runtime, {1}, infinilm::runtime::DataType::kInt32);
        last_token_shift_->copy_from(runtime, shift_host);

    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

void VideoNSAForConditionalGeneration::replace_embeddings(infinilm::runtime::Runtime &runtime,
                                                          infinilm::runtime::Tensor inputs_embeds,
                                                          const infinilm::runtime::Tensor &vision_hidden,
                                                          const infinilm::runtime::Tensor &image_bound) const {
    auto bounds_cpu = host_metadata(runtime, image_bound);
    auto out_slice = inputs_embeds->squeeze(0);
    auto bound_slice = bounds_cpu->squeeze(0);
    auto bound_count = bound_slice->size(0);
    size_t vision_offset = 0;
    for (size_t i = 0; i < bound_count; ++i) {
        auto bound = bound_slice->narrow({{0, i, 1}});
        auto bound_ptr = reinterpret_cast<const int64_t *>(bound->data());
        auto start = bound_ptr[0];
        auto end = bound_ptr[1];
        if (end <= start) {
            continue;
        }
        const size_t len = static_cast<size_t>(end - start);
        auto patch_embed = vision_hidden->narrow({{0, vision_offset, len}});
        out_slice->narrow({{0, size_t(start), len}})->copy_from(runtime, patch_embed);
        vision_offset += len;
    }
}

infinilm::runtime::Tensor VideoNSAForConditionalGeneration::select_logits_input(
    infinilm::runtime::Runtime &runtime, const Input &input,
    const infinilm::runtime::Tensor &hidden_states) const {
    if (input.sample_all_positions || !input.input_offsets.has_value()) {
        return hidden_states;
    }
    const auto &offsets = input.input_offsets.value();
    const size_t num_requests = offsets->numel() - 1;
    const bool packed_prefill = hidden_states->ndim() == 3
                             && hidden_states->size(0) == 1
                             && hidden_states->size(1) > num_requests;
    if (!packed_prefill) {
        return hidden_states;
    }
    auto end_offsets = offsets->narrow({{0, 1, num_requests}});
    auto last_positions = infinilm::runtime::Tensor::empty(
        runtime, end_offsets->shape(), end_offsets->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        end_offsets, last_token_shift_, last_positions);
    auto packed_hidden = hidden_states->view(
        {hidden_states->size(1), hidden_states->size(2)});
    auto gathered = infinilm::runtime::Tensor::empty(
        runtime, {num_requests, hidden_states->size(2)}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        last_positions, packed_hidden, gathered);
    return gathered->view({1, num_requests, hidden_states->size(2)});
}

namespace {
// Build the packed KV gather index on device from block_tables + cumsum(tot),
// avoiding the per-step host memcpyD2H(block_tables) + host loop + memcpyH2D.
infinilm::runtime::Tensor build_gather_idx_device(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &bt,
    const infinilm::runtime::Tensor &cuk,
    size_t nb, size_t w, size_t page, int64_t total) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Size;
    using infinilm::runtime::Tensor;
    const auto dev = runtime.device().type();
    const auto pol = infinilm::execution::RecordingPolicy::DeviceOnly;
    const auto I32 = DataType::kInt32;
    auto empty = [&](int64_t n) { return Tensor::empty(runtime, {(Size)n}, I32); };
    // o = 0..total-1
    auto ones = empty(total);
    infinilm::execution::submit<infini::ops::Fill>(runtime, pol, infini::ops::Fill::DefaultConfig(dev), ones, 1.0, ones);
    auto cum = empty(total);
    infinilm::execution::submit<infini::ops::Cumsum>(runtime, pol, infini::ops::Cumsum::DefaultConfig(dev),
                                                     ones, static_cast<int64_t>(0), std::optional<DataType>{}, cum);
    auto o = empty(total);
    infinilm::execution::submit<infini::ops::Sub>(runtime, pol, infini::ops::Sub::DefaultConfig(dev), cum, 1.0, 1.0, o);
    // s = bucketize(o, cuk, right=false)  -> request index per packed token
    auto s = empty(total);
    infinilm::execution::submit<infini::ops::Bucketize>(runtime, pol, infini::ops::Bucketize::DefaultConfig(dev),
                                                        o, cuk, true, false, s);
    // base = cuk[s]; local = o - base
    auto base = empty(total);
    infinilm::execution::submit<infini::ops::Take>(runtime, pol, infini::ops::Take::DefaultConfig(dev), cuk, s, base);
    auto local = empty(total);
    infinilm::execution::submit<infini::ops::Sub>(runtime, pol, infini::ops::Sub::DefaultConfig(dev), o, base, 1.0, local);
    // blk = local // page ; off = local % page
    auto blk = empty(total);
    infinilm::execution::submit<infini::ops::FloorDivide>(runtime, pol, infini::ops::FloorDivide::DefaultConfig(dev),
                                                          local, static_cast<double>(page), blk);
    auto off = empty(total);
    infinilm::execution::submit<infini::ops::Remainder>(runtime, pol, infini::ops::Remainder::DefaultConfig(dev),
                                                        local, static_cast<double>(page), off);
    // flat = s*w + blk ; phys = bt_flat[flat] ; idx = phys*page + off
    auto sw = empty(total);
    infinilm::execution::submit<infini::ops::Mul>(runtime, pol, infini::ops::Mul::DefaultConfig(dev), s, static_cast<double>(w), sw);
    auto flat = empty(total);
    infinilm::execution::submit<infini::ops::Add>(runtime, pol, infini::ops::Add::DefaultConfig(dev), sw, blk, flat);
    auto bt_flat = bt->view({(Size)(nb * w)});
    auto phys = empty(total);
    infinilm::execution::submit<infini::ops::Take>(runtime, pol, infini::ops::Take::DefaultConfig(dev), bt_flat, flat, phys);
    auto pphys = empty(total);
    infinilm::execution::submit<infini::ops::Mul>(runtime, pol, infini::ops::Mul::DefaultConfig(dev), phys, static_cast<double>(page), pphys);
    auto idx = empty(total);
    infinilm::execution::submit<infini::ops::Add>(runtime, pol, infini::ops::Add::DefaultConfig(dev), pphys, off, idx);
    return idx;
}
}  // namespace

infinilm::InfinilmModel::Output VideoNSAForConditionalGeneration::forward(
    const infinilm::InfinilmModel::Input &input, global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    {
        const char *m = std::getenv("VIDEONSA_DECODE");
        const std::string decode_mode = m == nullptr ? std::string() : std::string(m);
        // Both dense decode variants need the same host snapshot (totals,
        // cu_seqlens, maxk); only the materialize path also builds gather_idx.
        const bool want_snap = (decode_mode == "materialize"
                                || decode_mode == "varlen_paged")
            && !runtime.isGraphRecording()
            && forward_context.attn_metadata.total_sequence_lengths.has_value()
            && forward_context.attn_metadata.block_tables.has_value();
        if (want_snap) {
            const auto &tot = *forward_context.attn_metadata.total_sequence_lengths;
            const auto &bt = *forward_context.attn_metadata.block_tables;
            const size_t nb = static_cast<size_t>(tot->numel());
            const size_t w = static_cast<size_t>(bt->size(1));
            if (nb > 0 && w > 0 && bt->numel() >= nb * w
                && tot->dtype() == infinilm::runtime::DataType::kInt32
                && bt->dtype() == infinilm::runtime::DataType::kInt32) {
                const auto &host_totals =
                    forward_context.attn_metadata.host_total_sequence_lengths;
                if (host_totals.has_value() && host_totals->size() == nb) {
                    forward_context.videonsa_host_totals = *host_totals;
                } else {
                    forward_context.videonsa_host_totals.emplace(nb);
                    runtime.memcpyD2H(forward_context.videonsa_host_totals->data(), tot->data(), nb * sizeof(int32_t));
                }
                // varlen_paged reads the device block table directly.  Copying
                // it to host here adds a second synchronous D2H on every decode
                // step without being consumed.
                if (decode_mode == "materialize") {
                    forward_context.videonsa_host_bt.emplace(nb * w);
                    runtime.memcpyD2H(forward_context.videonsa_host_bt->data(), bt->data(), nb * w * sizeof(int32_t));
                    forward_context.videonsa_host_bt_width = w;
                } else {
                    forward_context.videonsa_host_bt.reset();
                    forward_context.videonsa_host_bt_width = 0;
                }
                std::vector<int32_t> cuq(nb + 1), cuk(nb + 1, 0);
                int64_t maxk = 0;
                for (size_t i = 0; i < nb; ++i) {
                    cuq[i] = static_cast<int32_t>(i);
                    cuk[i + 1] = cuk[i] + forward_context.videonsa_host_totals->at(i);
                    if (forward_context.videonsa_host_totals->at(i) > maxk) maxk = forward_context.videonsa_host_totals->at(i);
                }
                cuq[nb] = static_cast<int32_t>(nb);
                auto qt = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)(nb + 1)}, infinilm::runtime::DataType::kInt32);
                auto kt = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)(nb + 1)}, infinilm::runtime::DataType::kInt32);
                runtime.memcpyH2D(qt->data(), cuq.data(), cuq.size() * sizeof(int32_t), false);
                runtime.memcpyH2D(kt->data(), cuk.data(), cuk.size() * sizeof(int32_t), false);
                forward_context.videonsa_cu_q = qt;
                forward_context.videonsa_cu_k = kt;
                forward_context.videonsa_maxk = maxk;
                // Per-step packed gather index (row = phys_block*page + offset),
                // reused by every layer to avoid per-layer host narrow+cat.
                if (decode_mode == "materialize"
                    && !forward_context.kv_cache_vec.empty() && forward_context.kv_cache_vec[0]) {
                    const size_t page = static_cast<size_t>(forward_context.kv_cache_vec[0]->size(2));
                    const int64_t total = cuk[nb];
                    std::vector<int32_t> idx(static_cast<size_t>(total));
                    size_t o = 0;
                    for (size_t s = 0; s < nb; ++s) {
                        const size_t len = static_cast<size_t>(forward_context.videonsa_host_totals->at(s));
                        for (size_t t = 0; t < len; ++t) {
                            const int32_t phys = forward_context.videonsa_host_bt->at(s * w + (t / page));
                            idx[o++] = phys * static_cast<int32_t>(page) + static_cast<int32_t>(t % page);
                        }
                    }
                    auto it = infinilm::runtime::Tensor::empty(runtime, {(infinilm::runtime::Size)total}, infinilm::runtime::DataType::kInt32);
                    runtime.memcpyH2D(it->data(), idx.data(), idx.size() * sizeof(int32_t), false);
                    forward_context.videonsa_gather_idx = it;
                } else {
                    forward_context.videonsa_gather_idx.reset();
                }
            } else {
                forward_context.videonsa_host_totals.reset();
                forward_context.videonsa_host_bt.reset();
                forward_context.videonsa_cu_q.reset();
                forward_context.videonsa_cu_k.reset();
                forward_context.videonsa_gather_idx.reset();
            }
        } else {
            forward_context.videonsa_host_totals.reset();
            forward_context.videonsa_host_bt.reset();
            forward_context.videonsa_cu_q.reset();
            forward_context.videonsa_cu_k.reset();
            forward_context.videonsa_gather_idx.reset();
        }
    }
    if (input.pixel_values.has_value() && input.pixel_values.value().size() > 0) {
        if (!input.image_bound.has_value() || !input.tgt_sizes.has_value()) {
            throw std::runtime_error("VideoNSAForConditionalGeneration: image_bound and tgt_sizes must be provided with pixel_values");
        }
        auto input_ids = input.input_ids.value();
        auto inputs_embeds = model_->embed_tokens(input_ids, forward_context);
        auto input_offsets_cpu = host_metadata(runtime, input.input_offsets.value());
        int32_t *offsets = reinterpret_cast<int32_t *>(input_offsets_cpu->data());

        const auto &image_req_ids = forward_context.mm_metadata.image_req_ids.value();
        if (input.pixel_values->size() != image_req_ids.size() || input.image_bound->size() != image_req_ids.size() || input.tgt_sizes->size() != image_req_ids.size()) {
            throw std::runtime_error("VideoNSAForConditionalGeneration: multimodal tensor lists must match image_req_ids");
        }

        std::vector<infinilm::runtime::Tensor> pixel_tensors;
        std::vector<infinilm::runtime::Tensor> grid_tensors;
        pixel_tensors.reserve(image_req_ids.size());
        grid_tensors.reserve(image_req_ids.size());
        for (size_t media_idx = 0; media_idx < image_req_ids.size(); ++media_idx) {
            pixel_tensors.push_back(input.pixel_values.value().at(media_idx));
            grid_tensors.push_back(input.tgt_sizes.value().at(media_idx));
        }
        infinilm::runtime::Tensor batched_pixels;
        if (pixel_tensors.size() == 1) {
            batched_pixels = pixel_tensors.front();
        } else {
            batched_pixels = infinilm::execution::cat_alloc(runtime, pixel_tensors, 0);
        }
        infinilm::runtime::Tensor batched_grids;
        if (grid_tensors.size() == 1) {
            batched_grids = grid_tensors.front();
        } else {
            batched_grids = infinilm::execution::cat_alloc(runtime, grid_tensors, 0);
        }
        if (std::getenv("VIDEONSA_VIS_TRACE")) {
            std::fprintf(stderr, "[VISTRACE] media=%zu seq=%lld\n",
                         image_req_ids.size(),
                         static_cast<long long>(batched_pixels->size(0)));
            std::fflush(stderr);
        }
        auto _pf0 = std::chrono::steady_clock::now();
        auto batched_vision_hidden = visual_->forward(runtime, batched_pixels, batched_grids);
        auto _pf1 = std::chrono::steady_clock::now();

        size_t vision_offset = 0;
        for (size_t media_idx = 0; media_idx < image_req_ids.size(); ++media_idx) {
            const size_t req_id = image_req_ids[media_idx];
            auto bounds_cpu = host_metadata(runtime, input.image_bound.value().at(media_idx))->squeeze(0);
            auto bound_count = bounds_cpu->size(0);
            auto bounds = reinterpret_cast<const int64_t *>(bounds_cpu->data());
            size_t vision_len = 0;
            for (size_t i = 0; i < bound_count; ++i) {
                auto start = bounds[i * 2];
                auto end = bounds[i * 2 + 1];
                if (end > start) {
                    vision_len += static_cast<size_t>(end - start);
                }
            }

            auto vision_hidden = batched_vision_hidden->narrow({{0, vision_offset, vision_len}});
            auto req_embeds = inputs_embeds->narrow({{1, size_t(offsets[req_id]), size_t(offsets[req_id + 1] - offsets[req_id])}});
            replace_embeddings(runtime, req_embeds, vision_hidden, input.image_bound.value().at(media_idx));
            vision_offset += vision_len;
        }

        auto hidden_states = model_->forward_embeds(inputs_embeds, input.position_ids.value(), forward_context);
        auto _pf2 = std::chrono::steady_clock::now();
        auto lm_input = select_logits_input(runtime, input, hidden_states);
        auto logits = lm_head_->forward(runtime, lm_input);
        auto _pf3 = std::chrono::steady_clock::now();
        if (std::getenv("VIDEONSA_PREFILL_TIME")) {
            runtime.syncStream();
            auto _pf4 = std::chrono::steady_clock::now();
            auto _d = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::fprintf(stderr, "[PREFILL] media=%zu vision=%.1f text=%.1f head=%.1f sync=%.1f total=%.1f\n",
                         image_req_ids.size(), _d(_pf0, _pf1), _d(_pf1, _pf2),
                         _d(_pf2, _pf3), _d(_pf3, _pf4), _d(_pf0, _pf4));
            std::fflush(stderr);
        }
        return {logits};
    }

    auto hidden_states = model_->forward(input, forward_context);
    auto lm_input = select_logits_input(runtime, input, hidden_states);
    auto logits = lm_head_->forward(runtime, lm_input);
    return {logits};
}

void VideoNSAForConditionalGeneration::prepare_paged_owner(global_state::ForwardContext &context) const {
    // Traverse actual Module ownership, only this model's NSA attention type.
    const auto visit = [&](const auto &self, const infinilm::weights::ModelWeights *module) -> void {
        if (const auto *attention = dynamic_cast<const VideoNSAAttention *>(module)) {
            attention->prepare_paged_owner(context);
        }
        for (const auto &[name, child] : module->children()) {
            (void)name;
            self(self, child.get());
        }
    };
    visit(visit, this);
}
void VideoNSAForConditionalGeneration::finish_paged_owner(bool completed) const {
    // Traverse actual Module ownership, only this model's NSA attention type.
    const auto visit = [&](const auto &self, const infinilm::weights::ModelWeights *module) -> void {
        if (const auto *attention = dynamic_cast<const VideoNSAAttention *>(module)) {
            attention->finish_paged_owner(completed);
        }
        for (const auto &[name, child] : module->children()) {
            (void)name;
            self(self, child.get());
        }
    };
    visit(visit, this);
}
void VideoNSAForConditionalGeneration::invalidate_paged_owner() const noexcept {
    // Traverse actual Module ownership, only this model's NSA attention type.
    const auto visit = [&](const auto &self, const infinilm::weights::ModelWeights *module) -> void {
        if (const auto *attention = dynamic_cast<const VideoNSAAttention *>(module)) {
            attention->invalidate_paged_owner();
        }
        for (const auto &[name, child] : module->children()) {
            (void)name;
            self(self, child.get());
        }
    };
    visit(visit, this);
}

void VideoNSAForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (nullptr == cache_config) {
        InfinilmModel::reset_cache(nullptr, forward_context, attention_backend, rank);
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    cache_config_ = cache_config->unique_copy();

    auto text_config = text_config_from(model_config_);
    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    kv_cache_vec = std::move(default_allocate_kv_cache_tensors(runtime, rank, cache_config, text_config, attention_backend));
}

std::shared_ptr<infinilm::config::ModelConfig> create_videonsa_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    const std::string &model_type = model_config->get<std::string>("model_type");
    if ("videonsa" != model_type) {
        throw std::runtime_error("infinilm::models::videonsa::create_videonsa_model_config: model_type is not videonsa");
    }

    nlohmann::json &config_json = model_config->get_config_json();
    if (config_json.contains("text_config")) {
        nlohmann::json &text_config_json = config_json["text_config"];
        if (text_config_json["num_attention_heads"].get<int64_t>() <= 0) {
            throw std::invalid_argument("VideoNSA requires positive attention heads");
        }
        if (!text_config_json.contains("head_dim")) {
            text_config_json["head_dim"] = text_config_json["hidden_size"].get<size_t>() / text_config_json["num_attention_heads"].get<size_t>();
        }
        if (!text_config_json.contains("attention_bias")) {
            text_config_json["attention_bias"] = true;
        }
        if (!config_json.contains("torch_dtype") && text_config_json.contains("torch_dtype")) {
            config_json["torch_dtype"] = text_config_json["torch_dtype"];
        }
    } else {
        if (model_config->get<int64_t>("num_attention_heads") <= 0) {
            throw std::invalid_argument("VideoNSA requires positive attention heads");
        }
        if (!config_json.contains("head_dim")) {
            config_json["head_dim"] = model_config->get<size_t>("hidden_size") / model_config->get<size_t>("num_attention_heads");
        }
        if (!config_json.contains("attention_bias")) {
            config_json["attention_bias"] = true;
        }
    }
    if (config_json.contains("vision_config")) {
        const auto &vision = config_json["vision_config"];
        if (vision.value("depth", 32) > 0) {
            const int width = vision.value("hidden_size", 1280), heads = vision.value("num_heads", 16);
            if (width <= 0 || heads <= 0 || width % heads != 0) {
                throw std::invalid_argument("VideoNSA vision head geometry is invalid");
            }
        }
    }
    return model_config;
}

} // namespace infinilm::models::videonsa

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    videonsa,
    infinilm::models::videonsa::VideoNSAForConditionalGeneration,
    infinilm::models::videonsa::create_videonsa_model_config);
} // namespace
