#include "denoiser.hpp"
#include "ggml_weights.hpp"
#include "motion_rep.hpp"
#include "motion_graph_cache.hpp"
#include "cfg_dedup.hpp"
#include "diffusion.hpp"
#include "perturbation.hpp"
#include "profile.hpp"
#include "progress.hpp"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

namespace kimodo::detail {
namespace {
constexpr int width=1024, heads=8, head_width=128, text_tokens=50, prefix_tokens=52;
constexpr size_t cached_context_bytes = 1ULL*1024*1024;
thread_local std::vector<std::pair<ggml_tensor *, std::span<const float>>> inputs;
struct execution_profile {
    unsigned calls = 0;
    double graph_ms = 0, allocation_ms = 0, upload_ms = 0, compute_ms = 0, download_ms = 0;
};
thread_local execution_profile *active_profile = nullptr;
struct active_profile_guard {
    execution_profile *previous;
    explicit active_profile_guard(execution_profile *current) : previous(active_profile) {
        active_profile = current;
    }
    ~active_profile_guard() { active_profile = previous; }
};
bool packed_motion_attention() noexcept {
    const char *value = std::getenv("KIMODO_MOTION_PACKED_ATTENTION");
    return !value || std::string_view(value) != "0";
}
bool motion_graph_cache_enabled() noexcept {
    const char *value = std::getenv("KIMODO_MOTION_GRAPH_CACHE");
    return packed_motion_attention() && (!value || std::string_view(value) != "0");
}
std::uint64_t pad_mask_fingerprint(std::span<const float> pad_mask) noexcept {
    // FNV-1a over the boolean validity pattern.  The graph topology itself is
    // identical for every mask with the same shape; the fingerprint is a cache
    // key so a different padding configuration rebuilds in the same way the
    // unmasked/masked topology switch does.  The bias values are still uploaded
    // per call, so even a hash collision cannot produce wrong outputs.
    std::uint64_t hash = 1469598103934665603ULL;
    hash ^= static_cast<std::uint64_t>(pad_mask.size());
    hash *= 1099511628211ULL;
    for (const float value : pad_mask) {
        hash ^= value > 0.5f ? 2ULL : 1ULL;
        hash *= 1099511628211ULL;
    }
    return hash;
}
int motion_layer_chunk_size() noexcept {
    const int fallback = packed_motion_attention() ? 8 : 4;
    const int maximum = packed_motion_attention() ? 16 : 4;
    const char *value = std::getenv("KIMODO_MOTION_LAYER_CHUNK");
    if (!value) return fallback;
    char *end = nullptr;
    errno = 0;
    const long parsed = std::strtol(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed < 1 || parsed > maximum)
        return fallback;
    return static_cast<int>(parsed);
}
ggml_tensor *input(ggml_context *ctx, std::span<const float> values, int a, int b, int c) {
    auto *r=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,a,b,c); inputs.emplace_back(r, values); return r;
}
ggml_tensor *input4(ggml_context *ctx, std::span<const float> values, int a, int b, int c, int d) {
    auto *r=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,a,b,c,d); inputs.emplace_back(r, values); return r;
}
ggml_tensor *linear(ggml_context *ctx, ggml_tensor *x, ggml_tensor *w, ggml_tensor *bias) {
    auto *y=ggml_mul_mat(ctx,w,x);
    // F32 parity takes precedence over Tensor Core throughput.  In
    // particular, do not let a Vulkan backend lower the accumulation
    // precision for the reference model.
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    // ggml_add supports the [rows] bias broadcast directly (same per-element
    // y + bias operands as repeat+add), avoiding the materialized repeat node.
    return ggml_add(ctx,y,bias);
}
ggml_tensor *norm(ggml_context *ctx, ggml_tensor *x, ggml_tensor *scale, ggml_tensor *bias) {
    auto *n=ggml_norm(ctx,x,1.e-5f);
    // Both elementwise ops broadcast the [width] scale/bias with the same
    // per-element operand pair as repeat+mul/repeat+add, without extra nodes.
    return ggml_add(ctx,ggml_mul(ctx,n,scale),bias);
}
std::expected<std::vector<float>,std::string> execute(ggml_context *ctx, ggml_tensor *out, size_t values, const ggml_motion_weights &weights) {
    auto started = std::chrono::steady_clock::now();
    auto *graph=ggml_new_graph(ctx); ggml_build_forward_expand(graph,out);
    if (active_profile) { active_profile->calls++; active_profile->graph_ms += profile_elapsed_ms(started); }
    started = std::chrono::steady_clock::now();
    auto *alloc=weights.allocator();
    if(!alloc || !ggml_gallocr_reserve(alloc,graph) || !ggml_gallocr_alloc_graph(alloc,graph))
        return std::unexpected("GGML graph allocation failed");
    if (active_profile) active_profile->allocation_ms += profile_elapsed_ms(started);
    started = std::chrono::steady_clock::now();
    for(const auto &[t,data]:inputs) ggml_backend_tensor_set(t,data.data(),0,data.size()*sizeof(float));
    inputs.clear();
    if (active_profile) active_profile->upload_ms += profile_elapsed_ms(started);
    started = std::chrono::steady_clock::now();
    if(ggml_backend_graph_compute(weights.backend(),graph)!=GGML_STATUS_SUCCESS) return std::unexpected("GGML graph execution failed");
    if (active_profile) active_profile->compute_ms += profile_elapsed_ms(started);
    started = std::chrono::steady_clock::now();
    std::vector<float> r(values); ggml_backend_tensor_get(out,r.data(),0,r.size()*sizeof(float));
    if (active_profile) active_profile->download_ms += profile_elapsed_ms(started);
    return r;
}
std::expected<std::unique_ptr<cached_motion_graph>, std::string> cache_graph(
    ggml_context *ctx, ggml_tensor *out, size_t values,
    std::initializer_list<bool> retain_inputs, const ggml_motion_weights &weights) {
    if (retain_inputs.size() != inputs.size()) {
        inputs.clear();
        ggml_free(ctx);
        return std::unexpected("GGML cached graph retention count changed");
    }
    auto result = std::make_unique<cached_motion_graph>();
    result->context = ctx;
    result->output = out;
    result->output_values = values;
    result->inputs.reserve(inputs.size());
    result->retained_inputs.resize(inputs.size());
    auto retain_it = retain_inputs.begin();
    size_t input_index = 0;
    for (const auto &[tensor, data] : inputs) {
        result->inputs.push_back(tensor);
        if (*retain_it++)
            result->retained_inputs[input_index].assign(data.begin(), data.end());
        ++input_index;
    }

    auto started = std::chrono::steady_clock::now();
    result->graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(result->graph, out);
    if (active_profile) active_profile->graph_ms += profile_elapsed_ms(started);

    started = std::chrono::steady_clock::now();
    result->allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(weights.backend()));
    if (!result->allocator || !ggml_gallocr_reserve(result->allocator, result->graph) ||
        !ggml_gallocr_alloc_graph(result->allocator, result->graph)) {
        inputs.clear();
        return std::unexpected("GGML cached graph allocation failed");
    }
    result->scratch_bytes = ggml_gallocr_get_buffer_size(result->allocator, 0);
    if (active_profile) active_profile->allocation_ms += profile_elapsed_ms(started);
    if (profile_enabled())
        std::fprintf(stderr,
                     "profile motion.graph_cache nodes=%d metadata_kib=%.1f scratch_mib=%.2f\n",
                     ggml_graph_n_nodes(result->graph),
                     static_cast<double>(ggml_used_mem(ctx))/1024.0,
                     static_cast<double>(result->scratch_bytes)/(1024.0*1024.0));
    return result;
}
void bind_inputs(cached_motion_graph &graph,
                 std::initializer_list<std::span<const float>> values,
                 std::initializer_list<bool> changed) {
    if (values.size() != graph.inputs.size() || changed.size() != graph.inputs.size())
        throw std::runtime_error("cached GGML graph input count changed");
    inputs.clear();
    size_t index = 0;
    auto changed_it = changed.begin();
    for (auto value : values) {
        auto *tensor = graph.inputs[index];
        if (*changed_it++) {
            if (static_cast<size_t>(ggml_nelements(tensor)) != value.size())
                throw std::runtime_error("cached GGML graph input shape changed");
            if (!graph.retained_inputs[index].empty())
                graph.retained_inputs[index].assign(value.begin(), value.end());
            inputs.emplace_back(tensor, value);
        } else {
            if (graph.retained_inputs[index].empty())
                throw std::runtime_error("cached GGML graph input was not retained");
            inputs.emplace_back(tensor, graph.retained_inputs[index]);
        }
        ++index;
    }
}
std::expected<std::vector<float>,std::string> execute(cached_motion_graph &cached,
                                                       const ggml_motion_weights &weights) {
    if (inputs.size() != cached.inputs.size()) {
        inputs.clear();
        return std::unexpected("cached GGML graph inputs are incomplete");
    }
    if (active_profile) active_profile->calls++;
    auto started = std::chrono::steady_clock::now();
    for (size_t index = 0; index < inputs.size(); ++index) {
        const auto &[tensor, data] = inputs[index];
        if (tensor != cached.inputs[index]) {
            inputs.clear();
            return std::unexpected("cached GGML graph inputs changed");
        }
        ggml_backend_tensor_set(tensor, data.data(), 0, data.size()*sizeof(float));
    }
    inputs.clear();
    if (active_profile) active_profile->upload_ms += profile_elapsed_ms(started);
    started = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(weights.backend(), cached.graph) != GGML_STATUS_SUCCESS)
        return std::unexpected("GGML cached graph execution failed");
    if (active_profile) active_profile->compute_ms += profile_elapsed_ms(started);
    started = std::chrono::steady_clock::now();
    std::vector<float> result(cached.output_values);
    ggml_backend_tensor_get(cached.output, result.data(), 0, result.size()*sizeof(float));
    if (active_profile) active_profile->download_ms += profile_elapsed_ms(started);
    return result;
}
cached_motion_transformer *transformer_cache(const ggml_motion_weights &weights,
                                             std::string_view prefix, size_t motion_dim,
                                             size_t batch, size_t frames, int layer_chunk,
                                             bool mask_active,
                                             std::uint64_t mask_fingerprint) {
    auto *cache = weights.graph_cache();
    if (!cache || cache->batch != batch || cache->frames != frames ||
        cache->layer_chunk != layer_chunk || cache->mask_active != mask_active ||
        cache->mask_fingerprint != mask_fingerprint) {
        auto replacement = std::make_unique<motion_graph_cache>();
        replacement->batch = batch;
        replacement->frames = frames;
        replacement->layer_chunk = layer_chunk;
        replacement->mask_active = mask_active;
        replacement->mask_fingerprint = mask_fingerprint;
        weights.graph_cache(std::move(replacement));
        cache = weights.graph_cache();
    }
    for (auto &candidate : cache->transformers)
        if (candidate->prefix == prefix && candidate->motion_dim == motion_dim)
            return candidate.get();
    auto result = std::make_unique<cached_motion_transformer>();
    result->prefix = prefix;
    result->motion_dim = motion_dim;
    result->stages.resize(static_cast<size_t>(2 + (16 + layer_chunk - 1) / layer_chunk));
    auto *value = result.get();
    cache->transformers.push_back(std::move(result));
    return value;
}
ggml_tensor *weight(const ggml_motion_weights&w,std::string_view n) { auto*t=w.tensor(n); if(!t) throw std::runtime_error("missing GGML tensor: "+std::string(n)); return t; }
ggml_tensor *layer(ggml_context *ctx,ggml_tensor*x,const ggml_motion_weights&w,std::string_view p,int seq,int batch,bool packed,ggml_tensor *attention_bias) {
    const std::string s(p); auto*qkv=linear(ctx,x,weight(w,s+"self_attn.in_proj_weight"),weight(w,s+"self_attn.in_proj_bias"));
    ggml_tensor *a = nullptr;
    if (packed) {
        auto pack = [&](int index) {
            auto *value = ggml_view_4d(ctx, qkv, head_width, heads, seq, batch,
                                      static_cast<size_t>(head_width) * sizeof(float),
                                      qkv->nb[1], qkv->nb[2],
                                      static_cast<size_t>(index * width) * sizeof(float));
            return ggml_cont(ctx, ggml_permute(ctx, value, 0, 2, 1, 3));
        };
        auto *q = pack(0), *k = pack(1), *v = pack(2);
        auto *scores = ggml_mul_mat(ctx, k, q);
        ggml_mul_mat_set_prec(scores, GGML_PREC_F32);
        // With an x_pad_mask the upstream TransformerEncoder adds the negated
        // padding mask to the attention logits before softmax (all heads,
        // every query).  ggml_soft_max_ext applies the same additive bias and
        // fuses the 1/sqrt(head_width) scale, so the unmasked value is
        // unchanged.  The bias is [seq_keys, seq_queries, 1, batch].  With no
        // bias, the fused scale performs the same copy-and-scale F32 multiply
        // as ggml_scale before max/exp (the extra multiply by 1.0f in the
        // unfused softmax is exact), so it removes a graph node bit-exactly.
        ggml_tensor *probability = ggml_soft_max_ext(ctx, scores, attention_bias,
                                                     1.f/std::sqrt(float(head_width)), 0.f);
        auto *values = ggml_mul_mat(ctx, probability, ggml_cont(ctx, ggml_transpose(ctx, v)));
        ggml_mul_mat_set_prec(values, GGML_PREC_F32);
        values = ggml_cont(ctx, ggml_transpose(ctx, values));
        values = ggml_cont(ctx, ggml_permute(ctx, values, 0, 2, 1, 3));
        a = ggml_reshape_3d(ctx, values, width, seq, batch);
    } else {
        // The explicit [head, batch] graph is the byte-stable reference path.
        auto head = [&](int block, int h, int b) {
            return ggml_view_2d(ctx, qkv, head_width, seq, qkv->nb[1],
                static_cast<size_t>(block*width)*sizeof(float) +
                static_cast<size_t>(b)*qkv->nb[2] +
                static_cast<size_t>(h*head_width)*sizeof(float));
        };
        std::vector<ggml_tensor *> batches;
        batches.reserve(static_cast<size_t>(batch));
        for (int b=0; b<batch; ++b) {
            std::vector<ggml_tensor *> joined_heads;
            joined_heads.reserve(heads);
            for (int h=0; h<heads; ++h) {
                auto *q=ggml_cont(ctx,head(0,h,b)), *k=ggml_cont(ctx,head(1,h,b)), *v=ggml_cont(ctx,head(2,h,b));
                auto *scores=ggml_mul_mat(ctx,k,q);
                ggml_mul_mat_set_prec(scores, GGML_PREC_F32);
                auto *prob=ggml_soft_max(ctx,ggml_scale(ctx,scores,1.f/std::sqrt(float(head_width))));
                auto *value_product=ggml_mul_mat(ctx,prob,ggml_cont(ctx,ggml_transpose(ctx,v)));
                ggml_mul_mat_set_prec(value_product, GGML_PREC_F32);
                joined_heads.push_back(ggml_transpose(ctx,value_product));
            }
            auto *joined=joined_heads.front();
            for (int h=1; h<heads; ++h) joined=ggml_concat(ctx,joined,joined_heads[static_cast<size_t>(h)],0);
            batches.push_back(ggml_reshape_3d(ctx,joined,width,seq,1));
        }
        a=batches.front();
        for (int b=1; b<batch; ++b) a=ggml_concat(ctx,a,batches[static_cast<size_t>(b)],2);
    }
    a=linear(ctx,a,weight(w,s+"self_attn.out_proj.weight"),weight(w,s+"self_attn.out_proj.bias")); x=norm(ctx,ggml_add(ctx,x,a),weight(w,s+"norm1.weight"),weight(w,s+"norm1.bias")); auto*ff=linear(ctx,x,weight(w,s+"linear1.weight"),weight(w,s+"linear1.bias")); ff=ggml_gelu_erf(ctx,ff); ff=linear(ctx,ff,weight(w,s+"linear2.weight"),weight(w,s+"linear2.bias")); return norm(ctx,ggml_add(ctx,x,ff),weight(w,s+"norm2.weight"),weight(w,s+"norm2.bias"));
}
}
std::expected<std::vector<float>, std::string> run_motion_transformer(
    const ggml_motion_weights &w, std::string_view prefix,
    std::span<const float> motion, size_t motion_dim,
    std::span<const float> embedding, std::span<const float> timesteps,
    std::span<const float> headings, size_t batch, size_t frames,
    std::span<const float> pad_mask) try {
    const auto profile_started = std::chrono::steady_clock::now();
    execution_profile profile;
    active_profile_guard profile_guard(profile_enabled() ? &profile : nullptr);
    if (!batch || !frames || motion.size() != batch*frames*motion_dim ||
        embedding.size() != batch*4096 || timesteps.size() != batch ||
        headings.size() != batch)
        return std::unexpected("invalid Transformer input dimensions");
    if (!pad_mask.empty() && pad_mask.size() != batch*frames)
        return std::unexpected("invalid Transformer attention padding mask dimensions");
    const bool mask_active = !pad_mask.empty() && !pad_mask_all_valid(pad_mask, batch, frames);
    // Keep only the tiny per-key bias on the host.  The full
    // [batch, query, key] matrix is rebuilt inside each layer-chunk graph with
    // ggml_repeat; materializing it on the host every DDIM step allocated (and
    // re-uploaded) batch * seq^2 floats (about 135 MB for B=8, T=2000).
    std::vector<float> attention_key_bias;
    std::uint64_t mask_fingerprint = 0;
    if (mask_active) {
        if (auto valid = validate_pad_mask(pad_mask, batch, frames); !valid)
            return std::unexpected(valid.error());
        // The byte-stable non-packed reference path has no masked attention
        // formulation; padded batches require the packed attention graph.
        if (!packed_motion_attention())
            return std::unexpected("attention padding masks require packed motion attention "
                                   "(unset KIMODO_MOTION_PACKED_ATTENTION)");
        auto bias = build_attention_padding_key_bias(pad_mask, batch, frames, prefix_tokens);
        if (!bias) return std::unexpected(bias.error());
        attention_key_bias = std::move(*bias);
        mask_fingerprint = pad_mask_fingerprint(pad_mask);
    }
    const bool packed = packed_motion_attention();

    const int seq = prefix_tokens + static_cast<int>(frames);
    const std::string p(prefix);
    const int layer_chunk = motion_layer_chunk_size();
    cached_motion_transformer *cached = nullptr;
    // Cache keyed by graph shape and padding-mask configuration.  Masked
    // variable-length batches reuse the same topology across DDIM steps; the
    // per-call key bias [batch, seq] is bound as a normal graph input.
    if (motion_graph_cache_enabled()) {
        cached = transformer_cache(w, prefix, motion_dim, batch, frames, layer_chunk,
                                   mask_active, mask_fingerprint);
    } else if (w.graph_cache()) {
        w.graph_cache({});
    }

    const bool setup_cached = cached && cached->stages[0];
    const bool embedding_changed = !setup_cached ||
        cached->last_embedding.size() != embedding.size() ||
        !std::equal(cached->last_embedding.begin(), cached->last_embedding.end(), embedding.begin());
    const bool headings_changed = !setup_cached ||
        cached->last_headings.size() != headings.size() ||
        !std::equal(cached->last_headings.begin(), cached->last_headings.end(), headings.begin());
    std::vector<float> text, angle, position;
    std::vector<float> time(batch*width);
    if (embedding_changed) text.resize(batch*text_tokens*4096);
    if (headings_changed) angle.resize(batch*2);
    if (!setup_cached) position.resize(size_t(seq)*width);
    for (size_t b=0; b<batch; ++b) {
        if (embedding_changed)
            std::memcpy(text.data()+b*text_tokens*4096, embedding.data()+b*4096,
                        4096*sizeof(float));
        for (int d=0; d<width; d+=2) {
            const float value = timesteps[b]*std::pow(10000.f, -float(d)/width);
            time[b*width+d] = std::sin(value);
            time[b*width+d+1] = std::cos(value);
        }
        if (headings_changed) {
            angle[2*b] = std::cos(headings[b]);
            angle[2*b+1] = std::sin(headings[b]);
        }
    }
    if (!setup_cached) {
        for (int s=0; s<seq; ++s) for (int d=0; d<width; d+=2) {
            const float value = float(s)*std::pow(10000.f, -float(d)/width);
            position[size_t(s)*width+d] = std::sin(value);
            position[size_t(s)*width+d+1] = std::cos(value);
        }
    }

    auto run_graph = [&](size_t stage, size_t context_bytes, size_t output_values,
                         std::initializer_list<std::span<const float>> values,
                         std::initializer_list<bool> changed,
                         std::initializer_list<bool> retain,
                         auto &&build) -> std::expected<std::vector<float>, std::string> {
        if (cached && cached->stages[stage]) {
            bind_inputs(*cached->stages[stage], values, changed);
            return execute(*cached->stages[stage], w);
        }
        inputs.clear();
        auto *raw = ggml_init({context_bytes, nullptr, true});
        if (!raw) return std::unexpected("GGML context allocation failed");
        // Owner guard: build()/cache_graph()/execute() can throw (memory,
        // tensor lookup), and the outer catch below clears the thread-local
        // input list but has no context handle.  The guard frees the GGML
        // metadata context on every non-cached return and exception path.
        std::unique_ptr<ggml_context, void (*)(ggml_context *)> owner(raw, ggml_free);
        auto *ctx = owner.get();
        auto *out = build(ctx);
        if (cached) {
            // cache_graph takes ownership of ctx: it frees the context itself
            // on its retention-count error path, and the cached_motion_graph
            // destructor frees it on the remaining failure paths.
            owner.release();
            auto built = cache_graph(ctx, out, output_values, retain, w);
            if (!built) return std::unexpected(built.error());
            cached->stages[stage] = std::move(*built);
            return execute(*cached->stages[stage], w);
        }
        auto result = execute(ctx, out, output_values, w);
        return result;  // owner frees the context, including on throw
    };

    const size_t setup_context = cached ? cached_context_bytes : 128ULL*1024*1024;
    auto state_result = run_graph(0, setup_context, size_t(width)*seq*batch,
        {motion, text, time, angle, position},
        {true, embedding_changed, true, headings_changed, !setup_cached},
        {false, true, false, true, true},
        [&](ggml_context *ctx) {
            auto *m = linear(ctx, input(ctx,motion,int(motion_dim),int(frames),int(batch)),
                             weight(w,p+"input_linear.weight"), weight(w,p+"input_linear.bias"));
            auto *te = linear(ctx, input(ctx,text,4096,text_tokens,int(batch)),
                              weight(w,p+"embed_text.weight"), weight(w,p+"embed_text.bias"));
            auto *ti = linear(ctx, input(ctx,time,width,1,int(batch)),
                              weight(w,p+"embed_timestep.time_embed.0.weight"),
                              weight(w,p+"embed_timestep.time_embed.0.bias"));
            ti = linear(ctx, ggml_silu(ctx,ti),
                        weight(w,p+"embed_timestep.time_embed.2.weight"),
                        weight(w,p+"embed_timestep.time_embed.2.bias"));
            auto *he = linear(ctx, input(ctx,angle,2,1,int(batch)),
                              weight(w,p+"linear_first_heading_angle.weight"),
                              weight(w,p+"linear_first_heading_angle.bias"));
            auto *x = ggml_concat(ctx,ggml_concat(ctx,ggml_concat(ctx,te,ti,1),he,1),m,1);
            auto *pos = input(ctx,position,width,seq,1);
            return ggml_add(ctx,x,ggml_repeat(ctx,pos,x));
        });
    if (!state_result) return std::unexpected(state_result.error());
    if (cached) {
        if (embedding_changed) cached->last_embedding.assign(embedding.begin(), embedding.end());
        if (headings_changed) cached->last_headings.assign(headings.begin(), headings.end());
    }
    std::vector<float> state = std::move(*state_result);

    size_t stage = 1;
    for (int first=0; first<16; first+=layer_chunk, ++stage) {
        const size_t layer_context = cached ? cached_context_bytes : 256ULL*1024*1024;
        auto build_layers = [&](ggml_context *ctx) {
            auto *x = input(ctx,state,width,seq,int(batch));
            ggml_tensor *bias = nullptr;
            if (mask_active) {
                // key bias [seq, 1, 1, batch] -> [seq, seq, 1, batch]:
                // every query row sees the same key-validity pattern.
                auto *key_bias = input4(ctx, attention_key_bias, seq, 1, 1, int(batch));
                auto *masked_shape = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, seq, seq, 1,
                                                        int(batch));
                bias = ggml_repeat(ctx, key_bias, masked_shape);
            }
            for (int i=first; i<std::min(first+layer_chunk,16); ++i)
                x=layer(ctx,x,w,p+"seqTransEncoder.layers."+std::to_string(i)+".",seq,int(batch),packed,bias);
            return x;
        };
        auto next = mask_active
            ? run_graph(stage, layer_context, size_t(width)*seq*batch,
                        {state, attention_key_bias}, {true, true}, {false, false}, build_layers)
            : run_graph(stage, layer_context, size_t(width)*seq*batch,
                        {state}, {true}, {false}, build_layers);
        if (!next) return std::unexpected(next.error());
        state = std::move(*next);
    }

    const size_t outdim = size_t(weight(w,p+"output_linear.bias")->ne[0]);
    const size_t output_context = cached ? cached_context_bytes : 32ULL*1024*1024;
    auto result = run_graph(stage, output_context, outdim*frames*batch,
        {state}, {true}, {false},
        [&](ggml_context *ctx) {
            auto *all = input(ctx,state,width,seq,int(batch));
            auto *part = ggml_view_3d(ctx,all,width,frames,batch,all->nb[1],all->nb[2],
                                      size_t(prefix_tokens)*width*sizeof(float));
            part = ggml_cont(ctx,part);
            return linear(ctx,part,weight(w,p+"output_linear.weight"),
                          weight(w,p+"output_linear.bias"));
        });
    if (profile_enabled()) {
        std::fprintf(stderr,
                     "profile motion.transformer stage=%.*s calls=%u graph_ms=%.3f allocation_ms=%.3f upload_ms=%.3f compute_ms=%.3f download_ms=%.3f total_ms=%.3f\n",
                     static_cast<int>(prefix.size() - 1), prefix.data(), profile.calls, profile.graph_ms,
                     profile.allocation_ms, profile.upload_ms, profile.compute_ms, profile.download_ms,
                     profile_elapsed_ms(profile_started));
    }
    return result;
} catch(const std::exception&e){inputs.clear();return std::unexpected(e.what());}

std::expected<std::vector<float>, std::string> run_two_stage_denoiser(
    const ggml_motion_weights &weights, std::span<const float> x,
    std::span<const float> embedding, std::span<const float> timesteps,
    std::span<const float> headings, std::span<const float> mask,
    std::size_t batch, std::size_t frames) try {
    const size_t dim=weights.motion_dim(), root_input_dim=2*dim, body_input_dim=2*dim-1;
    if (!batch || !frames || !dim || x.size()!=batch*frames*root_input_dim || mask.size()!=batch*frames)
        return std::unexpected("invalid two-stage denoiser input dimensions");
    // Upstream twostage_denoiser.forward passes x_pad_mask to both stages and
    // uses lengths = x_pad_mask.sum(-1) for global_root_to_local_root.
    if (auto valid = validate_pad_mask(mask, batch, frames); !valid)
        return std::unexpected(valid.error());
    auto root=run_motion_transformer(weights,"root_model.",x,root_input_dim,embedding,timesteps,headings,batch,frames,mask);
    if(!root)return std::unexpected(root.error());
    auto gm=weights.f32_values("stats.global_root.mean"), gs=weights.f32_values("stats.global_root.std"), lm=weights.f32_values("stats.local_root.mean"), ls=weights.f32_values("stats.local_root.std");
    if(!gm)return std::unexpected(gm.error());
    if(!gs)return std::unexpected(gs.error());
    if(!lm)return std::unexpected(lm.error());
    if(!ls)return std::unexpected(ls.error());
    auto local=global_root_to_local_root(*root,mask,batch,frames,*gm,*gs,*lm,*ls);
    if(!local)return std::unexpected(local.error());
    std::vector<float> body_input(batch*frames*body_input_dim);
    for(std::size_t b=0;b<batch;++b) for(std::size_t t=0;t<frames;++t) {
        const auto src=(b*frames+t)*root_input_dim, dst=(b*frames+t)*body_input_dim;
        std::memcpy(body_input.data()+dst,local->data()+(b*frames+t)*4,4*sizeof(float));
        std::memcpy(body_input.data()+dst+4,x.data()+src+5,(root_input_dim-5)*sizeof(float));
    }
    auto body=run_motion_transformer(weights,"body_model.",body_input,body_input_dim,embedding,timesteps,headings,batch,frames,mask);
    if(!body)return std::unexpected(body.error());
    std::vector<float> output(batch*frames*dim);
    for(std::size_t b=0;b<batch;++b)for(std::size_t t=0;t<frames;++t){const auto r=(b*frames+t)*5, q=(b*frames+t)*(dim-5), o=(b*frames+t)*dim;std::memcpy(output.data()+o,root->data()+r,5*sizeof(float));std::memcpy(output.data()+o+5,body->data()+q,(dim-5)*sizeof(float));}
    return output;
} catch (const std::exception &error) {
    return std::unexpected(error.what());
}

std::expected<std::vector<float>, std::string> run_cfg_denoiser_conditioned(
    const ggml_motion_weights &weights, cfg_type mode,
    std::span<const float> motion, std::span<const float> embeddings,
    std::span<const float> observed, std::span<const float> observed_mask,
    std::span<const float> timesteps, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    float text_weight, float constraint_weight) try {
    const std::size_t dim = weights.motion_dim();
    if (!dim || !batch || !frames || motion.size() != batch*frames*dim ||
        (!embeddings.empty() && embeddings.size() != batch*4096) ||
        (!observed.empty() && observed.size() != batch*frames*dim) ||
        (!observed_mask.empty() && observed_mask.size() != batch*frames*dim) ||
        timesteps.size() != batch || headings.size() != batch)
        return std::unexpected("invalid CFG denoiser input dimensions");
    if (!pad_mask.empty() && pad_mask.size() != batch*frames)
        return std::unexpected("invalid CFG denoiser padding mask dimensions");
    for (std::size_t b=0;b<batch;++b)
        if (!std::isfinite(timesteps[b]) || !std::isfinite(headings[b]))
            return std::unexpected("non-finite CFG timestep or heading");
    if (mode != cfg_type::nocfg && (!std::isfinite(text_weight) || !std::isfinite(constraint_weight)))
        return std::unexpected("invalid CFG guidance weights");
    auto prepared = build_cfg_batch(mode, motion, embeddings, observed, observed_mask,
                                    headings, pad_mask, batch, frames, dim);
    if (!prepared) return std::unexpected(prepared.error());
    const std::size_t rows = prepared->multiplier * batch;
    std::vector<float> per_row_timesteps(rows);
    for (std::size_t row=0;row<rows;++row) per_row_timesteps[row] = timesteps[row % batch];
    const auto dedup = deduplicate_cfg_rows(*prepared, per_row_timesteps, rows, frames, dim);
    const std::size_t unique_rows = dedup.unique_rows.size();
    if (unique_rows == rows) {
        auto prediction = run_two_stage_denoiser(weights, prepared->motion_and_mask, prepared->text,
                                                 per_row_timesteps, prepared->headings,
                                                 prepared->pad_mask, rows, frames);
        if (!prediction) return std::unexpected(prediction.error());
        return reduce_cfg(mode, *prediction, text_weight, constraint_weight, batch, frames, dim);
    }
    // Run only the unique rows (deterministic first-occurrence order), then
    // copy each unique prediction back to every original row before the
    // unchanged reduce_cfg arithmetic.
    const std::size_t motion_row_values = frames * 2 * dim;
    std::vector<float> compact_motion(unique_rows * motion_row_values);
    std::vector<float> compact_text(unique_rows * 4096);
    std::vector<float> compact_headings(unique_rows);
    std::vector<float> compact_pad_mask(unique_rows * frames);
    std::vector<float> compact_timesteps(unique_rows);
    for (std::size_t index = 0; index < unique_rows; ++index) {
        const std::size_t row = dedup.unique_rows[index];
        std::memcpy(compact_motion.data() + index * motion_row_values,
                    prepared->motion_and_mask.data() + row * motion_row_values,
                    motion_row_values * sizeof(float));
        std::memcpy(compact_text.data() + index * 4096,
                    prepared->text.data() + row * 4096, 4096 * sizeof(float));
        compact_headings[index] = prepared->headings[row];
        std::memcpy(compact_pad_mask.data() + index * frames,
                    prepared->pad_mask.data() + row * frames, frames * sizeof(float));
        compact_timesteps[index] = per_row_timesteps[row];
    }
    auto compact_prediction = run_two_stage_denoiser(
        weights, compact_motion, compact_text, compact_timesteps,
        compact_headings, compact_pad_mask, unique_rows, frames);
    if (!compact_prediction) return std::unexpected(compact_prediction.error());
    const std::size_t prediction_row_values = frames * dim;
    std::vector<float> prediction(rows * prediction_row_values);
    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t unique_row = dedup.row_to_unique[row];
        std::memcpy(prediction.data() + row * prediction_row_values,
                    compact_prediction->data() + unique_row * prediction_row_values,
                    prediction_row_values * sizeof(float));
    }
    return reduce_cfg(mode, prediction, text_weight, constraint_weight, batch, frames, dim);
} catch (const std::exception &error) {
    return std::unexpected(error.what());
}

std::expected<std::vector<float>, std::string> run_separated_cfg_denoiser(
    const ggml_motion_weights &weights, std::span<const float> motion,
    std::span<const float> embedding, float timestep, float text_weight,
    float constraint_weight, std::size_t frames) {
    const float times[1] = {timestep};
    const float headings[1] = {0.f};
    return run_cfg_denoiser_conditioned(weights, cfg_type::separated, motion, embedding,
                                        {}, {}, times, headings, {}, 1, frames,
                                        text_weight, constraint_weight);
}

std::expected<std::vector<float>, std::string> run_separated_cfg_denoiser_conditioned(
    const ggml_motion_weights &weights, std::span<const float> motion,
    std::span<const float> embedding, std::span<const float> observed,
    std::span<const float> observed_mask, float timestep, float heading,
    float text_weight, float constraint_weight, std::size_t frames) {
    const float times[1] = {timestep};
    const float headings[1] = {heading};
    return run_cfg_denoiser_conditioned(weights, cfg_type::separated, motion, embedding,
                                        observed, observed_mask, times, headings, {},
                                        1, frames, text_weight, constraint_weight);
}

namespace {
std::expected<std::vector<float>, std::string> sample_batch_impl(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embeddings, std::span<const float> observed,
    std::span<const float> observed_mask, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    unsigned steps, cfg_type mode, float text_weight, float constraint_weight,
    progress_reporter *progress, const diffusion_perturbation_plan *perturbation_plan,
    std::string_view snapshot_label) {
    const std::size_t dim = weights.motion_dim();
    if (!dim || !batch || !frames || initial_noise.size() != batch*frames*dim)
        return std::unexpected("invalid initial motion noise dimensions");
    if (!embeddings.empty() && embeddings.size() != batch*4096)
        return std::unexpected("invalid motion embedding dimensions");
    if (!observed.empty() && observed.size() != batch*frames*dim)
        return std::unexpected("invalid observed motion dimensions");
    if (!observed_mask.empty() && observed_mask.size() != batch*frames*dim)
        return std::unexpected("invalid observed motion mask dimensions");
    if (headings.size() != batch)
        return std::unexpected("invalid first heading angle dimensions");
    if (!pad_mask.empty() && pad_mask.size() != batch*frames)
        return std::unexpected("invalid attention padding mask dimensions");
    auto schedule=make_cosine_schedule(1000,steps); if(!schedule)return std::unexpected(schedule.error());
    diffusion_perturbation_binding perturbation;
    bool perturbed = false;
    if (perturbation_plan && !perturbation_plan->empty()) {
        auto bound = bind_diffusion_perturbation_plan(*perturbation_plan, steps, batch,
                                                      frames, dim, snapshot_label);
        if (!bound) return std::unexpected(bound.error());
        perturbation = std::move(*bound);
        perturbed = true;
    }
    std::vector<float> state(initial_noise.begin(),initial_noise.end()), next(state.size());
    std::vector<float> timesteps(batch);
    for(unsigned i=steps;i-->0;) {
        const auto step_started = std::chrono::steady_clock::now();
        std::fill(timesteps.begin(), timesteps.end(), float(schedule->use_timesteps[i]));
        if (perturbed) {
            auto applied = apply_diffusion_perturbations(
                perturbation, i, perturbation_target::state, state.data(), state.size());
            if (!applied) return std::unexpected(applied.error());
            auto snapshot = write_diffusion_snapshots(
                perturbation, i, perturbation_target::state, state.data(), state.size());
            if (!snapshot) return std::unexpected(snapshot.error());
        }
        auto clean=run_cfg_denoiser_conditioned(weights, mode, state, embeddings, observed,
                                                observed_mask, timesteps, headings, pad_mask,
                                                batch, frames, text_weight, constraint_weight);
        if(!clean)return std::unexpected(clean.error());
        if (perturbed) {
            auto applied = apply_diffusion_perturbations(
                perturbation, i, perturbation_target::clean, clean->data(), clean->size());
            if (!applied) return std::unexpected(applied.error());
            auto snapshot = write_diffusion_snapshots(
                perturbation, i, perturbation_target::clean, clean->data(), clean->size());
            if (!snapshot) return std::unexpected(snapshot.error());
        }
        auto stepped=ddim_step(*schedule,i,state.data(),clean->data(),next.data(),state.size());
        if(!stepped)return std::unexpected(stepped.error());
        if (perturbed) {
            auto applied = apply_diffusion_perturbations(
                perturbation, i, perturbation_target::state_after, next.data(), next.size());
            if (!applied) return std::unexpected(applied.error());
            auto snapshot = write_diffusion_snapshots(
                perturbation, i, perturbation_target::state_after, next.data(), next.size());
            if (!snapshot) return std::unexpected(snapshot.error());
        }
        state.swap(next);
        if (progress)
            progress->on_denoise_step(static_cast<std::uint64_t>(steps - i), steps);
        if (profile_enabled())
            std::fprintf(stderr, "profile motion.diffusion_step index=%u ms=%.3f\n", i, profile_elapsed_ms(step_started));
    }
    return state;
}
} // namespace

std::expected<std::vector<float>, std::string> sample_motion_from_noise_conditioned_batch(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embeddings, std::span<const float> observed,
    std::span<const float> observed_mask, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    unsigned steps, cfg_type mode, float text_weight, float constraint_weight,
    progress_reporter *progress) {
    return sample_batch_impl(weights, initial_noise, embeddings, observed, observed_mask,
                             headings, pad_mask, batch, frames, steps, mode, text_weight,
                             constraint_weight, progress, nullptr, {});
}

std::expected<std::vector<float>, std::string> sample_motion_from_noise_conditioned_batch(
    const ggml_motion_weights &weights, std::span<const float> initial_noise,
    std::span<const float> embeddings, std::span<const float> observed,
    std::span<const float> observed_mask, std::span<const float> headings,
    std::span<const float> pad_mask, std::size_t batch, std::size_t frames,
    unsigned steps, cfg_type mode, float text_weight, float constraint_weight,
    progress_reporter *progress, const diffusion_perturbation_plan *perturbation_plan,
    std::string_view snapshot_label) {
    return sample_batch_impl(weights, initial_noise, embeddings, observed, observed_mask,
                             headings, pad_mask, batch, frames, steps, mode, text_weight,
                             constraint_weight, progress, perturbation_plan, snapshot_label);
}

std::expected<std::vector<float>, std::string> sample_motion_from_noise(
    const ggml_motion_weights &weights, std::span<const float> initial,
    std::span<const float> embedding, std::size_t frames, unsigned steps,
    float text_weight, float constraint_weight, progress_reporter *progress) {
    const float headings[1] = {0.f};
    return sample_motion_from_noise_conditioned_batch(weights, initial, embedding, {}, {}, headings, {},
                                                      1, frames, steps, cfg_type::separated,
                                                      text_weight, constraint_weight, progress);
}

std::expected<std::vector<float>, std::string> sample_motion_from_noise(
    const ggml_motion_weights &weights, std::span<const float> initial,
    std::span<const float> embedding, std::size_t frames, unsigned steps,
    float text_weight, float constraint_weight, progress_reporter *progress,
    const diffusion_perturbation_plan *perturbation_plan, std::string_view snapshot_label) {
    const float headings[1] = {0.f};
    return sample_motion_from_noise_conditioned_batch(
        weights, initial, embedding, {}, {}, headings, {}, 1, frames, steps,
        cfg_type::separated, text_weight, constraint_weight, progress, perturbation_plan,
        snapshot_label);
}

std::expected<std::vector<float>, std::string> sample_motion_from_noise_conditioned(
    const ggml_motion_weights &weights, std::span<const float> initial,
    std::span<const float> embedding, std::span<const float> observed,
    std::span<const float> observed_mask, float heading, std::size_t frames,
    unsigned steps, float text_weight, float constraint_weight,
    progress_reporter *progress) {
    const float headings[1] = {heading};
    return sample_motion_from_noise_conditioned_batch(weights, initial, embedding, observed,
                                                      observed_mask, headings, {}, 1, frames,
                                                      steps, cfg_type::separated, text_weight,
                                                      constraint_weight, progress);
}

std::expected<std::vector<float>, std::string> sample_motion_from_noise_conditioned(
    const ggml_motion_weights &weights, std::span<const float> initial,
    std::span<const float> embedding, std::span<const float> observed,
    std::span<const float> observed_mask, float heading, std::size_t frames,
    unsigned steps, float text_weight, float constraint_weight,
    progress_reporter *progress, const diffusion_perturbation_plan *perturbation_plan,
    std::string_view snapshot_label) {
    const float headings[1] = {heading};
    return sample_motion_from_noise_conditioned_batch(
        weights, initial, embedding, observed, observed_mask, headings, {}, 1, frames, steps,
        cfg_type::separated, text_weight, constraint_weight, progress, perturbation_plan,
        snapshot_label);
}
}
