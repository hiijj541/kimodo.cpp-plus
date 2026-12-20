// Synthetic-weight bit-exact regression and invalidation stress for P1-9
// masked graph caching.
//
// The real-weight equivalents live in tests/denoiser_runtime_test.cpp (stages
// "cache", "cfg", "sample", "cache-stress") and are re-run against the three
// released checkpoints.  This test builds sparse synthetic motion GGUFs whose
// selected tensors are non-zero and exercises the real transformer/cache code
// on the CPU backend:
//
//   * masked variable-length batches: cached vs KIMODO_MOTION_GRAPH_CACHE=0
//     bit-exact on first/subsequent steps, with cached topology reuse;
//   * invalidation on batch, frames, layer-chunk, mask_active and pad-mask
//     validity-fingerprint changes, including A->B->A single-slot eviction;
//   * per-call changing motion/timesteps/embedding/headings never read stale
//     retained inputs;
//   * KIMODO_MOTION_GRAPH_CACHE=0 clears the cache and re-enabling rebuilds;
//   * root vs body prefixes share the cache owner without colliding, and the
//     two-stage denoiser reuses both transformers bit-exactly;
//   * all-valid mask vs absent mask equivalence and packed vs reference
//     attention layout bit-exactness (unmasked);
//   * independent model handles (different skeleton/motion_dim) keep separate
//     caches and reloading a handle starts with an empty cache.

#include "synthetic_model.hpp"

#include "denoiser.hpp"
#include "ggml_weights.hpp"
#include "motion_graph_cache.hpp"
#include "skeleton.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void write_synthetic_weights(std::ofstream &out, const std::string &name,
                             std::uint64_t offset, std::uint64_t elements) {
    (void) offset;
    const auto fill = [&](auto &&generate) {
        std::vector<float> values(static_cast<std::size_t>(elements));
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = generate(static_cast<std::uint64_t>(i));
        out.write(reinterpret_cast<const char *>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
    };
    const auto ends_with = [&](std::string_view suffix) {
        return std::string_view(name).ends_with(suffix);
    };
    if (ends_with("input_linear.weight")) {
        fill([](std::uint64_t i) {
            return 0.01f * static_cast<float>(static_cast<int>((i * 13 + 7) % 19) - 9);
        });
    } else if (ends_with("output_linear.weight")) {
        fill([](std::uint64_t i) {
            return 0.02f * static_cast<float>(static_cast<int>((i * 7 + 2) % 11) - 5);
        });
    } else if (ends_with("output_linear.bias")) {
        fill([](std::uint64_t i) {
            return 0.05f * static_cast<float>(static_cast<int>((i * 3 + 1) % 7) - 3);
        });
    } else if (ends_with("embed_text.weight")) {
        fill([](std::uint64_t i) {
            return 0.0005f * static_cast<float>(static_cast<int>((i * 11 + 5) % 23) - 11);
        });
    } else if (ends_with("embed_text.bias")) {
        fill([](std::uint64_t i) {
            return 0.005f * static_cast<float>(static_cast<int>(i % 13) - 6);
        });
    } else if (ends_with("embed_timestep.time_embed.0.weight") ||
               ends_with("embed_timestep.time_embed.2.weight")) {
        fill([](std::uint64_t i) {
            return 0.002f * static_cast<float>(static_cast<int>((i * 19 + 3) % 29) - 14);
        });
    } else if (ends_with("embed_timestep.time_embed.0.bias") ||
               ends_with("embed_timestep.time_embed.2.bias")) {
        fill([](std::uint64_t i) {
            return 0.003f * static_cast<float>(static_cast<int>(i % 17) - 8);
        });
    } else if (ends_with("linear_first_heading_angle.weight")) {
        fill([](std::uint64_t i) {
            return 0.004f * static_cast<float>(static_cast<int>((i * 5 + 1) % 11) - 5);
        });
    } else if (ends_with("linear_first_heading_angle.bias")) {
        fill([](std::uint64_t i) {
            return 0.002f * static_cast<float>(static_cast<int>(i % 5) - 2);
        });
    } else if (ends_with("layers.0.self_attn.in_proj_weight")) {
        fill([](std::uint64_t i) {
            return 0.002f * static_cast<float>(static_cast<int>((i * 17 + 3) % 23) - 11);
        });
    } else if (ends_with("layers.0.self_attn.out_proj.weight")) {
        fill([](std::uint64_t i) {
            return 0.002f * static_cast<float>(static_cast<int>((i * 29 + 5) % 31) - 15);
        });
    } else if (ends_with("norm1.weight") || ends_with("norm2.weight")) {
        fill([](std::uint64_t) { return 1.0f; });
    } else if (ends_with("self_attn.in_proj_bias") ||
               ends_with("self_attn.out_proj.bias") || ends_with("linear1.bias") ||
               ends_with("linear2.bias") || ends_with("norm1.bias") ||
               ends_with("norm2.bias")) {
        fill([](std::uint64_t i) {
            return 0.001f * static_cast<float>(static_cast<int>(i % 9) - 4);
        });
    }
}

bool bit_equal(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

void require_bit_exact(const std::vector<float> &actual,
                       const std::vector<float> &expected, const std::string &label) {
    require(actual.size() == expected.size(), label + ": size mismatch");
    require(actual.empty() ||
                std::memcmp(actual.data(), expected.data(),
                            actual.size() * sizeof(float)) == 0,
            label + ": not bit-exact");
}

void set_environment(const char *name, const char *value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) (void) setenv(name, value, 1);
    else (void) unsetenv(name);
#endif
}

std::vector<float> make_motion(std::size_t batch, std::size_t frames, std::size_t dim,
                               float phase) {
    std::vector<float> values(batch * frames * dim);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = 0.03f * std::sin(static_cast<float>(i + 1) * 0.37f + phase) +
                    0.02f * std::cos(static_cast<float>(i + 3) * 0.11f - phase);
    return values;
}

std::vector<float> make_embedding(std::size_t batch, float phase) {
    std::vector<float> values(batch * 4096);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = 0.02f * std::cos(static_cast<float>(i + 5) * 0.11f + phase) +
                    0.01f * std::sin(static_cast<float>(i % 97) * 0.23f - phase);
    return values;
}

std::vector<float> make_timesteps(std::size_t batch, float phase) {
    std::vector<float> values(batch);
    for (std::size_t b = 0; b < batch; ++b)
        values[b] = 10.f + 13.f * phase + 101.f * static_cast<float>(b);
    return values;
}

std::vector<float> make_headings(std::size_t batch, float phase) {
    std::vector<float> values(batch);
    for (std::size_t b = 0; b < batch; ++b)
        values[b] = 0.17f * phase + 0.31f * static_cast<float>(b) - 0.4f;
    return values;
}

std::vector<float> make_mask(std::size_t batch, std::size_t frames,
                             const std::vector<std::size_t> &lengths,
                             float valid_value = 1.f) {
    std::vector<float> mask(batch * frames, 0.f);
    for (std::size_t b = 0; b < batch; ++b)
        for (std::size_t t = 0; t < lengths.at(b) && t < frames; ++t)
            mask[b * frames + t] = valid_value;
    return mask;
}

std::vector<float> all_valid_mask(std::size_t batch, std::size_t frames) {
    return std::vector<float>(batch * frames, 1.f);
}

std::vector<float> run_transformer(const kimodo::detail::ggml_motion_weights &weights,
                                   const char *prefix, std::size_t input_dim,
                                   const std::vector<float> &motion,
                                   const std::vector<float> &embedding,
                                   const std::vector<float> &timesteps,
                                   const std::vector<float> &headings,
                                   std::size_t batch, std::size_t frames,
                                   const std::vector<float> &mask) {
    auto result = kimodo::detail::run_motion_transformer(
        weights, prefix, motion, input_dim, embedding, timesteps, headings,
        batch, frames, mask);
    if (!result) throw std::runtime_error(result.error());
    return *result;
}

std::vector<float> run_full(const kimodo::detail::ggml_motion_weights &weights,
                            const std::vector<float> &motion_and_mask,
                            const std::vector<float> &embedding,
                            const std::vector<float> &timesteps,
                            const std::vector<float> &headings,
                            const std::vector<float> &mask,
                            std::size_t batch, std::size_t frames) {
    auto result = kimodo::detail::run_two_stage_denoiser(
        weights, motion_and_mask, embedding, timesteps, headings, mask, batch, frames);
    if (!result) throw std::runtime_error(result.error());
    return *result;
}

} // namespace

int main() try {
    const auto started = std::chrono::steady_clock::now();
    const auto stats = kimodo_test::default_synthetic_stats();
    auto metadata = kimodo_test::metadata_defaults();
    metadata.write_tensor = [](std::ofstream &out, const std::string &name,
                               std::uint64_t offset, std::uint64_t elements) {
        write_synthetic_weights(out, name, offset, elements);
    };
    const auto model_path = kimodo_test::write_synthetic_motion_gguf(
        "kimodo-motion-cache-parity-test.gguf", metadata, &stats);
    std::printf("synthetic model written in %.3f s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    kimodo::detail::configure_backend_environment();
    auto weights = kimodo::detail::ggml_motion_weights::load(model_path.string());
    if (!weights) throw std::runtime_error(weights.error());
    const std::size_t motion_dim = (*weights)->motion_dim();
    const std::size_t root_dim = 2 * motion_dim;
    const std::size_t body_dim = 2 * motion_dim - 1;

    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "1");
    set_environment("KIMODO_MOTION_LAYER_CHUNK", "8");
    set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");

    const auto uncached_root = [&](const std::vector<float> &motion,
                                   const std::vector<float> &embedding,
                                   const std::vector<float> &timesteps,
                                   const std::vector<float> &headings,
                                   std::size_t batch, std::size_t frames,
                                   const std::vector<float> &mask,
                                   const char *prefix = "root_model.",
                                   std::size_t input_dim = 0,
                                   const char *chunk = nullptr) -> std::vector<float> {
        const std::size_t dim = input_dim ? input_dim : root_dim;
        std::string previous_chunk;
        if (const char *value = std::getenv("KIMODO_MOTION_LAYER_CHUNK")) previous_chunk = value;
        if (chunk) set_environment("KIMODO_MOTION_LAYER_CHUNK", chunk);
        set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
        auto result = run_transformer(**weights, prefix, dim, motion, embedding, timesteps,
                                      headings, batch, frames, mask);
        require((*weights)->graph_cache() == nullptr,
                "KIMODO_MOTION_GRAPH_CACHE=0 did not keep the cache cleared");
        if (chunk) {
            if (previous_chunk.empty()) set_environment("KIMODO_MOTION_LAYER_CHUNK", "8");
            else set_environment("KIMODO_MOTION_LAYER_CHUNK", previous_chunk.c_str());
        }
        return result;
    };
    const auto uncached_full = [&](const std::vector<float> &motion_and_mask,
                                   const std::vector<float> &embedding,
                                   const std::vector<float> &timesteps,
                                   const std::vector<float> &headings,
                                   const std::vector<float> &mask,
                                   std::size_t batch, std::size_t frames) {
        set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
        auto result = run_full(**weights, motion_and_mask, embedding, timesteps, headings,
                               mask, batch, frames);
        require((*weights)->graph_cache() == nullptr,
                "KIMODO_MOTION_GRAPH_CACHE=0 did not keep the cache cleared (full)");
        return result;
    };

    // ---- Configuration inputs and uncached references --------------------
    const std::size_t batch_a = 2, frames_a = 8;
    const auto motion_a = make_motion(batch_a, frames_a, root_dim, 0.2f);
    const auto embedding_a = make_embedding(batch_a, 0.3f);
    const auto times_a = make_timesteps(batch_a, 0.f);
    const auto headings_a = make_headings(batch_a, 0.f);
    const auto mask_a = make_mask(batch_a, frames_a, {8, 5});
    const auto mask_a_float = make_mask(batch_a, frames_a, {8, 5}, 0.6f);
    const auto mask_m2 = make_mask(batch_a, frames_a, {8, 2});
    const auto empty_mask = std::vector<float>{};
    const auto all_valid_a = all_valid_mask(batch_a, frames_a);

    const auto times_a_changed = make_timesteps(batch_a, 1.f);
    const auto headings_a_changed = make_headings(batch_a, 1.f);
    const auto embedding_a_changed = make_embedding(batch_a, 1.4f);
    const auto motion_a_changed = make_motion(batch_a, frames_a, root_dim, 1.1f);

    const std::size_t batch_b = 3;
    const auto motion_b = make_motion(batch_b, frames_a, root_dim, 2.0f);
    const auto embedding_b = make_embedding(batch_b, 2.0f);
    const auto times_b = make_timesteps(batch_b, 2.f);
    const auto headings_b = make_headings(batch_b, 2.f);
    const auto mask_b = make_mask(batch_b, frames_a, {8, 5, 3});

    const std::size_t frames_f = 6;
    const auto motion_f = make_motion(batch_a, frames_f, root_dim, 3.0f);
    const auto embedding_f = make_embedding(batch_a, 3.0f);
    const auto times_f = make_timesteps(batch_a, 3.f);
    const auto headings_f = make_headings(batch_a, 3.f);
    const auto mask_f = make_mask(batch_a, frames_f, {6, 4});

    const std::size_t frames_body = 4;
    const auto motion_body = make_motion(batch_a, frames_body, body_dim, 4.0f);
    const auto embedding_body = make_embedding(batch_a, 4.0f);
    const auto times_body = make_timesteps(batch_a, 4.f);
    const auto headings_body = make_headings(batch_a, 4.f);
    const auto mask_body = make_mask(batch_a, frames_body, {4, 3});
    const auto motion_root_small = make_motion(batch_a, frames_body, root_dim, 4.5f);

    const std::size_t frames_full = 6;
    const auto full_motion = make_motion(batch_a, frames_full, root_dim, 5.0f);
    const auto full_embedding = make_embedding(batch_a, 5.0f);
    const auto full_times = make_timesteps(batch_a, 5.f);
    const auto full_headings = make_headings(batch_a, 5.f);
    const auto full_mask = make_mask(batch_a, frames_full, {6, 5});
    const auto full_times_next = make_timesteps(batch_a, 6.f);
    const auto full_motion_next = make_motion(batch_a, frames_full, root_dim, 6.0f);

    std::printf("building uncached references...\n");
    const auto ref_a = uncached_root(motion_a, embedding_a, times_a, headings_a,
                                     batch_a, frames_a, mask_a);
    const auto ref_a_times = uncached_root(motion_a, embedding_a, times_a_changed,
                                           headings_a, batch_a, frames_a, mask_a);
    const auto ref_a_headings = uncached_root(motion_a, embedding_a, times_a,
                                              headings_a_changed, batch_a, frames_a, mask_a);
    const auto ref_a_embedding = uncached_root(motion_a, embedding_a_changed, times_a,
                                               headings_a, batch_a, frames_a, mask_a);
    const auto ref_a_motion = uncached_root(motion_a_changed, embedding_a, times_a,
                                            headings_a, batch_a, frames_a, mask_a);
    const auto ref_a_float_mask = uncached_root(motion_a, embedding_a, times_a,
                                                headings_a, batch_a, frames_a, mask_a_float);
    const auto ref_m2 = uncached_root(motion_a, embedding_a, times_a, headings_a,
                                      batch_a, frames_a, mask_m2);
    const auto ref_empty = uncached_root(motion_a, embedding_a, times_a, headings_a,
                                         batch_a, frames_a, empty_mask);
    const auto ref_all_valid = uncached_root(motion_a, embedding_a, times_a, headings_a,
                                             batch_a, frames_a, all_valid_a);
    const auto ref_chunk4 = uncached_root(motion_a, embedding_a, times_a, headings_a,
                                          batch_a, frames_a, mask_a, "root_model.",
                                          root_dim, "4");
    const auto ref_chunk16 = uncached_root(motion_a, embedding_a, times_a, headings_a,
                                           batch_a, frames_a, mask_a, "root_model.",
                                           root_dim, "16");
    const auto ref_b = uncached_root(motion_b, embedding_b, times_b, headings_b,
                                     batch_b, frames_a, mask_b);
    const auto ref_f = uncached_root(motion_f, embedding_f, times_f, headings_f,
                                     batch_a, frames_f, mask_f);
    const auto ref_body = uncached_root(motion_body, embedding_body, times_body,
                                        headings_body, batch_a, frames_body, mask_body,
                                        "body_model.", body_dim);
    const auto ref_root_small = uncached_root(motion_root_small, embedding_body, times_body,
                                              headings_body, batch_a, frames_body, mask_body,
                                              "root_model.", root_dim);
    const auto ref_full0 = uncached_full(full_motion, full_embedding, full_times,
                                         full_headings, full_mask, batch_a, frames_full);
    const auto ref_full1 = uncached_full(full_motion_next, full_embedding, full_times_next,
                                         full_headings, full_mask, batch_a, frames_full);
    // Reference attention layout (KIMODO_MOTION_PACKED_ATTENTION=0) must be
    // bit-exact with the packed unmasked path.
    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "0");
    const auto ref_empty_packed0 = uncached_root(motion_a, embedding_a, times_a, headings_a,
                                                 batch_a, frames_a, empty_mask);
    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "1");
    require_bit_exact(ref_empty, ref_empty_packed0, "packed vs reference attention (unmasked)");
    require_bit_exact(ref_all_valid, ref_empty, "all-valid pad mask vs absent mask");
    require_bit_exact(ref_a_float_mask, ref_a, "pad-mask valid threshold 0.6 vs 1.0");
    require_bit_exact(ref_chunk4, ref_a, "layer chunk 4 vs 8");
    require_bit_exact(ref_chunk16, ref_a, "layer chunk 16 vs 8");

    // ---- Cached sequence with pointer/invalidation checks ----------------
    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "1");
    set_environment("KIMODO_MOTION_LAYER_CHUNK", "8");
    set_environment("KIMODO_MOTION_GRAPH_CACHE", nullptr);

    const auto run_cached = [&](const std::vector<float> &motion,
                                const std::vector<float> &embedding,
                                const std::vector<float> &timesteps,
                                const std::vector<float> &headings,
                                std::size_t batch, std::size_t frames,
                                const std::vector<float> &mask,
                                const char *prefix = "root_model.",
                                std::size_t input_dim = 0) {
        return run_transformer(**weights, prefix, input_dim ? input_dim : root_dim,
                               motion, embedding, timesteps, headings, batch, frames, mask);
    };

    const auto first = run_cached(motion_a, embedding_a, times_a, headings_a,
                                  batch_a, frames_a, mask_a);
    require_bit_exact(first, ref_a, "first cached run");
    auto *cache = (*weights)->graph_cache();
    require(cache != nullptr, "first cached run did not create a cache");
    require(cache->batch == batch_a && cache->frames == frames_a &&
                cache->layer_chunk == 8 && cache->mask_active &&
                cache->transformers.size() == 1 &&
                cache->transformers[0]->stages.size() >= 4 &&
                cache->transformers[0]->stages[1] != nullptr &&
                cache->transformers[0]->stages[2] != nullptr,
            "first cached run cache keys/stages mismatch");
    auto *transformer_ptr = cache->transformers[0].get();
    auto *layer_graph_ptr = cache->transformers[0]->stages[1].get();
    const std::uint64_t fingerprint_a = cache->mask_fingerprint;
    require(fingerprint_a != 0, "masked cache fingerprint is zero");

    // Error paths after a graph is cached must not poison the retained inputs or
    // replace the cache: a non-finite mask, a non-prefix mask and a wrong
    // embedding extent all fail validation before graph execution.
    {
        auto bad_mask = mask_a;
        bad_mask[0] = std::numeric_limits<float>::quiet_NaN();
        auto rejected = kimodo::detail::run_motion_transformer(
            **weights, "root_model.", motion_a, root_dim, embedding_a, times_a,
            headings_a, batch_a, frames_a, bad_mask);
        require(!rejected.has_value(), "non-finite pad mask was not rejected");
        auto non_prefix = mask_a;
        non_prefix[0] = 0.f;
        rejected = kimodo::detail::run_motion_transformer(
            **weights, "root_model.", motion_a, root_dim, embedding_a, times_a,
            headings_a, batch_a, frames_a, non_prefix);
        require(!rejected.has_value(), "non-prefix pad mask was not rejected");
        const auto short_embedding = std::vector<float>(embedding_a.size() - 1, 0.1f);
        rejected = kimodo::detail::run_motion_transformer(
            **weights, "root_model.", motion_a, root_dim, short_embedding, times_a,
            headings_a, batch_a, frames_a, mask_a);
        require(!rejected.has_value(), "invalid embedding extent was not rejected");
        require((*weights)->graph_cache() == cache &&
                    cache->transformers[0].get() == transformer_ptr &&
                    cache->transformers[0]->stages[1].get() == layer_graph_ptr,
                "rejected calls disturbed the cached topology");
        require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                     batch_a, frames_a, mask_a),
                          first, "valid call after rejected inputs");
    }

    const auto next = run_cached(motion_a, embedding_a, times_a_changed, headings_a,
                                 batch_a, frames_a, mask_a);
    require_bit_exact(next, ref_a_times, "subsequent cached step");
    require(!bit_equal(next, first), "timestep change had no effect on output");
    require((*weights)->graph_cache() == cache &&
                cache->transformers[0].get() == transformer_ptr &&
                cache->transformers[0]->stages[1].get() == layer_graph_ptr,
            "same-shape/subsequent step rebuilt the cached topology");

    const auto headings_out = run_cached(motion_a, embedding_a, times_a,
                                         headings_a_changed, batch_a, frames_a, mask_a);
    require_bit_exact(headings_out, ref_a_headings, "cached heading change");
    require(!bit_equal(headings_out, first), "heading change had no effect on output");
    const auto embedding_out = run_cached(motion_a, embedding_a_changed, times_a,
                                          headings_a, batch_a, frames_a, mask_a);
    require_bit_exact(embedding_out, ref_a_embedding, "cached embedding change");
    require(!bit_equal(embedding_out, first), "embedding change had no effect on output");
    const auto motion_out = run_cached(motion_a_changed, embedding_a, times_a,
                                       headings_a, batch_a, frames_a, mask_a);
    require_bit_exact(motion_out, ref_a_motion, "cached motion change");
    require(!bit_equal(motion_out, first), "motion change had no effect on output");
    require((*weights)->graph_cache() == cache &&
                cache->transformers[0].get() == transformer_ptr &&
                cache->transformers[0]->stages[1].get() == layer_graph_ptr,
            "per-call input changes rebuilt the cached topology");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "return to original per-call inputs");

    // Same validity pattern but different valid float value (0.6 vs 1.0): the
    // fingerprint key is unchanged and the output stays bit-identical.
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a_float),
                      ref_a_float_mask, "float-value-equivalent pad mask");
    require((*weights)->graph_cache() == cache &&
                cache->transformers[0].get() == transformer_ptr,
            "equivalent pad-mask float change rebuilt the cache");

    // Pad-mask validity fingerprint change (same batch/frames).
    const auto m2_out = run_cached(motion_a, embedding_a, times_a, headings_a,
                                   batch_a, frames_a, mask_m2);
    require_bit_exact(m2_out, ref_m2, "changed pad-mask fingerprint");
    require(!bit_equal(m2_out, first), "changed pad-mask fingerprint had no effect");
    auto *cache_m2 = (*weights)->graph_cache();
    require(cache_m2 != nullptr && cache_m2 != cache && cache_m2->mask_active &&
                cache_m2->mask_fingerprint != fingerprint_a,
            "pad-mask fingerprint change did not replace the cache key");
    auto *m2_layer_graph = cache_m2->transformers[0]->stages[1].get();
    require(m2_layer_graph != layer_graph_ptr, "pad-mask change reused the old layer graph");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "A after B-mask eviction");
    auto *cache_a_again = (*weights)->graph_cache();
    require(cache_a_again != nullptr && cache_a_again != cache_m2 &&
                cache_a_again->mask_fingerprint == fingerprint_a,
            "returning to A mask did not rebuild the single-slot cache");

    // batch change and return.
    const auto b_out = run_cached(motion_b, embedding_b, times_b, headings_b,
                                  batch_b, frames_a, mask_b);
    require_bit_exact(b_out, ref_b, "batch change");
    auto *cache_b = (*weights)->graph_cache();
    require(cache_b != nullptr && cache_b != cache_a_again && cache_b->batch == batch_b,
            "batch change did not replace the cache");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "A after batch eviction");

    // frames change and return.
    const auto f_out = run_cached(motion_f, embedding_f, times_f, headings_f,
                                  batch_a, frames_f, mask_f);
    require_bit_exact(f_out, ref_f, "frames change");
    auto *cache_f = (*weights)->graph_cache();
    require(cache_f != nullptr && cache_f->frames == frames_f,
            "frames change did not replace the cache");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "A after frames eviction");

    // layer-chunk change and return (bit-exact across chunk sizes).
    set_environment("KIMODO_MOTION_LAYER_CHUNK", "4");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      ref_chunk4, "layer chunk 4 cached");
    require((*weights)->graph_cache() != nullptr &&
                (*weights)->graph_cache()->layer_chunk == 4,
            "layer chunk change did not replace the cache");
    set_environment("KIMODO_MOTION_LAYER_CHUNK", "16");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      ref_chunk16, "layer chunk 16 cached");
    require((*weights)->graph_cache() != nullptr &&
                (*weights)->graph_cache()->layer_chunk == 16,
            "layer chunk 16 did not replace the cache");
    set_environment("KIMODO_MOTION_LAYER_CHUNK", "8");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "layer chunk return to 8");
    auto *cache_chunk8 = (*weights)->graph_cache();
    // An invalid chunk string falls back to the same default (8) key.
    set_environment("KIMODO_MOTION_LAYER_CHUNK", "not-a-number");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "invalid layer chunk fallback");
    require((*weights)->graph_cache() == cache_chunk8,
            "invalid layer chunk fallback did not reuse the chunk-8 cache");
    set_environment("KIMODO_MOTION_LAYER_CHUNK", "8");

    // mask_active toggle and all-valid/absent mask equivalence.
    const auto empty_out = run_cached(motion_a, embedding_a, times_a, headings_a,
                                      batch_a, frames_a, empty_mask);
    require_bit_exact(empty_out, ref_empty, "unmasked cached");
    require(!bit_equal(empty_out, first), "padding mask did not affect output");
    auto *cache_unmasked = (*weights)->graph_cache();
    require(cache_unmasked != nullptr && !cache_unmasked->mask_active,
            "unmasked run did not switch the cache topology");
    const auto all_valid_out = run_cached(motion_a, embedding_a, times_a, headings_a,
                                          batch_a, frames_a, all_valid_a);
    require_bit_exact(all_valid_out, ref_all_valid, "all-valid mask cached");
    require((*weights)->graph_cache() == cache_unmasked,
            "all-valid mask did not share the unmasked cache key");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "masked A after unmasked cache");

    // root and body prefixes share the cache owner without colliding.
    const auto body_out = run_cached(motion_body, embedding_body, times_body,
                                     headings_body, batch_a, frames_body, mask_body,
                                     "body_model.", body_dim);
    require_bit_exact(body_out, ref_body, "body prefix cached");
    auto *cache_prefix = (*weights)->graph_cache();
    require(cache_prefix != nullptr && cache_prefix->transformers.size() == 1 &&
                cache_prefix->transformers[0]->prefix == "body_model.",
            "body prefix cache state mismatch");
    const auto root_small_out = run_cached(motion_root_small, embedding_body, times_body,
                                           headings_body, batch_a, frames_body, mask_body,
                                           "root_model.", root_dim);
    require_bit_exact(root_small_out, ref_root_small, "root prefix same shape cached");
    require((*weights)->graph_cache() == cache_prefix &&
                cache_prefix->transformers.size() == 2,
            "root and body prefixes did not coexist under one cache key");
    require_bit_exact(run_cached(motion_body, embedding_body, times_body, headings_body,
                                 batch_a, frames_body, mask_body,
                                 "body_model.", body_dim),
                      ref_body, "body prefix reuse with root present");
    require((*weights)->graph_cache() == cache_prefix,
            "body/root prefix reuse replaced the cache");

    // two-stage denoiser reuses both transformers.
    const auto full0 = run_full(**weights, full_motion, full_embedding, full_times,
                                full_headings, full_mask, batch_a, frames_full);
    require_bit_exact(full0, ref_full0, "two-stage cached step 0");
    auto *cache_full = (*weights)->graph_cache();
    require(cache_full != nullptr && cache_full->transformers.size() == 2 &&
                cache_full->frames == frames_full,
            "two-stage cache did not retain root+body transformers");
    auto *full_root_transformer = cache_full->transformers[0].get();
    auto *full_body_transformer = cache_full->transformers[1].get();
    auto *full_root_layer = full_root_transformer->stages[1].get();
    auto *full_body_layer = full_body_transformer->stages[1].get();
    require(full_root_layer != nullptr && full_body_layer != nullptr,
            "two-stage cache did not build both layer graphs");
    const auto full1 = run_full(**weights, full_motion_next, full_embedding,
                                full_times_next, full_headings, full_mask, batch_a,
                                frames_full);
    require_bit_exact(full1, ref_full1, "two-stage cached step 1");
    require((*weights)->graph_cache() == cache_full &&
                cache_full->transformers[0].get() == full_root_transformer &&
                cache_full->transformers[1].get() == full_body_transformer &&
                full_root_transformer->stages[1].get() == full_root_layer &&
                full_body_transformer->stages[1].get() == full_body_layer,
            "two-stage cache rebuilt between steps");

    // cache disable and re-enable.
    set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "cache disabled A");
    require((*weights)->graph_cache() == nullptr,
            "KIMODO_MOTION_GRAPH_CACHE=0 did not clear the cache");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a_changed, headings_a,
                                 batch_a, frames_a, mask_a),
                      ref_a_times, "cache disabled A next");
    require((*weights)->graph_cache() == nullptr,
            "cache disabled run unexpectedly created a cache");
    set_environment("KIMODO_MOTION_GRAPH_CACHE", nullptr);
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "cache re-enabled A");
    auto *cache_reenabled = (*weights)->graph_cache();
    require(cache_reenabled != nullptr && cache_reenabled != cache_full,
            "cache re-enable did not rebuild");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a_changed, headings_a,
                                 batch_a, frames_a, mask_a),
                      ref_a_times, "cache re-enabled next");
    require((*weights)->graph_cache() == cache_reenabled,
            "cache re-enabled next step rebuilt the cache");

    // A -> B -> A eviction loop: every shape transition replaces the single
    // retained topology, and returning to A reproduces the same bits.
    auto *previous_cache = cache_reenabled;
    for (int cycle = 0; cycle < 3; ++cycle) {
        const auto b_cycle = run_cached(motion_b, embedding_b, times_b, headings_b,
                                        batch_b, frames_a, mask_b);
        require_bit_exact(b_cycle, ref_b, "eviction loop B");
        auto *cache_b_cycle = (*weights)->graph_cache();
        require(cache_b_cycle != nullptr && cache_b_cycle != previous_cache,
                "eviction loop did not replace cache on A->B");
        const auto a_cycle = run_cached(motion_a, embedding_a, times_a, headings_a,
                                        batch_a, frames_a, mask_a);
        require_bit_exact(a_cycle, first, "eviction loop A");
        auto *cache_a_cycle = (*weights)->graph_cache();
        require(cache_a_cycle != nullptr && cache_a_cycle != cache_b_cycle,
                "eviction loop did not replace cache on B->A");
        previous_cache = cache_a_cycle;
    }

    // packed-attention-off reference path: cache is disabled/cleared on
    // unmasked runs and masked runs are rejected before graph construction.
    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "0");
    const auto packed0_out = run_cached(motion_a, embedding_a, times_a, headings_a,
                                        batch_a, frames_a, empty_mask);
    require_bit_exact(packed0_out, ref_empty_packed0, "packed-off unmasked cached");
    require((*weights)->graph_cache() == nullptr,
            "KIMODO_MOTION_PACKED_ATTENTION=0 did not clear the motion cache");
    {
        auto rejected = kimodo::detail::run_motion_transformer(
            **weights, "root_model.", motion_a, root_dim, embedding_a, times_a,
            headings_a, batch_a, frames_a, mask_a);
        require(!rejected.has_value() &&
                    rejected.error().find("packed motion attention") != std::string::npos,
                "masked run with packed attention off was not rejected");
    }
    require((*weights)->graph_cache() == nullptr,
            "rejected packed-off masked run created a cache");
    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "1");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "packed attention re-enabled A");

    // ---- Independent model handle (different skeleton / motion_dim) ------
    const auto g1_stats = kimodo_test::default_synthetic_stats(412);
    auto g1_metadata = kimodo_test::metadata_defaults();
    g1_metadata.motion_dim = 417;
    g1_metadata.body_dim = 412;
    g1_metadata.skeleton = "g1skel34";
    g1_metadata.write_tensor = [](std::ofstream &out, const std::string &name,
                                  std::uint64_t offset, std::uint64_t elements) {
        write_synthetic_weights(out, name, offset, elements);
    };
    const auto g1_path = kimodo_test::write_synthetic_motion_gguf(
        "kimodo-motion-cache-parity-g1.gguf", g1_metadata, &g1_stats);
    auto g1_weights = kimodo::detail::ggml_motion_weights::load(g1_path.string());
    if (!g1_weights) throw std::runtime_error(g1_weights.error());
    const std::size_t g1_dim = (*g1_weights)->motion_dim();
    require(g1_dim == 417 && g1_dim != motion_dim, "G1 synthetic motion_dim mismatch");
    require((*g1_weights)->graph_cache() == nullptr,
            "new model handle unexpectedly shared a graph cache");
    const std::size_t g1_root_dim = 2 * g1_dim;
    const auto g1_motion = make_motion(batch_a, frames_a, g1_root_dim, 7.0f);
    const auto g1_embedding = make_embedding(batch_a, 7.0f);
    const auto g1_times = make_timesteps(batch_a, 7.f);
    const auto g1_headings = make_headings(batch_a, 7.f);
    const auto g1_mask = make_mask(batch_a, frames_a, {8, 4});
    set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
    const auto g1_ref = run_transformer(**g1_weights, "root_model.", g1_root_dim,
                                        g1_motion, g1_embedding, g1_times,
                                        g1_headings, batch_a, frames_a, g1_mask);
    require((*g1_weights)->graph_cache() == nullptr,
            "G1 uncached run created a cache");
    set_environment("KIMODO_MOTION_GRAPH_CACHE", nullptr);
    auto *first_cache_before_g1 = (*weights)->graph_cache();
    require(first_cache_before_g1 != nullptr,
            "SMPLX cache unexpectedly empty before G1 test");
    const auto g1_out = run_transformer(**g1_weights, "root_model.", g1_root_dim,
                                        g1_motion, g1_embedding, g1_times,
                                        g1_headings, batch_a, frames_a, g1_mask);
    require_bit_exact(g1_out, g1_ref, "G1 cached vs uncached");
    auto *g1_cache = (*g1_weights)->graph_cache();
    require(g1_cache != nullptr && g1_cache != first_cache_before_g1,
            "G1 cache pointer collided with the SMPLX model cache");
    const auto first_after_g1 = run_cached(motion_a, embedding_a, times_a, headings_a,
                                           batch_a, frames_a, mask_a);
    require_bit_exact(first_after_g1, first, "SMPLX cached after G1 load");
    require((*weights)->graph_cache() == first_cache_before_g1 &&
                (*weights)->graph_cache() != g1_cache,
            "loading/running a second model handle disturbed the first cache");

    // Reloading a model handle starts with an empty cache and is deterministic.
    weights = std::unexpected(std::string("released for reload test"));
    weights = kimodo::detail::ggml_motion_weights::load(model_path.string());
    if (!weights) throw std::runtime_error(weights.error());
    require((*weights)->graph_cache() == nullptr,
            "reloaded model handle did not start with an empty cache");
    const auto reloaded = run_cached(motion_a, embedding_a, times_a, headings_a,
                                     batch_a, frames_a, mask_a);
    require_bit_exact(reloaded, first, "reloaded model cached run");

    g1_weights = std::unexpected(std::string("released"));
    weights = std::unexpected(std::string("released"));
    std::error_code ignored;
    std::filesystem::remove(model_path, ignored);
    std::filesystem::remove(g1_path, ignored);
    std::printf("synthetic masked cache stress bit-exact passed (%.3f s)\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
