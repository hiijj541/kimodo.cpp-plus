// Real-weight graph-cache invalidation stress for P1-9.
//
// Usage: kimodo-cache-invalidation-test MODEL.gguf [SECOND_MODEL.gguf]
//
// Exercises the production run_motion_transformer / run_two_stage_denoiser
// masked graph cache on the released motion GGUFs and verifies cached vs
// KIMODO_MOTION_GRAPH_CACHE=0 outputs are bit-exact across:
//   * batch, frames and layer-chunk changes (including A->B->A eviction);
//   * mask_active toggle, pad-mask validity fingerprint changes, and
//     all-valid-vs-absent mask equivalence;
//   * per-call motion / timestep / heading / embedding updates;
//   * cache disable/re-enable, root vs body prefixes, two-stage denoiser;
//   * packed vs reference attention (unmasked) and packed-off rejection;
//   * an optional second model handle / reload.
//
// A missing model path reports ctest SKIP (77); a present but corrupt model
// fails.  The synthetic-weight equivalent (with a second G1-shaped model) is
// tests/integration/motion_cache_parity_test.cpp.

#include "denoiser.hpp"
#include "ggml_weights.hpp"
#include "motion_graph_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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

bool bit_equal(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void require_finite(const std::vector<float> &values, const std::string &label) {
    for (const float value : values)
        require(std::isfinite(value), label + ": non-finite output");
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

int main(int argc, char **argv) try {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [SECOND_MODEL.gguf]\n", argv[0]);
        return 2;
    }
    if (!std::filesystem::is_regular_file(argv[1])) {
        std::printf("kimodo-cache-invalidation-test: skipped (model file is missing: %s)\n", argv[1]);
        return 77;
    }
    const auto started = std::chrono::steady_clock::now();
    kimodo::detail::configure_backend_environment();
    auto weights = kimodo::detail::ggml_motion_weights::load(argv[1]);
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
        std::string previous_chunk;
        if (const char *value = std::getenv("KIMODO_MOTION_LAYER_CHUNK")) previous_chunk = value;
        if (chunk) set_environment("KIMODO_MOTION_LAYER_CHUNK", chunk);
        set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
        auto result = run_transformer(**weights, prefix, input_dim ? input_dim : root_dim,
                                      motion, embedding, timesteps, headings, batch,
                                      frames, mask);
        require((*weights)->graph_cache() == nullptr,
                "cache=0 did not keep the cache cleared");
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
                "cache=0 did not keep the cache cleared (full)");
        return result;
    };

    const std::size_t batch_a = 2, frames_a = 8;
    const auto motion_a = make_motion(batch_a, frames_a, root_dim, 0.2f);
    const auto embedding_a = make_embedding(batch_a, 0.3f);
    const auto times_a = make_timesteps(batch_a, 0.f);
    const auto headings_a = make_headings(batch_a, 0.f);
    const auto mask_a = make_mask(batch_a, frames_a, {8, 5});
    const auto mask_a_float = make_mask(batch_a, frames_a, {8, 5}, 0.6f);
    const auto mask_m2 = make_mask(batch_a, frames_a, {8, 2});
    const auto empty_mask = std::vector<float>{};
    const auto all_valid_a = std::vector<float>(batch_a * frames_a, 1.f);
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

    const auto ref_a = uncached_root(motion_a, embedding_a, times_a, headings_a,
                                     batch_a, frames_a, mask_a);
    require_finite(ref_a, "reference A");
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
    require_finite(ref_full0, "reference full0");
    const auto ref_full1 = uncached_full(full_motion_next, full_embedding, full_times_next,
                                         full_headings, full_mask, batch_a, frames_full);
    require_bit_exact(ref_all_valid, ref_empty, "all-valid mask vs absent mask");
    require_bit_exact(ref_a_float_mask, ref_a, "pad-mask threshold 0.6 vs 1.0");
    require_bit_exact(ref_chunk4, ref_a, "layer chunk 4 vs 8");
    require_bit_exact(ref_chunk16, ref_a, "layer chunk 16 vs 8");
    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "0");
    const auto ref_empty_packed0 = uncached_root(motion_a, embedding_a, times_a, headings_a,
                                                 batch_a, frames_a, empty_mask);
    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "1");
    require_bit_exact(ref_empty, ref_empty_packed0, "packed vs reference attention (unmasked)");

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
    require_finite(first, "first cached run");
    auto *cache = (*weights)->graph_cache();
    require(cache != nullptr && cache->batch == batch_a && cache->frames == frames_a &&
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

    const auto next = run_cached(motion_a, embedding_a, times_a_changed, headings_a,
                                 batch_a, frames_a, mask_a);
    require_bit_exact(next, ref_a_times, "subsequent cached step");
    require(!bit_equal(next, first), "timestep change had no effect");
    require((*weights)->graph_cache() == cache &&
                cache->transformers[0].get() == transformer_ptr &&
                cache->transformers[0]->stages[1].get() == layer_graph_ptr,
            "same-shape step rebuilt the cached topology");

    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a_changed,
                                 batch_a, frames_a, mask_a),
                      ref_a_headings, "cached heading change");
    require_bit_exact(run_cached(motion_a, embedding_a_changed, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      ref_a_embedding, "cached embedding change");
    require_bit_exact(run_cached(motion_a_changed, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      ref_a_motion, "cached motion change");
    require(!bit_equal(run_cached(motion_a, embedding_a_changed, times_a, headings_a,
                                  batch_a, frames_a, mask_a),
                       first), "embedding change had no effect");
    require((*weights)->graph_cache() == cache &&
                cache->transformers[0].get() == transformer_ptr &&
                cache->transformers[0]->stages[1].get() == layer_graph_ptr,
            "per-call input changes rebuilt the cached topology");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "return to original per-call inputs");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a_float),
                      ref_a_float_mask, "float-equivalent pad mask");
    require((*weights)->graph_cache() == cache &&
                cache->transformers[0].get() == transformer_ptr,
            "equivalent pad-mask float change rebuilt the cache");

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
                      first, "A after mask eviction");
    auto *cache_a_again = (*weights)->graph_cache();
    require(cache_a_again != nullptr && cache_a_again != cache_m2 &&
                cache_a_again->mask_fingerprint == fingerprint_a,
            "returning to A mask did not rebuild the single-slot cache");

    const auto b_out = run_cached(motion_b, embedding_b, times_b, headings_b,
                                  batch_b, frames_a, mask_b);
    require_bit_exact(b_out, ref_b, "batch change");
    auto *cache_b = (*weights)->graph_cache();
    require(cache_b != nullptr && cache_b != cache_a_again && cache_b->batch == batch_b,
            "batch change did not replace the cache");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "A after batch eviction");

    const auto f_out = run_cached(motion_f, embedding_f, times_f, headings_f,
                                  batch_a, frames_f, mask_f);
    require_bit_exact(f_out, ref_f, "frames change");
    require((*weights)->graph_cache() != nullptr &&
                (*weights)->graph_cache()->frames == frames_f,
            "frames change did not replace the cache");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "A after frames eviction");

    set_environment("KIMODO_MOTION_LAYER_CHUNK", "4");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      ref_chunk4, "layer chunk 4 cached");
    require((*weights)->graph_cache() != nullptr &&
                (*weights)->graph_cache()->layer_chunk == 4,
            "layer chunk 4 did not replace the cache");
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

    const auto body_out = run_cached(motion_body, embedding_body, times_body,
                                     headings_body, batch_a, frames_body, mask_body,
                                     "body_model.", body_dim);
    require_bit_exact(body_out, ref_body, "body prefix cached");
    auto *cache_prefix = (*weights)->graph_cache();
    require(cache_prefix != nullptr && cache_prefix->transformers.size() == 1 &&
                cache_prefix->transformers[0]->prefix == "body_model.",
            "body prefix cache state mismatch");
    require_bit_exact(run_cached(motion_root_small, embedding_body, times_body,
                                 headings_body, batch_a, frames_body, mask_body,
                                 "root_model.", root_dim),
                      ref_root_small, "root prefix same shape cached");
    require((*weights)->graph_cache() == cache_prefix &&
                cache_prefix->transformers.size() == 2,
            "root and body prefixes did not coexist under one cache key");
    require_bit_exact(run_cached(motion_body, embedding_body, times_body, headings_body,
                                 batch_a, frames_body, mask_body,
                                 "body_model.", body_dim),
                      ref_body, "body prefix reuse with root present");
    require((*weights)->graph_cache() == cache_prefix,
            "body/root prefix reuse replaced the cache");

    const auto full0 = run_full(**weights, full_motion, full_embedding, full_times,
                                full_headings, full_mask, batch_a, frames_full);
    require_bit_exact(full0, ref_full0, "two-stage cached step 0");
    require_finite(full0, "two-stage cached step 0");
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

    set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "cache disabled A");
    require((*weights)->graph_cache() == nullptr,
            "cache=0 did not clear the cache");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a_changed, headings_a,
                                 batch_a, frames_a, mask_a),
                      ref_a_times, "cache disabled A next");
    require((*weights)->graph_cache() == nullptr,
            "cache disabled run created a cache");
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
            "cache re-enabled next rebuilt the cache");

    auto *previous_cache = cache_reenabled;
    for (int cycle = 0; cycle < 3; ++cycle) {
        require_bit_exact(run_cached(motion_b, embedding_b, times_b, headings_b,
                                     batch_b, frames_a, mask_b),
                          ref_b, "eviction loop B");
        auto *cache_b_cycle = (*weights)->graph_cache();
        require(cache_b_cycle != nullptr && cache_b_cycle != previous_cache,
                "eviction loop did not replace cache on A->B");
        require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                     batch_a, frames_a, mask_a),
                          first, "eviction loop A");
        auto *cache_a_cycle = (*weights)->graph_cache();
        require(cache_a_cycle != nullptr && cache_a_cycle != cache_b_cycle,
                "eviction loop did not replace cache on B->A");
        previous_cache = cache_a_cycle;
    }

    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "0");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, empty_mask),
                      ref_empty_packed0, "packed-off unmasked cached");
    require((*weights)->graph_cache() == nullptr,
            "packed attention off did not clear the motion cache");
    {
        auto rejected = kimodo::detail::run_motion_transformer(
            **weights, "root_model.", motion_a, root_dim, embedding_a, times_a,
            headings_a, batch_a, frames_a, mask_a);
        require(!rejected.has_value() &&
                    rejected.error().find("packed motion attention") != std::string::npos,
                "masked run with packed attention off was not rejected");
    }
    set_environment("KIMODO_MOTION_PACKED_ATTENTION", "1");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "packed attention re-enabled A");

    // Reloading the model starts from an empty cache and reproduces the bits.
    const std::string model_path = argv[1];
    auto *old_cache = (*weights)->graph_cache();
    weights = std::unexpected(std::string("released for reload test"));
    weights = kimodo::detail::ggml_motion_weights::load(model_path);
    if (!weights) throw std::runtime_error(weights.error());
    require((*weights)->graph_cache() == nullptr && old_cache != nullptr,
            "reloaded model did not start with an empty cache");
    require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                 batch_a, frames_a, mask_a),
                      first, "reloaded model cached run");

    // Optional second model handle (different skeleton / motion_dim).
    if (argc == 3) {
        if (!std::filesystem::is_regular_file(argv[2]))
            throw std::runtime_error(std::string("second model file is missing: ") + argv[2]);
        auto *first_cache_before = (*weights)->graph_cache();
        require(first_cache_before != nullptr, "expected a populated first-model cache");
        auto second = kimodo::detail::ggml_motion_weights::load(argv[2]);
        if (!second) throw std::runtime_error(second.error());
        const std::size_t second_dim = (*second)->motion_dim();
        require((*second)->graph_cache() == nullptr,
                "second model handle unexpectedly shared the first cache");
        const std::size_t second_root = 2 * second_dim;
        const auto s_motion = make_motion(batch_a, frames_a, second_root, 8.0f);
        const auto s_embedding = make_embedding(batch_a, 8.0f);
        const auto s_times = make_timesteps(batch_a, 8.f);
        const auto s_headings = make_headings(batch_a, 8.f);
        const auto s_mask = make_mask(batch_a, frames_a, {8, 4});
        set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
        const auto s_ref = run_transformer(**second, "root_model.", second_root,
                                           s_motion, s_embedding, s_times, s_headings,
                                           batch_a, frames_a, s_mask);
        set_environment("KIMODO_MOTION_GRAPH_CACHE", nullptr);
        const auto s_out = run_transformer(**second, "root_model.", second_root,
                                           s_motion, s_embedding, s_times, s_headings,
                                           batch_a, frames_a, s_mask);
        require_bit_exact(s_out, s_ref, "second model cached vs uncached");
        auto *second_cache = (*second)->graph_cache();
        require(second_cache != nullptr && second_cache != first_cache_before,
                "second model cache pointer collided with the first handle");
        require_bit_exact(run_cached(motion_a, embedding_a, times_a, headings_a,
                                     batch_a, frames_a, mask_a),
                          first, "first model cached after second model run");
        require((*weights)->graph_cache() == first_cache_before,
                "second model run disturbed the first model cache");
        std::printf("second model dims matched=%d\n",
                    static_cast<int>(second_dim == motion_dim));
    }

    weights = std::unexpected(std::string("released"));
    std::printf("cache_invalidation_test: model=%s bit-exact stress passed (%.3f s)\n",
                argv[1], std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
