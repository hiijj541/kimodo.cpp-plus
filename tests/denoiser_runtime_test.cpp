#include "denoiser.hpp"
#include "cfg_dedup.hpp"
#include "ggml_weights.hpp"
#include "motion_graph_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::vector<float> read(const std::string &path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream || stream.tellg() < 0) throw std::runtime_error("bad fixture");
    std::vector<float> values(static_cast<std::size_t>(stream.tellg()) / 4);
    stream.seekg(0);
    stream.read(reinterpret_cast<char *>(values.data()),
                static_cast<std::streamsize>(values.size() * 4));
    if (!stream) throw std::runtime_error("short fixture");
    return values;
}

void require_bit_exact(const std::vector<float> &actual,
                       const std::vector<float> &expected,
                       const char *label) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(label) + " size mismatch");
    std::size_t first = actual.size();
    float max_difference = 0.f;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
            if (first == actual.size()) first = i;
            max_difference = std::max(max_difference, std::abs(actual[i] - expected[i]));
        }
    }
    if (first != actual.size())
        throw std::runtime_error(std::string(label) + " is not bit-exact at index " +
                                 std::to_string(first) + " max_abs=" +
                                 std::to_string(max_difference));
}

void set_environment(const char *name, const char *value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) (void) setenv(name, value, 1);
    else (void) unsetenv(name);
#endif
}

std::vector<float> expanded_cfg_prediction(
    const kimodo::detail::ggml_motion_weights &weights,
    kimodo::detail::cfg_type mode,
    const std::vector<float> &motion, const std::vector<float> &embedding,
    float timestep, float heading, float text_weight, float constraint_weight,
    std::size_t frames, std::size_t dim, std::size_t *dedup_unique_rows,
    std::vector<std::size_t> *dedup_mapping) {
    auto prepared = kimodo::detail::build_cfg_batch(
        mode, motion, embedding, {}, {}, std::vector<float>{heading}, {},
        1, frames, dim);
    if (!prepared) throw std::runtime_error(prepared.error());
    const std::size_t rows = prepared->multiplier;
    const std::vector<float> per_row_timesteps(rows, timestep);
    const auto dedup = kimodo::detail::deduplicate_cfg_rows(
        *prepared, per_row_timesteps, rows, frames, dim);
    if (dedup_unique_rows) *dedup_unique_rows = dedup.unique_rows.size();
    if (dedup_mapping) *dedup_mapping = dedup.row_to_unique;
    auto prediction = kimodo::detail::run_two_stage_denoiser(
        weights, prepared->motion_and_mask, prepared->text, per_row_timesteps,
        prepared->headings, prepared->pad_mask, rows, frames);
    if (!prediction) throw std::runtime_error(prediction.error());
    auto reduced = kimodo::detail::reduce_cfg(
        mode, *prediction, text_weight, constraint_weight, 1, frames, dim);
    if (!reduced) throw std::runtime_error(reduced.error());
    return *reduced;
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 4) return 2;
    // A host without the reference fixture reports ctest SKIP (77).
    if (!std::filesystem::is_directory(argv[2])) {
        std::printf("kimodo-denoiser-runtime-test: skipped (reference fixture directory is missing)\n"); return 77;
    }
    const std::string directory = std::string(argv[2]) + "/";
    const std::string stage = argv[3];
    // Explicit one-time backend setup (also done by model::load); direct
    // weight loaders use this instead of mutating the environment per load.
    kimodo::detail::configure_backend_environment();
    auto weights = kimodo::detail::ggml_motion_weights::load(argv[1]);
    if (!weights) throw std::runtime_error(weights.error());
    // L-030: derive all widths from the loaded model instead of hardcoding the
    // SMPLX dimensions (273/268/546/545).
    const std::size_t motion_dim = (*weights)->motion_dim();
    const std::size_t body_dim = (*weights)->body_dim();
    const std::size_t batch = 3, frames = 8;
    if (stage == "cache") {
        // P1-9 bit-exact regression: a masked (variable-length) batch must
        // produce the same bits through the cached and uncached paths on both
        // the first and a subsequent DDIM-style step, while actually using the
        // cached masked topology.  The fixture supplies a batch of 3 sequences;
        // use the first two samples with lengths 8 and 5 over an 8-frame pad.
        const std::size_t test_batch = 2;
        const std::size_t root_input_dim = 2 * motion_dim;
        const auto motion_all = read(directory + "root_input_0.f32");
        const auto embedding_all = read(directory + "root_input_2.f32");
        const auto timesteps_all = read(directory + "root_input_4.f32");
        const auto headings_all = read(directory + "root_input_5.f32");
        if (motion_all.size() < test_batch * frames * root_input_dim ||
            embedding_all.size() < test_batch * 4096 || timesteps_all.size() < test_batch ||
            headings_all.size() < test_batch)
            throw std::runtime_error("cache fixture is smaller than the expected batch");
        std::vector<float> motion(motion_all.begin(),
                                  motion_all.begin() +
                                      static_cast<std::ptrdiff_t>(test_batch * frames * root_input_dim));
        std::vector<float> embedding(
            embedding_all.begin(),
            embedding_all.begin() + static_cast<std::ptrdiff_t>(test_batch * 4096));
        std::vector<float> timesteps(
            timesteps_all.begin(),
            timesteps_all.begin() + static_cast<std::ptrdiff_t>(test_batch));
        std::vector<float> headings(
            headings_all.begin(),
            headings_all.begin() + static_cast<std::ptrdiff_t>(test_batch));
        std::vector<float> pad_mask(test_batch * frames, 1.f);
        for (std::size_t t = 5; t < frames; ++t) pad_mask[frames + t] = 0.f;
        std::vector<float> timesteps_next = timesteps;
        for (float &value : timesteps_next) value += 17.f;
        const auto run = [&](const std::vector<float> &times,
                             const std::vector<float> &mask) {
            auto result = kimodo::detail::run_motion_transformer(
                **weights, "root_model.", motion, root_input_dim, embedding, times, headings,
                test_batch, frames, mask);
            if (!result) throw std::runtime_error(result.error());
            return *result;
        };
        set_environment("KIMODO_MOTION_PACKED_ATTENTION", "1");
        set_environment("KIMODO_MOTION_LAYER_CHUNK", "8");

        set_environment("KIMODO_MOTION_GRAPH_CACHE", nullptr);
        const auto cached_first = run(timesteps, pad_mask);
        auto *cache = (*weights)->graph_cache();
        if (!cache || !cache->mask_active || cache->transformers.size() != 1 ||
            cache->transformers.front()->stages.size() < 4 ||
            !cache->transformers.front()->stages[1])
            throw std::runtime_error("masked batch did not populate the cached topology");
        auto *cached_layer_graph = cache->transformers.front()->stages[1].get();
        const auto cached_next = run(timesteps_next, pad_mask);
        if ((*weights)->graph_cache() != cache ||
            cache->transformers.front()->stages[1].get() != cached_layer_graph)
            throw std::runtime_error("masked cached graph was replaced between steps");

        set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
        const auto uncached_first = run(timesteps, pad_mask);
        if ((*weights)->graph_cache() != nullptr)
            throw std::runtime_error("KIMODO_MOTION_GRAPH_CACHE=0 did not clear the cache");
        const auto uncached_next = run(timesteps_next, pad_mask);

        const std::vector<float> empty_mask;
        set_environment("KIMODO_MOTION_GRAPH_CACHE", nullptr);
        const auto unmasked_cached = run(timesteps, empty_mask);
        if ((*weights)->graph_cache() == nullptr ||
            (*weights)->graph_cache()->mask_active ||
            (*weights)->graph_cache()->transformers.empty())
            throw std::runtime_error("unmasked batch did not use the unmasked cache topology");
        set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
        const auto unmasked_uncached = run(timesteps, empty_mask);
        set_environment("KIMODO_MOTION_GRAPH_CACHE", nullptr);

        require_bit_exact(cached_first, uncached_first, "masked first-step output");
        require_bit_exact(cached_next, uncached_next, "masked subsequent-step output");
        require_bit_exact(unmasked_cached, unmasked_uncached, "unmasked output");
        if (cached_first.size() == unmasked_cached.size() &&
            std::memcmp(cached_first.data(), unmasked_cached.data(),
                        cached_first.size() * sizeof(float)) == 0)
            throw std::runtime_error("padding mask did not affect the transformer output");
        std::printf("runtime cache bit-exact: masked first/subsequent cached vs uncached, "
                    "unmasked cached vs uncached\n");
        return 0;
    }
    std::expected<std::vector<float>, std::string> output = std::unexpected("unset");
    std::vector<float> reference;
    if (stage == "full") {
        output = kimodo::detail::run_two_stage_denoiser(
            **weights, read(directory + "root_input_0.f32"),
            read(directory + "root_input_2.f32"),
            read(directory + "root_input_4.f32"),
            read(directory + "root_input_5.f32"),
            read(directory + "root_input_1.f32"), batch, frames);
        const auto root_output = read(directory + "root_output.f32");
        const auto body_output = read(directory + "body_output.f32");
        reference.resize(batch * frames * motion_dim);
        for (std::size_t index = 0; index < batch * frames; ++index) {
            std::memcpy(reference.data() + index * motion_dim,
                        root_output.data() + index * 5, 5 * sizeof(float));
            std::memcpy(reference.data() + index * motion_dim + 5,
                        body_output.data() + index * body_dim,
                        body_dim * sizeof(float));
        }
    } else if (stage == "cfg") {
        const auto motion = read(directory + "sampling_input_0.f32");
        const auto embedding = read(directory + "text_features.f32");
        const auto timesteps = read(directory + "root_input_4.f32");
        // Default path: separated CFG with unconstrained observed/mask, whose
        // three prepared rows collapse to two unique rows in deduplicate_cfg_rows.
        output = kimodo::detail::run_separated_cfg_denoiser(
            **weights, motion, embedding, timesteps[0], 2.f, 2.f, frames);
        if (!output) throw std::runtime_error(output.error());
        // Strict bit-exact reference: run the same batch expanded (no dedup)
        // through the two-stage denoiser and the unchanged reduce_cfg.
        std::size_t unique_rows = 0;
        std::vector<std::size_t> mapping;
        const auto expanded = expanded_cfg_prediction(
            **weights, kimodo::detail::cfg_type::separated, motion, embedding,
            timesteps[0], 0.f, 2.f, 2.f, frames, motion_dim, &unique_rows, &mapping);
        // The reference fixture uses a zero text embedding, so the text,
        // constraint and unconditional branches are all byte-identical and
        // collapse 3->1; a non-zero embedding exercises the default 3->2 path.
        const bool fixture_embedding_nonzero =
            std::any_of(embedding.begin(), embedding.end(), [](float value) { return value != 0.f; });
        if (!fixture_embedding_nonzero) {
            if (unique_rows != 1 || mapping != std::vector<std::size_t>{0, 0, 0})
                throw std::runtime_error("cfg zero-embedding separated dedup did not collapse 3->1");
        } else if (unique_rows != 2 || mapping != std::vector<std::size_t>{0, 1, 1}) {
            throw std::runtime_error("cfg separated unconstrained dedup did not collapse 3->2");
        }
        require_bit_exact(*output, expanded, "cfg dedup-expanded reference");
        // Non-zero embedding: default separated CFG deduplicates 3->2.
        std::vector<float> nonzero_embedding(embedding.size());
        for (std::size_t i = 0; i < nonzero_embedding.size(); ++i)
            nonzero_embedding[i] = 0.001f * static_cast<float>((i * 7 + 3) % 23 - 11);
        std::size_t nonzero_unique_rows = 0;
        std::vector<std::size_t> nonzero_mapping;
        const auto nonzero_expanded = expanded_cfg_prediction(
            **weights, kimodo::detail::cfg_type::separated, motion, nonzero_embedding,
            timesteps[0], 0.f, 2.f, 2.f, frames, motion_dim, &nonzero_unique_rows,
            &nonzero_mapping);
        if (nonzero_unique_rows != 2 || nonzero_mapping != std::vector<std::size_t>{0, 1, 1})
            throw std::runtime_error("cfg non-zero embedding dedup did not collapse 3->2");
        const auto nonzero_output = kimodo::detail::run_separated_cfg_denoiser(
            **weights, motion, nonzero_embedding, timesteps[0], 2.f, 2.f, frames);
        if (!nonzero_output) throw std::runtime_error(nonzero_output.error());
        require_bit_exact(*nonzero_output, nonzero_expanded, "cfg 3->2 dedup-expanded reference");
        // Cache-disabled execution must be bit-exact with the cached path too.
        set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
        const auto uncached = kimodo::detail::run_separated_cfg_denoiser(
            **weights, motion, embedding, timesteps[0], 2.f, 2.f, frames);
        if (!uncached) throw std::runtime_error(uncached.error());
        require_bit_exact(*output, *uncached, "cfg cached vs cache-disabled");
        set_environment("KIMODO_MOTION_GRAPH_CACHE", nullptr);
        std::printf("runtime cfg bit-exact: dedup-expanded (3->1 fixture, 3->2 nonzero) "
                    "and cache-disabled references\n");
        reference = read(directory + "sampling_output_0.f32");
    } else if (stage == "sample") {
        const auto initial_noise = read(directory + "sampling_initial_noise.f32");
        const auto embedding = read(directory + "text_features.f32");
        output = kimodo::detail::sample_motion_from_noise(
            **weights, initial_noise, embedding, frames, 1, 2.f, 2.f);
        if (!output) throw std::runtime_error(output.error());
        // Strict bit-exact reference: one DDIM step over the expanded CFG batch
        // (no CFG-row dedup), using the identical schedule/ddim_step primitives.
        const auto schedule = kimodo::detail::make_cosine_schedule(1000, 1);
        if (!schedule) throw std::runtime_error(schedule.error());
        if (schedule->use_timesteps.size() != 1)
            throw std::runtime_error("unexpected one-step schedule size");
        const float timestep = static_cast<float>(schedule->use_timesteps[0]);
        const auto clean = expanded_cfg_prediction(
            **weights, kimodo::detail::cfg_type::separated, initial_noise, embedding,
            timestep, 0.f, 2.f, 2.f, frames, motion_dim, nullptr, nullptr);
        std::vector<float> next(initial_noise.size());
        auto stepped = kimodo::detail::ddim_step(
            *schedule, 0, initial_noise.data(), clean.data(), next.data(), initial_noise.size());
        if (!stepped) throw std::runtime_error(stepped.error());
        require_bit_exact(*output, next, "sample dedup-expanded DDIM reference");
        // Non-zero embedding exercises the 3->2 CFG-row dedup in the sampler.
        std::vector<float> nonzero_embedding(embedding.size());
        for (std::size_t i = 0; i < nonzero_embedding.size(); ++i)
            nonzero_embedding[i] = 0.001f * static_cast<float>((i * 5 + 1) % 29 - 14);
        std::size_t nonzero_unique_rows = 0;
        std::vector<std::size_t> nonzero_mapping;
        const auto clean_nonzero = expanded_cfg_prediction(
            **weights, kimodo::detail::cfg_type::separated, initial_noise,
            nonzero_embedding, timestep, 0.f, 2.f, 2.f, frames, motion_dim,
            &nonzero_unique_rows, &nonzero_mapping);
        if (nonzero_unique_rows != 2 || nonzero_mapping != std::vector<std::size_t>{0, 1, 1})
            throw std::runtime_error("sample non-zero embedding dedup did not collapse 3->2");
        std::vector<float> next_nonzero(initial_noise.size());
        auto stepped_nonzero = kimodo::detail::ddim_step(
            *schedule, 0, initial_noise.data(), clean_nonzero.data(),
            next_nonzero.data(), initial_noise.size());
        if (!stepped_nonzero) throw std::runtime_error(stepped_nonzero.error());
        const auto nonzero_sample = kimodo::detail::sample_motion_from_noise(
            **weights, initial_noise, nonzero_embedding, frames, 1, 2.f, 2.f);
        if (!nonzero_sample) throw std::runtime_error(nonzero_sample.error());
        require_bit_exact(*nonzero_sample, next_nonzero,
                          "sample 3->2 dedup-expanded DDIM reference");
        set_environment("KIMODO_MOTION_GRAPH_CACHE", "0");
        const auto uncached = kimodo::detail::sample_motion_from_noise(
            **weights, initial_noise, embedding, frames, 1, 2.f, 2.f);
        if (!uncached) throw std::runtime_error(uncached.error());
        require_bit_exact(*output, *uncached, "sample cached vs cache-disabled");
        set_environment("KIMODO_MOTION_GRAPH_CACHE", nullptr);
        std::printf("runtime sample bit-exact: dedup-expanded DDIM (3->1 fixture, 3->2 "
                    "nonzero) and cache-disabled references\n");
        reference = read(directory + "sampling_final_state.f32");
    } else {
        const std::size_t input_dim =
            stage == "root" ? 2 * motion_dim : 2 * motion_dim - 1;
        output = kimodo::detail::run_motion_transformer(
            **weights, stage + "_model.", read(directory + stage + "_input_0.f32"),
            input_dim, read(directory + stage + "_input_2.f32"),
            read(directory + stage + "_input_4.f32"),
            read(directory + stage + "_input_5.f32"), batch, frames);
        reference = read(directory + stage + "_output.f32");
    }
    if (!output) throw std::runtime_error(output.error());
    if (reference.size() != output->size())
        throw std::runtime_error("runtime output size mismatch");
    float maximum = 0.f;
    for (std::size_t index = 0; index < reference.size(); ++index)
        maximum = std::max(maximum, std::abs((*output)[index] - reference[index]));
    std::printf("runtime %s max_abs=%g\n", stage.c_str(), maximum);
    return maximum < 2.e-3f ? 0 : 1;
} catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
