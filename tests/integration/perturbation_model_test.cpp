// Real-weight end-to-end tests for the opt-in diffusion perturbation injector
// and intermediate snapshot export.
//
// Covers:
//   * disabled feature / empty plan / snapshot-only export are byte-identical
//     to the baseline sampling path;
//   * per-step perturbations at different schedule steps are deterministic and
//     change the output as expected;
//   * every perturbation kind (bias, scale, affine, noise_file, gaussian)
//     matches exact hand-computed arithmetic at the last executed step;
//   * snapshots at the first/mid/last executed steps are valid raw F32 bytes
//     matching the in-process state, and export does not alter the final
//     output;
//   * single-sample, batched and multi-prompt sequence paths;
//   * CLI flag wiring (when the kmd-generate binary is supplied).
//
// The test returns 77 (ctest SKIP) when the motion GGUF is missing.

#include <kimodo/kimodo.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using std::filesystem::path;

struct scratch_directory {
    path directory;
    explicit scratch_directory(const char *label) {
        std::random_device device;
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto bits = (static_cast<unsigned long long>(device()) << 32) ^
                          static_cast<unsigned long long>(device());
        directory = std::filesystem::temp_directory_path() /
                    (std::string(label) + "-" + std::to_string(stamp) + "-" +
                     std::to_string(bits));
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        if (error) throw std::runtime_error("cannot create scratch directory");
    }
    ~scratch_directory() {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
    scratch_directory(const scratch_directory &) = delete;
    scratch_directory &operator=(const scratch_directory &) = delete;
};

void write_text(const path &file, const std::string &text) {
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    assert(output);
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    assert(output);
}

void write_f32(const path &file, const std::vector<float> &values) {
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    assert(output);
    if (!values.empty())
        output.write(reinterpret_cast<const char *>(values.data()),
                     static_cast<std::streamsize>(values.size() * sizeof(float)));
    assert(output);
}

std::vector<float> read_f32(const path &file) {
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    if (!input) return {};
    const auto bytes = input.tellg();
    if (bytes <= 0 || bytes % static_cast<std::streamoff>(sizeof(float)) != 0) return {};
    std::vector<float> values(static_cast<std::size_t>(bytes) / sizeof(float));
    input.seekg(0);
    input.read(reinterpret_cast<char *>(values.data()),
               static_cast<std::streamsize>(bytes));
    return values;
}

std::string read_optional(const path &file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) return {};
    return std::string(std::istreambuf_iterator<char>(input), {});
}

bool bits_equal(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return false;
    for (std::size_t index = 0; index < a.size(); ++index)
        if (std::memcmp(&a[index], &b[index], sizeof(float)) != 0) return false;
    return true;
}

std::string quote(const std::string &value) {
    std::string out = "\"";
    for (const char character : value) {
        if (character == '"' || character == '\\' || character == '$' || character == '`')
            out.push_back('\\');
        out.push_back(character);
    }
    out += "\"";
    return out;
}

std::vector<float> deterministic_embedding() {
    std::vector<float> values(kimodo::embedding_width);
    for (std::size_t index = 0; index < values.size(); ++index)
        values[index] = 0.001f * static_cast<float>(static_cast<int>(index % 19) - 9);
    return values;
}

std::vector<float> deterministic_noise(std::size_t count) {
    std::vector<float> values(count);
    for (std::size_t index = 0; index < count; ++index)
        values[index] = 0.125f * static_cast<float>(static_cast<int>(index % 13) - 6);
    return values;
}

struct combined_stats {
    std::vector<float> mean;
    std::vector<float> stddev;
    float epsilon = 1.e-5f;
};

combined_stats make_stats(const kimodo::model &model) {
    auto stats = model.motion_statistics();
    assert(stats);
    const unsigned dim = model.info().motion_dim;
    const unsigned body = model.info().body_dim;
    combined_stats result;
    result.mean.resize(dim);
    result.stddev.resize(dim);
    std::copy_n(stats->global_root_mean.begin(), 5, result.mean.begin());
    std::copy_n(stats->global_root_std.begin(), 5, result.stddev.begin());
    std::copy_n(stats->body_mean.begin(), body, result.mean.begin() + 5);
    std::copy_n(stats->body_std.begin(), body, result.stddev.begin() + 5);
    result.epsilon = model.info().normalization_epsilon;
    return result;
}

std::vector<float> unnormalize_exact(const std::vector<float> &normalized,
                                     const combined_stats &stats) {
    const std::size_t dim = stats.mean.size();
    assert(normalized.size() % dim == 0);
    const std::size_t rows = normalized.size() / dim;
    std::vector<float> scale(dim);
    for (std::size_t d = 0; d < dim; ++d) {
        volatile float squared = stats.stddev[d] * stats.stddev[d];
        scale[d] = std::sqrt(static_cast<float>(squared) + stats.epsilon);
    }
    std::vector<float> result(normalized.size());
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t d = 0; d < dim; ++d) {
            const volatile float scaled = normalized[row * dim + d] * scale[d];
            result[row * dim + d] = static_cast<float>(scaled) + stats.mean[d];
        }
    }
    return result;
}

std::string plan_with_bias(unsigned step, const char *target, float bias) {
    return "{\"version\":1,\"perturbations\":[{\"step\":" + std::to_string(step) +
           ",\"target\":\"" + target + "\",\"kind\":\"bias\",\"bias\":" +
           std::to_string(static_cast<double>(bias)) + "}]}";
}

struct run_options {
    unsigned frames = 2;
    unsigned num_samples = 1;
    unsigned steps = 3;
    std::vector<unsigned> frames_per_sample;
    std::vector<float> initial_noise;
    std::string plan_json;
    std::vector<unsigned> snapshot_steps;
    std::string snapshot_stage;
    std::string snapshot_dir;
};

kimodo::motion_features run_features(const kimodo::model &model,
                                     const std::vector<float> &embedding,
                                     const run_options &input) {
    kimodo::feature_options options;
    options.frames = input.frames;
    options.num_samples = input.num_samples;
    options.frames_per_sample = input.frames_per_sample;
    options.diffusion_steps = input.steps;
    options.seed = 7;
    options.cfg = kimodo::cfg_type::nocfg;
    options.text_cfg_weight = 2.f;
    options.constraint_cfg_weight = 2.f;
    options.initial_noise = input.initial_noise;
    options.perturbation_plan_json = input.plan_json;
    options.snapshot_steps = input.snapshot_steps;
    options.snapshot_stage = input.snapshot_stage;
    options.snapshot_dir = input.snapshot_dir;
    const unsigned samples =
        input.frames_per_sample.empty() ? input.num_samples
                                        : static_cast<unsigned>(input.frames_per_sample.size());
    std::vector<std::array<float, kimodo::embedding_width>> embeddings(samples);
    std::copy_n(embedding.begin(), kimodo::embedding_width, embeddings.front().begin());
    for (auto &value : embeddings) value = embeddings.front();
    auto generated = model.generate_embedding_features(embeddings, options, nullptr);
    if (!generated) throw std::runtime_error("generate_embedding_features failed: " +
                                             generated.error());
    return *generated;
}

void require_bits_equal(const std::vector<float> &actual,
                        const std::vector<float> &expected, const char *label) {
    if (!bits_equal(actual, expected)) {
        std::size_t first = actual.size();
        for (std::size_t index = 0; index < actual.size() && index < expected.size(); ++index) {
            if (std::memcmp(&actual[index], &expected[index], sizeof(float)) != 0) {
                first = index;
                break;
            }
        }
        std::fprintf(stderr, "%s mismatch at %zu (sizes %zu vs %zu)\n", label, first,
                     actual.size(), expected.size());
        throw std::runtime_error(std::string(label) + " is not bit-exact");
    }
}

void test_single_sample(const kimodo::model &model, const path &scratch) {
    const auto embedding = deterministic_embedding();
    const unsigned dim = model.info().motion_dim;
    const std::size_t values = 2 * dim;
    const auto stats = make_stats(model);

    run_options baseline;
    baseline.frames = 2;
    baseline.steps = 3;
    baseline.initial_noise = deterministic_noise(values);
    const auto base_features = run_features(model, embedding, baseline);
    const auto base_again = run_features(model, embedding, baseline);
    require_bits_equal(base_again.data, base_features.data, "baseline determinism");

    // Disabled vs empty plan JSON: byte-identical.
    for (const char *empty_json : {R"({"version":1})",
                                   R"({"version":1,"perturbations":[]})"}) {
        run_options empty = baseline;
        empty.plan_json = empty_json;
        const auto empty_features = run_features(model, embedding, empty);
        require_bits_equal(empty_features.data, base_features.data, "empty plan");
    }

    // Snapshot-only export (no perturbations) keeps the final output
    // byte-identical and writes all selected steps including first (steps-1)
    // and last (0).
    const path base_snaps = scratch / "base-snaps";
    run_options snapshot_only = baseline;
    // Empty plan_json string (feature disabled) plus C++ convenience snapshot
    // fields must also enable export without changing arithmetic.
    snapshot_only.plan_json.clear();
    snapshot_only.snapshot_steps = {0, 1, 2};
    snapshot_only.snapshot_stage = "state_after";
    snapshot_only.snapshot_dir = base_snaps.string();
    const auto snapshot_features = run_features(model, embedding, snapshot_only);
    require_bits_equal(snapshot_features.data, base_features.data,
                       "snapshot-only final output");
    std::vector<std::vector<float>> base_states(3);
    for (unsigned step = 0; step < 3; ++step) {
        const path file = base_snaps / ("state_after_step_" + std::to_string(step) + ".f32");
        base_states[step] = read_f32(file);
        assert(base_states[step].size() == values);
    }
    // The step-0 state_after snapshot is the final normalized state; its exact
    // unnormalization equals the public output features.
    require_bits_equal(unnormalize_exact(base_states[0], stats), base_features.data,
                       "final snapshot unnormalize");

    // Plan-embedded snapshots at all three stages for the first/middle/last
    // executed steps. State snapshots chain into the next step's input and
    // state_after snapshots; the final clean/state_after snapshots correspond
    // to the final normalized output. Exporting leaves output unchanged.
    {
        const path all_snaps = scratch / "all-stages";
        run_options all_stages = baseline;
        all_stages.plan_json =
            "{\"version\":1,\"snapshots\":{\"steps\":[0,1,2],"
            "\"stage\":[\"state\",\"clean\",\"state_after\"],\"dir\":\"" +
            all_snaps.string() + "\",\"prefix\":\"all\"}}";
        const auto all_stage_features = run_features(model, embedding, all_stages);
        require_bits_equal(all_stage_features.data, base_features.data,
                           "plan JSON snapshot final output");
        const auto all_state_2 = read_f32(all_snaps / "all_state_step_2.f32");
        const auto all_state_1 = read_f32(all_snaps / "all_state_step_1.f32");
        const auto all_state_0 = read_f32(all_snaps / "all_state_step_0.f32");
        const auto all_clean_2 = read_f32(all_snaps / "all_clean_step_2.f32");
        const auto all_clean_1 = read_f32(all_snaps / "all_clean_step_1.f32");
        const auto all_clean_0 = read_f32(all_snaps / "all_clean_step_0.f32");
        const auto all_after_2 = read_f32(all_snaps / "all_state_after_step_2.f32");
        const auto all_after_1 = read_f32(all_snaps / "all_state_after_step_1.f32");
        const auto all_after_0 = read_f32(all_snaps / "all_state_after_step_0.f32");
        for (const auto *snapshot :
             {&all_state_2, &all_state_1, &all_state_0, &all_clean_2, &all_clean_1,
              &all_clean_0, &all_after_2, &all_after_1, &all_after_0}) {
            assert(snapshot->size() == values);
            for (const float value : *snapshot) assert(std::isfinite(value));
        }
        require_bits_equal(all_state_2, baseline.initial_noise, "first state snapshot");
        require_bits_equal(all_state_1, all_after_2,
                           "state snapshot chains previous state_after");
        require_bits_equal(all_state_0, all_after_1,
                           "last state snapshot chains previous state_after");
        require_bits_equal(all_after_0, base_states[0],
                           "state_after snapshot vs convenience snapshot");
        require_bits_equal(unnormalize_exact(all_clean_0, stats), base_features.data,
                           "final clean snapshot corresponds to output");
    }

    // Mid-step perturbation: bias added after the DDIM update at step 1.
    // Step 2 (first executed) is unaffected; step 1 is base + bias exactly;
    // step 0 and the final output change; export does not alter the output.
    const path perturbed_snaps = scratch / "perturbed-snaps";
    run_options perturbed = baseline;
    perturbed.plan_json = plan_with_bias(1, "state_after", 0.5f);
    perturbed.snapshot_steps = {0, 1, 2};
    perturbed.snapshot_stage = "state_after";
    perturbed.snapshot_dir = perturbed_snaps.string();
    const auto perturbed_features = run_features(model, embedding, perturbed);
    const auto perturbed_again = run_features(model, embedding, perturbed);
    require_bits_equal(perturbed_again.data, perturbed_features.data,
                       "perturbed determinism");
    assert(!bits_equal(perturbed_features.data, base_features.data));
    std::vector<float> expected_step1 = base_states[1];
    for (float &value : expected_step1) value = value + 0.5f;
    const auto state2 = read_f32(perturbed_snaps / "state_after_step_2.f32");
    const auto state1 = read_f32(perturbed_snaps / "state_after_step_1.f32");
    const auto state0 = read_f32(perturbed_snaps / "state_after_step_0.f32");
    assert(state2.size() == values && state1.size() == values && state0.size() == values);
    require_bits_equal(state2, base_states[2], "pre-perturbation snapshot");
    require_bits_equal(state1, expected_step1, "mid-step perturbed snapshot");
    assert(!bits_equal(state0, base_states[0]));

    // Same perturbations without snapshots => same final output bit-for-bit.
    run_options perturbed_no_snapshots = perturbed;
    perturbed_no_snapshots.snapshot_steps.clear();
    perturbed_no_snapshots.snapshot_stage.clear();
    perturbed_no_snapshots.snapshot_dir.clear();
    const auto no_snapshot_features = run_features(model, embedding, perturbed_no_snapshots);
    require_bits_equal(no_snapshot_features.data, perturbed_features.data,
                       "export does not alter final output");

    // State snapshot at the first executed step equals the supplied initial
    // noise; clean snapshot bytes are valid; stages are distinct files.
    {
        const path stage_snaps = scratch / "stage-snaps";
        run_options staged = baseline;
        staged.plan_json = R"({"version":1})";
        staged.snapshot_steps = {2, 0};
        staged.snapshot_stage = "state";
        staged.snapshot_dir = stage_snaps.string();
        (void)run_features(model, embedding, staged);
        const auto initial_state = read_f32(stage_snaps / "state_step_2.f32");
        require_bits_equal(initial_state, baseline.initial_noise, "initial state snapshot");
        assert(std::filesystem::exists(stage_snaps / "state_step_0.f32"));
        staged.snapshot_stage = "clean";
        staged.snapshot_dir = (stage_snaps / "clean").string();
        (void)run_features(model, embedding, staged);
        const auto clean_first = read_f32(stage_snaps / "clean" / "clean_step_2.f32");
        assert(clean_first.size() == values);
        for (const float value : clean_first) assert(std::isfinite(value));
    }

    // Every perturbation kind at every target (state, clean, state_after) on
    // the last executed step (step 0 of a 1-step run) must match the exact
    // hand-computed binary32 arithmetic applied to the baseline snapshot at
    // that target.
    run_options one_step;
    one_step.frames = 2;
    one_step.steps = 1;
    one_step.initial_noise = deterministic_noise(values);
    const path one_snaps = scratch / "one-step";
    one_step.plan_json = R"({"version":1})";
    one_step.snapshot_steps = {0};
    one_step.snapshot_stage = "state_after";
    one_step.snapshot_dir = (one_snaps / "base").string();
    const auto one_features = run_features(model, embedding, one_step);
    const auto one_base_state = read_f32(one_snaps / "base" / "state_after_step_0.f32");
    assert(one_base_state.size() == values);
    {
        run_options clean_base = one_step;
        clean_base.snapshot_stage = "clean";
        clean_base.snapshot_dir = (one_snaps / "base-clean").string();
        (void)run_features(model, embedding, clean_base);
    }
    const auto one_base_clean = read_f32(one_snaps / "base-clean" / "clean_step_0.f32");
    assert(one_base_clean.size() == values);
    require_bits_equal(one_base_clean, one_base_state,
                       "final clean prediction vs final state_after");

    std::vector<float> noise_values(values);
    for (std::size_t index = 0; index < values; ++index)
        noise_values[index] =
            0.25f * static_cast<float>(static_cast<int>(index % 7) - 3);
    const path noise_file = scratch / "kind-noise.f32";
    write_f32(noise_file, noise_values);

    const auto expected_for_kind = [&](int kind, const std::vector<float> &base) {
        std::vector<float> out = base;
        std::mt19937_64 rng(12345);
        std::normal_distribution<float> normal(0.f, 1.f);
        for (std::size_t index = 0; index < values; ++index) {
            switch (kind) {
                case 0:
                    out[index] = base[index] + 0.25f;
                    break;
                case 1:
                    out[index] = 0.5f * base[index];
                    break;
                case 2: {
                    const volatile float product = 0.75f * base[index];
                    out[index] = static_cast<float>(product) + 0.125f;
                    break;
                }
                case 3: {
                    const volatile float term = 0.5f * noise_values[index];
                    const volatile float sum = base[index] + static_cast<float>(term);
                    out[index] = static_cast<float>(sum) + 0.125f;
                    break;
                }
                case 4: {
                    const float sample = normal(rng);
                    const volatile float term = 0.1f * sample;
                    const volatile float sum = base[index] + static_cast<float>(term);
                    out[index] = static_cast<float>(sum) - 0.05f;
                    break;
                }
            }
        }
        return out;
    };
    const auto entry_for_kind = [&](int kind, const char *target) {
        std::string entry = "{\"step\":0,\"target\":\"" + std::string(target) +
                            "\",\"kind\":";
        switch (kind) {
            case 0:
                entry += "\"bias\",\"bias\":0.25";
                break;
            case 1:
                entry += "\"scale\",\"scale\":0.5";
                break;
            case 2:
                entry += "\"affine\",\"scale\":0.75,\"bias\":0.125";
                break;
            case 3:
                entry += "\"noise_file\",\"file\":\"" + noise_file.string() +
                         "\",\"scale\":0.5,\"bias\":0.125";
                break;
            case 4:
                entry += "\"gaussian\",\"seed\":12345,\"scale\":0.1,\"bias\":-0.05";
                break;
        }
        entry += "}";
        return entry;
    };
    const char *const target_names[3] = {"state", "clean", "state_after"};
    const char *const kind_names[5] = {"bias", "scale", "affine", "noise_file",
                                       "gaussian"};
    const std::vector<float> *const target_bases[3] = {
        &one_step.initial_noise, &one_base_clean, &one_base_state};
    for (int target_index = 0; target_index < 3; ++target_index) {
        for (int kind_index = 0; kind_index < 5; ++kind_index) {
            const std::string name = std::string(target_names[target_index]) + "-" +
                                     kind_names[kind_index];
            run_options options = one_step;
            options.plan_json = "{\"version\":1,\"perturbations\":[" +
                                entry_for_kind(kind_index, target_names[target_index]) +
                                "]}";
            options.snapshot_stage = target_names[target_index];
            options.snapshot_dir = (one_snaps / name).string();
            const auto features = run_features(model, embedding, options);
            const auto snapshot = read_f32(
                one_snaps / name / (std::string(target_names[target_index]) + "_step_0.f32"));
            assert(snapshot.size() == values);
            const auto expected = expected_for_kind(kind_index, *target_bases[target_index]);
            const std::string label = name;
            require_bits_equal(snapshot, expected, label.c_str());
            if (target_index != 0)
                require_bits_equal(unnormalize_exact(expected, stats), features.data,
                                   (label + " output").c_str());
            assert(!bits_equal(features.data, one_features.data));
        }
    }
    // Repeated same-step operations on one target compose in plan order.
    {
        const std::string name = "state_after-repeated";
        run_options options = one_step;
        options.plan_json =
            R"({"version":1,"perturbations":[
                 {"step":0,"target":"state_after","kind":"bias","bias":0.25},
                 {"step":0,"target":"state_after","kind":"scale","scale":0.5}
               ]})";
        options.snapshot_dir = (one_snaps / name).string();
        const auto features = run_features(model, embedding, options);
        const auto snapshot = read_f32(one_snaps / name / "state_after_step_0.f32");
        assert(snapshot.size() == values);
        auto expected = one_base_state;
        for (float &value : expected) {
            const volatile float added = value + 0.25f;
            value = 0.5f * static_cast<float>(added);
        }
        require_bits_equal(snapshot, expected, "repeated same-step snapshot");
        require_bits_equal(unnormalize_exact(expected, stats), features.data,
                           "repeated same-step output");
    }
}

void test_batched(const kimodo::model &model, const path &scratch) {
    const auto embedding = deterministic_embedding();
    const unsigned dim = model.info().motion_dim;
    const unsigned frames = 3;
    const std::size_t values = 2 * frames * dim;

    const auto stats = make_stats(model);
    run_options baseline;
    baseline.frames_per_sample = {2, 3};
    baseline.num_samples = 2;
    baseline.steps = 2;
    baseline.initial_noise = deterministic_noise(values);
    const auto base_features = run_features(model, embedding, baseline);
    const path base_snaps = scratch / "batch-base-snaps";
    run_options base_snapshot = baseline;
    base_snapshot.snapshot_steps = {1, 0};
    base_snapshot.snapshot_stage = "state_after";
    base_snapshot.snapshot_dir = base_snaps.string();
    require_bits_equal(run_features(model, embedding, base_snapshot).data,
                       base_features.data, "batched snapshot-only output");
    const auto base_step1 = read_f32(base_snaps / "state_after_step_1.f32");
    const auto base_step0 = read_f32(base_snaps / "state_after_step_0.f32");
    assert(base_step1.size() == values && base_step0.size() == values);
    require_bits_equal(unnormalize_exact(base_step0, stats), base_features.data,
                       "batched final snapshot unnormalize");

    run_options empty = baseline;
    empty.plan_json = R"({"version":1})";
    require_bits_equal(run_features(model, embedding, empty).data, base_features.data,
                       "batched empty plan");

    const path snaps = scratch / "batch-snaps";
    run_options perturbed = baseline;
    perturbed.plan_json = plan_with_bias(1, "state_after", 0.25f);
    perturbed.snapshot_steps = {1, 0};
    perturbed.snapshot_stage = "state_after";
    perturbed.snapshot_dir = snaps.string();
    const auto perturbed_features = run_features(model, embedding, perturbed);
    assert(!bits_equal(perturbed_features.data, base_features.data));
    require_bits_equal(run_features(model, embedding, perturbed).data,
                       perturbed_features.data, "batched determinism");
    const auto step1 = read_f32(snaps / "state_after_step_1.f32");
    const auto step0 = read_f32(snaps / "state_after_step_0.f32");
    assert(step1.size() == values && step0.size() == values);
    std::vector<float> expected_step1 = base_step1;
    for (float &value : expected_step1) value = value + 0.25f;
    require_bits_equal(step1, expected_step1, "batched perturbed step snapshot");
    assert(!bits_equal(step0, base_step0));
    require_bits_equal(unnormalize_exact(step0, stats), perturbed_features.data,
                       "batched perturbed final snapshot unnormalize");
    run_options no_snaps = perturbed;
    no_snaps.snapshot_steps.clear();
    no_snaps.snapshot_stage.clear();
    no_snaps.snapshot_dir.clear();
    require_bits_equal(run_features(model, embedding, no_snaps).data,
                       perturbed_features.data, "batched export bit-exact");
}

void test_sequence(const kimodo::model &model, const path &scratch) {
    const auto embedding = deterministic_embedding();
    const auto stats = make_stats(model);
    const unsigned dim = model.info().motion_dim;
    std::vector<std::array<float, kimodo::embedding_width>> embeddings(2);
    embeddings[0].fill(0.f);
    std::copy_n(embedding.begin(), kimodo::embedding_width, embeddings[0].begin());
    embeddings[1] = embeddings[0];
    const std::vector<unsigned> segment_frames{2, 2};
    const unsigned transition = 1;
    const unsigned total_frames = 4;

    kimodo::feature_options options;
    options.num_samples = 1;
    options.diffusion_steps = 1;
    options.seed = 11;
    options.cfg = kimodo::cfg_type::nocfg;
    options.text_cfg_weight = 2.f;
    options.constraint_cfg_weight = 2.f;
    auto base = model.generate_embedding_features_sequence(
        embeddings, segment_frames, transition, options);
    if (!base) throw std::runtime_error(base.error());
    assert(base->data.size() == static_cast<std::size_t>(total_frames) * dim);
    const path base_snaps = scratch / "sequence-base-snaps";
    {
        auto base_snapshot = options;
        base_snapshot.snapshot_steps = {0};
        base_snapshot.snapshot_stage = "state_after";
        base_snapshot.snapshot_dir = base_snaps.string();
        auto with_snapshot = model.generate_embedding_features_sequence(
            embeddings, segment_frames, transition, base_snapshot);
        assert(with_snapshot);
        require_bits_equal(with_snapshot->data, base->data,
                           "sequence snapshot-only output");
    }
    const auto base_segment0 =
        read_f32(base_snaps / "state_after_sample0_segment0_step_0.f32");
    const auto base_segment1 =
        read_f32(base_snaps / "state_after_sample0_segment1_step_0.f32");
    assert(base_segment0.size() == static_cast<std::size_t>(2) * dim);
    assert(base_segment1.size() == static_cast<std::size_t>(2 + transition) * dim);

    // State-stage snapshots expose the exact per-segment initial noise drawn
    // from seed (segment 1 includes the transition prefix), and state-target
    // perturbation adds exactly to both segments' snapshots.
    const path state_snaps = scratch / "sequence-state-snaps";
    {
        auto state_options = options;
        state_options.snapshot_steps = {0};
        state_options.snapshot_stage = "state";
        state_options.snapshot_dir = state_snaps.string();
        auto state_result = model.generate_embedding_features_sequence(
            embeddings, segment_frames, transition, state_options);
        assert(state_result);
        require_bits_equal(state_result->data, base->data,
                           "sequence state-snapshot output");
    }
    const auto state_segment0 =
        read_f32(state_snaps / "state_sample0_segment0_step_0.f32");
    const auto state_segment1 =
        read_f32(state_snaps / "state_sample0_segment1_step_0.f32");
    assert(state_segment0.size() == static_cast<std::size_t>(2) * dim);
    assert(state_segment1.size() == static_cast<std::size_t>(2 + transition) * dim);
    assert(!bits_equal(state_segment0, base_segment0));
    {
        const path state_perturbed_snaps = scratch / "sequence-state-perturbed-snaps";
        auto state_perturbed = options;
        state_perturbed.perturbation_plan_json = plan_with_bias(0, "state", 0.25f);
        state_perturbed.snapshot_steps = {0};
        state_perturbed.snapshot_stage = "state";
        state_perturbed.snapshot_dir = state_perturbed_snaps.string();
        auto state_perturbed_result = model.generate_embedding_features_sequence(
            embeddings, segment_frames, transition, state_perturbed);
        assert(state_perturbed_result);
        assert(!bits_equal(state_perturbed_result->data, base->data));
        std::vector<float> expected0 = state_segment0;
        std::vector<float> expected1 = state_segment1;
        for (float &value : expected0) value = value + 0.25f;
        for (float &value : expected1) value = value + 0.25f;
        require_bits_equal(
            read_f32(state_perturbed_snaps /
                     "state_sample0_segment0_step_0.f32"),
            expected0, "sequence segment0 perturbed state snapshot");
        require_bits_equal(
            read_f32(state_perturbed_snaps /
                     "state_sample0_segment1_step_0.f32"),
            expected1, "sequence segment1 perturbed state snapshot");
    }

    auto empty = options;
    empty.perturbation_plan_json = R"({"version":1})";
    auto empty_result = model.generate_embedding_features_sequence(
        embeddings, segment_frames, transition, empty);
    assert(empty_result);
    require_bits_equal(empty_result->data, base->data, "sequence empty plan");

    const path snaps = scratch / "sequence-snaps";
    auto perturbed = options;
    perturbed.perturbation_plan_json = plan_with_bias(0, "state_after", 0.1f);
    perturbed.snapshot_steps = {0};
    perturbed.snapshot_stage = "state_after";
    perturbed.snapshot_dir = snaps.string();
    auto result = model.generate_embedding_features_sequence(
        embeddings, segment_frames, transition, perturbed);
    if (!result) throw std::runtime_error(result.error());
    assert(!bits_equal(result->data, base->data));
    auto again = model.generate_embedding_features_sequence(
        embeddings, segment_frames, transition, perturbed);
    assert(again);
    require_bits_equal(again->data, result->data, "sequence determinism");
    const auto segment0 = read_f32(snaps / "state_after_sample0_segment0_step_0.f32");
    const auto segment1 = read_f32(snaps / "state_after_sample0_segment1_step_0.f32");
    assert(segment0.size() == static_cast<std::size_t>(2) * dim);
    assert(segment1.size() == static_cast<std::size_t>(2 + transition) * dim);
    std::vector<float> expected_segment0 = base_segment0;
    for (float &value : expected_segment0) value = value + 0.1f;
    require_bits_equal(segment0, expected_segment0,
                       "sequence segment0 perturbed snapshot");
    // Segment 1 also depends on segment 0's perturbed output through the
    // transition condition, so its exact expected value is not base + bias;
    // it must change and retain the continuation-prefix length.
    assert(!bits_equal(segment1, base_segment1));
    const std::vector<float> first_segment(
        result->data.begin(),
        result->data.begin() + static_cast<std::ptrdiff_t>(2 * dim));
    require_bits_equal(unnormalize_exact(segment0, stats), first_segment,
                       "sequence segment0 snapshot output");

    // Multi-sample sequence runs use distinct sample/segment snapshot labels.
    {
        const path multi_snaps = scratch / "sequence-multi-snaps";
        kimodo::feature_options multi = perturbed;
        multi.num_samples = 2;
        multi.snapshot_dir = multi_snaps.string();
        auto multi_result = model.generate_embedding_features_sequence(
            embeddings, segment_frames, transition, multi);
        if (!multi_result) throw std::runtime_error(multi_result.error());
        assert(multi_result->num_samples == 2);
        assert(multi_result->data.size() ==
               static_cast<std::size_t>(2) * total_frames * dim);
        for (unsigned sample = 0; sample < 2; ++sample) {
            for (unsigned segment = 0; segment < 2; ++segment) {
                const unsigned frames =
                    segment_frames[segment] + (segment ? transition : 0);
                const auto bytes = read_f32(
                    multi_snaps /
                    ("state_after_sample" + std::to_string(sample) + "_segment" +
                     std::to_string(segment) + "_step_0.f32"));
                assert(bytes.size() == static_cast<std::size_t>(frames) * dim);
            }
        }
        auto multi_again = model.generate_embedding_features_sequence(
            embeddings, segment_frames, transition, multi);
        assert(multi_again);
        require_bits_equal(multi_again->data, multi_result->data,
                           "multi-sample sequence determinism");
    }

    // Separated-CFG unconstrained first segment exercises the legacy
    // sample_motion_from_noise fast path with the perturbation/snapshot
    // overloads; the snapshot unnormalizes to the first segment's output.
    {
        const path fast_snaps = scratch / "sequence-fast-snaps";
        kimodo::feature_options fast = options;
        fast.cfg = kimodo::cfg_type::separated;
        fast.text_cfg_weight = 2.f;
        fast.constraint_cfg_weight = 2.f;
        auto fast_base = model.generate_embedding_features_sequence(
            embeddings, segment_frames, transition, fast);
        if (!fast_base) throw std::runtime_error(fast_base.error());
        fast.perturbation_plan_json = plan_with_bias(0, "state_after", 0.1f);
        fast.snapshot_steps = {0};
        fast.snapshot_stage = "state_after";
        fast.snapshot_dir = fast_snaps.string();
        auto fast_perturbed = model.generate_embedding_features_sequence(
            embeddings, segment_frames, transition, fast);
        if (!fast_perturbed) throw std::runtime_error(fast_perturbed.error());
        assert(!bits_equal(fast_perturbed->data, fast_base->data));
        const auto segment0 =
            read_f32(fast_snaps / "state_after_sample0_segment0_step_0.f32");
        const auto segment1 =
            read_f32(fast_snaps / "state_after_sample0_segment1_step_0.f32");
        assert(segment0.size() == static_cast<std::size_t>(2) * dim);
        assert(segment1.size() == static_cast<std::size_t>(2 + transition) * dim);
        const std::vector<float> first_segment(
            fast_perturbed->data.begin(),
            fast_perturbed->data.begin() + static_cast<std::ptrdiff_t>(2 * dim));
        require_bits_equal(first_segment, unnormalize_exact(segment0, stats),
                           "fast-path sequence snapshot output");
    }

    auto no_snaps = perturbed;
    no_snaps.snapshot_steps.clear();
    no_snaps.snapshot_stage.clear();
    no_snaps.snapshot_dir.clear();
    auto no_snaps_result = model.generate_embedding_features_sequence(
        embeddings, segment_frames, transition, no_snaps);
    assert(no_snaps_result);
    require_bits_equal(no_snaps_result->data, result->data,
                       "sequence export bit-exact");
}

void test_cli(const kimodo::model &model, const std::string &model_path,
              const path &cli, const path &scratch) {
    const auto embedding = deterministic_embedding();
    const auto stats = make_stats(model);
    const path embedding_file = scratch / "embedding.f32";
    write_f32(embedding_file, embedding);
    const path plan_file = scratch / "cli-plan.json";
    write_text(plan_file, plan_with_bias(0, "state_after", 0.5f));
    const path cli_out = scratch / "cli-out";
    const path cli_out_no_snapshots = scratch / "cli-out-no-snapshots";
    const path cli_out_plan_snapshots = scratch / "cli-out-plan-snapshots";
    const path cli_snaps = scratch / "cli-snaps";
    const path cli_plan_snaps = scratch / "cli-plan-snaps";
    const path plan_snapshots_file = scratch / "cli-plan-snapshots.json";
    write_text(plan_snapshots_file,
               "{\"version\":1,\"perturbations\":[{\"step\":0,\"target\":\"state_after\","
               "\"kind\":\"bias\",\"bias\":0.5}],\"snapshots\":{\"steps\":[0],"
               "\"stage\":\"state_after\",\"dir\":\"" +
                   cli_plan_snaps.string() + "\"}}");
    const std::string base_command =
        quote(cli.string()) + " " + quote(model_path) + " - --embedding " +
        quote(embedding_file.string()) +
        " --frames 2 --num-samples 1 --steps 1 --seed 7 --cfg-type nocfg --no-progress";
    const auto run_cli = [&](const std::string &extra, const std::string &label) {
        const path out_file = scratch / (label + "-stdout.txt");
        const path err_file = scratch / (label + "-stderr.txt");
        const std::string command = base_command + " " + extra + " > " +
                                    quote(out_file.string()) + " 2> " +
                                    quote(err_file.string());
        const int status = std::system(command.c_str());
        if (status != 0) {
            std::fprintf(stderr, "CLI run %s failed: %s\n", label.c_str(),
                         read_optional(err_file).c_str());
            throw std::runtime_error("kmd-generate perturbation run failed");
        }
    };
    run_cli("--perturbation-plan " + quote(plan_file.string()) +
                " --snapshot-steps 0 --snapshot-stage state_after --snapshot-out " +
                quote(cli_snaps.string()) + " --features-out " +
                quote(cli_out.string()),
            "cli-flags");
    run_cli("--perturbation-plan " + quote(plan_file.string()) + " --features-out " +
                quote(cli_out_no_snapshots.string()),
            "cli-no-snapshots");
    run_cli("--perturbation-plan " + quote(plan_snapshots_file.string()) +
                " --features-out " + quote(cli_out_plan_snapshots.string()),
            "cli-plan-snapshots");
    const auto cli_features = read_f32(cli_out / "features.f32");
    const auto cli_snapshot = read_f32(cli_snaps / "state_after_step_0.f32");
    assert(cli_snapshot.size() == 2 * static_cast<std::size_t>(model.info().motion_dim));
    require_bits_equal(read_f32(cli_out_no_snapshots / "features.f32"), cli_features,
                       "CLI snapshot export does not alter final output");
    require_bits_equal(read_f32(cli_out_plan_snapshots / "features.f32"), cli_features,
                       "plan JSON snapshot CLI output");
    require_bits_equal(read_f32(cli_plan_snaps / "state_after_step_0.f32"), cli_snapshot,
                       "plan JSON snapshot bytes vs CLI snapshot flags");
    require_bits_equal(unnormalize_exact(cli_snapshot, stats), cli_features,
                       "CLI snapshot equals normalized final output");

    run_options options;
    options.frames = 2;
    options.num_samples = 1;
    options.steps = 1;
    options.plan_json = read_optional(plan_file);
    options.snapshot_steps = {0};
    options.snapshot_stage = "state_after";
    options.snapshot_dir = (scratch / "inproc-snaps").string();
    const auto features = run_features(model, embedding, options);
    require_bits_equal(cli_features, features.data, "CLI features vs in-process");
    require_bits_equal(cli_snapshot,
                       read_f32(scratch / "inproc-snaps" / "state_after_step_0.f32"),
                       "CLI snapshot vs in-process");

    // Multi-prompt CLI end-to-end: snapshot-only export is bit-identical to
    // disabled output, perturbed export matches unperturbed-export bytes, and
    // per-sample/per-segment snapshot files are written with expected shapes.
    const path multi_base_out = scratch / "multi-base-out";
    const path multi_export_out = scratch / "multi-export-out";
    const path multi_export_snaps = scratch / "multi-export-snaps";
    const path multi_bias_out = scratch / "multi-bias-out";
    const path multi_bias_nosnap_out = scratch / "multi-bias-nosnap-out";
    const path multi_bias_snaps = scratch / "multi-bias-snaps";
    const path multi_plan_out = scratch / "multi-plan-out";
    const path multi_plan_snaps = scratch / "multi-plan-snaps";
    const path multi_plan_file = scratch / "multi-plan-snapshots.json";
    write_text(multi_plan_file,
               "{\"version\":1,\"perturbations\":[{\"step\":0,"
               "\"target\":\"state_after\",\"kind\":\"bias\",\"bias\":0.5}],"
               "\"snapshots\":{\"steps\":[0],\"stage\":\"state_after\",\"dir\":\"" +
                   multi_plan_snaps.string() + "\"}}");
    const std::string multi_base =
        quote(cli.string()) + " " + quote(model_path) + " - --embedding " +
        quote(embedding_file.string()) +
        " --multi-prompt --num-frames 2,3 --num-transition-frames 1 --num-samples 2"
        " --steps 1 --seed 7 --cfg-type nocfg --no-progress";
    const auto run_multi_cli = [&](const std::string &extra, const std::string &label) {
        const path out_file = scratch / (label + "-stdout.txt");
        const path err_file = scratch / (label + "-stderr.txt");
        const std::string command = multi_base + " " + extra + " > " +
                                    quote(out_file.string()) + " 2> " +
                                    quote(err_file.string());
        const int status = std::system(command.c_str());
        if (status != 0) {
            std::fprintf(stderr, "multi CLI run %s failed: %s\n", label.c_str(),
                         read_optional(err_file).c_str());
            throw std::runtime_error("kmd-generate multi-prompt perturbation run failed");
        }
    };
    run_multi_cli("--features-out " + quote(multi_base_out.string()), "multi-base");
    run_multi_cli("--snapshot-steps 0 --snapshot-stage state_after --snapshot-out " +
                      quote(multi_export_snaps.string()) + " --features-out " +
                      quote(multi_export_out.string()),
                  "multi-export-only");
    run_multi_cli("--perturbation-plan " + quote(plan_file.string()) +
                      " --snapshot-steps 0 --snapshot-stage state_after --snapshot-out " +
                      quote(multi_bias_snaps.string()) + " --features-out " +
                      quote(multi_bias_out.string()),
                  "multi-bias-snap");
    run_multi_cli("--perturbation-plan " + quote(plan_file.string()) +
                      " --features-out " + quote(multi_bias_nosnap_out.string()),
                  "multi-bias-nosnap");
    run_multi_cli("--perturbation-plan " + quote(multi_plan_file.string()) +
                      " --features-out " + quote(multi_plan_out.string()),
                  "multi-plan-snap");
    const unsigned dim = model.info().motion_dim;
    for (unsigned sample_index = 0; sample_index < 2; ++sample_index) {
        const std::string sample_suffix =
            sample_index < 10 ? "0" + std::to_string(sample_index)
                              : std::to_string(sample_index);
        const std::string base_file = "features_" + sample_suffix + ".f32";
        const auto base_values = read_f32(multi_base_out / base_file);
        assert(base_values.size() == static_cast<std::size_t>(5) * dim);
        require_bits_equal(read_f32(multi_export_out / base_file), base_values,
                           "multi-prompt snapshot-only CLI output");
        const auto bias_values = read_f32(multi_bias_out / base_file);
        require_bits_equal(read_f32(multi_bias_nosnap_out / base_file), bias_values,
                           "multi-prompt CLI export bit-exact");
        require_bits_equal(read_f32(multi_plan_out / base_file), bias_values,
                           "multi-prompt plan JSON snapshot CLI output");
        assert(!bits_equal(bias_values, base_values));
        for (unsigned segment = 0; segment < 2; ++segment) {
            const unsigned sampled_frames = segment == 0 ? 2 : 3 + 1;
            const std::string name = "state_after_sample" +
                                     std::to_string(sample_index) +
                                     "_segment" + std::to_string(segment) +
                                     "_step_0.f32";
            const auto cli_bytes = read_f32(multi_bias_snaps / name);
            assert(cli_bytes.size() == static_cast<std::size_t>(sampled_frames) * dim);
            require_bits_equal(read_f32(multi_plan_snaps / name), cli_bytes,
                               "multi-prompt plan vs CLI snapshot bytes");
            if (segment == 0) {
                const std::vector<float> first_segment(
                    bias_values.begin(),
                    bias_values.begin() + static_cast<std::ptrdiff_t>(2 * dim));
                require_bits_equal(unnormalize_exact(cli_bytes, stats), first_segment,
                                   "multi-prompt segment0 snapshot output");
            }
        }
    }
}

} // namespace

int main(int argc, char **argv) try {
    if (argc < 2) return 2;
    std::error_code error;
    if (!std::filesystem::is_regular_file(argv[1], error)) {
        std::printf("kimodo-integration-perturbation-model-test: skipped "
                    "(motion model is missing: %s)\n", argv[1]);
        return 77;
    }
    const std::string model_path = argv[1];
    auto loaded = kimodo::model::load(model_path);
    if (!loaded) {
        std::fprintf(stderr, "model load failed: %s\n", loaded.error().c_str());
        return 1;
    }
    const kimodo::model &model = **loaded;
    const scratch_directory scratch("kimodo-perturbation-model");
    test_single_sample(model, scratch.directory);
    test_batched(model, scratch.directory);
    test_sequence(model, scratch.directory);
    if (argc >= 3 && argv[2] && argv[2][0] != '\0' &&
        std::filesystem::is_regular_file(argv[2], error))
        test_cli(model, model_path, std::filesystem::path(argv[2]), scratch.directory);
    std::printf("perturbation model tests passed\n");
    return 0;
} catch (const std::exception &failure) {
    std::fprintf(stderr, "perturbation model test failed: %s\n", failure.what());
    return 1;
}
