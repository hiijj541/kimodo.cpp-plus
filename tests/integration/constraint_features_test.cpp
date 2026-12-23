// Phase 2 integration test: the model-level constraint-conditioned generation
// surface (spec 9.4) wired to the T5 conditioning module.
//
// Uses the synthetic motion GGUF (with real normalization-statistics tensors)
// so the whole condition-building path is exercised without the ~1 GB release
// weights:
//   model::build_constraint_condition -> model statistics -> T5
//   build_constraint_condition(..., to_normalize=true) -> normalized
//   observed/mask batch shared across num_samples.
// The DDIM sampling itself is weight-shape dependent and covered by the
// weight-dependent parity suite (T11).

#include "synthetic_model.hpp"

#include <kimodo/kimodo.hpp>

#include <nlohmann/json.hpp>

#include "constraint/conditioning.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {
const char *root2d_json =
    "[{\"type\": \"root2d\", "
    "\"frame_indices\": [0, 2], "
    "\"smooth_root_2d\": [[0.0, 0.0], [1.0, 2.0]]}]";

std::vector<float> combined_mean(const kimodo::motion_stats &stats, unsigned motion_dim) {
    std::vector<float> mean(motion_dim);
    std::copy_n(stats.global_root_mean.begin(), 5, mean.begin());
    std::copy_n(stats.body_mean.begin(), motion_dim - 5, mean.begin() + 5);
    return mean;
}
std::vector<float> combined_std(const kimodo::motion_stats &stats, unsigned motion_dim) {
    std::vector<float> stddev(motion_dim);
    std::copy_n(stats.global_root_std.begin(), 5, stddev.begin());
    std::copy_n(stats.body_std.begin(), motion_dim - 5, stddev.begin() + 5);
    return stddev;
}

// One-frame constraint document for the 22-joint synthetic skeleton.  Only the
// frames written by the constraint are set; the local rotations are all
// identity so the document stays small and readable.
std::string one_frame_constraint_json(const char *type, unsigned joint_count,
                                      int frame_index) {
    std::string document = "[{\"type\": \"";
    document += type;
    document += "\", \"frame_indices\": [";
    document += std::to_string(frame_index);
    document += "], \"local_joints_rot\": [[";
    for (unsigned joint = 0; joint < joint_count; ++joint) {
        if (joint != 0) document += ", ";
        document += "[0.0, 0.0, 0.0]";
    }
    document += "]], \"root_positions\": [[0.0, 1.0, 0.0]], "
                "\"smooth_root_2d\": [[0.0, 0.0]]}]";
    return document;
}

std::size_t count_true(const std::vector<float> &mask) {
    std::size_t count = 0;
    for (float value : mask) count += value > 0.5f ? 1 : 0;
    return count;
}
} // namespace

int main() {
    const auto expected_stats = kimodo_test::default_synthetic_stats();
    const auto path = kimodo_test::write_synthetic_motion_gguf(
        "kimodo-constraint-features-test.gguf", kimodo_test::metadata_defaults(),
        &expected_stats);
    auto loaded = kimodo::model::load(path.string());
    assert(loaded);
    auto model = std::move(*loaded);
    const unsigned motion_dim = model->info().motion_dim;
    assert(motion_dim == 273);

    // 1. Statistics come from the GGUF stats tensors.
    auto stats = model->motion_statistics();
    assert(stats);
    assert(stats->global_root_mean == expected_stats.global_mean);
    assert(stats->global_root_std == expected_stats.global_std);
    assert(stats->local_root_mean == expected_stats.local_mean);
    assert(stats->local_root_std == expected_stats.local_std);
    assert(stats->body_mean == expected_stats.body_mean);
    assert(stats->body_std == expected_stats.body_std);

    // 2. Constraint conditions are built with the T5 module and emitted in
    // normalized feature space, shared across the requested sample batch.
    constexpr unsigned frames = 5;
    constexpr unsigned samples = 3;
    auto condition = model->build_constraint_condition(root2d_json, frames, samples);
    assert(condition);
    const auto values = static_cast<std::size_t>(frames) * motion_dim;
    assert(condition->frames.size() == samples);
    for (unsigned sample = 0; sample < samples; ++sample)
        assert(condition->frames[sample] == frames);
    assert(condition->observed.size() == values * samples);
    assert(condition->mask.size() == values * samples);
    const auto mean = combined_mean(*stats, motion_dim);
    const auto stddev = combined_std(*stats, motion_dim);
    auto direct = kimodo::detail::build_constraint_condition(
        model->info().gguf_skeleton, mean, stddev, root2d_json, frames,
        /*to_normalize=*/true);
    assert(direct && direct->normalized);
    assert(direct->frames == frames && direct->motion_dim == motion_dim);
    for (std::size_t i = 0; i < values; ++i) {
        assert(condition->observed[i] == direct->observed[i]);
        assert(condition->mask[i] == direct->mask[i]);
    }
    for (unsigned sample = 1; sample < samples; ++sample) {
        assert(std::memcmp(condition->observed.data() + sample * values,
                           condition->observed.data(), values * sizeof(float)) == 0);
        assert(std::memcmp(condition->mask.data() + sample * values,
                           condition->mask.data(), values * sizeof(float)) == 0);
    }
    // The root2d constraint must set the smooth-root/root-y columns and leave
    // the rest masked out.
    std::size_t mask_true = 0;
    for (float value : condition->mask) mask_true += value > 0.5f ? 1 : 0;
    assert(mask_true > 0);
    assert(mask_true != values * samples);  // sparse conditioning
    assert(mask_true == samples * direct->mask_true_count());

    // 2b. The fullbody and end-effector families (not just root2d) must reach
    // the same T5 conditioning through the model API; compare against the
    // model-free T5 build and require the write sets to differ.
    const std::string fullbody_json =
        one_frame_constraint_json("fullbody", model->info().joints, 0);
    const std::string end_effector_json =
        one_frame_constraint_json("left-hand", model->info().joints, 1);
    auto fullbody = model->build_constraint_condition(fullbody_json, frames, 1);
    auto end_effector = model->build_constraint_condition(end_effector_json, frames, 1);
    assert(fullbody && end_effector);
    auto fullbody_direct = kimodo::detail::build_constraint_condition(
        model->info().gguf_skeleton, mean, stddev, fullbody_json, frames, true);
    auto end_effector_direct = kimodo::detail::build_constraint_condition(
        model->info().gguf_skeleton, mean, stddev, end_effector_json, frames, true);
    assert(fullbody_direct && end_effector_direct);
    assert(fullbody->observed == fullbody_direct->observed);
    assert(fullbody->mask == fullbody_direct->mask);
    assert(end_effector->observed == end_effector_direct->observed);
    assert(end_effector->mask == end_effector_direct->mask);
    const std::size_t root2d_cells = count_true(condition->mask);
    const std::size_t fullbody_cells = count_true(fullbody->mask);
    const std::size_t end_effector_cells = count_true(end_effector->mask);
    assert(fullbody_cells > root2d_cells);
    assert(end_effector_cells > 0);
    assert(fullbody_cells != end_effector_cells);

    // 2c. Conflict policy propagation through the model API: default
    // upstream last-JSON-entry wins vs deterministic_priority Python order.
    {
        nlohmann::json local = nlohmann::json::array();
        nlohmann::json row = nlohmann::json::array();
        for (unsigned joint = 0; joint < model->info().joints; ++joint)
            row.push_back(nlohmann::json::array({0.0, 0.0, 0.0}));
        local.push_back(row);
        const nlohmann::json fullbody_doc = nlohmann::json::array({{
            {"type", "fullbody"},
            {"frame_indices", nlohmann::json::array({0})},
            {"local_joints_rot", local},
            {"root_positions", nlohmann::json::array({nlohmann::json::array({0.1, 0.9, 0.2})})},
            {"smooth_root_2d", nlohmann::json::array({nlohmann::json::array({0.1, 0.2})})},
        }});
        const nlohmann::json root2d_doc = nlohmann::json::array({{
            {"type", "root2d"},
            {"frame_indices", nlohmann::json::array({0})},
            {"smooth_root_2d", nlohmann::json::array({nlohmann::json::array({0.6, 0.7})})},
        }});
        const std::string conflict_forward =
            nlohmann::json::array({fullbody_doc[0], root2d_doc[0]}).dump();
        const std::string conflict_reverse =
            nlohmann::json::array({root2d_doc[0], fullbody_doc[0]}).dump();
        for (const unsigned sample_count : {1u, 3u}) {
            auto upstream = model->build_constraint_condition(
                conflict_forward, frames, sample_count,
                kimodo::constraint_conflict_policy::upstream_last_wins);
            auto priority = model->build_constraint_condition(
                conflict_forward, frames, sample_count,
                kimodo::constraint_conflict_policy::deterministic_priority);
            auto priority_reverse = model->build_constraint_condition(
                conflict_reverse, frames, sample_count,
                kimodo::constraint_conflict_policy::deterministic_priority);
            assert(upstream && priority && priority_reverse);
            assert(upstream->conflict_policy ==
                   kimodo::constraint_conflict_policy::upstream_last_wins);
            assert(priority->conflict_policy ==
                   kimodo::constraint_conflict_policy::deterministic_priority);
            assert(!upstream->warnings.empty());
            assert(priority->warnings.empty());
            assert(priority->observed == priority_reverse->observed);
            assert(priority->mask == priority_reverse->mask);
            assert(priority->mask == upstream->mask);
            assert(priority->observed != upstream->observed);
            // Both samples share the repeated condition.
            const std::size_t per_sample = static_cast<std::size_t>(frames) * motion_dim;
            for (unsigned sample = 1; sample < sample_count; ++sample) {
                assert(std::memcmp(priority->observed.data() + sample * per_sample,
                                   priority->observed.data(), per_sample * sizeof(float)) == 0);
                assert(std::memcmp(priority->mask.data() + sample * per_sample,
                                   priority->mask.data(), per_sample * sizeof(float)) == 0);
            }
            // The model-level condition must equal the direct T5 build for
            // the same policy (normalized).
            auto model_priority_direct = kimodo::detail::build_constraint_condition(
                model->info().gguf_skeleton, mean, stddev, conflict_forward, frames, true,
                kimodo::constraint_conflict_policy::deterministic_priority);
            assert(model_priority_direct);
            for (unsigned sample = 0; sample < sample_count; ++sample) {
                assert(std::memcmp(model_priority_direct->observed.data(),
                                   priority->observed.data() + sample * per_sample,
                                   per_sample * sizeof(float)) == 0);
                assert(std::memcmp(model_priority_direct->mask.data(),
                                   priority->mask.data() + sample * per_sample,
                                   per_sample * sizeof(float)) == 0);
            }
        }
        // Frame 0 smooth root winner differs while mask stays identical.
        auto upstream = model->build_constraint_condition(conflict_forward, frames, 1);
        auto priority = model->build_constraint_condition(
            conflict_forward, frames, 1,
            kimodo::constraint_conflict_policy::deterministic_priority);
        assert(upstream && priority);
        // Raw values: normalized columns 0/2 differ; root y column 1 comes
        // from fullbody in both and is therefore identical.
        assert(priority->observed[1] == upstream->observed[1]);
        assert(priority->observed[0] != upstream->observed[0]); // fullbody 0.1 vs root2d 0.6
        // Invalid policy enum is rejected by the model API before weights.
        auto bad_policy = model->build_constraint_condition(
            conflict_forward, frames, 1,
            static_cast<kimodo::constraint_conflict_policy>(9));
        assert(!bad_policy);
        assert(bad_policy.error().find("conflict policy") != std::string::npos);
    }

    // 3. to_normalize=true normalizes the WHOLE buffer: cells no constraint
    // wrote become (0 - mean) / sqrt(std^2 + 1e-5), not zero (spec 7.2/7.5).
    auto empty = model->build_constraint_condition("[]", frames, 1);
    assert(empty);
    for (float value : empty->mask) assert(value == 0.f);
    for (unsigned t = 0; t < frames; ++t) {
        for (unsigned d = 0; d < motion_dim; ++d) {
            const float scale = std::sqrt(stddev[d] * stddev[d] + 1.e-5f);
            const float expected = (0.f - mean[d]) / scale;
            const float actual = empty->observed[static_cast<std::size_t>(t) * motion_dim + d];
            assert(std::abs(actual - expected) <= 1e-6f * (1.f + std::abs(expected)));
        }
    }

    // M-07: a condition built for the batch max_frames (frames recorded as
    // {max_frames,...}) can be combined with per-sample generation lengths.
    // Use a deliberately malformed initial_noise (checked after conditions)
    // so the call fails on the noise shape rather than loading weights.
    {
        auto condition = model->build_constraint_condition(root2d_json, frames, 2);
        assert(condition);
        assert(condition->frames.size() == 2 && condition->frames[0] == frames &&
               condition->frames[1] == frames);
        const std::vector<std::array<float, kimodo::embedding_width>> two_embeddings(
            2, std::array<float, kimodo::embedding_width>{});
        kimodo::feature_options per_sample;
        per_sample.frames_per_sample = {frames, 3};
        per_sample.diffusion_steps = 1;
        per_sample.initial_noise = {0.f};  // size mismatch caught after conditions
        auto result = model->generate_embedding_features(two_embeddings, per_sample, &*condition);
        assert(!result);
        assert(result.error().find("condition frames") == std::string::npos);
        assert(result.error().find("initial noise") != std::string::npos);
        // An unrelated condition frame count is still rejected.
        kimodo::motion_condition wrong_condition;
        wrong_condition.frames = {frames, 3};
        kimodo::feature_options uniform;
        uniform.frames = frames;
        uniform.num_samples = 2;
        uniform.diffusion_steps = 1;
        auto rejected = model->generate_embedding_features(
            two_embeddings, uniform, &wrong_condition);
        assert(!rejected);
        assert(rejected.error().find("condition frames") != std::string::npos);
    }

    // 4. Error handling: malformed documents and invalid frame counts fail
    // loudly instead of falling back to unconstrained generation.
    assert(!model->build_constraint_condition("not json", frames, 1));
    assert(!model->build_constraint_condition("{}", frames, 1));
    assert(!model->build_constraint_condition(root2d_json, 0, 1));
    assert(!model->build_constraint_condition(root2d_json, 10001, 1));
    assert(!model->build_constraint_condition(root2d_json, frames, 0));
    assert(!model->build_constraint_condition(root2d_json, frames, 257));
    // Unknown skeleton in the constraint JSON is rejected by the T5 module;
    // a malformed body keeps the error path loud.
    assert(!model->build_constraint_condition(
        "[{\"type\": \"bogus\", \"frame_indices\": [0]}]", frames, 1));

    // 5. Feature-generation argument validation happens before any denoiser
    // work, so the public generation API can be exercised safely with the
    // placeholder weights: every invalid input must produce a diagnostic, not
    // a crash or a silent unconstrained fallback.
    std::vector<std::array<float, kimodo::embedding_width>> embeddings(
        1, std::array<float, kimodo::embedding_width>{});
    kimodo::feature_options options;
    options.frames = frames;
    options.diffusion_steps = 1;
    const auto expect_error = [&](const kimodo::feature_options &opts,
                                  const kimodo::motion_condition *extra,
                                  const char *needle) {
        auto result = model->generate_embedding_features(embeddings, opts, extra);
        assert(!result);
        assert(result.error().find(needle) != std::string::npos);
    };
    {
        auto opts = options;
        opts.frames = 0;
        expect_error(opts, nullptr, "frames");
    }
    {
        auto opts = options;
        opts.frames = 10001;
        expect_error(opts, nullptr, "frames");
    }
    {
        auto opts = options;
        opts.num_samples = 300;
        expect_error(opts, nullptr, "num_samples");
    }
    {
        auto opts = options;
        opts.frames_per_sample.assign(300, frames);
        expect_error(opts, nullptr, "num_samples");
    }
    {
        auto opts = options;
        opts.diffusion_steps = 0;
        expect_error(opts, nullptr, "diffusion_steps");
    }
    {
        auto opts = options;
        opts.conflict_policy = static_cast<kimodo::constraint_conflict_policy>(7);
        expect_error(opts, nullptr, "conflict policy");
    }
    {
        auto opts = options;
        opts.cfg = kimodo::cfg_type::regular;
        opts.text_cfg_weight = 5.f;
        opts.constraint_cfg_weight = 1.f;
        expect_error(opts, nullptr, "single guidance weight");
    }
    {
        auto opts = options;
        opts.initial_noise.assign(3, 0.f);
        expect_error(opts, nullptr, "initial noise");
    }
    {
        auto opts = options;
        opts.frames_per_sample = {frames, frames + 1};
        expect_error(opts, nullptr, "embeddings");
    }
    {
        auto opts = options;
        opts.frames_per_sample = {0};
        expect_error(opts, nullptr, "frames");
    }
    {
        auto modified = embeddings;
        modified[0][0] = std::numeric_limits<float>::infinity();
        auto opts = options;
        auto result = model->generate_embedding_features(modified, opts, nullptr);
        assert(!result && result.error().find("non-finite") != std::string::npos);
    }
    {
        kimodo::motion_condition bad;
        bad.observed.assign(static_cast<std::size_t>(frames) * motion_dim, 0.f);
        auto opts = options;
        expect_error(opts, &bad, "together");
    }
    {
        kimodo::motion_condition bad;
        bad.observed.assign(3, 0.f);
        bad.mask.assign(3, 0.f);
        auto opts = options;
        expect_error(opts, &bad, "dimensions");
    }
    {
        kimodo::motion_condition bad;
        bad.observed.assign(static_cast<std::size_t>(frames) * motion_dim, 0.f);
        bad.mask.assign(static_cast<std::size_t>(frames) * motion_dim, 0.f);
        bad.frames = {frames + 1};
        auto opts = options;
        expect_error(opts, &bad, "frames");
    }
    {
        kimodo::motion_condition bad;
        bad.observed.assign(static_cast<std::size_t>(frames) * motion_dim, 0.f);
        bad.mask.assign(static_cast<std::size_t>(frames) * motion_dim, 0.f);
        bad.first_heading = {std::numeric_limits<float>::quiet_NaN()};
        auto opts = options;
        expect_error(opts, &bad, "heading");
    }

    // 6. C ABI shape validation: every optional caller buffer is checked
    // against the exact expected element count before it is copied.  An
    // oversized count paired with a small buffer must be a structured error,
    // never an out-of-bounds read.
    {
        char error[512] = {};
        kimodo_runtime_options runtime{};
        runtime.size = sizeof(runtime);
        kimodo_model *capi_model =
            kimodo_model_load(path.string().c_str(), nullptr, nullptr, &runtime, error, sizeof(error));
        assert(capi_model != nullptr);
        const std::vector<float> embedding_values(4096, 0.1f);
        const kimodo_embedding embedding{
            embedding_values.data(), static_cast<std::uint32_t>(embedding_values.size())};
        kimodo_feature_options capi_options{};
        capi_options.size = sizeof(capi_options);
        capi_options.frames = frames;
        capi_options.num_samples = 1;
        kimodo_motion_features *features = nullptr;

        {
            const float reduced_observed[4] = {};
            const float reduced_mask[4] = {};
            auto malformed = capi_options;
            malformed.observed = reduced_observed;
            malformed.observed_mask = reduced_mask;
            malformed.condition_values = 100000;
            error[0] = '\0';
            features = kimodo_generate_features(capi_model, &embedding, &malformed, error, sizeof(error));
            assert(features == nullptr);
            assert(std::strstr(error, "condition_values") != nullptr);
        }
        {
            const float reduced_noise[4] = {};
            auto malformed = capi_options;
            malformed.initial_noise = reduced_noise;
            malformed.initial_noise_values = 100000;
            error[0] = '\0';
            features = kimodo_generate_features(capi_model, &embedding, &malformed, error, sizeof(error));
            assert(features == nullptr);
            assert(std::strstr(error, "initial_noise_values") != nullptr);
        }
        {
            const float reduced_heading[1] = {};
            auto malformed = capi_options;
            malformed.num_samples = 2;
            malformed.first_heading = reduced_heading;
            malformed.first_heading_count = 1;
            error[0] = '\0';
            features = kimodo_generate_features(capi_model, &embedding, &malformed, error, sizeof(error));
            assert(features == nullptr);
            assert(std::strstr(error, "first_heading_count") != nullptr);
        }
        {
            auto malformed = capi_options;
            malformed.num_samples = 300;
            error[0] = '\0';
            features = kimodo_generate_features(capi_model, &embedding, &malformed, error, sizeof(error));
            assert(features == nullptr);
            assert(std::strstr(error, "num_samples") != nullptr);
        }
        {
            auto malformed = capi_options;
            malformed.frames = 20000;
            error[0] = '\0';
            features = kimodo_generate_features(capi_model, &embedding, &malformed, error, sizeof(error));
            assert(features == nullptr);
            assert(std::strstr(error, "frames") != nullptr);
        }
        // P1-7: the exact motion_dim budget check rejects an over-budget
        // separated-CFG batch before any copy, constraint build or weight load,
        // while the same request under REGULAR/NOCFG CFG reaches translation's
        // own count validation.
        {
            const float dummy = 0.f;
            kimodo_feature_options over{};
            over.size = sizeof(over);
            over.frames = 10000;
            over.num_samples = 20;
            over.cfg_type = KIMODO_CFG_SEPARATED;
            over.initial_noise = &dummy;
            over.initial_noise_values = 1;
            error[0] = '\0';
            features = kimodo_generate_features(capi_model, &embedding, &over, error, sizeof(error));
            assert(features == nullptr);
            assert(std::strstr(error, "exceed the supported allocation limit") != nullptr);
            over.cfg_type = KIMODO_CFG_REGULAR;
            error[0] = '\0';
            features = kimodo_generate_features(capi_model, &embedding, &over, error, sizeof(error));
            assert(features == nullptr);
            assert(std::strstr(error, "initial_noise_values") != nullptr);
            over.cfg_type = KIMODO_CFG_NOCFG;
            error[0] = '\0';
            features = kimodo_generate_features(capi_model, &embedding, &over, error, sizeof(error));
            assert(features == nullptr);
            assert(std::strstr(error, "initial_noise_values") != nullptr);
            over.cfg_type = KIMODO_CFG_SEPARATED;
            over.initial_noise = nullptr;
            over.initial_noise_values = 0;
            over.constraints_json = "[]";
            error[0] = '\0';
            features = kimodo_generate_constraints(capi_model, &embedding, &over, error, sizeof(error));
            assert(features == nullptr);
            assert(std::strstr(error, "exceed the supported allocation limit") != nullptr);
        }
        // Legacy C API option validation now runs before text encoding or
        // lazy weight loading.
        {
            kimodo_generation_options legacy{};
            legacy.size = sizeof(legacy);
            legacy.frames = 0;
            legacy.diffusion_steps = 1;
            legacy.text_cfg_weight = 2.f;
            legacy.constraint_cfg_weight = 2.f;
            error[0] = '\0';
            assert(kimodo_generate_embedding(capi_model, &embedding, &legacy, error, sizeof(error)) == nullptr);
            assert(std::strstr(error, "frames") != nullptr);
            legacy.frames = 5;
            legacy.diffusion_steps = 0;
            error[0] = '\0';
            assert(kimodo_generate_embedding(capi_model, &embedding, &legacy, error, sizeof(error)) == nullptr);
            assert(std::strstr(error, "diffusion_steps") != nullptr);
            legacy.diffusion_steps = 1;
            legacy.text_cfg_weight = std::numeric_limits<float>::quiet_NaN();
            error[0] = '\0';
            assert(kimodo_generate_embedding(capi_model, &embedding, &legacy, error, sizeof(error)) == nullptr);
            assert(std::strstr(error, "CFG weights") != nullptr);
            error[0] = '\0';
            assert(kimodo_generate(capi_model, "a prompt", &legacy, error, sizeof(error)) == nullptr);
            assert(std::strstr(error, "CFG weights") != nullptr);
        }
        // L-035: concurrent error reporting on one model handle must be
        // synchronized (no data race on the stored last_error string).
        {
            std::atomic<bool> thread_failure{false};
            const float reduced_observed[4] = {};
            const float reduced_mask[4] = {};
            kimodo_feature_options malformed = capi_options;
            malformed.observed = reduced_observed;
            malformed.observed_mask = reduced_mask;
            malformed.condition_values = 100000;
            std::vector<std::thread> workers;
            for (int worker = 0; worker < 4; ++worker) {
                workers.emplace_back([&] {
                    char local_error[256];
                    for (int iteration = 0; iteration < 50; ++iteration) {
                        auto local_options = malformed;
                        local_error[0] = '\0';
                        kimodo_motion_features *result = kimodo_generate_features(
                            capi_model, &embedding, &local_options, local_error, sizeof(local_error));
                        if (result != nullptr || std::strstr(local_error, "condition_values") == nullptr) {
                            thread_failure.store(true);
                            break;
                        }
                        const char *last_message = kimodo_model_last_error(capi_model);
                        if (last_message == nullptr || last_message[0] == '\0') {
                            thread_failure.store(true);
                            break;
                        }
                    }
                });
            }
            for (auto &worker : workers) worker.join();
            assert(!thread_failure.load());
        }
        kimodo_model_free(capi_model);
    }

    std::filesystem::remove(path);
    std::printf("constraint features tests passed\n");
    return 0;
}
