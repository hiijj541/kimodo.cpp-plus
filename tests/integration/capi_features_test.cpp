// C API tests for the additive T8 feature API (ABI v1 stays unchanged):
// argument validation, cfg-type helpers, accessor safety and the constraint
// entry-point contract.  No weights are required; the weight-dependent paths
// are covered by the existing capi test when models are available.

#include <kimodo/kimodo_capi.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool file_readable(const char *path) {
    if (!path || !*path) return false;
    std::ifstream input(path, std::ios::binary);
    return static_cast<bool>(input);
}

// M2 weight-gated end-to-end: one borrowed C embedding must generate a whole
// batch (num_samples > 1 and a num_frames list both work) through the C ABI.
void test_embedding_batch_e2e(const char *motion_gguf) {
    char error[512] = {};
    kimodo_runtime_options runtime{};
    runtime.size = sizeof(runtime);
    kimodo_model *model = kimodo_model_load(motion_gguf, nullptr, nullptr, &runtime, error, sizeof(error));
    assert(model != nullptr);
    const std::vector<float> embedding_values(4096, 0.1f);
    const kimodo_embedding embedding{embedding_values.data(),
                                     static_cast<std::uint32_t>(embedding_values.size())};
    kimodo_feature_options options{};
    options.size = sizeof(options);
    options.seed = 7;
    options.frames = 4;
    options.diffusion_steps = 1;
    options.num_samples = 2;
    options.cfg_type = KIMODO_CFG_SEPARATED;
    options.text_cfg_weight = 2.f;
    options.constraint_cfg_weight = 2.f;
    // M2 regression: pre-fix this failed with "expected 2 embeddings, got 1".
    kimodo_motion_features *features =
        kimodo_generate_features(model, &embedding, &options, error, sizeof(error));
    if (!features) std::printf("generate_features(num_samples=2) error: %s\n", error);
    assert(features != nullptr);
    assert(kimodo_motion_features_num_samples(features) == 2);
    const int motion_dim = kimodo_motion_features_motion_dim(features);
    assert(motion_dim > 0);
    // m9: frames() is the first sample's valid frame count, max_frames() the
    // padded batch extent (equal for a uniform batch).
    assert(kimodo_motion_features_frames(features) == 4);
    assert(kimodo_motion_features_max_frames(features) == 4);
    assert(kimodo_motion_features_sample_frames(features, 0) == 4);
    assert(kimodo_motion_features_sample_frames(features, 1) == 4);
    const float *data = kimodo_motion_features_data(features);
    assert(data != nullptr);
    for (std::size_t i = 0; i < 2ull * 4 * static_cast<std::size_t>(motion_dim); ++i)
        assert(std::isfinite(data[i]));
    // The two samples draw independent seeded noise and must not be identical.
    const std::size_t sample_values = 4ull * static_cast<std::size_t>(motion_dim);
    assert(std::memcmp(data, data + sample_values, sample_values * sizeof(float)) != 0);
    kimodo_motion_features_free(features);

    // num_frames list path: the effective batch is the list length and
    // frames()/max_frames() report the first length / padded extent.
    const std::uint32_t frame_list[2] = {4, 8};
    options.frames = 0;
    options.num_samples = 0;  // ignored when num_frames is set
    options.num_frames = frame_list;
    options.num_frames_count = 2;
    error[0] = '\0';
    features = kimodo_generate_features(model, &embedding, &options, error, sizeof(error));
    if (!features) std::printf("generate_features(num_frames={4,8}) error: %s\n", error);
    assert(features != nullptr);
    assert(kimodo_motion_features_num_samples(features) == 2);
    assert(kimodo_motion_features_frames(features) == 4);
    assert(kimodo_motion_features_max_frames(features) == 8);
    assert(kimodo_motion_features_sample_frames(features, 0) == 4);
    assert(kimodo_motion_features_sample_frames(features, 1) == 8);
    data = kimodo_motion_features_data(features);
    assert(data != nullptr);
    for (std::size_t i = 0; i < 2ull * 8 * static_cast<std::size_t>(motion_dim); ++i)
        assert(std::isfinite(data[i]));
    kimodo_motion_features_free(features);

    // Masked-attention regression (P-20): changing the initial noise of a
    // padded frame must not change ANY valid output of that sample.  Before the
    // padding mask reached the attention graph, padded keys leaked into the
    // softmax and this invariance failed.  Sample 0 has 4 valid frames of 8.
    const std::size_t max_frames = 8;
    const std::size_t values_per_noise = 2ull * max_frames * static_cast<std::size_t>(motion_dim);
    std::vector<float> first_noise(values_per_noise);
    std::vector<float> second_noise(values_per_noise);
    for (std::size_t index = 0; index < values_per_noise; ++index) {
        first_noise[index] = 0.01f * std::sin(static_cast<float>(index) * 0.37f);
        second_noise[index] = first_noise[index];
    }
    for (std::size_t frame = 4; frame < max_frames; ++frame)
        for (std::size_t feature = 0; feature < static_cast<std::size_t>(motion_dim); ++feature)
            second_noise[frame * static_cast<std::size_t>(motion_dim) + feature] += 0.5f;
    options.initial_noise = first_noise.data();
    options.initial_noise_values = static_cast<std::uint32_t>(first_noise.size());
    kimodo_motion_features *features_a =
        kimodo_generate_features(model, &embedding, &options, error, sizeof(error));
    if (!features_a) std::printf("generate_features(noise_a) error: %s\n", error);
    assert(features_a != nullptr);
    options.initial_noise = second_noise.data();
    kimodo_motion_features *features_b =
        kimodo_generate_features(model, &embedding, &options, error, sizeof(error));
    if (!features_b) std::printf("generate_features(noise_b) error: %s\n", error);
    assert(features_b != nullptr);
    const std::size_t valid_values = 4ull * static_cast<std::size_t>(motion_dim);
    assert(std::memcmp(kimodo_motion_features_data(features_a),
                       kimodo_motion_features_data(features_b), valid_values * sizeof(float)) == 0);
    kimodo_motion_features_free(features_a);
    kimodo_motion_features_free(features_b);
    options.initial_noise = nullptr;
    options.initial_noise_values = 0;

    // L-027 numeric oracle: with a non-uniform padding batch, every sample's
    // valid frames must match an unpadded single-sample run with the same
    // noise slice, embedding and guidance weights.
    {
        const std::uint32_t oracle_frames[2] = {4, 8};
        kimodo_feature_options batch_options{};
        batch_options.size = sizeof(batch_options);
        batch_options.seed = 17;
        batch_options.diffusion_steps = 1;
        batch_options.cfg_type = KIMODO_CFG_SEPARATED;
        batch_options.text_cfg_weight = 2.f;
        batch_options.constraint_cfg_weight = 2.f;
        batch_options.num_frames = oracle_frames;
        batch_options.num_frames_count = 2;
        const std::size_t max_frames_oracle = 8;
        const std::size_t slice_values = max_frames_oracle * static_cast<std::size_t>(motion_dim);
        std::vector<float> oracle_noise(2 * slice_values);
        for (std::size_t index = 0; index < oracle_noise.size(); ++index)
            oracle_noise[index] = 0.01f * std::sin(static_cast<float>(index + 1) * 0.37f);
        batch_options.initial_noise = oracle_noise.data();
        batch_options.initial_noise_values = static_cast<std::uint32_t>(oracle_noise.size());
        error[0] = '\0';
        kimodo_motion_features *batch_features =
            kimodo_generate_features(model, &embedding, &batch_options, error, sizeof(error));
        if (!batch_features) std::printf("oracle batch error: %s\n", error);
        assert(batch_features != nullptr);
        const float *batch_values = kimodo_motion_features_data(batch_features);
        for (std::size_t sample = 0; sample < 2; ++sample) {
            const std::size_t sample_frames = oracle_frames[sample];
            kimodo_feature_options single_options = batch_options;
            single_options.frames = static_cast<std::uint32_t>(sample_frames);
            single_options.num_samples = 1;
            single_options.num_frames = nullptr;
            single_options.num_frames_count = 0;
            std::vector<float> single_noise(sample_frames * static_cast<std::size_t>(motion_dim));
            std::copy_n(oracle_noise.data() + sample * slice_values, single_noise.size(),
                        single_noise.data());
            single_options.initial_noise = single_noise.data();
            single_options.initial_noise_values = static_cast<std::uint32_t>(single_noise.size());
            error[0] = '\0';
            kimodo_motion_features *single_features =
                kimodo_generate_features(model, &embedding, &single_options, error, sizeof(error));
            if (!single_features) std::printf("oracle single error: %s\n", error);
            assert(single_features != nullptr);
            const float *single_values = kimodo_motion_features_data(single_features);
            float max_difference = 0.f;
            for (std::size_t index = 0; index < single_noise.size(); ++index)
                max_difference = std::max(
                    max_difference,
                    std::abs(batch_values[sample * slice_values + index] - single_values[index]));
            if (max_difference > 5e-4f)
                std::printf("oracle sample %zu max_abs=%g\n", sample, max_difference);
            assert(max_difference <= 5e-4f);
            kimodo_motion_features_free(single_features);
        }
        kimodo_motion_features_free(batch_features);
    }

    kimodo_model_free(model);
    std::printf("capi embedding batch e2e passed (num_samples=2, num_frames list, masked attention)\n");
}

// P-20 regression: the legacy sampler must stay repeatable for diffusion_steps
// > 1 (the T8 rewrite changed the schedule/DDIM internals) and a one-step run
// must actually differ from a two-step run.
void test_multistep_sampling_e2e(const char *motion_gguf) {
    char error[512] = {};
    kimodo_runtime_options runtime{};
    runtime.size = sizeof(runtime);
    kimodo_model *model = kimodo_model_load(motion_gguf, nullptr, nullptr, &runtime, error, sizeof(error));
    assert(model != nullptr);
    const std::vector<float> embedding_values(4096, 0.1f);
    const kimodo_embedding embedding{embedding_values.data(),
                                     static_cast<std::uint32_t>(embedding_values.size())};
    kimodo_feature_options options{};
    options.size = sizeof(options);
    options.seed = 5;
    options.frames = 4;
    options.num_samples = 1;
    auto generate = [&](unsigned steps) {
        options.diffusion_steps = steps;
        error[0] = '\0';
        kimodo_motion_features *features =
            kimodo_generate_features(model, &embedding, &options, error, sizeof(error));
        if (!features) std::printf("generate_features(steps=%u) error: %s\n", steps, error);
        assert(features != nullptr);
        const int motion_dim = kimodo_motion_features_motion_dim(features);
        const std::size_t count = static_cast<std::size_t>(
            kimodo_motion_features_num_samples(features)) *
            kimodo_motion_features_max_frames(features) * static_cast<std::size_t>(motion_dim);
        const float *values = kimodo_motion_features_data(features);
        std::vector<float> copy(values, values + count);
        kimodo_motion_features_free(features);
        return copy;
    };
    const std::vector<float> first_two_step = generate(2);
    const std::vector<float> second_two_step = generate(2);
    assert(first_two_step == second_two_step);
    const std::vector<float> one_step = generate(1);
    assert(one_step != first_two_step);
    kimodo_model_free(model);
    std::printf("capi multi-step sampling e2e passed (deterministic at 2 steps)\n");
}

// P-09 regression: the per-sample first_heading array must reach the model with
// or without observed/mask, be merged into the constraint-built condition, and
// the has_first_heading_angle switch must gate the scalar angle.
void test_first_heading_e2e(const char *motion_gguf) {
    char error[512] = {};
    kimodo_runtime_options runtime{};
    runtime.size = sizeof(runtime);
    kimodo_model *model = kimodo_model_load(motion_gguf, nullptr, nullptr, &runtime, error, sizeof(error));
    assert(model != nullptr);
    const std::vector<float> embedding_values(4096, 0.1f);
    const kimodo_embedding embedding{embedding_values.data(),
                                     static_cast<std::uint32_t>(embedding_values.size())};
    kimodo_feature_options options{};
    options.size = sizeof(options);
    options.seed = 11;
    options.frames = 4;
    options.diffusion_steps = 1;
    options.num_samples = 2;
    const float per_sample_headings[2] = {0.3f, -0.4f};

    auto generate = [&](void) -> kimodo_motion_features * {
        error[0] = '\0';
        kimodo_motion_features *features =
            kimodo_generate_features(model, &embedding, &options, error, sizeof(error));
        if (!features) std::printf("generate_features(heading) error: %s\n", error);
        assert(features != nullptr);
        return features;
    };
    auto copy_values = [](kimodo_motion_features *features) {
        const int motion_dim = kimodo_motion_features_motion_dim(features);
        const std::size_t count =
            static_cast<std::size_t>(kimodo_motion_features_num_samples(features)) *
            kimodo_motion_features_max_frames(features) * static_cast<std::size_t>(motion_dim);
        const float *values = kimodo_motion_features_data(features);
        return std::vector<float>(values, values + count);
    };

    // Baseline: no per-sample heading and the scalar flag off.
    kimodo_motion_features *baseline = generate();
    const std::vector<float> baseline_values = copy_values(baseline);
    kimodo_motion_features_free(baseline);

    // A nonzero scalar angle with the switch OFF must behave like zero.
    options.first_heading_angle = 0.7f;
    options.has_first_heading_angle = 0;
    kimodo_motion_features *switch_off = generate();
    assert(copy_values(switch_off) == baseline_values);
    kimodo_motion_features_free(switch_off);

    // L-041: with the scalar switch ON the angle must change the result.
    options.has_first_heading_angle = 1;
    kimodo_motion_features *switch_on = generate();
    const std::vector<float> switch_on_values = copy_values(switch_on);
    kimodo_motion_features_free(switch_on);
    assert(switch_on_values != baseline_values);

    // Per-sample headings without observed/mask must change the result.
    options.has_first_heading_angle = 0;
    options.first_heading_angle = 0.0f;
    options.first_heading = per_sample_headings;
    options.first_heading_count = 2;
    kimodo_motion_features *per_sample = generate();
    const std::vector<float> per_sample_values = copy_values(per_sample);
    kimodo_motion_features_free(per_sample);
    assert(per_sample_values != baseline_values);

    // Same headings on the constraints path (merged into the built condition).
    const char *constraints_json =
        "[{\"type\": \"root2d\", \"frame_indices\": [0], "
        "\"smooth_root_2d\": [[0.0, 0.0]]}]";
    auto generate_constraints = [&](void) -> kimodo_motion_features * {
        error[0] = '\0';
        kimodo_motion_features *features =
            kimodo_generate_constraints(model, &embedding, &options, error, sizeof(error));
        if (!features) std::printf("generate_constraints(heading) error: %s\n", error);
        assert(features != nullptr);
        return features;
    };
    options.constraints_json = constraints_json;
    kimodo_motion_features *constraint_with_heading = generate_constraints();
    const std::vector<float> constraint_with_heading_values = copy_values(constraint_with_heading);
    kimodo_motion_features_free(constraint_with_heading);
    options.first_heading = nullptr;
    options.first_heading_count = 0;
    kimodo_motion_features *constraint_without_heading = generate_constraints();
    const std::vector<float> constraint_without_heading_values =
        copy_values(constraint_without_heading);
    kimodo_motion_features_free(constraint_without_heading);
    assert(constraint_with_heading_values != constraint_without_heading_values);
    kimodo_model_free(model);
    std::printf("capi first heading e2e passed (per-sample, switch, constraints merge)\n");
}

} // namespace

int main(int argc, char **argv) {
    // ABI version and legacy surface.
    assert(kimodo_abi_version() == 1);
    assert(kimodo_cfg_type_parse("nocfg") == KIMODO_CFG_NOCFG);
    assert(kimodo_cfg_type_parse("regular") == KIMODO_CFG_REGULAR);
    assert(kimodo_cfg_type_parse("separated") == KIMODO_CFG_SEPARATED);
    assert(kimodo_cfg_type_parse("bogus") == -1);
    assert(kimodo_cfg_type_parse(nullptr) == -1);
    assert(std::strcmp(kimodo_cfg_type_name(KIMODO_CFG_NOCFG), "nocfg") == 0);
    assert(std::strcmp(kimodo_cfg_type_name(KIMODO_CFG_REGULAR), "regular") == 0);
    assert(std::strcmp(kimodo_cfg_type_name(KIMODO_CFG_SEPARATED), "separated") == 0);

    char error[256] = {};
    const std::vector<float> embedding_values(4096, 0.25f);
    const kimodo_embedding embedding{embedding_values.data(),
                                     static_cast<std::uint32_t>(embedding_values.size())};

    // Invalid options are rejected with a message.
    kimodo_feature_options options{};
    assert(kimodo_generate_features(nullptr, &embedding, &options, error, sizeof(error)) == nullptr);
    assert(std::strlen(error) > 0);
    options.size = sizeof(options);
    options.cfg_type = static_cast<kimodo_cfg_type>(99);
    error[0] = '\0';
    assert(kimodo_generate_features(nullptr, &embedding, &options, error, sizeof(error)) == nullptr);
    assert(std::strstr(error, "cfg_type") != nullptr);
    options.cfg_type = KIMODO_CFG_SEPARATED;
    options.frames = 4;
    options.num_samples = 1;
    // A null model fails before touching any generation state.
    error[0] = '\0';
    assert(kimodo_generate_features(nullptr, &embedding, &options, error, sizeof(error)) == nullptr);
    assert(std::strlen(error) > 0);

    // H-01: batch/frame bounds are rejected before any caller-sized allocation.
    {
        kimodo_feature_options oversized = options;
        oversized.num_samples = 300;
        error[0] = '\0';
        assert(kimodo_generate_features(nullptr, &embedding, &oversized, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "num_samples") != nullptr);
    }
    {
        kimodo_feature_options oversized = options;
        oversized.frames = 20000;
        error[0] = '\0';
        assert(kimodo_generate_features(nullptr, &embedding, &oversized, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "frames") != nullptr);
    }
    {
        kimodo_feature_options oversized = options;
        const std::uint32_t frame_list[300] = {};
        oversized.num_frames = frame_list;
        oversized.num_frames_count = 300;
        error[0] = '\0';
        assert(kimodo_generate_features(nullptr, &embedding, &oversized, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "num_frames_count") != nullptr);
    }
    {
        kimodo_feature_options invalid_value = options;
        const std::uint32_t frame_list[1] = {10001};
        invalid_value.num_frames = frame_list;
        invalid_value.num_frames_count = 1;
        error[0] = '\0';
        assert(kimodo_generate_features(nullptr, &embedding, &invalid_value, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "frames") != nullptr);
    }
    {
        kimodo_feature_options invalid_count = options;
        const float scalar = 0.f;
        invalid_count.first_heading = &scalar;
        invalid_count.first_heading_count = 257;
        error[0] = '\0';
        assert(kimodo_generate_features(nullptr, &embedding, &invalid_count, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "first_heading_count") != nullptr);
    }
    // Mismatched optional buffers are rejected.
    const float dummy = 0.f;
    options.observed = &dummy;
    error[0] = '\0';
    assert(kimodo_generate_features(nullptr, &embedding, &options, error, sizeof(error)) == nullptr);
    assert(std::strstr(error, "observed") != nullptr);
    options.observed = nullptr;
    options.observed_mask = &dummy;
    error[0] = '\0';
    assert(kimodo_generate_features(nullptr, &embedding, &options, error, sizeof(error)) == nullptr);
    assert(std::strstr(error, "observed") != nullptr);
    options.observed_mask = nullptr;
    // constraints_json is required by kimodo_generate_constraints.
    error[0] = '\0';
    assert(kimodo_generate_constraints(nullptr, &embedding, &options, error, sizeof(error)) == nullptr);
    assert(std::strstr(error, "constraints_json") != nullptr);
    // m2: the struct size is validated BEFORE constraints_json is dereferenced.
    // A zeroed struct (size 0, constraints_json null) must report the invalid
    // options struct, never the constraint-document error.
    kimodo_feature_options wrong_size{};
    error[0] = '\0';
    assert(kimodo_generate_constraints(nullptr, &embedding, &wrong_size, error, sizeof(error)) == nullptr);
    assert(std::strstr(error, "kimodo_feature_options") != nullptr);
    assert(std::strstr(error, "constraints_json") == nullptr);
    // A null options pointer takes the same invalid-options path.
    error[0] = '\0';
    assert(kimodo_generate_constraints(nullptr, &embedding, nullptr, error, sizeof(error)) == nullptr);
    assert(std::strstr(error, "kimodo_feature_options") != nullptr);
    assert(std::strstr(error, "constraints_json") == nullptr);
    // A null embedding for a non-null model is caught later; with a null model
    // the diagnostic must still be the invalid-model one.
    error[0] = '\0';
    assert(kimodo_generate_text_features(nullptr, "a prompt", &options, error, sizeof(error)) == nullptr);
    assert(std::strlen(error) > 0);
    error[0] = '\0';
    assert(kimodo_generate_text_features(nullptr, nullptr, &options, error, sizeof(error)) == nullptr);
    assert(std::strstr(error, "prompt") != nullptr);

    // Accessors are safe on null handles.
    assert(kimodo_motion_features_num_samples(nullptr) == 0);
    assert(kimodo_motion_features_frames(nullptr) == 0);
    assert(kimodo_motion_features_max_frames(nullptr) == 0);
    assert(kimodo_motion_features_motion_dim(nullptr) == 0);
    assert(kimodo_motion_features_sample_frames(nullptr, 0) == -1);
    assert(kimodo_motion_features_data(nullptr) == nullptr);
    kimodo_motion_features_free(nullptr);
    assert(kimodo_motion_from_features(nullptr, nullptr, 0, error, sizeof(error)) == nullptr);
    assert(kimodo_model_motion_dim(nullptr) == 0);
    assert(kimodo_model_joints(nullptr) == 0);
    assert(kimodo_model_skeleton(nullptr) == nullptr);

    // L-036: size fields are prefix-compatible (larger accepted, smaller rejected).
    {
        struct padded_runtime_options {
            kimodo_runtime_options fields;
            std::uint32_t trailing;
        } padded_runtime{};
        padded_runtime.fields.size = sizeof(padded_runtime);
        error[0] = '\0';
        assert(kimodo_model_load("missing.gguf", nullptr, nullptr,
                                 reinterpret_cast<const kimodo_runtime_options *>(&padded_runtime),
                                 error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "invalid kimodo_runtime_options") == nullptr);
        assert(std::strstr(error, "not implemented") == nullptr);

        struct padded_feature_options {
            kimodo_feature_options fields;
            std::uint32_t trailing;
        } padded_features{};
        padded_features.fields.size = sizeof(padded_features);
        padded_features.fields.frames = 4;
        padded_features.fields.num_samples = 1;
        error[0] = '\0';
        assert(kimodo_generate_features(nullptr, &embedding,
                                        reinterpret_cast<const kimodo_feature_options *>(&padded_features),
                                        error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "invalid kimodo_feature_options") == nullptr);
        assert(std::strstr(error, "invalid model") != nullptr);
    }

    // M-10 / L-039: non-default runtime options and separate adapters are
    // reported as structured not-implemented/unsupported errors.
    {
        kimodo_runtime_options runtime{};
        runtime.size = sizeof(runtime);
        error[0] = '\0';
        runtime.threads = 4;
        assert(kimodo_model_load("missing.gguf", nullptr, nullptr, &runtime, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "not implemented") != nullptr);
        runtime.threads = 0;
        runtime.device = KIMODO_DEVICE_CPU;
        error[0] = '\0';
        assert(kimodo_model_load("missing.gguf", nullptr, nullptr, &runtime, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "not implemented") != nullptr);
        runtime.device = KIMODO_DEVICE_AUTO;
        runtime.backend_dir = "some-directory";
        error[0] = '\0';
        assert(kimodo_model_load("missing.gguf", nullptr, nullptr, &runtime, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "not implemented") != nullptr);
        runtime.backend_dir = nullptr;
        error[0] = '\0';
        assert(kimodo_model_load("missing.gguf", "missing.gguf", "separate.gguf", &runtime,
                                 error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "adapter") != nullptr);
    }

    // L-038: symmetric condition_values and scalar/per-sample heading conflict.
    {
        kimodo_feature_options malformed = options;
        malformed.condition_values = 7;
        error[0] = '\0';
        assert(kimodo_generate_features(nullptr, &embedding, &malformed, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "condition_values") != nullptr);
    }
    {
        const float heading_value = 0.25f;
        kimodo_feature_options malformed = options;
        malformed.first_heading = &heading_value;
        malformed.first_heading_count = 1;
        malformed.has_first_heading_angle = 1;
        malformed.first_heading_angle = 0.5f;
        error[0] = '\0';
        assert(kimodo_generate_features(nullptr, &embedding, &malformed, error, sizeof(error)) == nullptr);
        assert(std::strstr(error, "mutually exclusive") != nullptr);
    }

    // Legacy structs keep their v1 layouts (size fields and field order).
    static_assert(sizeof(kimodo_embedding) >= sizeof(const float *) + sizeof(std::uint32_t));
    static_assert(offsetof(kimodo_runtime_options, size) == 0);
    static_assert(offsetof(kimodo_feature_options, size) == 0);
    static_assert(offsetof(kimodo_generation_options, size) == 0);
    static_assert(offsetof(kimodo_generation_options, seed) >= sizeof(std::uint32_t));
    static_assert(offsetof(kimodo_generation_options, frames) > offsetof(kimodo_generation_options, seed));
    static_assert(offsetof(kimodo_generation_options, diffusion_steps) > offsetof(kimodo_generation_options, frames));
    static_assert(offsetof(kimodo_generation_options, text_cfg_weight) > offsetof(kimodo_generation_options, diffusion_steps));
    static_assert(offsetof(kimodo_generation_options, constraint_cfg_weight) > offsetof(kimodo_generation_options, text_cfg_weight));
    static_assert(offsetof(kimodo_embedding, data) == 0);
    static_assert(offsetof(kimodo_embedding, values) > offsetof(kimodo_embedding, data));

    // M2 weight-gated end-to-end (C API batch from one embedding).  The CTest
    // registration passes the configured motion GGUF as argv[1]; builds without
    // a model path skip this section.
    if (argc >= 2 && file_readable(argv[1])) {
        test_embedding_batch_e2e(argv[1]);
        test_first_heading_e2e(argv[1]);
        test_multistep_sampling_e2e(argv[1]);
    } else {
        std::printf("SKIP weight-gated embedding batch e2e (no readable motion GGUF argument)\n");
    }
    std::printf("capi features tests passed\n");
    return 0;
}
