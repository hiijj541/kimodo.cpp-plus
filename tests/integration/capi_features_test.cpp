// C API tests for the additive T8 feature API (ABI v1 stays unchanged):
// argument validation, cfg-type helpers, accessor safety and the constraint
// entry-point contract.  No weights are required; the weight-dependent paths
// are covered by the existing capi test when models are available.

#include <kimodo/kimodo_capi.h>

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
    kimodo_model_free(model);
    std::printf("capi embedding batch e2e passed (num_samples=2 and num_frames list)\n");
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
    // A null model fails before touching any generation state.
    error[0] = '\0';
    assert(kimodo_generate_features(nullptr, &embedding, &options, error, sizeof(error)) == nullptr);
    assert(std::strlen(error) > 0);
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

    // Legacy structs keep their v1 layouts (size fields and field order).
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
    } else {
        std::printf("SKIP weight-gated embedding batch e2e (no readable motion GGUF argument)\n");
    }
    std::printf("capi features tests passed\n");
    return 0;
}
