#include <kimodo/kimodo_capi.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

template <class T> static void put(std::ofstream &out, T value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}
static void put_string(std::ofstream &out, const char *value) {
    const auto n = static_cast<std::uint64_t>(std::strlen(value)); put(out, n); out.write(value, static_cast<std::streamsize>(n));
}
static void put_key_string(std::ofstream &out, const char *key, const char *value) {
    put_string(out, key); put(out, std::uint32_t{8}); put_string(out, value);
}
static void put_key_uint(std::ofstream &out, const char *key, std::uint64_t value) {
    put_string(out, key); put(out, std::uint32_t{10}); put(out, value);
}
static void motion_gguf(const char *path) {
    std::ofstream out(path, std::ios::binary);
    put(out, std::uint32_t{0x46554747}); put(out, std::uint32_t{3}); put(out, std::uint64_t{0}); put(out, std::uint64_t{17});
    put_key_string(out, "general.architecture", "kimodo-motion");
    put_key_string(out, "general.name", "kimodo-capi-fixture");
    put_key_uint(out, "kimodo.format_version", 1);
    put_key_string(out, "kimodo.skeleton", "smplx22");
    put_key_uint(out, "kimodo.text_embedding_width", 4096);
    put_key_string(out, "kimodo.model_identity", "fixture-v1");
    put_key_uint(out, "kimodo.motion_dim", 273);
    put_key_uint(out, "kimodo.body_dim", 268);
    put_key_uint(out, "kimodo.global_root_dim", 5);
    put_key_uint(out, "kimodo.local_root_dim", 4);
    put_key_uint(out, "kimodo.hidden_size", 1024);
    put_key_uint(out, "kimodo.layers", 16);
    put_key_uint(out, "kimodo.heads", 8);
    put_key_uint(out, "kimodo.feed_forward_size", 2048);
    put_key_uint(out, "kimodo.num_text_tokens", 50);
    put_key_uint(out, "kimodo.base_diffusion_steps", 1000);
    put_key_uint(out, "kimodo.fps", 30);
}

int main(int argc, char **argv) {
    // L-041: weight-independent ABI checks must run even when the real-weight
    // fixture is absent; only the weight-gated section reports SKIP 77.
    assert(kimodo_abi_version() == 1);
    char error[128];
    auto *model = kimodo_model_load("does-not-exist.gguf", nullptr, nullptr, nullptr, error, sizeof(error));
    assert(model == nullptr && std::strlen(error) > 0);
    const char *path = "kimodo-test-motion.gguf";
    motion_gguf(path);
    model = kimodo_model_load(path, nullptr, nullptr, nullptr, error, sizeof(error));
    assert(model == nullptr);
    assert(std::strlen(error) > 0 && std::strstr(error, "tensor") != nullptr);
    // A tensorless metadata-only fixture must never be treated as a model.
    std::remove(path);
    assert(kimodo_generate_embedding(nullptr, nullptr, nullptr, error, sizeof(error)) == nullptr);

    if (argc < 2 || argv[1][0] == '\0' || !std::filesystem::is_regular_file(argv[1])) {
        std::printf("kimodo-capi-test: skipped weight-gated checks (model fixture argv[1] is missing)\n");
        return 77;
    }

    if (argc == 2 || argc == 3) {
        kimodo_runtime_options runtime{};
        runtime.size = sizeof(runtime);
        // M-32: the production text bundle is a component directory; accept
        // both a directory bundle and a monolithic .gguf file here.  A
        // missing/empty argument still selects the no-text motion path.
        const bool has_text_bundle = argc == 3 &&
            (std::filesystem::is_directory(argv[2]) ||
             std::filesystem::is_regular_file(argv[2]));
        // A text bundle directory without tokenizer.gguf must be rejected by
        // the text-load firewall rather than being silently ignored.
        const auto incomplete_text_bundle =
            std::filesystem::temp_directory_path() / "kimodo-capi-test-incomplete-text-bundle";
        std::error_code cleanup_error;
        std::filesystem::remove_all(incomplete_text_bundle, cleanup_error);
        cleanup_error.clear();
        std::filesystem::create_directories(incomplete_text_bundle, cleanup_error);
        if (!cleanup_error) {
            auto *rejected_text = kimodo_model_load(
                argv[1], incomplete_text_bundle.string().c_str(), nullptr, &runtime,
                error, sizeof(error));
            assert(rejected_text == nullptr && std::strlen(error) > 0);
            std::filesystem::remove_all(incomplete_text_bundle, cleanup_error);
        }
        auto *loaded = kimodo_model_load(argv[1], has_text_bundle ? argv[2] : nullptr,
                                         nullptr, &runtime, error, sizeof(error));
        assert(loaded != nullptr);

        std::vector<float> embedding(4096);
        kimodo_embedding input{embedding.data(), static_cast<uint32_t>(embedding.size())};
        kimodo_generation_options options{};
        options.size = sizeof(options);
        options.seed = 42;
        options.frames = 2;
        options.diffusion_steps = 1;
        options.text_cfg_weight = 2.f;
        options.constraint_cfg_weight = 2.f;
        auto *motion = kimodo_generate_embedding(loaded, &input, &options, error, sizeof(error));
        assert(motion != nullptr);
        assert(kimodo_motion_frames(motion) == 2);
        assert(kimodo_motion_joints(motion) == 22);
        const float *root = kimodo_motion_root_positions(motion);
        const float *rotations = kimodo_motion_local_rotations_xyzw(motion);
        assert(root != nullptr && rotations != nullptr);
        for (int i = 0; i < 6; ++i) assert(std::isfinite(root[i]));
        for (int i = 0; i < 2 * 22 * 4; ++i) assert(std::isfinite(rotations[i]));
        kimodo_motion_free(motion);
        if (has_text_bundle) {
            motion = kimodo_generate(loaded,
                "A person runs forward and then leaps over an obstacle in front of them.",
                &options, error, sizeof(error));
            assert(motion != nullptr);
            assert(kimodo_motion_frames(motion) == 2);
            assert(kimodo_motion_joints(motion) == 22);
            kimodo_motion_free(motion);
        }
        kimodo_model_free(loaded);
    }
}
