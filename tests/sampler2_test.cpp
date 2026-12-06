#include "denoiser.hpp"
#include "ggml_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> read_f32_vector(const std::string &path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() < 0) {
        throw std::runtime_error("missing fixture: " + path);
    }
    std::vector<float> values(static_cast<std::size_t>(input.tellg()) / sizeof(float));
    input.seekg(0);
    input.read(reinterpret_cast<char *>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(float)));
    return values;
}

bool has_fixture_file(const std::string &directory, const char *name) {
    return std::filesystem::is_regular_file(std::filesystem::path(directory) / name);
}

} // namespace

int main(int argc, char **argv) {
    // argv[1] = motion GGUF, argv[2] = legacy sampling fixture directory,
    // argv[3] = frames, argv[4] = diffusion steps.
    if (argc != 5) {
        return 2;
    }
    // A host without the recorded weights/fixture reports ctest SKIP (77)
    // instead of failing: the comparison only has meaning with both inputs.
    if (!std::filesystem::is_regular_file(argv[1])) {
        std::printf("kimodo-sampler2-test: skipped (motion GGUF argv[1] is missing)\n");
        return 77;
    }
    const std::string fixture_directory = argv[2];
    if (!has_fixture_file(fixture_directory, "sampling_initial_noise.f32") ||
        !has_fixture_file(fixture_directory, "text_features.f32") ||
        !has_fixture_file(fixture_directory, "sampling_final_state.f32")) {
        std::printf("kimodo-sampler2-test: skipped (legacy sampling fixture is missing)\n");
        return 77;
    }
    try {
        auto weights = kimodo::detail::ggml_motion_weights::load(argv[1]);
        if (!weights) {
            throw std::runtime_error(weights.error());
        }
        const std::string prefix = fixture_directory + "/";
        auto sampled = kimodo::detail::sample_motion_from_noise(
            **weights, read_f32_vector(prefix + "sampling_initial_noise.f32"),
            read_f32_vector(prefix + "text_features.f32"),
            static_cast<std::size_t>(std::stoul(argv[3])),
            static_cast<unsigned>(std::stoul(argv[4])), 2.0F, 2.0F);
        if (!sampled) {
            throw std::runtime_error(sampled.error());
        }
        const std::vector<float> expected = read_f32_vector(prefix + "sampling_final_state.f32");
        float max_difference = 0.0F;
        for (std::size_t index = 0; index < expected.size(); ++index) {
            max_difference = std::max(max_difference, std::abs(expected[index] - (*sampled)[index]));
        }
        std::printf("sampler max_abs=%g\n", max_difference);
        return max_difference < 3.0e-3F ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
