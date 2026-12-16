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
        const std::vector<float> initial_noise =
            read_f32_vector(prefix + "sampling_initial_noise.f32");
        const std::vector<float> text_features =
            read_f32_vector(prefix + "text_features.f32");
        const std::size_t frames = static_cast<std::size_t>(std::stoul(argv[3]));
        const unsigned steps = static_cast<unsigned>(std::stoul(argv[4]));
        auto sampled = kimodo::detail::sample_motion_from_noise(
            **weights, initial_noise, text_features, frames, steps, 2.0F, 2.0F);
        if (!sampled) {
            throw std::runtime_error(sampled.error());
        }
        const std::vector<float> expected = read_f32_vector(prefix + "sampling_final_state.f32");
        // L-025: verify the sampled extent before indexing so a size mismatch
        // cannot read past the returned vector.
        if (sampled->size() != expected.size()) {
            std::fprintf(stderr, "sampler2: sampled size %zu != expected size %zu\n",
                         sampled->size(), expected.size());
            return 1;
        }
        float max_difference = 0.0F;
        for (std::size_t index = 0; index < expected.size(); ++index) {
            max_difference = std::max(max_difference, std::abs(expected[index] - (*sampled)[index]));
        }
        std::printf("sampler max_abs=%g\n", max_difference);

        // Multi-step regression: a longer schedule must stay deterministic,
        // finite and the same extent as the initial noise.
        const unsigned multi_steps = steps + 1;
        auto multi_first = kimodo::detail::sample_motion_from_noise(
            **weights, initial_noise, text_features, frames, multi_steps, 2.0F, 2.0F);
        auto multi_second = kimodo::detail::sample_motion_from_noise(
            **weights, initial_noise, text_features, frames, multi_steps, 2.0F, 2.0F);
        if (!multi_first || !multi_second || multi_first->size() != expected.size() ||
            multi_second->size() != expected.size()) {
            std::fprintf(stderr, "sampler2: multi-step sampling failed or changed size\n");
            return 1;
        }
        for (const float value : *multi_first) {
            if (!std::isfinite(value)) {
                std::fprintf(stderr, "sampler2: multi-step output contains non-finite value\n");
                return 1;
            }
        }
        if (*multi_first != *multi_second) {
            std::fprintf(stderr, "sampler2: multi-step sampling is not deterministic\n");
            return 1;
        }
        std::printf("sampler multi-step steps=%u size=%zu finite=1 deterministic=1\n",
                    multi_steps, multi_first->size());
        return max_difference < 3.0e-3F ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
