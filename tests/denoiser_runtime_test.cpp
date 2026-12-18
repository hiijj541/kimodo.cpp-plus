#include "denoiser.hpp"
#include "ggml_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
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
} // namespace

int main(int argc, char **argv) try {
    if (argc != 4) return 2;
    // A host without the reference fixture reports ctest SKIP (77).
    if (!std::filesystem::is_directory(argv[2])) {
        std::printf("kimodo-denoiser-runtime-test: skipped (reference fixture directory is missing)\n"); return 77;
    }
    const std::string directory = std::string(argv[2]) + "/";
    const std::string stage = argv[3];
    auto weights = kimodo::detail::ggml_motion_weights::load(argv[1]);
    if (!weights) throw std::runtime_error(weights.error());
    // L-030: derive all widths from the loaded model instead of hardcoding the
    // SMPLX dimensions (273/268/546/545).
    const std::size_t motion_dim = (*weights)->motion_dim();
    const std::size_t body_dim = (*weights)->body_dim();
    const std::size_t batch = 3, frames = 8;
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
        const auto timesteps = read(directory + "root_input_4.f32");
        output = kimodo::detail::run_separated_cfg_denoiser(
            **weights, read(directory + "sampling_input_0.f32"),
            read(directory + "text_features.f32"), timesteps[0], 2.f, 2.f, frames);
        reference = read(directory + "sampling_output_0.f32");
    } else if (stage == "sample") {
        output = kimodo::detail::sample_motion_from_noise(
            **weights, read(directory + "sampling_initial_noise.f32"),
            read(directory + "text_features.f32"), frames, 1, 2.f, 2.f);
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
