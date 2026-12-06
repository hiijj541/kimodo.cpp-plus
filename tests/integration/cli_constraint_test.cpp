// CLI integration test for constraint-conditioned generation plumbing and the
// --condition-out parity dump.  Builds a synthetic motion GGUF (header-valid,
// with real normalization-statistics tensors), runs kmd-generate in
// condition-only mode and checks the emitted normalized observed/mask buffers
// against the public model API.  No release weights are needed.

#include "synthetic_model.hpp"

#include <kimodo/kimodo.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
std::string quote(const std::filesystem::path &path) { return "\"" + path.string() + "\""; }
std::vector<unsigned char> read_bytes(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    assert(input);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(input), {});
}
std::vector<float> read_f32(const std::filesystem::path &path) {
    const auto bytes = read_bytes(path);
    assert(bytes.size() % sizeof(float) == 0);
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}
void write_text(const std::filesystem::path &path, const std::string &text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    assert(output);
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    assert(output);
}
std::string read_text(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    assert(input);
    return std::string(std::istreambuf_iterator<char>(input), {});
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s KMD_GENERATE_BINARY SOMA_FULLBODY_CONSTRAINTS_JSON\n", argv[0]);
        return 2;
    }
    const auto temporary = std::filesystem::temp_directory_path() /
                           "kimodo-cli-constraint-test";
    std::filesystem::remove_all(temporary);
    std::filesystem::create_directories(temporary);
    const auto stats = kimodo_test::default_synthetic_stats();
    const auto model_path = kimodo_test::write_synthetic_motion_gguf(
        "kimodo-cli-constraint-test.gguf", kimodo_test::metadata_defaults(), &stats);
    const std::string root2d_json =
        "[{\"type\": \"root2d\", "
        "\"frame_indices\": [0, 2], "
        "\"smooth_root_2d\": [[0.0, 0.0], [1.0, 2.0]]}]";
    const auto constraints_path = temporary / "constraints.json";
    write_text(constraints_path, root2d_json);
    const auto output_path = temporary / "condition";

    std::string command = quote(argv[1]);
    command += " " + quote(model_path) + " -";
    command += " --constraints " + quote(constraints_path);
    command += " --frames 5 --num-samples 2";
    command += " --condition-out " + quote(output_path);
    const int status = std::system(command.c_str());
    assert(status == 0);

    const auto observed = read_f32(output_path / "observed.f32");
    const auto mask = read_f32(output_path / "mask.f32");
    auto loaded = kimodo::model::load(model_path.string());
    assert(loaded);
    const unsigned motion_dim = (*loaded)->info().motion_dim;
    const std::size_t expected = 2 * 5 * motion_dim;
    assert(observed.size() == expected);
    assert(mask.size() == expected);
    auto direct = (*loaded)->build_constraint_condition(root2d_json, 5, 2);
    assert(direct);
    assert(direct->observed.size() == observed.size());
    for (std::size_t i = 0; i < expected; ++i) {
        assert(direct->observed[i] == observed[i]);
        assert(direct->mask[i] == mask[i]);
    }
    std::ifstream meta_input(output_path / "meta.json", std::ios::binary);
    assert(meta_input);
    const std::string meta_raw{std::istreambuf_iterator<char>(meta_input), {}};
    const auto meta = nlohmann::json::parse(meta_raw);
    assert(meta["format"].get<std::string>() == "kimodo-constraint-condition-v1");
    assert(meta["skeleton"].get<std::string>() == "smplx22");
    assert(meta["joints"].get<unsigned>() == 22);
    assert(meta["motion_dim"].get<unsigned>() == motion_dim);
    assert(meta["frames"].get<unsigned>() == 5);
    assert(meta["batch"].get<unsigned>() == 2);
    assert(meta["normalized"].get<bool>() == true);
    assert(meta["stats"]["global_root"]["mean"].size() == 5);
    assert(meta["stats"]["body"]["mean"].size() == motion_dim - 5);
    assert(!meta["observed_sha256"].get<std::string>().empty());
    assert(!meta["mask_sha256"].get<std::string>().empty());

    // P-17: a constraints path containing a backslash (the Windows path case)
    // must be JSON-escaped in meta.json; the raw path made the document
    // unparsable.  The directory name uses a backslash so the assertion is
    // meaningful on POSIX too.
    {
        const auto escaped_directory = temporary / "windows\\style";
        std::filesystem::create_directories(escaped_directory);
        const auto escaped_constraints = escaped_directory / "constraints.json";
        write_text(escaped_constraints, root2d_json);
        const auto escaped_output = temporary / "condition-escaped";
        std::string escaped_command = quote(argv[1]);
        escaped_command += " " + quote(model_path) + " -";
        escaped_command += " --constraints " + quote(escaped_constraints.string());
        escaped_command += " --frames 5 --num-samples 2";
        escaped_command += " --condition-out " + quote(escaped_output.string());
        assert(std::system(escaped_command.c_str()) == 0);
        std::ifstream escaped_meta_input(escaped_output / "meta.json", std::ios::binary);
        assert(escaped_meta_input);
        const std::string escaped_meta_raw{std::istreambuf_iterator<char>(escaped_meta_input), {}};
        const auto escaped_meta = nlohmann::json::parse(escaped_meta_raw);
        assert(escaped_meta["constraints"]["path"].get<std::string>() ==
               escaped_constraints.string());
    }

    std::filesystem::remove_all(temporary);
    std::filesystem::remove(model_path);

    // Second pass with a soma30 synthetic model and a real upstream demo
    // fullbody-constraint file: exercises the 30-joint FK/conditioning path
    // through the model API + CLI and checks the measured upstream condition
    // shape (docs/CONSTRAINT_INPUT_SPEC.md demo fixture manifest: T=135,
    // normalized mask_true=190 for 03_full_body_keyframes).
    const auto soma_stats = kimodo_test::default_synthetic_stats(364);
    auto soma_metadata = kimodo_test::metadata_defaults();
    soma_metadata.motion_dim = 369;
    soma_metadata.body_dim = 364;
    soma_metadata.skeleton = "soma30";
    const auto soma_model_path = kimodo_test::write_synthetic_motion_gguf(
        "kimodo-cli-constraint-test-soma.gguf", soma_metadata, &soma_stats);
    const auto soma_output = temporary / "condition-soma";
    std::string soma_command = quote(argv[1]);
    soma_command += " " + quote(soma_model_path) + " -";
    soma_command += " --constraints " + quote(argv[2]);
    soma_command += " --frames 135 --condition-out " + quote(soma_output);
    assert(std::system(soma_command.c_str()) == 0);
    const auto soma_observed = read_f32(soma_output / "observed.f32");
    const auto soma_mask = read_f32(soma_output / "mask.f32");
    assert(soma_observed.size() == 135 * 369);
    assert(soma_mask.size() == 135 * 369);
    std::size_t soma_mask_true = 0;
    for (const float value : soma_mask) soma_mask_true += value > 0.5f ? 1 : 0;
    assert(soma_mask_true == 190);
    std::ifstream soma_meta_input(soma_output / "meta.json", std::ios::binary);
    assert(soma_meta_input);
    const std::string soma_meta_raw{std::istreambuf_iterator<char>(soma_meta_input), {}};
    const auto soma_meta = nlohmann::json::parse(soma_meta_raw);
    assert(soma_meta["skeleton"].get<std::string>() == "somaskel30");
    assert(soma_meta["joints"].get<unsigned>() == 30);
    assert(soma_meta["motion_dim"].get<unsigned>() == 369);
    assert(soma_meta["frames"].get<unsigned>() == 135);
    auto soma_loaded = kimodo::model::load(soma_model_path.string());
    assert(soma_loaded);
    auto soma_direct = (*soma_loaded)->build_constraint_condition(
        read_text(argv[2]), 135, 1);
    assert(soma_direct);
    assert(soma_direct->observed.size() == soma_observed.size());
    for (std::size_t i = 0; i < soma_observed.size(); ++i)
        assert(soma_direct->observed[i] == soma_observed[i]);

    std::filesystem::remove_all(temporary);
    std::filesystem::remove(soma_model_path);
    std::printf("cli constraint tests passed\n");
    return 0;
}
