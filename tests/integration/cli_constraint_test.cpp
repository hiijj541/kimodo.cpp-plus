// CLI integration test for constraint-conditioned generation plumbing and the
// --condition-out parity dump.  Builds a synthetic motion GGUF (header-valid,
// with real normalization-statistics tensors), runs kmd-generate in
// condition-only mode and checks the emitted normalized observed/mask buffers
// against the public model API.  No release weights are needed.

#include "synthetic_model.hpp"

#include <kimodo/kimodo.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace {
std::string quote(const std::filesystem::path &path) { return "\"" + path.string() + "\""; }

// Minimal SHA-256 so the test independently verifies the hashes recorded in
// condition meta.json against the exact bytes on disk.
struct sha256_state {
    std::uint32_t h[8];
    std::uint64_t length = 0;
    unsigned char block[64];
    std::size_t used = 0;
};
constexpr std::uint32_t sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
std::uint32_t rotr32(std::uint32_t value, unsigned bits) {
    return (value >> bits) | (value << (32u - bits));
}
std::string sha256_hex(const std::vector<unsigned char> &bytes) {
    sha256_state state{};
    state.h[0] = 0x6a09e667u; state.h[1] = 0xbb67ae85u;
    state.h[2] = 0x3c6ef372u; state.h[3] = 0xa54ff53au;
    state.h[4] = 0x510e527fu; state.h[5] = 0x9b05688cu;
    state.h[6] = 0x1f83d9abu; state.h[7] = 0x5be0cd19u;
    const auto compress = [&](const unsigned char *block) {
        std::uint32_t w[64];
        for (unsigned i = 0; i < 16; ++i)
            w[i] = (std::uint32_t(block[i * 4]) << 24) |
                   (std::uint32_t(block[i * 4 + 1]) << 16) |
                   (std::uint32_t(block[i * 4 + 2]) << 8) | std::uint32_t(block[i * 4 + 3]);
        for (unsigned i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = state.h[0], b = state.h[1], c = state.h[2], d = state.h[3];
        std::uint32_t e = state.h[4], f = state.h[5], g = state.h[6], h = state.h[7];
        for (unsigned i = 0; i < 64; ++i) {
            const std::uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const std::uint32_t choose = (e & f) ^ (~e & g);
            const std::uint32_t temp1 = h + s1 + choose + sha256_k[i] + w[i];
            const std::uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = s0 + majority;
            h = g; g = f; f = e; e = d + temp1; d = c; c = b; b = a; a = temp1 + temp2;
        }
        state.h[0] += a; state.h[1] += b; state.h[2] += c; state.h[3] += d;
        state.h[4] += e; state.h[5] += f; state.h[6] += g; state.h[7] += h;
    };
    for (const unsigned char byte : bytes) {
        state.block[state.used++] = byte;
        if (state.used == 64) { compress(state.block); state.length += 512; state.used = 0; }
    }
    const std::uint64_t bits = state.length + state.used * 8;
    state.block[state.used++] = 0x80;
    if (state.used > 56) {
        while (state.used < 64) state.block[state.used++] = 0;
        compress(state.block);
        state.used = 0;
    }
    while (state.used < 56) state.block[state.used++] = 0;
    for (int i = 7; i >= 0; --i)
        state.block[state.used++] = static_cast<unsigned char>((bits >> (i * 8)) & 0xffu);
    compress(state.block);
    char buffer[65];
    for (unsigned i = 0; i < 8; ++i) std::snprintf(buffer + i * 8, 9, "%08x", state.h[i]);
    return std::string(buffer, 64);
}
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
void write_f32(const std::filesystem::path &path, const std::vector<float> &values) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    assert(output);
    output.write(reinterpret_cast<const char *>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
    assert(output);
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
    // P1-10: hashes in meta.json must match the exact bytes written, and the
    // atomic writer must not leave temporary files behind.
    assert(meta["observed_sha256"].get<std::string>() ==
           sha256_hex(read_bytes(output_path / "observed.f32")));
    assert(meta["mask_sha256"].get<std::string>() ==
           sha256_hex(read_bytes(output_path / "mask.f32")));
    {
        std::size_t entries = 0;
        for (const auto &entry : std::filesystem::directory_iterator(output_path)) {
            assert(entry.is_regular_file());
            const std::string name = entry.path().filename().string();
            assert(name == "observed.f32" || name == "mask.f32" || name == "meta.json");
            assert(name.size() < 4 || name.compare(name.size() - 4, 4, ".tmp") != 0);
            ++entries;
        }
        assert(entries == 3);
    }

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

    // Constraint conflict policy propagation through the CLI + condition-out:
    // default upstream last-wins vs deterministic priority, JSON-order
    // invariance and structured metadata diagnostics.
    {
        const auto model = kimodo::model::load(model_path.string());
        assert(model);
        const unsigned joints = (*model)->info().joints;
        nlohmann::json local = nlohmann::json::array();
        nlohmann::json row = nlohmann::json::array();
        for (unsigned joint = 0; joint < joints; ++joint) {
            row.push_back(nlohmann::json::array({0.0, 0.0, 0.0}));
        }
        local.push_back(row);
        nlohmann::json fullbody = nlohmann::json::array({{
            {"type", "fullbody"},
            {"frame_indices", nlohmann::json::array({0})},
            {"local_joints_rot", local},
            {"root_positions", nlohmann::json::array({nlohmann::json::array({0.1, 0.9, 0.2})})},
            {"smooth_root_2d", nlohmann::json::array({nlohmann::json::array({0.1, 0.2})})},
        }});
        fullbody[0]["local_joints_rot"][0][0] = nlohmann::json::array({0.0, 0.2, 0.0});
        nlohmann::json root2d = nlohmann::json::array({{
            {"type", "root2d"},
            {"frame_indices", nlohmann::json::array({0})},
            {"smooth_root_2d", nlohmann::json::array({nlohmann::json::array({0.6, 0.7})})},
        }});
        const auto conflict_forward = temporary / "conflict_forward.json";
        const auto conflict_reverse = temporary / "conflict_reverse.json";
        write_text(conflict_forward, nlohmann::json::array({fullbody[0], root2d[0]}).dump());
        write_text(conflict_reverse, nlohmann::json::array({root2d[0], fullbody[0]}).dump());

        auto run_condition = [&](const std::filesystem::path &constraints,
                                 const std::filesystem::path &output,
                                 const std::string &extra) -> bool {
            std::string flag_command = quote(argv[1]);
            flag_command += " " + quote(model_path) + " - --constraints " + quote(constraints.string());
            flag_command += " --frames 5 --condition-out " + quote(output.string()) + " " + extra;
            return std::system(flag_command.c_str()) == 0;
        };
        const auto priority_forward = temporary / "condition-priority-forward";
        const auto priority_reverse = temporary / "condition-priority-reverse";
        const auto upstream_forward = temporary / "condition-upstream-forward";
        assert(run_condition(conflict_forward, priority_forward,
                             "--constraint-conflict-policy priority"));
        assert(run_condition(conflict_reverse, priority_reverse,
                             "--constraint-conflict-policy=priority"));
        assert(run_condition(conflict_forward, upstream_forward,
                             "--constraint-conflict-policy upstream"));

        const auto priority_observed = read_f32(priority_forward / "observed.f32");
        const auto priority_mask = read_f32(priority_forward / "mask.f32");
        const auto reverse_observed = read_f32(priority_reverse / "observed.f32");
        const auto reverse_mask = read_f32(priority_reverse / "mask.f32");
        const auto upstream_observed = read_f32(upstream_forward / "observed.f32");
        const auto upstream_mask = read_f32(upstream_forward / "mask.f32");
        assert(priority_observed.size() == 5 * motion_dim);
        assert(priority_observed == reverse_observed);
        assert(priority_mask == reverse_mask);
        assert(priority_mask == upstream_mask);
        assert(priority_observed != upstream_observed);

        auto direct_priority = (*model)->build_constraint_condition(
            read_text(conflict_forward), 5, 1,
            kimodo::constraint_conflict_policy::deterministic_priority);
        assert(direct_priority);
        assert(direct_priority->observed == priority_observed);
        assert(direct_priority->mask == priority_mask);
        assert(direct_priority->conflict_policy ==
                   kimodo::constraint_conflict_policy::deterministic_priority);
        assert(direct_priority->warnings.empty());
        auto direct_upstream = (*model)->build_constraint_condition(
            read_text(conflict_forward), 5, 1,
            kimodo::constraint_conflict_policy::upstream_last_wins);
        assert(direct_upstream);
        assert(direct_upstream->observed == upstream_observed);
        assert(direct_upstream->mask == upstream_mask);
        assert(direct_upstream->conflict_policy ==
                   kimodo::constraint_conflict_policy::upstream_last_wins);
        assert(!direct_upstream->warnings.empty());

        const auto priority_meta =
            nlohmann::json::parse(read_text(priority_forward / "meta.json"));
        const auto upstream_meta =
            nlohmann::json::parse(read_text(upstream_forward / "meta.json"));
        assert(priority_meta["conflict_policy"].get<std::string>() == "deterministic_priority");
        assert(priority_meta["constraint_warnings"].is_array() &&
               priority_meta["constraint_warnings"].empty());
        assert(upstream_meta["conflict_policy"].get<std::string>() == "upstream_last_wins");
        assert(upstream_meta["constraint_warnings"].is_array() &&
               !upstream_meta["constraint_warnings"].empty());
        bool warnings_ok = true;
        for (const auto &warning : upstream_meta["constraint_warnings"]) {
            warnings_ok = warnings_ok &&
                          warning["code"].get<std::string>() == "overlapping_constraint_targets" &&
                          warning["message"].get<std::string>().find("last JSON entry") !=
                              std::string::npos &&
                          warning["message"].get<std::string>().find(
                              "--constraint-conflict-policy priority") != std::string::npos;
        }
        assert(warnings_ok);
        // Frame 0 smooth root: upstream last entry root2d (0.6, 0.7), priority
        // fullbody winner (0.1, 0.2); root y is fullbody (0.9) in both.  The
        // condition-out buffers are normalized with the model statistics.
        auto model_stats = (*model)->motion_statistics();
        assert(model_stats);
        const auto expected_normalized = [&](std::size_t dimension, float raw) {
            const float mean = dimension < 5 ? model_stats->global_root_mean[dimension]
                                             : model_stats->body_mean[dimension - 5];
            const float deviation = dimension < 5 ? model_stats->global_root_std[dimension]
                                                  : model_stats->body_std[dimension - 5];
            volatile float squared = deviation * deviation;
            return (raw - mean) / std::sqrt(static_cast<float>(squared) + 1e-5f);
        };
        const auto close = [](float left, float right) {
            return std::fabs(left - right) <= 1e-6f * (1.0f + std::fabs(right));
        };
        assert(close(upstream_observed[0], expected_normalized(0, 0.6f)) &&
               close(upstream_observed[2], expected_normalized(2, 0.7f)));
        assert(close(priority_observed[0], expected_normalized(0, 0.1f)) &&
               close(priority_observed[2], expected_normalized(2, 0.2f)) &&
               close(priority_observed[1], expected_normalized(1, 0.9f)));
    }

    // L-048/U-049: condition-only --stats-out writes even without generated
    // features and creates missing parent directories.
    {
        const auto nested_stats = temporary / "nested" / "dirs" / "statistics.json";
        std::string stats_command = quote(argv[1]);
        stats_command += " " + quote(model_path) + " - --constraints " + quote(constraints_path);
        stats_command += " --frames 5 --num-samples 2 --condition-out " +
                         quote((temporary / "condition-stats").string());
        stats_command += " --stats-out " + quote(nested_stats.string());
        assert(std::system(stats_command.c_str()) == 0);
        assert(std::filesystem::is_regular_file(nested_stats));
        const auto stats_json = nlohmann::json::parse(read_text(nested_stats));
        assert(stats_json["global_root"]["mean"].size() == 5);
        assert(stats_json["body"]["mean"].size() == motion_dim - 5);
    }
    // L-043: condition meta records effective per-sample heading angles, and
    // L-044: a whitespace-only inline prompt is treated like an empty prompt.
    {
        const auto headings_path = temporary / "headings.f32";
        write_f32(headings_path, {0.25f, -0.5f});
        const auto heading_condition = temporary / "condition-heading";
        std::string heading_command = quote(argv[1]);
        heading_command += " " + quote(model_path) + " - --constraints " + quote(constraints_path);
        heading_command += " --frames 5 --num-samples 2 --headings-file " +
                           quote(headings_path.string());
        heading_command += " --condition-out " + quote(heading_condition.string());
        assert(std::system(heading_command.c_str()) == 0);
        const auto heading_meta = nlohmann::json::parse(read_text(heading_condition / "meta.json"));
        assert(heading_meta["first_heading_angles"].size() == 2);
        assert(std::abs(heading_meta["first_heading_angles"][0].get<float>() - 0.25f) < 1e-6f);
        assert(std::abs(heading_meta["first_heading_angles"][1].get<float>() + 0.5f) < 1e-6f);
        assert(std::filesystem::exists(heading_condition / "observed.f32"));
    }
    {
        const auto blank_condition = temporary / "condition-blank-prompt";
        const std::string blank_out = quote((blank_condition / "meta.json").string());
        std::string blank_command = quote(argv[1]);
        blank_command += " " + quote(model_path) + " - --constraints " + quote(constraints_path);
        blank_command += " --frames 5 --num-samples 2 --text \"   \"";
        blank_command += " --condition-out " + quote(blank_condition.string());
        assert(std::system(blank_command.c_str()) == 0);
        assert(std::filesystem::is_regular_file(blank_condition / "observed.f32"));
        // Without --condition-out, a whitespace-only prompt is not a source.
        std::string missing_command = quote(argv[1]);
        missing_command += " " + quote(model_path) + " - --text \"   \" --frames 5";
        assert(std::system(missing_command.c_str()) != 0);
        (void)blank_out;
    }
    // M-14: --condition-out with only --headings-file must fail before load.
    {
        const auto headings_only_path = temporary / "headings-only.f32";
        write_f32(headings_only_path, {0.1f});
        std::string headings_only = quote(argv[1]);
        headings_only += " " + quote(model_path) + " - --headings-file " +
                         quote(headings_only_path.string()) + " --frames 5";
        headings_only += " --condition-out " + quote((temporary / "condition-headings-only").string());
        assert(std::system(headings_only.c_str()) != 0);
    }
    // L-049: a non-finite statistic is emitted as JSON null (never the
    // invalid token "nan.0"), keeping condition meta.json parseable.
    {
        auto nan_stats = stats;
        nan_stats.global_std[0] = std::numeric_limits<float>::quiet_NaN();
        const auto nan_model = kimodo_test::write_synthetic_motion_gguf(
            "kimodo-cli-constraint-test-nan.gguf", kimodo_test::metadata_defaults(), &nan_stats);
        const auto observed_file = temporary / "nan-observed.f32";
        const auto mask_file = temporary / "nan-mask.f32";
        const std::size_t values = 5u * 273u;
        write_f32(observed_file, std::vector<float>(values, 0.f));
        write_f32(mask_file, std::vector<float>(values, 0.f));
        const auto nan_out = temporary / "condition-nan";
        std::string nan_command = quote(argv[1]);
        nan_command += " " + quote(nan_model) + " - --observed " + quote(observed_file.string());
        nan_command += " --mask " + quote(mask_file.string()) + " --observed-normalized";
        nan_command += " --frames 5 --condition-out " + quote(nan_out.string());
        assert(std::system(nan_command.c_str()) == 0);
        const auto nan_meta = nlohmann::json::parse(read_text(nan_out / "meta.json"));
        assert(nan_meta["stats"]["global_root"]["std"][0].is_null());
        std::filesystem::remove(nan_model);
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
