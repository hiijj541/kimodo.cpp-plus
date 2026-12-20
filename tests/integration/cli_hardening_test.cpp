// CLI hardening regression tests (P1-10, P2 CLI items).
//
// Covers:
//   - early numeric/float option validation before any model/text load
//   - repeated --cfg-weight rejection and --frames 0 handling
//   - output path conflict checks (stats-out vs condition/features/inputs, etc.)
//   - condition-out atomic writes (failure leaves previous outputs intact and
//     cleans staged temp files; successful overwrite leaves no temp files)
//   - --server path confinement (default cwd root, KIMODO_SERVER_ALLOWED_ROOT,
//     traversal, symlink escape, prompt regular-file requirement)
//
// All model-dependent sections use the sparse synthetic motion GGUF helper;
// no real weights are required.

#include "synthetic_model.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace std::filesystem;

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

std::string quote(const path &value) { return quote(value.string()); }

std::string read_optional(const path &file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) return {};
    return std::string(std::istreambuf_iterator<char>(input), {});
}

std::vector<unsigned char> read_bytes(const path &file) {
    std::ifstream input(file, std::ios::binary);
    assert(input);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(input), {});
}

void write_bytes(const path &file, const std::vector<unsigned char> &bytes) {
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    assert(output);
    output.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    assert(output);
}

void write_text(const path &file, const std::string &text) {
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    assert(output);
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    assert(output);
}

std::string unique_suffix() {
    static const std::string suffix = [] {
        std::random_device device;
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto bits = (static_cast<unsigned long long>(device()) << 32) ^
                          static_cast<unsigned long long>(device());
        return std::to_string(stamp) + "-" + std::to_string(bits);
    }();
    return suffix;
}

path unique_directory(const char *prefix) {
    const auto base = temp_directory_path();
    for (unsigned attempt = 0; attempt < 64; ++attempt) {
        const auto candidate =
            base / (std::string(prefix) + "-" + unique_suffix() + "-" + std::to_string(attempt));
        std::error_code error;
        if (create_directories(candidate, error) && !error) return candidate;
    }
    throw std::runtime_error("cannot create unique test directory");
}

struct command_result {
    int status = 0;
    std::string output;
    std::string error;
};

command_result run_command(const std::string &command, const path &scratch, unsigned &counter) {
    const auto out_file = scratch / ("capture-out-" + std::to_string(counter) + ".txt");
    const auto err_file = scratch / ("capture-err-" + std::to_string(counter) + ".txt");
    ++counter;
    const std::string full = command + " > " + quote(out_file) + " 2> " + quote(err_file);
    const int status = std::system(full.c_str());
    return {status, read_optional(out_file), read_optional(err_file)};
}

command_result run_cli(const path &cli, const std::vector<std::string> &arguments,
                       const path &scratch, unsigned &counter) {
    std::string command = quote(cli);
    for (const auto &argument : arguments) {
        command += ' ';
        command += quote(argument);
    }
    return run_command(command, scratch, counter);
}

bool contains(const std::string &text, const char *needle) {
    return text.find(needle) != std::string::npos;
}

bool has_tmp_entry(const path &directory) {
    for (const auto &entry : directory_iterator(directory)) {
        const std::string name = entry.path().filename().string();
        if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) return true;
    }
    return false;
}

void test_early_validation(const path &cli, const path &scratch) {
    const std::string bogus_model = "/nonexistent/kimodo-cli-hardening-model.gguf";
    struct bad_case {
        std::vector<std::string> extra;
        const char *expected;
    };
    const std::vector<bad_case> cases = {
        {{"--frames", "0", "--text", "x"}, "frames must be in 1..10000"},
        {{"--num-frames", "0", "--text", "x"}, "num-frames must be in 1..10000"},
        {{"--num-frames", "5,0", "--text", "x"}, "num-frames must be in 1..10000"},
        {{"--text", "x"}, "--frames or --num-frames is required"},
        {{"--frames", "2", "--steps", "0", "--text", "x"}, "steps must be in 1..1000"},
        {{"--frames", "2", "--steps", "1001", "--text", "x"}, "steps"},
        {{"--frames", "2", "--num-samples", "0", "--text", "x"},
         "num-samples must be in 1..256"},
        {{"--frames", "2", "--num-samples", "257", "--text", "x"}, "num-samples"},
        {{"--frames", "2", "--num-transition-frames", "61", "--text", "x"},
         "num-transition-frames"},
        {{"--frames", "2", "--cfg-weight", "nan", "--text", "x"}, "must be finite"},
        {{"--frames", "2", "--cfg-weight", "inf", "--text", "x"}, "must be finite"},
        {{"--frames", "2", "--text-cfg", "nan", "--text", "x"}, "must be finite"},
        {{"--frames", "2", "--constraint-cfg", "-inf", "--text", "x"}, "must be finite"},
        {{"--frames", "2", "--first-heading-angle", "nan", "--text", "x"}, "must be finite"},
        {{"--frames", "2", "--cfg-weight", "2", "--cfg-weight", "3", "--text", "x"},
         "--cfg-weight may only be specified once"},
        {{"--frames", "2", "--cfg-weight", "", "--cfg-weight", "2", "--text", "x"},
         "--cfg-weight may only be specified once"},
        {{"--text", "a", "--text", "b", "--multi-prompt", "--num-frames", "6000,6000"},
         "total sequence frames must be in 1..10000"},
        {{"--text", "a", "--text", "b", "--num-frames", "1,5"},
         "each --num-frames segment length must be in 2..10000"},
        {{"--text", "a", "--text", "b", "--num-frames", "5,5",
          "--num-transition-frames", "0"},
         "--num-transition-frames must be in 1..60 for multi-segment runs"},
        {{"--frames", "5", "--num-frames", "5,6", "--constraints", "missing.json",
          "--text", "x"},
         "--constraints requires one shared frame count per batch"},
    };
    unsigned counter = 0;
    for (const auto &test : cases) {
        std::vector<std::string> arguments{bogus_model, "-"};
        arguments.insert(arguments.end(), test.extra.begin(), test.extra.end());
        const auto result = run_cli(cli, arguments, scratch, counter);
        assert(result.status != 0);
        assert(contains(result.error, test.expected));
        // Validation must happen before any attempt to open the motion model.
        assert(!contains(result.error, bogus_model.c_str()));
    }
    {
        std::string many_frames;
        for (unsigned index = 0; index < 257; ++index) {
            if (index) many_frames += ',';
            many_frames += '5';
        }
        const auto result = run_cli(
            cli, {bogus_model, "-", "--num-frames", many_frames, "--text", "x"}, scratch,
            counter);
        assert(result.status != 0);
        assert(contains(result.error, "num_samples must be in 1..256"));
        assert(!contains(result.error, bogus_model.c_str()));
    }
}

void test_path_conflicts(const path &cli, const path &scratch) {
    const std::string bogus_model = "ignored.gguf";
    struct conflict_case {
        std::vector<std::string> extra;
        const char *expected;
    };
    const auto condition = (scratch / "conflict-condition").string();
    const auto condition2 = (scratch / "conflict-condition2").string();
    const auto condition3 = (scratch / "conflict-condition3").string();
    const auto condition4 = (scratch / "conflict-condition4").string();
    const auto condition5 = (scratch / "conflict-condition5").string();
    const auto features = (scratch / "conflict-features").string();
    const auto features2 = (scratch / "conflict-features2").string();
    const auto features3 = (scratch / "conflict-features3").string();
    const auto features4 = (scratch / "conflict-features4").string();
    const auto out_dir = (scratch / "conflict-out").string();
    const std::vector<conflict_case> cases = {
        {{"--frames", "2", "--constraints", "missing.json", "--condition-out", condition,
          "--stats-out", condition + "/meta.json", "--text", "x"},
         "--stats-out"},
        {{"--frames", "2", "--constraints", "missing.json", "--condition-out", condition2,
          "--stats-out", condition2 + "/./meta.json", "--text", "x"},
         "--condition-out"},
        {{"--frames", "2", "--constraints", "missing.json", "--condition-out", condition3,
          "--stats-out", condition3 + "/observed.f32", "--text", "x"},
         "--stats-out"},
        {{"--frames", "2", "--constraints", "missing.json", "--condition-out", condition4,
          "--stats-out", condition4 + "/mask.f32", "--text", "x"},
         "--stats-out"},
        {{"--frames", "2", "--constraints", "missing.json", "--features-out", features,
          "--condition-out", features, "--text", "x"},
         "must not overlap"},
        {{"--frames", "2", "--constraints", "missing.json", "--features-out", features2,
          "--condition-out", features2 + "/cond", "--text", "x"},
         "must not overlap"},
        {{"--frames", "2", "--features-out", features3, "--stats-out",
          features3 + "/features_00.f32", "--text", "x"},
         "--features-out"},
        {{"--frames", "2", "--out", out_dir, "--stats-out", out_dir + "/root_positions.f32",
          "--text", "x"},
         "--out"},
        {{"--frames", "2", "--out", out_dir, "--stats-out", out_dir + "/stats.json",
          "--text", "x"},
         "--out"},
        {{"--frames", "2", "--stats-out", bogus_model, "--text", "x"},
         "overwrite input motion model"},
        {{"--frames", "2", "--constraints", "constraints.json", "--stats-out",
          "constraints.json", "--text", "x"},
         "overwrite input --constraints"},
        {{"--frames", "2", "--observed", "observed.f32", "--mask", "mask.f32",
          "--observed-normalized", "--stats-out", "observed.f32", "--text", "x"},
         "overwrite input --observed"},
        {{"--frames", "2", "--features-out", features4, "--constraints",
          features4 + "/meta.json", "--text", "x"},
         "matches a file managed by --features-out"},
        {{"--frames", "2", "--condition-out", condition5, "--constraints",
          condition5 + "/observed.f32", "--text", "x"},
         "matches a file managed by --condition-out"},
        {{"--frames", "2", "--condition-out", bogus_model, "--constraints", "missing.json",
          "--text", "x"},
         "conflicts with input motion model"},
        {{"--frames", "2", "--stats-out", "stats.json", "--constraints", "stats.json.tmp",
          "--text", "x"},
         "temporary file would overwrite input --constraints"},
    };
    unsigned counter = 0;
    for (const auto &test : cases) {
        std::vector<std::string> arguments{bogus_model, "-"};
        arguments.insert(arguments.end(), test.extra.begin(), test.extra.end());
        const auto result = run_cli(cli, arguments, scratch, counter);
        assert(result.status != 0);
        assert(contains(result.error, "output path conflict"));
        assert(contains(result.error, test.expected));
        assert(!contains(result.error, "cannot read ignored.gguf"));
    }
    for (const auto &directory :
         {condition, condition2, condition3, condition4, condition5, features, features2,
          features3, features4, out_dir})
        assert(!exists(directory));

    // Existing directories at output file/directory targets are rejected early.
    {
        const auto condition_dir = scratch / "conflict-target-dir";
        create_directories(condition_dir / "meta.json");
        const auto result = run_cli(
            cli,
            {bogus_model, "-", "--frames", "2", "--constraints", "missing.json",
             "--condition-out", condition_dir.string(), "--text", "x"},
            scratch, counter);
        assert(result.status != 0);
        assert(contains(result.error, "output path conflict"));
        assert(contains(result.error, "is a directory"));
    }
    {
        const auto stats_dir = scratch / "conflict-stats-dir";
        create_directories(stats_dir);
        const auto result = run_cli(
            cli,
            {bogus_model, "-", "--frames", "2", "--stats-out", stats_dir.string(), "--text", "x"},
            scratch, counter);
        assert(result.status != 0);
        assert(contains(result.error, "output path conflict"));
        assert(contains(result.error, "is a directory"));
    }
    {
        const auto output_file = scratch / "conflict-output-is-file";
        write_bytes(output_file, {1, 2, 3});
        const auto result = run_cli(
            cli,
            {bogus_model, "-", "--frames", "2", "--constraints", "missing.json",
             "--condition-out", output_file.string(), "--text", "x"},
            scratch, counter);
        assert(result.status != 0);
        assert(contains(result.error, "output path conflict"));
        assert(contains(result.error, "exists and is not a directory"));
        assert(read_bytes(output_file) == std::vector<unsigned char>({1, 2, 3}));
    }
}

void test_condition_atomic(const path &cli, const path &scratch,
                           const path &synthetic_model) {
    const auto constraints = scratch / "atomic-constraints.json";
    const auto constraints2 = scratch / "atomic-constraints2.json";
    write_text(constraints,
               "[{\"type\": \"root2d\", \"frame_indices\": [0, 2], "
               "\"smooth_root_2d\": [[0.0, 0.0], [1.0, 2.0]]}]");
    write_text(constraints2,
               "[{\"type\": \"root2d\", \"frame_indices\": [0, 2], "
               "\"smooth_root_2d\": [[3.0, -1.0], [-2.0, 4.0]]}]");
    const auto output_dir = scratch / "atomic-condition";
    const auto stats_file = scratch / "atomic-stats.json";
    unsigned counter = 0;

    auto run_condition = [&](const path &constraints_path) {
        return run_cli(
            cli,
            {synthetic_model.string(), "-", "--constraints", constraints_path.string(),
             "--frames", "5", "--num-samples", "2", "--condition-out", output_dir.string(),
             "--stats-out", stats_file.string()},
            scratch, counter);
    };

    const auto first = run_condition(constraints);
    assert(first.status == 0);
    assert(is_regular_file(output_dir / "observed.f32"));
    assert(is_regular_file(output_dir / "mask.f32"));
    assert(is_regular_file(output_dir / "meta.json"));
    assert(is_regular_file(stats_file));
    assert(!has_tmp_entry(output_dir));
    const auto old_observed = read_bytes(output_dir / "observed.f32");
    const auto old_mask = read_bytes(output_dir / "mask.f32");
    const auto old_meta = read_bytes(output_dir / "meta.json");
    assert(!old_observed.empty() && !old_mask.empty() && !old_meta.empty());

    const auto second = run_condition(constraints2);
    assert(second.status == 0);
    assert(!has_tmp_entry(output_dir));
    const auto new_observed = read_bytes(output_dir / "observed.f32");
    const auto new_mask = read_bytes(output_dir / "mask.f32");
    assert(new_observed != old_observed);
    assert(new_observed.size() == old_observed.size());
    std::size_t entries = 0;
    for (const auto &entry : directory_iterator(output_dir)) {
        assert(entry.is_regular_file());
        const std::string name = entry.path().filename().string();
        assert(name == "observed.f32" || name == "mask.f32" || name == "meta.json");
        ++entries;
    }
    assert(entries == 3);

    // Simulate a mid-staging failure: the meta temp path is a directory, so
    // observed/mask temps have already been written when the meta temp fails.
    // The old outputs must remain byte-identical and staged temps be removed.
    const auto failure_dir = scratch / "atomic-condition-failure";
    create_directories(failure_dir);
    const std::vector<unsigned char> sentinel_observed{7, 8, 9, 10};
    const std::vector<unsigned char> sentinel_mask{11, 12};
    const std::vector<unsigned char> sentinel_meta{'o', 'l', 'd'};
    write_bytes(failure_dir / "observed.f32", sentinel_observed);
    write_bytes(failure_dir / "mask.f32", sentinel_mask);
    write_bytes(failure_dir / "meta.json", sentinel_meta);
    create_directories(failure_dir / "meta.json.tmp");
    const auto failed = run_cli(
        cli,
        {synthetic_model.string(), "-", "--constraints", constraints.string(), "--frames", "5",
         "--num-samples", "2", "--condition-out", failure_dir.string()},
        scratch, counter);
    assert(failed.status != 0);
    assert(read_bytes(failure_dir / "observed.f32") == sentinel_observed);
    assert(read_bytes(failure_dir / "mask.f32") == sentinel_mask);
    assert(read_bytes(failure_dir / "meta.json") == sentinel_meta);
    assert(!exists(failure_dir / "observed.f32.tmp"));
    assert(!exists(failure_dir / "mask.f32.tmp"));
    assert(is_directory(failure_dir / "meta.json.tmp"));
}

void test_feature_outputs_atomic(const path &cli, const path &scratch,
                                 const path &synthetic_model) {
    const auto embedding = scratch / "features-embedding.f32";
    {
        std::vector<float> values(4096);
        for (std::size_t index = 0; index < values.size(); ++index)
            values[index] = 0.001f * static_cast<float>(index % 97) - 0.05f;
        std::ofstream output(embedding, std::ios::binary | std::ios::trunc);
        assert(output);
        output.write(reinterpret_cast<const char *>(values.data()),
                     static_cast<std::streamsize>(values.size() * sizeof(float)));
        assert(output);
    }
    unsigned counter = 0;
    const auto run_features = [&](const path &features_dir, const path &decoded_dir) {
        return run_cli(
            cli,
            {synthetic_model.string(), "-", "--embedding", embedding.string(), "--frames", "2",
             "--steps", "1", "--seed", "7", "--features-out", features_dir.string(), "--out",
             decoded_dir.string()},
            scratch, counter);
    };
    const auto features_dir = scratch / "features-atomic";
    const auto decoded_dir = scratch / "features-atomic-decoded";
    auto result = run_features(features_dir, decoded_dir);
    assert(result.status == 0);
    assert(is_regular_file(features_dir / "features.f32"));
    assert(is_regular_file(features_dir / "meta.json"));
    assert(is_regular_file(decoded_dir / "root_positions.f32"));
    assert(is_regular_file(decoded_dir / "local_rotations_xyzw.f32"));
    const auto first_features = read_bytes(features_dir / "features.f32");
    const auto first_meta = read_bytes(features_dir / "meta.json");
    const auto first_roots = read_bytes(decoded_dir / "root_positions.f32");

    // Stale contract outputs are removed only after the new outputs commit;
    // unrelated files are preserved.
    write_bytes(features_dir / "features_99.f32", {1, 2, 3, 4});
    write_bytes(features_dir / "meta_99.json", {'s', 't', 'a', 'l', 'e'});
    write_bytes(features_dir / "notes.txt", {'k', 'e', 'e', 'p'});
    write_bytes(decoded_dir / "root_positions_99.f32", {1, 2});
    write_bytes(decoded_dir / "local_rotations_xyzw_99.f32", {3, 4});
    write_bytes(decoded_dir / "keep.bin", {5});
    result = run_features(features_dir, decoded_dir);
    assert(result.status == 0);
    assert(!exists(features_dir / "features_99.f32"));
    assert(!exists(features_dir / "meta_99.json"));
    assert(exists(features_dir / "notes.txt"));
    assert(!exists(decoded_dir / "root_positions_99.f32"));
    assert(!exists(decoded_dir / "local_rotations_xyzw_99.f32"));
    assert(exists(decoded_dir / "keep.bin"));
    assert(!has_tmp_entry(features_dir));
    assert(!has_tmp_entry(decoded_dir));
    assert(read_bytes(features_dir / "features.f32") == first_features);
    assert(read_bytes(features_dir / "meta.json") == first_meta);
    assert(read_bytes(decoded_dir / "root_positions.f32") == first_roots);

    // Force a failure after the feature temp file was staged (the meta temp
    // path is a directory).  Previous feature/meta/stale/decoded files must
    // stay byte-identical and the staged feature temp must be cleaned up.
    const auto fail_features = scratch / "features-failure";
    const auto fail_decoded = scratch / "features-failure-decoded";
    create_directories(fail_features);
    create_directories(fail_decoded);
    const std::vector<unsigned char> sentinel_features{9, 9, 9};
    const std::vector<unsigned char> sentinel_meta{'o', 'l', 'd'};
    const std::vector<unsigned char> sentinel_stale{8, 8};
    const std::vector<unsigned char> sentinel_roots{7, 7};
    const std::vector<unsigned char> sentinel_rotations{6, 6};
    write_bytes(fail_features / "features.f32", sentinel_features);
    write_bytes(fail_features / "meta.json", sentinel_meta);
    write_bytes(fail_features / "features_77.f32", sentinel_stale);
    write_bytes(fail_decoded / "root_positions.f32", sentinel_roots);
    write_bytes(fail_decoded / "local_rotations_xyzw.f32", sentinel_rotations);
    create_directories(fail_features / "meta.json.tmp");
    result = run_features(fail_features, fail_decoded);
    assert(result.status != 0);
    assert(read_bytes(fail_features / "features.f32") == sentinel_features);
    assert(read_bytes(fail_features / "meta.json") == sentinel_meta);
    assert(read_bytes(fail_features / "features_77.f32") == sentinel_stale);
    assert(read_bytes(fail_decoded / "root_positions.f32") == sentinel_roots);
    assert(read_bytes(fail_decoded / "local_rotations_xyzw.f32") == sentinel_rotations);
    assert(!exists(fail_features / "features.f32.tmp"));
    assert(is_directory(fail_features / "meta.json.tmp"));
}

struct server_result {
    int status = 0;
    std::string response;
    std::string error;
};

server_result run_server_request(const path &cli, const path &model, const path &cwd,
                                 const std::optional<path> &allowed_root,
                                 const std::string &request, const path &scratch,
                                 unsigned &counter) {
    const auto request_file = scratch / ("server-request-" + std::to_string(counter) + ".txt");
    const auto out_file = scratch / ("server-out-" + std::to_string(counter) + ".txt");
    const auto err_file = scratch / ("server-err-" + std::to_string(counter) + ".txt");
    ++counter;
    write_text(request_file, request + "\n");
    std::string command = "cd " + quote(cwd) + " && ";
    if (allowed_root)
        command += "KIMODO_SERVER_ALLOWED_ROOT=" + quote(*allowed_root) + " ";
    else
        command += "KIMODO_SERVER_ALLOWED_ROOT=\"\" ";
    command += quote(cli) + " --server " + quote(model) + " - < " + quote(request_file) +
               " > " + quote(out_file) + " 2> " + quote(err_file);
    const int status = std::system(command.c_str());
    return {status, read_optional(out_file), read_optional(err_file)};
}

std::string first_line(const std::string &text) {
    const auto newline = text.find('\n');
    return newline == std::string::npos ? text : text.substr(0, newline);
}

std::string make_request(unsigned transition, unsigned steps, const std::string &output_dir,
                         const std::vector<std::pair<unsigned, std::string>> &segments) {
    std::string line = std::to_string(transition) + "\t" + std::to_string(steps) +
                       "\t42\t" + output_dir;
    for (const auto &segment : segments)
        line += "\t" + std::to_string(segment.first) + "\t" + segment.second;
    return line;
}

void test_server_paths(const path &cli, const path &model, const path &scratch) {
    const auto root = scratch / "server-root";
    const auto outside = scratch / "server-outside";
    create_directories(root / "subdir");
    create_directories(outside);
    write_text(root / "prompt.txt", "walk forward");
    write_text(outside / "prompt.txt", "escape");
    std::error_code link_error;
    create_directory_symlink(outside, root / "escape_dir", link_error);
    const bool symlink_ok = !link_error;
    unsigned counter = 0;

    const auto request_and_check = [&](const path &cwd, const std::optional<path> &env_root,
                                       const std::string &request, const char *expected) {
        const auto result = run_server_request(cli, model, cwd, env_root, request, scratch,
                                               counter);
        assert(result.status == 0);
        const std::string response = first_line(result.response);
        assert(contains(response, "ERR\t"));
        assert(contains(response, expected));
        return result;
    };

    const auto prompt = (root / "prompt.txt").string();
    const auto outside_prompt = (outside / "prompt.txt").string();
    const auto outside_gen = (outside / "gen").string();
    const auto inside_gen = (root / "gen").string();

    // Default allowed root = server working directory.
    request_and_check(root, std::nullopt,
                      make_request(5, 2, outside_gen, {{5, prompt}}),
                      "outside the allowed server root");
    assert(!exists(outside / "gen"));
    request_and_check(root, std::nullopt,
                      make_request(5, 2, "../server-outside/gen_rel", {{5, prompt}}),
                      "path traversal is not allowed");
    assert(!exists(outside / "gen_rel"));
    request_and_check(root, std::nullopt,
                      make_request(5, 2, inside_gen, {{5, outside_prompt}}),
                      "outside the allowed server root");
    assert(!exists(inside_gen));
    if (symlink_ok) {
        request_and_check(root, std::nullopt,
                          make_request(5, 2, (root / "escape_dir" / "gen_symlink").string(),
                                       {{5, prompt}}),
                          "outside the allowed server root");
        assert(!exists(outside / "gen_symlink"));
    }
    {
        // The allowed root itself is a valid output directory (it is inside
        // the policy boundary); generation fails only for lack of a text
        // bundle and leaves the directory untouched.
        const auto result = run_server_request(
            cli, model, root, std::nullopt,
            make_request(5, 2, root.string(), {{5, prompt}}), scratch, counter);
        assert(result.status == 0);
        const std::string response = first_line(result.response);
        assert(contains(response, "ERR\t"));
        assert(contains(response, "without a native text bundle"));
        assert(!exists(root / "root_positions.f32"));
    }
    request_and_check(root, std::nullopt,
                      make_request(5, 2, (root / "gen_prompt_dir").string(),
                                   {{5, (root / "subdir").string()}}),
                      "not a regular file");
    assert(!exists(root / "gen_prompt_dir"));
    request_and_check(root, std::nullopt,
                      make_request(5, 2, (root / "gen_prompt_traversal").string(),
                                   {{5, "../server-outside/prompt.txt"}}),
                      "path traversal is not allowed");
    assert(!exists(root / "gen_prompt_traversal"));
    request_and_check(root, std::nullopt,
                      make_request(5, 0, outside_gen, {{5, prompt}}),
                      "steps must be in 1..1000");
    assert(!exists(outside / "gen"));

    // Allowed paths pass the policy, reach prompt loading and model
    // generation (which fails here because the server was started without a
    // text bundle); the output directory must not be created on failure.
    {
        const auto allowed_gen = root / "allowed_out";
        const auto result = run_server_request(
            cli, model, root, std::nullopt,
            make_request(5, 2, allowed_gen.string(), {{5, prompt}}), scratch, counter);
        assert(result.status == 0);
        const std::string response = first_line(result.response);
        assert(contains(response, "ERR\t"));
        assert(contains(response, "without a native text bundle"));
        assert(!contains(response, "allowed server root"));
        assert(!exists(allowed_gen));
    }

    // KIMODO_SERVER_ALLOWED_ROOT overrides the server working directory.
    {
        const auto env_gen = root / "env_allowed_out";
        const auto result = run_server_request(
            cli, model, scratch, root,
            make_request(5, 2, env_gen.string(), {{5, prompt}}), scratch, counter);
        assert(result.status == 0);
        const std::string response = first_line(result.response);
        assert(contains(response, "ERR\t"));
        assert(contains(response, "without a native text bundle"));
        assert(!contains(response, "allowed server root"));
        assert(!exists(env_gen));
    }
    request_and_check(scratch, root, make_request(5, 2, outside_gen, {{5, prompt}}),
                      "outside the allowed server root");
    assert(!exists(outside / "gen"));
}

} // namespace

int main(int argc, char **argv) try {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s KMD_GENERATE_BINARY\n", argv[0]);
        return 2;
    }
    const path cli = weakly_canonical(path(argv[1]));
    const auto scratch = unique_directory("kimodo-cli-hardening");
    const auto stats = kimodo_test::default_synthetic_stats();
    const auto model_name = "kimodo-cli-hardening-" + unique_suffix() + ".gguf";
    const path synthetic_model = kimodo_test::write_synthetic_motion_gguf(
        model_name.c_str(), kimodo_test::metadata_defaults(), &stats);

    test_early_validation(cli, scratch);
    test_path_conflicts(cli, scratch);
    test_condition_atomic(cli, scratch, synthetic_model);
    test_feature_outputs_atomic(cli, scratch, synthetic_model);
    test_server_paths(cli, synthetic_model, scratch);

    remove(synthetic_model);
    remove_all(scratch);
    std::printf("cli hardening tests passed\n");
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "cli hardening test failed: %s\n", error.what());
    return 1;
}
