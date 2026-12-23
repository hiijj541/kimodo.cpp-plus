// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-License-Identifier: Apache-2.0
//
// Integration test for the kmd-constraint-dump CLI (pure C++, no GGML).
//
// argv[1] = golden data dir (tests/constraint/data/conditioning)
// argv[2] = path of the kmd-constraint-dump executable (CMake generator expr)
//
// It runs the real CLI against every fixture case and compares the files it
// writes with the upstream goldens (observed raw/normalized, mask, FK dump),
// validates the meta.json contract (dims, mask counts, sha256), and checks the
// CLI error paths and batch mode.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <sys/wait.h>
#include <unistd.h>

#include "conditioning.hpp"
#include "constraint_dump_util.hpp"
#include "golden_io.hpp"
#include "skeleton_data.hpp"

namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;
using kimodo::test::golden_dir;
using kimodo::test::max_abs_diff;
using kimodo::test::test_reporter;

constexpr float kObservedTolerance = 1e-5F;
constexpr float kFkTolerance = 1e-5F;

std::string shell_quote(const std::string& text) {
    std::string quoted = "'";
    for (const char character : text) {
        if (character == '\'') {
            quoted += "'\\''";
        } else {
            quoted += character;
        }
    }
    quoted += "'";
    return quoted;
}

int run_command(const std::string& command) {
    const int status = std::system(command.c_str());
    if (status == -1) {
        return -1;
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    return -1;
}

json read_json(const fs::path& path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("cannot open JSON file: " + path.string());
    }
    json document;
    stream >> document;
    return document;
}

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream << text;
}

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(stream), {});
}

class temp_tree {
  public:
    temp_tree() : root_(fs::temp_directory_path() / ("kimodo-constraint-dump-test-" + std::to_string(::getpid()))) {
        fs::remove_all(root_);
        fs::create_directories(root_);
    }
    ~temp_tree() {
        std::error_code code;
        fs::remove_all(root_, code);
    }
    temp_tree(const temp_tree&) = delete;
    temp_tree& operator=(const temp_tree&) = delete;
    [[nodiscard]] const fs::path& root() const noexcept { return root_; }

  private:
    fs::path root_;
};

std::string stats_json_for_case(const json& meta) {
    const std::vector<float> mean = meta["stats"]["mean"].get<std::vector<float>>();
    const std::vector<float> std_deviation = meta["stats"]["std"].get<std::vector<float>>();
    json stats;
    stats["global_root"]["mean"] = std::vector<float>(mean.begin(), mean.begin() + 5);
    stats["global_root"]["std"] = std::vector<float>(std_deviation.begin(), std_deviation.begin() + 5);
    stats["body"]["mean"] = std::vector<float>(mean.begin() + 5, mean.end());
    stats["body"]["std"] = std::vector<float>(std_deviation.begin() + 5, std_deviation.end());
    return stats.dump();
}

struct dump_run {
    int exit_code = -1;
    fs::path output_dir;
};

void check_fk_dump(test_reporter& reporter, const fs::path& case_dir, const fs::path& output_dir,
                   const std::string& label) {
    const golden_dir goldens(case_dir / "fk");
    const golden_dir actual(output_dir / "fk");
    const json golden_meta = read_json(case_dir / "fk" / "meta.json");
    const json actual_meta = read_json(output_dir / "fk" / "meta.json");
    const json& expected_entries = golden_meta["constraints"];
    const json& actual_entries = actual_meta["constraints"];
    if (expected_entries.size() != actual_entries.size()) {
        reporter.check(false, label + ": fk/meta.json constraint count");
        return;
    }
    bool all_ok = true;
    float worst = 0.0F;
    for (std::size_t index = 0; index < expected_entries.size(); ++index) {
        const json& expected = expected_entries[index];
        const json& got = actual_entries[index];
        if (expected["type"].get<std::string>() != got["type"].get<std::string>()) {
            all_ok = false;
            continue;
        }
        std::vector<std::string> expected_files;
        for (const json& file : expected["files"]) {
            expected_files.push_back(file.get<std::string>());
        }
        const std::string directory = got["dir"].get<std::string>();
        for (const std::string& file : expected_files) {
            if (file == "frame_indices.i32") {
                const std::vector<int> expected_values = goldens.i32_all(directory + "/" + file);
                const std::vector<int> actual_values = actual.i32_all(directory + "/" + file);
                if (expected_values != actual_values) {
                    all_ok = false;
                }
                continue;
            }
            try {
                const std::vector<float> expected_values = goldens.f32_all(directory + "/" + file);
                const std::vector<float> actual_values = actual.f32_all(directory + "/" + file);
                if (expected_values.size() != actual_values.size()) {
                    all_ok = false;
                    continue;
                }
                const kimodo::test::float_diff difference = max_abs_diff(actual_values, expected_values);
                if (difference.non_finite != 0) {
                    all_ok = false;
                }
                worst = std::max(worst, difference.max_abs);
            } catch (const std::exception&) {
                all_ok = false;
            }
        }
    }
    reporter.check(all_ok && worst <= kFkTolerance,
                   label + ": CLI --fk-dump matches the upstream FK goldens (max_abs=" + std::to_string(worst) + ")");
}

void test_argument_errors(const std::string& cli, test_reporter& reporter, const temp_tree& temp) {
    const fs::path constraints = temp.root() / "empty.json";
    write_text(constraints, "[]");
    reporter.check(run_command(shell_quote(cli) + " --help > /dev/null 2>&1") == 0, "CLI: --help exits 0");
    reporter.check(run_command(shell_quote(cli) + " > /dev/null 2>&1") != 0,
                   "CLI: no arguments is a usage error");
    reporter.check(run_command(shell_quote(cli) + " --skeleton nope --constraints " + shell_quote(constraints.string()) +
                               " --frames 2 --out " + shell_quote((temp.root() / "x").string()) + " > /dev/null 2>&1") !=
                       0,
                   "CLI: unknown skeleton is an error");
    reporter.check(run_command(shell_quote(cli) + " --skeleton soma30 --constraints " + shell_quote(constraints.string()) +
                               " --frames 2 --out /tmp --bogus-option > /dev/null 2>&1") != 0,
                   "CLI: unknown option is an error");
    reporter.check(run_command(shell_quote(cli) + " --skeleton soma30 --constraints " +
                               shell_quote((temp.root() / "missing.json").string()) + " --frames 2 --out " +
                               shell_quote((temp.root() / "x").string()) + " > /dev/null 2>&1") != 0,
                   "CLI: missing constraints file is an error");
    // A frame index beyond --frames must fail.
    const fs::path out_of_range = temp.root() / "out_of_range.json";
    write_text(out_of_range,
               R"json([{"type": "root2d", "frame_indices": [7], "smooth_root_2d": [[0.0, 0.0]]}])json");
    reporter.check(run_command(shell_quote(cli) + " --skeleton soma30 --constraints " +
                               shell_quote(out_of_range.string()) + " --frames 2 --out " +
                               shell_quote((temp.root() / "x").string()) + " > /dev/null 2>&1") != 0,
                   "CLI: frame index >= T is an error");
    // Stats schema violations are errors.
    const fs::path bad_stats = temp.root() / "bad_stats.json";
    write_text(bad_stats, R"json({"global_root": {"mean": [0.0], "std": [1.0]}, "body": {"mean": [], "std": []}})json");
    reporter.check(run_command(shell_quote(cli) + " --skeleton soma30 --constraints " +
                               shell_quote(constraints.string()) + " --frames 2 --stats " +
                               shell_quote(bad_stats.string()) + " --out " +
                               shell_quote((temp.root() / "x").string()) + " > /dev/null 2>&1") != 0,
                   "CLI: stats.json size mismatch is an error");
}

void test_frame_index_conversion(test_reporter& reporter) {
    const std::vector<std::int64_t> valid{0, 5, std::numeric_limits<std::int32_t>::max()};
    const std::expected<std::vector<std::int32_t>, std::string> converted =
        kimodo::constraint_dump::frame_indices_to_i32(valid);
    reporter.check(converted.has_value() && converted->size() == 3 && (*converted)[0] == 0 &&
                       (*converted)[1] == 5 && (*converted)[2] == std::numeric_limits<std::int32_t>::max(),
                   "fk dump: frame indices in int32 range convert cleanly");
    const std::vector<std::int64_t> too_big{static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) + 1};
    const std::expected<std::vector<std::int32_t>, std::string> overflow =
        kimodo::constraint_dump::frame_indices_to_i32(too_big);
    reporter.check(!overflow.has_value() && overflow.error().find("out of range") != std::string::npos,
                   "fk dump: frame index beyond int32 is rejected (no silent truncation)");
    const std::vector<std::int64_t> negative{-1};
    reporter.check(!kimodo::constraint_dump::frame_indices_to_i32(negative).has_value(),
                   "fk dump: negative frame index is rejected");
    reporter.check(kimodo::constraint_dump::frame_indices_to_i32(std::span<const std::int64_t>{}).has_value(),
                   "fk dump: empty frame index list converts cleanly");
}

// M1/M3: malformed documents (numeric overflow, hostile nesting) must produce a
// normal exit code 1, never an uncaught exception or a crash (a crash would be
// a signal and run_command would report -1).
void test_hardening_errors(const std::string& cli, test_reporter& reporter, const temp_tree& temp) {
    const fs::path out_dir = temp.root() / "hardening_out";
    auto run_with_inputs = [&](const fs::path& constraints, const std::string& extra) {
        return run_command(shell_quote(cli) + " --skeleton soma30 --constraints " +
                           shell_quote(constraints.string()) + " --frames 3 --out " + shell_quote(out_dir.string()) +
                           " --stats-recipe canonical " + extra + " > /dev/null 2>&1");
    };
    const std::size_t joints = kimodo::detail::find_skeleton_data("somaskel30")->joints();
    json local = json::array();
    json row = json::array();
    for (std::size_t joint = 0; joint < joints; ++joint) {
        row.push_back(json::array({0.0, 0.0, 0.0}));
    }
    local.push_back(row);
    const std::string valid_constraints = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({0})},
        {"local_joints_rot", local},
        {"root_positions", json::array({json::array({0.0, 0.9, 0.0})})},
    }}).dump();

    // Numeric overflow in a constraints value (json::out_of_range).
    const fs::path overflow_constraints = temp.root() / "overflow_constraints.json";
    write_text(overflow_constraints,
               R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":[[1e400,0.0]]}])json");
    reporter.check(run_with_inputs(overflow_constraints, "") == 1,
                   "hardening: CLI numeric overflow in constraints exits 1 (no crash)");

    // Hostile nesting in a constraints numeric field (stack-overflow guard).
    std::string deep_constraints = R"json([{"type":"root2d","frame_indices":[0],"smooth_root_2d":)json";
    for (int depth = 0; depth < 100000; ++depth) {
        deep_constraints += '[';
    }
    deep_constraints += "0.0";
    for (int depth = 0; depth < 100000; ++depth) {
        deep_constraints += ']';
    }
    deep_constraints += "}]";
    const fs::path deep_constraints_path = temp.root() / "deep_constraints.json";
    write_text(deep_constraints_path, deep_constraints);
    reporter.check(run_with_inputs(deep_constraints_path, "") == 1,
                   "hardening: CLI 100k-deep constraints JSON exits 1 (no crash)");

    // Numeric overflow in stats.json.
    const fs::path overflow_stats = temp.root() / "overflow_stats.json";
    write_text(overflow_stats, R"json({"global_root":{"mean":[1e400,0,0,0,0],"std":[1,1,1,1,1]},"body":{"mean":[],"std":[]}})json");
    const fs::path valid_constraints_path = temp.root() / "valid_constraints.json";
    write_text(valid_constraints_path, valid_constraints);
    reporter.check(run_command(shell_quote(cli) + " --skeleton soma30 --constraints " +
                               shell_quote(valid_constraints_path.string()) + " --frames 3 --stats " +
                               shell_quote(overflow_stats.string()) + " --out " + shell_quote(out_dir.string()) +
                               " > /dev/null 2>&1") == 1,
                   "hardening: CLI numeric overflow in stats exits 1 (no crash)");

    // Hostile nesting in stats.json.
    std::string deep_stats = R"json({"global_root":{"mean":)json";
    for (int depth = 0; depth < 100000; ++depth) {
        deep_stats += '[';
    }
    deep_stats += "0.0";
    for (int depth = 0; depth < 100000; ++depth) {
        deep_stats += ']';
    }
    deep_stats += R"json(,"std":[1,1,1,1,1]},"body":{"mean":[],"std":[]}})json";
    const fs::path deep_stats_path = temp.root() / "deep_stats.json";
    write_text(deep_stats_path, deep_stats);
    reporter.check(run_command(shell_quote(cli) + " --skeleton soma30 --constraints " +
                               shell_quote(valid_constraints_path.string()) + " --frames 3 --stats " +
                               shell_quote(deep_stats_path.string()) + " --out " + shell_quote(out_dir.string()) +
                               " > /dev/null 2>&1") == 1,
                   "hardening: CLI 100k-deep stats JSON exits 1 (no crash)");
}

// m1: with --batch, T = max(lengths) and --frames is optional/ignored.
void test_batch_frames_optional(const std::string& cli, test_reporter& reporter, const temp_tree& temp,
                                const fs::path& data_dir, const json& cases) {
    // Root2d-only fixture: its condition is written straight from the JSON, so
    // it is bit identical to the golden (no FK rounding involved).
    const json& manifest_case = cases[2];
    const fs::path case_dir = data_dir / manifest_case["dir"].get<std::string>();
    const json meta = read_json(case_dir / "meta.json");
    const std::string skeleton = meta["skeleton"].get<std::string>();
    const std::size_t frames = meta["frames"].get<std::size_t>();
    const std::size_t motion_dim = meta["motion_dim"].get<std::size_t>();
    const golden_dir goldens(case_dir);
    const std::vector<float> golden_raw = goldens.f32("observed_raw.f32", frames * motion_dim);
    const std::vector<float> golden_mask = goldens.f32("mask.f32", frames * motion_dim);
    const fs::path lengths_path = temp.root() / "batch_lengths_rootpath.txt";
    write_text(lengths_path, std::to_string(frames) + "\n" + std::to_string(frames) + "\n");

    auto run_batch = [&](const std::string& label, const std::string& frames_argument) -> fs::path {
        const fs::path output_dir = temp.root() / ("batch_" + label);
        const std::string command = shell_quote(cli) + " --skeleton " + shell_quote(skeleton) + " --constraints " +
                                    shell_quote((case_dir / "constraints.json").string()) + " --stats-recipe canonical" +
                                    frames_argument + " --out " + shell_quote(output_dir.string()) + " --batch " +
                                    shell_quote(lengths_path.string()) + " > /dev/null 2>&1";
        const int exit_code = run_command(command);
        reporter.check(exit_code == 0, "batch: exits 0 (" + label + ")");
        return exit_code == 0 ? output_dir : fs::path{};
    };
    const fs::path no_frames = run_batch("no_frames_option", "");
    const fs::path wrong_frames = run_batch("frames_one_ignored", " --frames 1");
    if (no_frames.empty() || wrong_frames.empty()) {
        return;
    }
    for (const auto& [label, directory] : {std::pair<std::string, fs::path>{"no --frames", no_frames},
                                           std::pair<std::string, fs::path>{"--frames 1 ignored", wrong_frames}}) {
        const json batch_meta = read_json(directory / "meta.json");
        reporter.check(batch_meta["batch"].get<std::size_t>() == 2 &&
                           batch_meta["frames"].get<std::size_t>() == frames,
                       "batch: " + label + " uses T = max(lengths)");
        const std::vector<float> values = golden_dir(directory).f32(
            "observed.f32", 2 * frames * motion_dim);
        const std::vector<float> masks = golden_dir(directory).f32("mask.f32", 2 * frames * motion_dim);
        reporter.check(std::equal(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(frames * motion_dim),
                                  golden_raw.begin()),
                       "batch: " + label + " sample 0 equals the golden raw condition");
        reporter.check(std::equal(masks.begin(), masks.begin() + static_cast<std::ptrdiff_t>(frames * motion_dim),
                                  golden_mask.begin()),
                       "batch: " + label + " sample 0 mask equals the golden mask");
        reporter.check(std::equal(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(frames * motion_dim),
                                  values.begin() + static_cast<std::ptrdiff_t>(frames * motion_dim)),
                       "batch: " + label + " repeats the shared condition for every sample");
    }
}

void test_conflict_policy_cli(const std::string& cli, test_reporter& reporter, const temp_tree& temp) {
    // --help advertises the policy surface; invalid values fail as usage errors
    // before touching constraints files.
    const fs::path help_path = temp.root() / "help.txt";
    reporter.check(run_command(shell_quote(cli) + " --help > " + shell_quote(help_path.string()) + " 2>&1") == 0,
                   "policy: --help exits 0");
    const std::string help_text = read_text(help_path);
    reporter.check(help_text.find("--constraint-conflict-policy upstream|priority") != std::string::npos &&
                       help_text.find("KIMODO_CONSTRAINT_CONFLICT_POLICY") != std::string::npos,
                   "policy: --help documents the flag, values and environment variable");
    const fs::path empty_constraints = temp.root() / "empty_policy.json";
    write_text(empty_constraints, "[]");
    const fs::path error_path = temp.root() / "policy_error.txt";
    const fs::path invalid_out = temp.root() / "invalid_policy_out";
    reporter.check(run_command(shell_quote(cli) + " --skeleton soma30 --constraints " +
                               shell_quote(empty_constraints.string()) + " --frames 2 --out " +
                               shell_quote(invalid_out.string()) + " --constraint-conflict-policy bogus > /dev/null 2> " +
                               shell_quote(error_path.string())) == 2,
                   "policy: invalid --constraint-conflict-policy is a usage error (exit 2)");
    reporter.check(read_text(error_path).find("expected upstream or priority") != std::string::npos,
                   "policy: invalid value reports the expected choices");
    reporter.check(!fs::exists(invalid_out), "policy: invalid value fails before creating output");
    reporter.check(run_command("KIMODO_CONSTRAINT_CONFLICT_POLICY=bogus " + shell_quote(cli) +
                               " --skeleton soma30 --constraints " + shell_quote(empty_constraints.string()) +
                               " --frames 2 --out " + shell_quote((temp.root() / "env_bad").string()) +
                               " > /dev/null 2> " + shell_quote(error_path.string())) == 2,
                   "policy: invalid KIMODO_CONSTRAINT_CONFLICT_POLICY is a usage error");
    reporter.check(read_text(error_path).find("KIMODO_CONSTRAINT_CONFLICT_POLICY") != std::string::npos,
                   "policy: invalid environment value names the variable");

    // Conflicting fullbody vs left-hand on frame 1, in both JSON orders.
    const std::size_t joints = 30;
    json local = json::array();
    json row = json::array();
    for (std::size_t joint = 0; joint < joints; ++joint) row.push_back(json::array({0.0, 0.0, 0.0}));
    local.push_back(row);
    json fullbody = json::array({{
        {"type", "fullbody"},
        {"frame_indices", json::array({1})},
        {"local_joints_rot", local},
        {"root_positions", json::array({json::array({0.1, 0.9, 0.2})})},
        {"smooth_root_2d", json::array({json::array({0.1, 0.2})})},
    }});
    json left_hand = json::array({{
        {"type", "left-hand"},
        {"frame_indices", json::array({1})},
        {"local_joints_rot", local},
        {"root_positions", json::array({json::array({1.1, 1.0, 1.2})})},
        {"smooth_root_2d", json::array({json::array({1.1, 1.2})})},
    }});
    fullbody[0]["local_joints_rot"][0][13] = json::array({0.0, 0.0, 0.3});
    left_hand[0]["local_joints_rot"][0][13] = json::array({0.0, 0.0, -0.5});
    const fs::path forward_path = temp.root() / "conflict_forward.json";
    const fs::path reverse_path = temp.root() / "conflict_reverse.json";
    write_text(forward_path, json::array({fullbody[0], left_hand[0]}).dump());
    write_text(reverse_path, json::array({left_hand[0], fullbody[0]}).dump());

    auto run_dump = [&](const fs::path& constraints, const fs::path& out, const std::string& extra,
                        const std::string& env = "") -> bool {
        const fs::path stderr_path = out.string() + ".stderr";
        const int code = run_command(env + shell_quote(cli) + " --skeleton somaskel30 --constraints " +
                                     shell_quote(constraints.string()) + " --frames 3 --stats-recipe canonical --out " +
                                     shell_quote(out.string()) + " " + extra + " > /dev/null 2> " +
                                     shell_quote(stderr_path.string()));
        if (code != 0) {
            return false;
        }
        // stderr is consumed by the conflict assertions below via meta; keep
        // the file around for callers that need it.
        return true;
    };

    const fs::path up_forward_dir = temp.root() / "policy_up_forward";
    const fs::path up_reverse_dir = temp.root() / "policy_up_reverse";
    const fs::path pr_forward_dir = temp.root() / "policy_pr_forward";
    const fs::path pr_reverse_dir = temp.root() / "policy_pr_reverse";
    reporter.check(run_dump(forward_path, up_forward_dir, ""), "policy CLI: upstream forward run exits 0");
    reporter.check(run_dump(reverse_path, up_reverse_dir, ""), "policy CLI: upstream reverse run exits 0");
    reporter.check(run_dump(forward_path, pr_forward_dir, "--constraint-conflict-policy priority"),
                   "policy CLI: priority forward run exits 0");
    reporter.check(run_dump(reverse_path, pr_reverse_dir, "--constraint-conflict-policy=priority"),
                   "policy CLI: priority reverse run exits 0 (inline flag)");

    auto read_values = [&](const fs::path& out, const std::string& name, std::size_t expected) {
        return golden_dir(out).f32(name, expected);
    };
    constexpr std::size_t dim = 369;
    constexpr std::size_t values = 3 * dim;
    const std::vector<float> up_f = read_values(up_forward_dir, "observed.f32", values);
    const std::vector<float> up_r = read_values(up_reverse_dir, "observed.f32", values);
    const std::vector<float> pr_f = read_values(pr_forward_dir, "observed.f32", values);
    const std::vector<float> pr_r = read_values(pr_reverse_dir, "observed.f32", values);
    const std::vector<float> up_mask = read_values(up_forward_dir, "mask.f32", values);
    const std::vector<float> pr_mask = read_values(pr_forward_dir, "mask.f32", values);
    reporter.check(up_f != up_r, "policy CLI: upstream default remains JSON-order-sensitive");
    reporter.check(pr_f == pr_r, "policy CLI: deterministic priority observed is bit-identical across JSON orders");
    reporter.check(up_mask == pr_mask, "policy CLI: deterministic priority preserves the upstream mask");
    // Frame 1 smooth root follows the winner: left-hand (1.1,1.2) upstream last;
    // fullbody (0.1,0.2) in deterministic priority (rank 2 > end-effector).
    const std::size_t base = 1 * dim;
    reporter.check(up_f[base + 0] == 1.1F && up_f[base + 2] == 1.2F,
                   "policy CLI: upstream smooth root follows the last JSON entry");
    reporter.check(pr_f[base + 0] == 0.1F && pr_f[base + 2] == 0.2F && pr_f[base + 1] == 0.9F,
                   "policy CLI: priority smooth root/root y follow the fullbody winner");

    const json up_meta = read_json(up_forward_dir / "meta.json");
    const json pr_meta = read_json(pr_forward_dir / "meta.json");
    const json pr_meta_reverse = read_json(pr_reverse_dir / "meta.json");
    reporter.check(up_meta["conflict_policy"].get<std::string>() == "upstream_last_wins" &&
                       up_meta["conflict_warnings"].is_array() && !up_meta["conflict_warnings"].empty(),
                   "policy CLI: upstream meta records policy and structured conflict warnings");
    bool upstream_warning_ok = true;
    for (const json& warning : up_meta["conflict_warnings"]) {
        const std::string code = warning["code"].get<std::string>();
        const std::string message = warning["message"].get<std::string>();
        upstream_warning_ok = upstream_warning_ok && code == "overlapping_constraint_targets" &&
                              warning["conflict_policy"].get<std::string>() == "upstream_last_wins" &&
                              message.find("last JSON entry") != std::string::npos &&
                              message.find("--constraint-conflict-policy priority") != std::string::npos;
    }
    reporter.check(upstream_warning_ok, "policy CLI: upstream warnings identify winner/Python rule/enable flag");
    reporter.check(pr_meta["conflict_policy"].get<std::string>() == "deterministic_priority" &&
                       pr_meta["conflict_warnings"].empty(),
                   "policy CLI: priority meta records policy and emits no warning for a cleanly resolved conflict");
    reporter.check(pr_meta.contains("constraint_order") && pr_meta["constraint_order"].size() == 2 &&
                       pr_meta["constraint_order"][0]["index"].get<std::size_t>() == 1 &&
                       pr_meta["constraint_order"][1]["index"].get<std::size_t>() == 0 &&
                       pr_meta_reverse["constraint_order"][0]["index"].get<std::size_t>() == 0 &&
                       pr_meta_reverse["constraint_order"][1]["index"].get<std::size_t>() == 1,
                   "policy CLI: priority meta exposes the deterministic processing order");
    reporter.check(pr_meta["constraint_order"][0]["digest"].get<std::string>() ==
                           pr_meta_reverse["constraint_order"][0]["digest"].get<std::string>() &&
                       pr_meta["constraint_order"][1]["digest"].get<std::string>() ==
                           pr_meta_reverse["constraint_order"][1]["digest"].get<std::string>(),
                   "policy CLI: constraint order digests are independent of JSON list order");

    // Environment variable selects the policy when no flag is given, and an
    // explicit CLI flag overrides it.
    const fs::path env_dir = temp.root() / "policy_env";
    const fs::path override_dir = temp.root() / "policy_env_override";
    reporter.check(run_dump(forward_path, env_dir, "", "KIMODO_CONSTRAINT_CONFLICT_POLICY=priority "),
                   "policy CLI: env priority run exits 0");
    reporter.check(read_json(env_dir / "meta.json")["conflict_policy"].get<std::string>() ==
                       "deterministic_priority",
                   "policy CLI: KIMODO_CONSTRAINT_CONFLICT_POLICY=priority selects priority");
    reporter.check(run_dump(forward_path, override_dir, "--constraint-conflict-policy upstream",
                            "KIMODO_CONSTRAINT_CONFLICT_POLICY=priority "),
                   "policy CLI: flag override run exits 0");
    reporter.check(read_json(override_dir / "meta.json")["conflict_policy"].get<std::string>() ==
                       "upstream_last_wins",
                   "policy CLI: explicit upstream flag overrides the environment");

    // Batch mode propagates the policy and reports it in meta.json.
    const fs::path lengths_path = temp.root() / "policy_lengths.txt";
    write_text(lengths_path, "3\n3\n");
    const fs::path batch_dir = temp.root() / "policy_batch";
    const int batch_code = run_command(shell_quote(cli) + " --skeleton somaskel30 --constraints " +
                                       shell_quote(forward_path.string()) + " --stats-recipe canonical --out " +
                                       shell_quote(batch_dir.string()) + " --constraint-conflict-policy priority --batch " +
                                       shell_quote(lengths_path.string()) + " > /dev/null 2>&1");
    reporter.check(batch_code == 0, "policy CLI: --batch with priority exits 0");
    if (batch_code == 0) {
        const json batch_meta = read_json(batch_dir / "meta.json");
        const std::vector<float> batch_obs = read_values(batch_dir, "observed.f32", 2 * values);
        reporter.check(batch_meta["conflict_policy"].get<std::string>() == "deterministic_priority" &&
                           batch_meta.contains("constraint_order") &&
                           batch_meta["conflict_warnings"].empty(),
                       "policy CLI: --batch propagates policy/order/warnings");
        reporter.check(std::equal(batch_obs.begin(), batch_obs.begin() + static_cast<std::ptrdiff_t>(values),
                                  pr_f.begin()),
                       "policy CLI: --batch priority condition matches the single-sample priority condition");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <golden-data-dir> <kmd-constraint-dump-path>\n", argv[0]);
        return 2;
    }
    const fs::path data_dir = argv[1];
    const std::string cli = argv[2];
    test_reporter reporter;
    try {
        const json manifest = read_json(data_dir / "manifest.json");
        const json& cases = manifest["cases"];
        reporter.check(cases.is_array() && !cases.empty(), "CLI test: manifest has cases");
        temp_tree temp;

        test_argument_errors(cli, reporter, temp);
        test_frame_index_conversion(reporter);
        test_hardening_errors(cli, reporter, temp);
        test_batch_frames_optional(cli, reporter, temp, data_dir, manifest["cases"]);
        test_conflict_policy_cli(cli, reporter, temp);

        std::size_t serial = 0;
        for (const json& manifest_case : cases) {
            const std::string name = manifest_case["name"].get<std::string>();
            const fs::path case_dir = data_dir / manifest_case["dir"].get<std::string>();
            const json meta = read_json(case_dir / "meta.json");
            const fs::path run_root = temp.root() / ("case" + std::to_string(serial++));
            fs::create_directories(run_root);
            const fs::path stats_path = run_root / "stats.json";
            write_text(stats_path, stats_json_for_case(meta));
            const fs::path output_dir = run_root / "out";
            const std::string command =
                shell_quote(cli) + " --skeleton " + shell_quote(meta["skeleton"].get<std::string>()) +
                " --constraints " + shell_quote((case_dir / "constraints.json").string()) + " --frames " +
                std::to_string(meta["frames"].get<std::size_t>()) + " --stats " + shell_quote(stats_path.string()) +
                " --out " + shell_quote(output_dir.string()) + " --to-normalize 0 --fk-dump > /dev/null 2>&1";
            const int exit_code = run_command(command);
            reporter.check(exit_code == 0, "CLI: " + name + " exits 0");
            if (exit_code != 0) {
                continue;
            }
            const std::size_t frames = meta["frames"].get<std::size_t>();
            const std::size_t motion_dim = meta["motion_dim"].get<std::size_t>();
            const golden_dir goldens(case_dir);
            const golden_dir actual(output_dir);
            const std::vector<float> expected_raw = goldens.f32("observed_raw.f32", frames * motion_dim);
            const std::vector<float> expected_mask = goldens.f32("mask.f32", frames * motion_dim);
            const std::vector<float> actual_raw = actual.f32("observed.f32", frames * motion_dim);
            const std::vector<float> actual_mask = actual.f32("mask.f32", frames * motion_dim);
            const float raw_error = max_abs_diff(actual_raw, expected_raw).max_abs;
            const std::size_t mask_mismatches =
                kimodo::test::exact_mask_mismatches(expected_mask, actual_mask);
            reporter.check(raw_error <= kObservedTolerance,
                           "CLI: " + name + " raw observed matches upstream (max_abs=" + std::to_string(raw_error) +
                               ")");
            reporter.check(mask_mismatches == 0, "CLI: " + name + " mask matches upstream");

            const json output_meta = read_json(output_dir / "meta.json");
            const auto& mt = output_meta;
            reporter.check(mt["skeleton"].get<std::string>() == meta["skeleton"].get<std::string>() &&
                               mt["joints"].get<std::size_t>() == meta["joints"].get<std::size_t>() &&
                               mt["motion_dim"].get<std::size_t>() == motion_dim &&
                               mt["frames"].get<std::size_t>() == frames && mt["normalized"].get<bool>() == false &&
                               mt["format"].get<std::string>() == "kimodo-constraint-condition-v1",
                           "CLI: " + name + " meta.json dims/flags");
            reporter.check(mt["mask_true"].get<std::size_t>() == meta["mask_true"].get<std::size_t>(),
                           "CLI: " + name + " meta.json mask_true");
            // The mask is bit identical to upstream, so its sha256 must equal
            // the fixture hash (validates the CLI SHA-256 implementation).
            reporter.check(mt["mask_sha256"].get<std::string>() == meta["mask_sha256"].get<std::string>(),
                           "CLI: " + name + " mask sha256 matches the Python fixture hash");
            bool only_root2d = true;
            for (const json& fk_entry : meta["fk"]) {
                only_root2d = only_root2d && fk_entry["type"].get<std::string>() == "root2d";
            }
            if (only_root2d) {
                reporter.check(mt["observed_sha256"].get<std::string>() ==
                                   meta["observed_raw_sha256"].get<std::string>(),
                               "CLI: " + name + " root2d-only observed sha256 is bit identical to upstream");
            }
            check_fk_dump(reporter, case_dir, output_dir, name);
        }

        // ---- normalized flag + canonical stats recipe --------------------
        const json& normalized_case = cases[4];
        const std::string name = normalized_case["name"].get<std::string>();
        const fs::path case_dir = data_dir / normalized_case["dir"].get<std::string>();
        const json meta = read_json(case_dir / "meta.json");
        const fs::path run_root = temp.root() / "normalized";
        fs::create_directories(run_root);
        const fs::path stats_path = run_root / "stats.json";
        write_text(stats_path, stats_json_for_case(meta));
        const fs::path output_dir = run_root / "out";
        const int exit_code =
            run_command(shell_quote(cli) + " --skeleton " + shell_quote(meta["skeleton"].get<std::string>()) +
                        " --constraints " + shell_quote((case_dir / "constraints.json").string()) + " --frames " +
                        std::to_string(meta["frames"].get<std::size_t>()) + " --stats " +
                        shell_quote(stats_path.string()) + " --out " + shell_quote(output_dir.string()) +
                        " --to-normalize 1 > /dev/null 2>&1");
        reporter.check(exit_code == 0, "CLI: normalized run exits 0 (" + name + ")");
        if (exit_code == 0) {
            const std::size_t frames = meta["frames"].get<std::size_t>();
            const std::size_t motion_dim = meta["motion_dim"].get<std::size_t>();
            const golden_dir goldens(case_dir);
            const golden_dir actual(output_dir);
            const std::vector<float> expected = goldens.f32("observed_norm.f32", frames * motion_dim);
            const std::vector<float> actual_values = actual.f32("observed.f32", frames * motion_dim);
            const float error = max_abs_diff(actual_values, expected).max_abs;
            const json output_meta = read_json(output_dir / "meta.json");
            reporter.check(error <= kObservedTolerance,
                           "CLI: --to-normalize 1 matches the normalized golden (max_abs=" +
                               std::to_string(error) + ")");
            reporter.check(output_meta["normalized"].get<bool>() && output_meta["to_normalize"].get<bool>(),
                           "CLI: meta.json normalized flags for --to-normalize 1");
        }

        // --stats-recipe canonical must reproduce the fixture canonical stats.
        // A root2d-only case is used because its condition values are written
        // straight from the JSON (no FK), so it is bit identical to upstream.
        {
            const json& recipe_case = cases[2];
            const fs::path recipe_case_dir = data_dir / recipe_case["dir"].get<std::string>();
            const json recipe_meta = read_json(recipe_case_dir / "meta.json");
            const fs::path recipe_out = temp.root() / "recipe";
            const int recipe_exit =
                run_command(shell_quote(cli) + " --skeleton " +
                            shell_quote(recipe_meta["skeleton"].get<std::string>()) + " --constraints " +
                            shell_quote((recipe_case_dir / "constraints.json").string()) + " --frames " +
                            std::to_string(recipe_meta["frames"].get<std::size_t>()) +
                            " --stats-recipe canonical --out " + shell_quote(recipe_out.string()) +
                            " --to-normalize 1 > /dev/null 2>&1");
            reporter.check(recipe_exit == 0, "CLI: --stats-recipe canonical exits 0");
            if (recipe_exit == 0) {
                const std::size_t frames = recipe_meta["frames"].get<std::size_t>();
                const std::size_t motion_dim = recipe_meta["motion_dim"].get<std::size_t>();
                const golden_dir goldens(recipe_case_dir);
                const golden_dir actual(recipe_out);
                const std::vector<float> expected = goldens.f32("observed_norm.f32", frames * motion_dim);
                const std::vector<float> actual_values = actual.f32("observed.f32", frames * motion_dim);
                reporter.check(max_abs_diff(actual_values, expected).max_abs == 0.0F,
                               "CLI: canonical stats recipe is bit identical to the fixture recipe");
                reporter.check(actual.f32("mask.f32", frames * motion_dim) ==
                                   goldens.f32("mask.f32", frames * motion_dim),
                               "CLI: canonical stats recipe run has the upstream mask");
            }
        }

        // ---- batch mode (shared constraints, T = max(lengths)) -----------
        {
            const fs::path lengths_path = temp.root() / "lengths.txt";
            write_text(lengths_path, "11\n12\n");
            const fs::path batch_out = temp.root() / "batch";
            const int exit_code =
                run_command(shell_quote(cli) + " --skeleton somaskel30 --constraints " +
                            shell_quote((data_dir / cases[11]["dir"].get<std::string>() / "constraints.json").string()) +
                            " --frames 12 --stats-recipe canonical --out " + shell_quote(batch_out.string()) +
                            " --to-normalize 0 --batch " + shell_quote(lengths_path.string()) + " > /dev/null 2>&1");
            reporter.check(exit_code == 0, "CLI: --batch run exits 0");
            if (exit_code == 0) {
                const json batch_meta = read_json(batch_out / "meta.json");
                reporter.check(batch_meta["batch"].get<std::size_t>() == 2 &&
                                   batch_meta["frames"].get<std::size_t>() == 12,
                               "CLI: --batch meta reports batch=2 frames=max(lengths)=12");
                const std::size_t sample_values = 12 * batch_meta["motion_dim"].get<std::size_t>();
                const std::vector<float> values = golden_dir(batch_out).f32("observed.f32", 2 * sample_values);
                bool samples_equal = true;
                for (std::size_t index = 0; index < sample_values; ++index) {
                    if (values[index] != values[sample_values + index]) {
                        samples_equal = false;
                    }
                }
                reporter.check(samples_equal, "CLI: --batch repeats the shared condition for every sample");
            }
        }

        // ---- oversized request limits (P-11) ------------------------------
        {
            const std::string constraints_path =
                (data_dir / cases[11]["dir"].get<std::string>() / "constraints.json").string();
            const fs::path message_path = temp.root() / "limit_message.txt";
            const int huge_frames = run_command(
                shell_quote(cli) + " --skeleton somaskel30 --constraints " + shell_quote(constraints_path) +
                " --frames 4294967295 --out " + shell_quote((temp.root() / "huge_frames").string()) +
                " > /dev/null 2> " + shell_quote(message_path.string()));
            reporter.check(huge_frames != 0, "limits: --frames 4294967295 is rejected");
            reporter.check(read_text(message_path).find("exceeds the supported maximum") != std::string::npos,
                           "limits: oversized --frames reports the supported maximum");
            const fs::path lengths_path = temp.root() / "long_lengths.txt";
            write_text(lengths_path, "10001\n");
            const int long_batch = run_command(
                shell_quote(cli) + " --skeleton somaskel30 --constraints " + shell_quote(constraints_path) +
                " --batch " + shell_quote(lengths_path.string()) + " --out " +
                shell_quote((temp.root() / "long_batch").string()) + " > /dev/null 2> " +
                shell_quote(message_path.string()));
            reporter.check(long_batch != 0, "limits: --batch length 10001 is rejected");
            reporter.check(read_text(message_path).find("exceeds the supported maximum") != std::string::npos,
                           "limits: oversized --batch length reports the supported maximum");
        }
    } catch (const std::exception& exception) {
        std::printf("[FAIL] unexpected exception: %s\n", exception.what());
        return 1;
    }
    return reporter.finish("kimodo-constraint-dump-test");
}