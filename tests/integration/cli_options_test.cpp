// Independent (no-GGML) unit tests for the kmd-generate option parser and the
// upstream CFG resolution rules (M-11, M-13, L-047).  The parser/header lives
// in src/cli_options.hpp so it can be tested on model-free builds too.

#include "cli_options.hpp"

#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using kimodo_cli::cli_options;
using kimodo_cli::resolved_cfg;

cli_options parse_args(std::initializer_list<std::string> extra) {
    std::vector<std::string> storage{"kmd-generate", "ignored.gguf", "ignored-text"};
    storage.insert(storage.end(), extra.begin(), extra.end());
    std::vector<char *> argv;
    argv.reserve(storage.size());
    for (std::string &argument : storage) argv.push_back(argument.data());
    return kimodo_cli::parse_flags(static_cast<int>(argv.size()), argv.data());
}

bool parse_throws(std::initializer_list<std::string> extra) {
    try {
        (void)parse_args(extra);
        return false;
    } catch (const std::runtime_error &) {
        return true;
    }
}

bool resolve_throws(std::initializer_list<std::string> extra) {
    try {
        (void)kimodo_cli::resolve_cfg(parse_args(extra));
        return false;
    } catch (const std::runtime_error &) {
        return true;
    }
}

void test_strict_counts() {
    using kimodo::detail::parse_count;
    assert(parse_count<unsigned>("0", "count").value() == 0U);
    assert(parse_count<unsigned>("5", "count").value() == 5U);
    assert(parse_count<unsigned>("5", "count", 5U).value() == 5U);
    assert(!parse_count<unsigned>("6", "count", 5U));
    assert(!parse_count<unsigned>("", "count"));
    assert(!parse_count<unsigned>("+2", "count"));
    assert(!parse_count<unsigned>("-1", "count"));
    assert(!parse_count<unsigned>(" 5", "count"));
    assert(!parse_count<unsigned>("5 ", "count"));
    assert(!parse_count<unsigned>("5x", "count"));
    assert(!parse_count<unsigned>("4294967296", "count"));
    assert(!parse_count<unsigned>("4294967297", "count"));
    assert(!parse_count<std::uint64_t>("18446744073709551616", "count"));

    const auto parsed = parse_args({"--frames", "5", "--steps", "2", "--seed", "42",
                                    "--num-samples", "3", "--num-frames", "5,8"});
    assert(parsed.frames == 5 && parsed.steps == 2 && parsed.seed == 42);
    assert(parsed.num_samples == 3);
    assert(parsed.num_frames.size() == 2 && parsed.num_frames[0] == 5 && parsed.num_frames[1] == 8);

    // M-11 truncation/sign/whitespace/trailing-garbage cases.
    assert(parse_throws({"--frames", "4294967297"}));
    assert(parse_throws({"--frames", "429429429429429429429429"}));
    assert(parse_throws({"--frames", "-1"}));
    assert(parse_throws({"--frames", "+1"}));
    assert(parse_throws({"--frames", "5x"}));
    assert(parse_throws({"--steps", " 5"}));
    assert(parse_throws({"--steps", "5 "}));
    assert(parse_throws({"--num-samples", "-4294967295"}));
    assert(parse_throws({"--num-frames", "4,-1"}));
    assert(parse_throws({"--num-frames", ""}));
    assert(parse_throws({"--seed", "-1"}));
    assert(parse_throws({"--seed", "18446744073709551616"}));
    assert(parse_throws({"--seed", "7x"}));

    // L-050: observed/mask pairing is checked while parsing, before any load.
    assert(parse_throws({"--observed", "o.f32"}));
    assert(parse_throws({"--mask", "m.f32"}));
    const auto paired = parse_args({"--observed", "o.f32", "--mask", "m.f32"});
    assert(paired.observed_file == "o.f32" && paired.mask_file == "m.f32");
    assert(parse_args({"--help"}).help);
    assert(parse_args({"-h"}).help);
}

void test_cfg_resolution() {
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(parse_args({}));
        assert(cfg.type == kimodo::cfg_type::separated && cfg.text == 2.f && cfg.constraint == 2.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(parse_args({"--cfg-weight", "2"}));
        assert(cfg.type == kimodo::cfg_type::regular && cfg.text == 2.f && cfg.constraint == 2.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(parse_args({"--cfg-weight", "1.5,4"}));
        assert(cfg.type == kimodo::cfg_type::separated && cfg.text == 1.5f && cfg.constraint == 4.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--cfg-type", "regular", "--cfg-weight", "3.5"}));
        assert(cfg.type == kimodo::cfg_type::regular && cfg.text == 3.5f && cfg.constraint == 3.5f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--cfg-type", "separated", "--cfg-weight", "1.5,4"}));
        assert(cfg.type == kimodo::cfg_type::separated && cfg.text == 1.5f && cfg.constraint == 4.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--cfg-type", "nocfg"}));
        assert(cfg.type == kimodo::cfg_type::nocfg);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--text-cfg", "1.5", "--constraint-cfg", "4"}));
        assert(cfg.type == kimodo::cfg_type::separated && cfg.text == 1.5f && cfg.constraint == 4.f);
    }
    {
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(
            parse_args({"--cfg-type", "regular", "--text-cfg", "3"}));
        assert(cfg.type == kimodo::cfg_type::regular && cfg.text == 3.f && cfg.constraint == 3.f);
    }
    // M-13 invalid combinations.
    assert(resolve_throws({"--cfg-type", "nocfg", "--cfg-weight", "2"}));
    assert(resolve_throws({"--cfg-type", "nocfg", "--text-cfg", "2"}));
    assert(resolve_throws({"--cfg-weight", ""}));
    assert(resolve_throws({"--cfg-weight", "1,2,3"}));
    assert(resolve_throws({"--cfg-weight", "2,"}));
    assert(resolve_throws({"--cfg-type", "separated", "--cfg-weight", "2"}));
    assert(resolve_throws({"--cfg-type", "separated"}));
    assert(resolve_throws({"--cfg-type", "regular"}));
    assert(resolve_throws({"--cfg-type", "regular", "--cfg-weight", "1,2"}));
    assert(resolve_throws({"--cfg-type", "regular", "--cfg-weight", "2,2"}));
    assert(resolve_throws({"--cfg-weight", "3", "--text-cfg", "1"}));
    assert(resolve_throws({"--cfg-weight", "3", "--constraint-cfg", "1"}));
    assert(resolve_throws({"--cfg-type", "regular", "--text-cfg", "2",
                                      "--constraint-cfg", "2"}));
}

void test_early_option_validation() {
    // P2: explicit --frames 0 is invalid, not "unset".
    assert(parse_throws({"--frames", "0"}));
    assert(parse_throws({"--frames", "10001"}));
    assert(parse_throws({"--num-frames", "0"}));
    assert(parse_throws({"--num-frames", "5,0"}));
    assert(parse_throws({"--num-frames", "5,10001"}));
    assert(parse_throws({"--num-samples", "0"}));
    assert(parse_throws({"--num-samples", "257"}));
    assert(parse_throws({"--steps", "0"}));
    assert(parse_throws({"--steps", "1001"}));
    assert(parse_throws({"--num-transition-frames", "61"}));
    // Float options must be finite at parse time (before model loading).
    assert(parse_throws({"--cfg-weight", "nan"}));
    assert(parse_throws({"--cfg-weight", "inf"}));
    assert(parse_throws({"--cfg-weight", "-inf"}));
    assert(parse_throws({"--cfg-weight", "1e999"}));
    assert(parse_throws({"--text-cfg", "nan"}));
    assert(parse_throws({"--constraint-cfg", "inf"}));
    assert(parse_throws({"--first-heading-angle", "nan"}));
    // Repeated --cfg-weight must not silently merge into a 2-weight list.
    assert(parse_throws({"--cfg-weight", "2", "--cfg-weight", "3"}));
    assert(parse_throws({"--cfg-weight", "2,2", "--cfg-weight", "3,3"}));
    assert(parse_throws({"--cfg-weight", "", "--cfg-weight", "2"}));

    {
        const auto parsed = parse_args({"--frames", "10000", "--steps", "1000",
                                        "--num-samples", "256",
                                        "--num-transition-frames", "60"});
        assert(parsed.frames == 10000 && parsed.frames_given);
        assert(parsed.steps == 1000 && parsed.num_samples == 256);
        assert(parsed.transition_frames == 60);
    }
    {
        const auto parsed = parse_args({"--num-transition-frames", "0"});
        assert(parsed.transition_frames == 0 && !parsed.frames_given);
    }
    {
        const auto parsed = parse_args({"--frames", "1"});
        assert(parsed.frames == 1 && parsed.frames_given);
    }
    {
        const auto parsed = parse_args({"--cfg-weight", "1.5,4"});
        const resolved_cfg cfg = kimodo_cli::resolve_cfg(parsed);
        assert(cfg.type == kimodo::cfg_type::separated && cfg.text == 1.5f &&
               cfg.constraint == 4.f);
    }
}

std::filesystem::path unique_test_directory(const char *prefix) {
    std::random_device device;
    const auto stamp = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto base = std::filesystem::temp_directory_path();
    for (unsigned attempt = 0; attempt < 64; ++attempt) {
        const auto candidate =
            base / (std::string(prefix) + "-" + std::to_string(stamp) + "-" +
                    std::to_string(device()) + "-" + std::to_string(attempt));
        std::error_code error;
        if (std::filesystem::create_directories(candidate, error) && !error)
            return candidate;
    }
    return {};
}

void write_small_file(const std::filesystem::path &path, const char *text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    assert(output);
    output << text;
    assert(output);
}

void test_conflict_policy_flags() {
    using kimodo::constraint_conflict_policy;
    // Default: upstream-compatible last JSON entry wins.
    const cli_options defaults = parse_args({});
    assert(!defaults.conflict_policy_given);
    assert(defaults.conflict_policy == constraint_conflict_policy::upstream_last_wins);
    assert(kimodo_cli::resolve_conflict_policy(defaults) ==
           constraint_conflict_policy::upstream_last_wins);

    // Long and inline spellings plus documented aliases.
    for (const char *value : {"upstream", "upstream_last_wins", "last-wins"}) {
        const cli_options parsed = parse_args({"--constraint-conflict-policy", value});
        assert(parsed.conflict_policy_given);
        assert(parsed.conflict_policy == constraint_conflict_policy::upstream_last_wins);
        assert(kimodo_cli::resolve_conflict_policy(parsed) ==
               constraint_conflict_policy::upstream_last_wins);
    }
    for (const char *value : {"priority", "deterministic", "deterministic_priority"}) {
        const cli_options parsed = parse_args({"--constraint-conflict-policy", value});
        assert(parsed.conflict_policy_given);
        assert(parsed.conflict_policy == constraint_conflict_policy::deterministic_priority);
        assert(kimodo_cli::resolve_conflict_policy(parsed) ==
               constraint_conflict_policy::deterministic_priority);
    }
    {
        const cli_options inline_priority = parse_args({"--constraint-conflict-policy=priority"});
        assert(inline_priority.conflict_policy_given &&
               inline_priority.conflict_policy == constraint_conflict_policy::deterministic_priority);
        const cli_options inline_upstream = parse_args({"--constraint-conflict-policy=upstream"});
        assert(inline_upstream.conflict_policy_given &&
               inline_upstream.conflict_policy == constraint_conflict_policy::upstream_last_wins);
    }
    // Invalid/missing values fail while parsing, before any model load.
    assert(parse_throws({"--constraint-conflict-policy", "bogus"}));
    assert(parse_throws({"--constraint-conflict-policy=bogus"}));
    assert(parse_throws({"--constraint-conflict-policy"}));
    try {
        (void)parse_args({"--constraint-conflict-policy", "bogus"});
        assert(false);
    } catch (const std::runtime_error &error) {
        assert(std::string(error.what()).find("expected upstream or priority") != std::string::npos);
    }

#if !defined(_WIN32)
    const char *saved = std::getenv("KIMODO_CONSTRAINT_CONFLICT_POLICY");
    const std::string saved_value = saved ? saved : "";
    const bool had_saved = saved != nullptr;
    unsetenv("KIMODO_CONSTRAINT_CONFLICT_POLICY");
    assert(kimodo_cli::resolve_conflict_policy(defaults) ==
           constraint_conflict_policy::upstream_last_wins);
    setenv("KIMODO_CONSTRAINT_CONFLICT_POLICY", "priority", 1);
    assert(kimodo_cli::resolve_conflict_policy(defaults) ==
           constraint_conflict_policy::deterministic_priority);
    // Explicit upstream flag overrides env priority.
    assert(kimodo_cli::resolve_conflict_policy(
               parse_args({"--constraint-conflict-policy", "upstream"})) ==
           constraint_conflict_policy::upstream_last_wins);
    // Explicit priority flag overrides even an invalid environment value.
    setenv("KIMODO_CONSTRAINT_CONFLICT_POLICY", "bogus", 1);
    assert(kimodo_cli::resolve_conflict_policy(
               parse_args({"--constraint-conflict-policy", "priority"})) ==
           constraint_conflict_policy::deterministic_priority);
    bool env_threw = false;
    try {
        (void)kimodo_cli::resolve_conflict_policy(defaults);
    } catch (const std::runtime_error &error) {
        env_threw = std::string(error.what()).find("KIMODO_CONSTRAINT_CONFLICT_POLICY") !=
                    std::string::npos;
    }
    assert(env_threw);
    // Env aliases parse with the same rules as the flag.
    setenv("KIMODO_CONSTRAINT_CONFLICT_POLICY", "deterministic-priority", 1);
    assert(kimodo_cli::resolve_conflict_policy(defaults) ==
           constraint_conflict_policy::deterministic_priority);
    if (had_saved) {
        setenv("KIMODO_CONSTRAINT_CONFLICT_POLICY", saved_value.c_str(), 1);
    } else {
        unsetenv("KIMODO_CONSTRAINT_CONFLICT_POLICY");
    }
#endif
}

void test_server_path_policy() {
    const auto root = unique_test_directory("kimodo-cli-options-policy");
    const auto outside = unique_test_directory("kimodo-cli-options-outside");
    assert(!root.empty() && !outside.empty());
    std::filesystem::create_directories(root / "sub");
    std::filesystem::create_directories(outside / "nested");
    write_small_file(root / "prompt.txt", "walk forward");
    write_small_file(root / "not_dir.txt", "x");
    write_small_file(outside / "prompt.txt", "escape");
    {
        std::ofstream large(root / "large-prompt.txt", std::ios::binary | std::ios::trunc);
        assert(large);
        std::vector<char> payload((1u << 20) + 1, 'a');
        large.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        assert(large);
    }

    std::error_code link_error;
    std::filesystem::create_directory_symlink(outside, root / "escape_dir", link_error);
    const bool symlink_dir_ok = !link_error;
    link_error.clear();
    std::filesystem::create_symlink(outside / "prompt.txt", root / "escape_prompt.txt",
                                    link_error);
    const bool symlink_file_ok = !link_error;

    const kimodo_cli::server_path_policy policy(root);
    const auto root_canonical = std::filesystem::weakly_canonical(root);
    assert(policy.root() == root_canonical);

    const auto throws_output = [&](const std::string &value) {
        try {
            (void)policy.resolve_output_directory(value);
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    };
    const auto throws_prompt = [&](const std::string &value) {
        try {
            (void)policy.resolve_prompt_file(value);
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    };

    const auto saved_cwd = std::filesystem::current_path();
    std::filesystem::current_path(root);
    assert(policy.resolve_output_directory("relative_out") ==
           std::filesystem::weakly_canonical(root / "relative_out"));
    assert(policy.resolve_output_directory((root / "out" / "nested").string()) ==
           std::filesystem::weakly_canonical(root / "out" / "nested"));
    assert(policy.resolve_output_directory(root_canonical.string()) == root_canonical);
    assert(throws_output((outside / "out").string()));
    assert(throws_output("../" + outside.filename().string() + "/out"));
    assert(throws_output("sub/../sub/out"));
    assert(throws_output((root / "not_dir.txt").string()));
    assert(throws_output((root / "not_dir.txt" / "child").string()));
    assert(throws_output(""));
    assert(throws_output(std::string("bad\0path", 8)));
    if (symlink_dir_ok) assert(throws_output((root / "escape_dir" / "new").string()));

    assert(policy.resolve_prompt_file("prompt.txt") ==
           std::filesystem::weakly_canonical(root / "prompt.txt"));
    assert(throws_prompt((outside / "prompt.txt").string()));
    assert(throws_prompt("../" + outside.filename().string() + "/prompt.txt"));
    assert(throws_prompt((root / "sub").string()));
    assert(throws_prompt((root / "missing.txt").string()));
    assert(throws_prompt((root / "large-prompt.txt").string()));
    assert(throws_prompt(""));
    if (symlink_file_ok)
        assert(throws_prompt((root / "escape_prompt.txt").string()));
    std::filesystem::current_path(saved_cwd);

    std::filesystem::remove_all(root);
    std::filesystem::remove_all(outside);
}
void test_perturbation_and_snapshot_flags() {
    {
        const auto parsed = parse_args({"--perturbation-plan", "plan.json"});
        assert(parsed.perturbation_plan_file == "plan.json");
        assert(parsed.snapshot_steps.empty() && parsed.snapshot_stage.empty() &&
               parsed.snapshot_out.empty());
    }
    assert(parse_throws({"--perturbation-plan"}));
    assert(parse_throws({"--perturbation-plan", ""}));
    assert(parse_throws({"--perturbation-plan", "a.json", "--perturbation-plan", "b.json"}));
    {
        const auto parsed = parse_args({"--steps", "4", "--snapshot-steps", "0,3",
                                        "--snapshot-stage", "clean",
                                        "--snapshot-out", "snaps"});
        assert(parsed.steps == 4);
        assert(parsed.snapshot_steps.size() == 2 && parsed.snapshot_steps[0] == 0 &&
               parsed.snapshot_steps[1] == 3);
        assert(parsed.snapshot_stage == "clean");
        assert(parsed.snapshot_out == "snaps");
    }
    {
        const auto parsed = parse_args({"--snapshot-steps", "1", "--snapshot-out", "snaps"});
        assert(parsed.snapshot_steps.size() == 1 && parsed.snapshot_steps[0] == 1);
        assert(parsed.snapshot_stage.empty());
    }
    assert(parse_throws({"--snapshot-steps", "0"}));
    assert(parse_throws({"--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-stage", "state"}));
    assert(parse_throws({"--snapshot-steps", "0", "--snapshot-stage", "state"}));
    assert(parse_throws({"--snapshot-steps", "0", "--snapshot-stage", "state",
                         "--snapshot-out", "snaps", "--snapshot-stage", "clean"}));
    assert(parse_throws({"--snapshot-steps", "0", "--snapshot-out", "snaps",
                         "--snapshot-out", "other"}));
    assert(parse_throws({"--snapshot-steps", "0", "--snapshot-steps", "1",
                         "--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-steps", "0,0", "--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-steps", "", "--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-steps", "0,", "--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-steps", "-1", "--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-steps", "1000", "--snapshot-out", "snaps"}));
    assert(parse_throws({"--steps", "3", "--snapshot-steps", "3",
                         "--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-steps", "100", "--snapshot-out", "snaps"}));
    {
        const auto parsed = parse_args({"--snapshot-steps", "3,0", "--steps", "4",
                                        "--snapshot-out", "snaps"});
        assert(parsed.steps == 4);
        assert(parsed.snapshot_steps.size() == 2 && parsed.snapshot_steps[0] == 3 &&
               parsed.snapshot_steps[1] == 0);
    }
    assert(parse_throws({"--snapshot-steps", "3", "--steps", "3",
                         "--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-steps", "0", "--snapshot-stage", "bogus",
                         "--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-steps", "0", "--snapshot-stage", "",
                         "--snapshot-out", "snaps"}));
    assert(parse_throws({"--snapshot-out", ""}));
    {
        const auto parsed = parse_args({"--steps", "3", "--snapshot-steps", "2",
                                        "--snapshot-out", "snaps"});
        assert(parsed.snapshot_steps.size() == 1 && parsed.snapshot_steps[0] == 2);
    }
}

} // namespace

int main() {
    test_strict_counts();
    test_cfg_resolution();
    test_early_option_validation();
    test_conflict_policy_flags();
    test_perturbation_and_snapshot_flags();
    test_server_path_policy();
    std::printf("cli options tests passed\n");
    return 0;
}
