// SPDX-License-Identifier: Apache-2.0
// Command-line option parsing and CFG-environment resolution for kmd-generate.
//
// This header is deliberately free of GGML dependencies so the parser and the
// upstream CFG resolution rules can be unit-tested on model-free/no-GGML
// builds (L-047) and reused by the CLI translation unit.
#pragma once

#include <kimodo/kimodo.hpp>

#include "parse_count.hpp"
#include "progress.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace kimodo_cli {

struct prompt_source {
    std::string value;
    bool is_file = false;
};

struct cli_options {
    std::string model_path;
    std::string text_path;
    std::vector<prompt_source> prompts;
    std::string prompts_file;
    std::string embedding_file;
    std::string constraints_file;
    std::string observed_file;
    std::string mask_file;
    std::string headings_file;
    std::string noise_file;
    std::string perturbation_plan_file;
    std::vector<unsigned> snapshot_steps;
    std::string snapshot_stage;
    std::string snapshot_out;
    std::string features_out;
    std::string stats_out;
    std::string out_dir;
    std::string condition_out;
    std::vector<unsigned> num_frames;
    bool multi_prompt = false;
    unsigned transition_frames = 5;
    unsigned frames = 0;
    bool frames_given = false;
    unsigned num_samples = 1;
    unsigned steps = 100;
    std::uint64_t seed = 42;
    bool cfg_type_given = false;
    kimodo::cfg_type cfg = kimodo::cfg_type::separated;
    bool cfg_weight_given = false;
    std::vector<float> cfg_weights;
    std::optional<float> text_cfg;
    std::optional<float> constraint_cfg;
    std::optional<float> first_heading;
    bool observed_raw = false;
    bool observed_normalized = false;
    bool run_observed = false;
    bool progress_given = false;
    kimodo::detail::progress_mode progress = kimodo::detail::progress_mode::automatic;
    bool conflict_policy_given = false;
    kimodo::constraint_conflict_policy conflict_policy =
        kimodo::constraint_conflict_policy::upstream_last_wins;
    bool help = false;
};

struct resolved_cfg {
    kimodo::cfg_type type = kimodo::cfg_type::separated;
    float text = 2.f;
    float constraint = 2.f;
};

[[nodiscard]] inline std::vector<std::string> split_comma(const std::string &text) {
    std::vector<std::string> fields;
    if (text.empty()) return fields;
    std::size_t start = 0;
    for (;;) {
        const std::size_t comma = text.find(',', start);
        if (comma == std::string::npos) {
            fields.push_back(text.substr(start));
            break;
        }
        fields.push_back(text.substr(start, comma - start));
        start = comma + 1;
    }
    return fields;
}

[[nodiscard]] inline unsigned parse_unsigned(const std::string &text, const char *what) {
    return kimodo::detail::parse_count_or_throw<unsigned>(text, what);
}

[[nodiscard]] inline unsigned parse_bounded_unsigned(const std::string &text, const char *what,
                                                    unsigned minimum, unsigned maximum) {
    const auto parsed = kimodo::detail::parse_count<unsigned>(text, what, maximum);
    if (!parsed) throw std::runtime_error(parsed.error());
    if (*parsed < minimum)
        throw std::runtime_error(std::string(what) + " must be in " + std::to_string(minimum) +
                                 ".." + std::to_string(maximum));
    return *parsed;
}

[[nodiscard]] inline float parse_float_arg(const std::string &text, const char *what) {
    std::size_t consumed = 0;
    float value = 0.f;
    try {
        value = std::stof(text, &consumed);
    } catch (const std::out_of_range &) {
        throw std::runtime_error(std::string("invalid ") + what + ": must be finite (" + text + ")");
    } catch (const std::exception &) {
        throw std::runtime_error(std::string("invalid ") + what + ": " + text);
    }
    if (consumed != text.size())
        throw std::runtime_error(std::string("invalid ") + what + ": " + text);
    if (!std::isfinite(value))
        throw std::runtime_error(std::string("invalid ") + what + ": must be finite (" + text + ")");
    return value;
}

[[nodiscard]] inline cli_options parse_flags(int argc, char **argv) {
    if (argc < 3) throw std::runtime_error("MOTION.gguf and TEXT_BUNDLE are required positional arguments");
    cli_options options;
    options.model_path = argv[1];
    options.text_path = argv[2];
    if (options.text_path == "-") options.text_path.clear();
    const auto need_value = [&](int &index, const char *flag) -> std::string {
        if (index + 1 >= argc)
            throw std::runtime_error(std::string("missing value for ") + flag);
        return argv[++index];
    };
    for (int index = 3; index < argc; ++index) {
        const std::string_view flag(argv[index]);
        if (flag == "--help" || flag == "-h") {
            options.help = true;
        } else if (flag == "--prompt") {
            options.prompts.push_back({need_value(index, "--prompt"), true});
        } else if (flag == "--text") {
            options.prompts.push_back({need_value(index, "--text"), false});
        } else if (flag == "--prompts-file") {
            options.prompts_file = need_value(index, "--prompts-file");
        } else if (flag == "--multi-prompt") {
            options.multi_prompt = true;
        } else if (flag == "--num-transition-frames") {
            options.transition_frames =
                parse_bounded_unsigned(need_value(index, "--num-transition-frames"),
                                       "num-transition-frames", 0, 60);
        } else if (flag == "--embedding") {
            options.embedding_file = need_value(index, "--embedding");
        } else if (flag == "--frames") {
            options.frames =
                parse_bounded_unsigned(need_value(index, "--frames"), "frames", 1, 10000);
            options.frames_given = true;
        } else if (flag == "--num-frames") {
            const std::string list = need_value(index, "--num-frames");
            if (list.empty())
                throw std::runtime_error("invalid num-frames: empty value");
            for (const auto &field : split_comma(list))
                options.num_frames.push_back(
                    parse_bounded_unsigned(field, "num-frames", 1, 10000));
        } else if (flag == "--num-samples") {
            options.num_samples =
                parse_bounded_unsigned(need_value(index, "--num-samples"), "num-samples", 1, 256);
        } else if (flag == "--steps" || flag == "--diffusion-steps") {
            options.steps = parse_bounded_unsigned(
                need_value(index, flag == "--steps" ? "--steps" : "--diffusion-steps"),
                "steps", 1, 1000);
        } else if (flag == "--seed") {
            const std::string value = need_value(index, "--seed");
            options.seed = kimodo::detail::parse_count_or_throw<std::uint64_t>(value, "seed");
        } else if (flag == "--cfg-type") {
            auto parsed = kimodo::parse_cfg_type(need_value(index, "--cfg-type"));
            if (!parsed) throw std::runtime_error(parsed.error());
            options.cfg_type_given = true;
            options.cfg = *parsed;
        } else if (flag == "--cfg-weight") {
            if (options.cfg_weight_given)
                throw std::runtime_error(
                    "--cfg-weight may only be specified once (use W or TEXT,CONSTRAINT)");
            options.cfg_weight_given = true;
            const std::string list = need_value(index, "--cfg-weight");
            if (list.empty()) continue;  // rejected by resolve_cfg as an empty weight list
            for (const auto &field : split_comma(list))
                options.cfg_weights.push_back(parse_float_arg(field, "cfg-weight"));
        } else if (flag == "--text-cfg") {
            options.text_cfg = parse_float_arg(need_value(index, "--text-cfg"), "text-cfg");
        } else if (flag == "--constraint-cfg") {
            options.constraint_cfg = parse_float_arg(need_value(index, "--constraint-cfg"), "constraint-cfg");
        } else if (flag == "--first-heading-angle") {
            options.first_heading = parse_float_arg(need_value(index, "--first-heading-angle"), "first-heading-angle");
        } else if (flag == "--constraints") {
            options.constraints_file = need_value(index, "--constraints");
        } else if (flag == "--observed") {
            options.observed_file = need_value(index, "--observed");
        } else if (flag == "--mask") {
            options.mask_file = need_value(index, "--mask");
        } else if (flag == "--observed-normalized") {
            options.observed_normalized = true;
            options.run_observed = true;
        } else if (flag == "--observed-raw") {
            options.observed_raw = true;
            options.run_observed = true;
        } else if (flag == "--headings-file") {
            options.headings_file = need_value(index, "--headings-file");
        } else if (flag == "--noise-file") {
            options.noise_file = need_value(index, "--noise-file");
        } else if (flag == "--perturbation-plan") {
            if (!options.perturbation_plan_file.empty())
                throw std::runtime_error("--perturbation-plan may only be specified once");
            options.perturbation_plan_file = need_value(index, "--perturbation-plan");
            if (options.perturbation_plan_file.empty())
                throw std::runtime_error("--perturbation-plan requires a file path");
        } else if (flag == "--snapshot-steps") {
            if (!options.snapshot_steps.empty())
                throw std::runtime_error("--snapshot-steps may only be specified once");
            const std::string list = need_value(index, "--snapshot-steps");
            if (list.empty())
                throw std::runtime_error("invalid snapshot-steps: empty value");
            for (const auto &field : split_comma(list)) {
                const unsigned step = parse_bounded_unsigned(
                    field, "snapshot-steps", 0, 999);
                if (std::find(options.snapshot_steps.begin(), options.snapshot_steps.end(),
                              step) != options.snapshot_steps.end())
                    throw std::runtime_error("duplicate snapshot step " +
                                             std::to_string(step));
                options.snapshot_steps.push_back(step);
            }
        } else if (flag == "--snapshot-stage") {
            if (!options.snapshot_stage.empty())
                throw std::runtime_error("--snapshot-stage may only be specified once");
            const std::string stage = need_value(index, "--snapshot-stage");
            if (stage != "state" && stage != "clean" && stage != "state_after")
                throw std::runtime_error(
                    "invalid snapshot-stage: " + stage +
                    " (expected state, clean or state_after)");
            options.snapshot_stage = stage;
        } else if (flag == "--snapshot-out") {
            if (!options.snapshot_out.empty())
                throw std::runtime_error("--snapshot-out may only be specified once");
            options.snapshot_out = need_value(index, "--snapshot-out");
            if (options.snapshot_out.empty())
                throw std::runtime_error("--snapshot-out requires a directory path");
        } else if (flag == "--features-out") {
            options.features_out = need_value(index, "--features-out");
        } else if (flag == "--stats-out") {
            options.stats_out = need_value(index, "--stats-out");
        } else if (flag == "--out") {
            options.out_dir = need_value(index, "--out");
        } else if (flag == "--condition-out") {
            options.condition_out = need_value(index, "--condition-out");
        } else if (flag == "--constraint-conflict-policy") {
            const std::string value = need_value(index, "--constraint-conflict-policy");
            auto parsed = kimodo::parse_constraint_conflict_policy(value);
            if (!parsed) throw std::runtime_error(parsed.error());
            options.conflict_policy = *parsed;
            options.conflict_policy_given = true;
        } else if (flag.starts_with("--constraint-conflict-policy=")) {
            const std::string_view value =
                flag.substr(std::string_view("--constraint-conflict-policy=").size());
            auto parsed = kimodo::parse_constraint_conflict_policy(value);
            if (!parsed)
                throw std::runtime_error(parsed.error());
            options.conflict_policy = *parsed;
            options.conflict_policy_given = true;
        } else if (flag == "--progress") {
            kimodo::detail::progress_mode mode = kimodo::detail::progress_mode::on;
            if (index + 1 < argc) {
                kimodo::detail::progress_mode candidate = mode;
                if (kimodo::detail::parse_progress_mode_value(argv[index + 1], candidate)) {
                    mode = candidate;
                    ++index;
                }
            }
            options.progress = mode;
            options.progress_given = true;
        } else if (flag == "--no-progress") {
            options.progress = kimodo::detail::progress_mode::off;
            options.progress_given = true;
        } else if (flag.starts_with("--progress=")) {
            const std::string_view value = flag.substr(std::string_view("--progress=").size());
            kimodo::detail::progress_mode mode = kimodo::detail::progress_mode::automatic;
            if (!kimodo::detail::parse_progress_mode_value(value, mode))
                throw std::runtime_error("invalid --progress value: " + std::string(value) +
                                         " (expected auto, on or off)");
            options.progress = mode;
            options.progress_given = true;
        } else if (flag == "--sequence" || flag == "--server") {
            throw std::runtime_error("use the positional form for --sequence/--server");
        } else {
            throw std::runtime_error("unknown option: " + std::string(flag));
        }
    }
    if (options.observed_raw && options.observed_normalized)
        throw std::runtime_error("--observed-raw and --observed-normalized are mutually exclusive");
    if (options.observed_file.empty() != options.mask_file.empty())
        throw std::runtime_error("--observed and --mask must be supplied together");
    if (options.snapshot_steps.empty() != options.snapshot_out.empty())
        throw std::runtime_error("--snapshot-steps and --snapshot-out must be supplied together");
    if (!options.snapshot_stage.empty() && options.snapshot_steps.empty())
        throw std::runtime_error("--snapshot-stage requires --snapshot-steps and --snapshot-out");
    for (const unsigned step : options.snapshot_steps)
        if (step >= options.steps)
            throw std::runtime_error("snapshot step " + std::to_string(step) +
                                     " is out of range (must be in 0.." +
                                     std::to_string(options.steps - 1) + ")");
    return options;
}

// Resolution rules mirror upstream kimodo/scripts/generate.py
// resolve_cfg_kwargs (M-13): weights are validated up front, including
// empty/extra lists, missing weights for an explicit type, and mutual
// exclusion of --cfg-weight with --text-cfg/--constraint-cfg.
[[nodiscard]] inline resolved_cfg resolve_cfg(const cli_options &options) {
    resolved_cfg result;
    for (const float weight : options.cfg_weights)
        if (!std::isfinite(weight))
            throw std::runtime_error("CFG weights must be finite");
    if (options.text_cfg && !std::isfinite(*options.text_cfg))
        throw std::runtime_error("CFG weights must be finite");
    if (options.constraint_cfg && !std::isfinite(*options.constraint_cfg))
        throw std::runtime_error("CFG weights must be finite");
    const bool has_cfg_weight = options.cfg_weight_given;
    const bool has_split_weights = options.text_cfg.has_value() || options.constraint_cfg.has_value();
    if (has_cfg_weight && has_split_weights)
        throw std::runtime_error("--cfg-weight cannot be combined with --text-cfg/--constraint-cfg");
    const bool has_any_weight = has_cfg_weight || has_split_weights;

    if (has_cfg_weight) {
        if (options.cfg_weights.empty())
            throw std::runtime_error("--cfg-weight requires one value (regular) or two values (separated)");
        if (options.cfg_weights.size() > 2)
            throw std::runtime_error("--cfg-weight accepts at most two values (regular: one, separated: two)");
    }

    if (options.cfg_type_given && options.cfg == kimodo::cfg_type::nocfg) {
        if (has_any_weight)
            throw std::runtime_error("nocfg forbids --cfg-weight/--text-cfg/--constraint-cfg");
        result.type = kimodo::cfg_type::nocfg;
        return result;
    }

    if (has_cfg_weight) {
        const std::size_t count = options.cfg_weights.size();
        if (options.cfg_type_given) {
            result.type = options.cfg;
            if (result.type == kimodo::cfg_type::regular) {
                if (count != 1)
                    throw std::runtime_error("--cfg-type regular requires exactly one --cfg-weight value");
                result.text = result.constraint = options.cfg_weights[0];
            } else {
                if (count != 2)
                    throw std::runtime_error("--cfg-type separated requires exactly two --cfg-weight values");
                result.text = options.cfg_weights[0];
                result.constraint = options.cfg_weights[1];
            }
        } else if (count == 1) {
            result.type = kimodo::cfg_type::regular;
            result.text = result.constraint = options.cfg_weights[0];
        } else {
            result.type = kimodo::cfg_type::separated;
            result.text = options.cfg_weights[0];
            result.constraint = options.cfg_weights[1];
        }
        return result;
    }

    if (has_split_weights) {
        if (options.cfg_type_given) {
            result.type = options.cfg;
            if (result.type == kimodo::cfg_type::regular) {
                const std::size_t count = (options.text_cfg ? 1U : 0U) +
                                          (options.constraint_cfg ? 1U : 0U);
                if (count != 1)
                    throw std::runtime_error("--cfg-type regular requires exactly one of --text-cfg/--constraint-cfg");
                result.text = result.constraint =
                    options.text_cfg ? *options.text_cfg : *options.constraint_cfg;
            } else {
                result.type = kimodo::cfg_type::separated;
                result.text = options.text_cfg.value_or(2.f);
                result.constraint = options.constraint_cfg.value_or(2.f);
            }
        } else {
            result.type = kimodo::cfg_type::separated;
            result.text = options.text_cfg.value_or(2.f);
            result.constraint = options.constraint_cfg.value_or(2.f);
        }
        return result;
    }

    if (options.cfg_type_given) {
        result.type = options.cfg;
        throw std::runtime_error(result.type == kimodo::cfg_type::regular
                                     ? "--cfg-type regular requires --cfg-weight with one value"
                                     : "--cfg-type separated requires --cfg-weight with two values");
    }
    result.type = kimodo::cfg_type::separated;
    result.text = 2.f;
    result.constraint = 2.f;
    return result;
}

// Progress mode precedence: an explicit CLI flag overrides KIMODO_PROGRESS;
// otherwise the environment value applies (default auto).  Server and legacy
// positional modes do not parse CLI progress flags and use the environment
// directly; server mode maps auto to off so a TTY-attached server stays quiet
// unless KIMODO_PROGRESS=on is given explicitly.
[[nodiscard]] inline kimodo::detail::progress_mode resolve_progress_mode(
    const cli_options &options, bool server_mode = false) {
    if (options.progress_given) return options.progress;
    return kimodo::detail::progress_mode_from_env(std::getenv("KIMODO_PROGRESS"), server_mode);
}

// Constraint conflict policy precedence: explicit CLI flag overrides
// KIMODO_CONSTRAINT_CONFLICT_POLICY; otherwise upstream_last_wins (the
// upstream-compatible default).  Resolved before any model load so an invalid
// environment value fails early.
[[nodiscard]] inline kimodo::constraint_conflict_policy
resolve_conflict_policy(const cli_options &options) {
    if (options.conflict_policy_given) return options.conflict_policy;
    const char *environment = std::getenv("KIMODO_CONSTRAINT_CONFLICT_POLICY");
    if (environment != nullptr && environment[0] != '\0') {
        auto parsed = kimodo::parse_constraint_conflict_policy(environment);
        if (!parsed)
            throw std::runtime_error(std::string("KIMODO_CONSTRAINT_CONFLICT_POLICY: ") + parsed.error());
        return *parsed;
    }
    return kimodo::constraint_conflict_policy::upstream_last_wins;
}

namespace detail {

[[nodiscard]] inline std::filesystem::path server_policy_absolute_normalized(
    const std::filesystem::path &path) {
    std::error_code error;
    const auto absolute = std::filesystem::absolute(path, error);
    if (error)
        throw std::runtime_error("cannot resolve path " + path.string() + ": " + error.message());
    std::error_code canonical_error;
    const auto canonical = std::filesystem::weakly_canonical(absolute, canonical_error);
    if (canonical_error) return absolute.lexically_normal();
    return canonical;
}

[[nodiscard]] inline bool server_policy_has_parent_reference(
    const std::filesystem::path &path) {
    const std::filesystem::path parent("..");
    for (const auto &part : path)
        if (part == parent) return true;
    return false;
}

[[nodiscard]] inline bool server_policy_path_within_or_equal(
    const std::filesystem::path &candidate, const std::filesystem::path &root) {
    auto root_part = root.begin();
    auto candidate_part = candidate.begin();
    for (; root_part != root.end(); ++root_part, ++candidate_part) {
        if (candidate_part == candidate.end() || *candidate_part != *root_part) return false;
    }
    return true;
}

inline void server_policy_reject_path_text(const std::string &text, const char *what) {
    if (text.empty()) throw std::runtime_error(std::string(what) + " path must not be empty");
    if (text.find('\0') != std::string::npos)
        throw std::runtime_error(std::string(what) + " path contains a NUL byte");
    const std::filesystem::path raw(text);
    if (server_policy_has_parent_reference(raw))
        throw std::runtime_error(std::string(what) + " path traversal is not allowed: " + text);
}

} // namespace detail

// Path policy for the newline-delimited --server protocol.  Request lines are
// untrusted client input: they may not read arbitrary prompt files or write
// motion outputs anywhere outside the allowed root.  The default allowed root
// is the server process working directory; KIMODO_SERVER_ALLOWED_ROOT replaces
// it with one explicit directory (relative values are resolved against the
// working directory).  Paths are lexically checked for "..", resolved through
// existing symlinks with weakly_canonical(), and confined to the root by path
// components.  Output directories may be the root or a descendant; prompt
// paths must name regular files inside the root.
class server_path_policy {
public:
    explicit server_path_policy(std::filesystem::path allowed_root) {
        if (allowed_root.empty())
            throw std::runtime_error("server allowed root must not be empty");
        root_ = detail::server_policy_absolute_normalized(allowed_root);
        if (root_.empty()) root_ = std::filesystem::path(".");
    }

    [[nodiscard]] static server_path_policy from_environment() {
        const char *value = std::getenv("KIMODO_SERVER_ALLOWED_ROOT");
        if (value && *value) return server_path_policy(std::filesystem::path(value));
        std::error_code error;
        const auto working_directory = std::filesystem::current_path(error);
        if (error)
            throw std::runtime_error("cannot determine server allowed root: " + error.message());
        return server_path_policy(working_directory);
    }

    [[nodiscard]] const std::filesystem::path &root() const noexcept { return root_; }

    [[nodiscard]] std::filesystem::path resolve_output_directory(const std::string &text) const {
        detail::server_policy_reject_path_text(text, "server output directory");
        const auto candidate =
            detail::server_policy_absolute_normalized(std::filesystem::path(text));
        if (!detail::server_policy_path_within_or_equal(candidate, root_))
            throw std::runtime_error("server output directory is outside the allowed server root (" +
                                     root_.string() + "): " + text);
        std::error_code error;
        const auto status = std::filesystem::status(candidate, error);
        if (!error && std::filesystem::exists(status) && !std::filesystem::is_directory(status))
            throw std::runtime_error("server output path exists and is not a directory: " + text);
        for (auto ancestor = candidate.parent_path(); !ancestor.empty();
             ancestor = ancestor.parent_path()) {
            std::error_code ancestor_error;
            const auto ancestor_status = std::filesystem::status(ancestor, ancestor_error);
            if (ancestor_error || !std::filesystem::exists(ancestor_status)) continue;
            if (!std::filesystem::is_directory(ancestor_status))
                throw std::runtime_error("server output path parent is not a directory: " + text);
            break;
        }
        return candidate;
    }

    [[nodiscard]] std::filesystem::path resolve_prompt_file(const std::string &text) const {
        detail::server_policy_reject_path_text(text, "server prompt file");
        const auto candidate =
            detail::server_policy_absolute_normalized(std::filesystem::path(text));
        if (!detail::server_policy_path_within_or_equal(candidate, root_))
            throw std::runtime_error("server prompt file is outside the allowed server root (" +
                                     root_.string() + "): " + text);
        std::error_code error;
        if (!std::filesystem::is_regular_file(candidate, error))
            throw std::runtime_error("server prompt path is not a regular file: " + text);
        const auto size = std::filesystem::file_size(candidate, error);
        if (error)
            throw std::runtime_error("cannot inspect server prompt file: " + text);
        // LLM2Vec prompts are capped at 511 tokens; a 1 MiB ceiling keeps a
        // malformed request from reading an arbitrary large in-root file.
        constexpr std::uintmax_t maximum_prompt_bytes = 1u << 20;
        if (size > maximum_prompt_bytes)
            throw std::runtime_error("server prompt file is too large: " + text);
        return candidate;
    }

private:
    std::filesystem::path root_;
};

} // namespace kimodo_cli
