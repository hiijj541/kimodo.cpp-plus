// SPDX-License-Identifier: Apache-2.0
// Command-line option parsing and CFG-environment resolution for kmd-generate.
//
// This header is deliberately free of GGML dependencies so the parser and the
// upstream CFG resolution rules can be unit-tested on model-free/no-GGML
// builds (L-047) and reused by the CLI translation unit.
#pragma once

#include <kimodo/kimodo.hpp>

#include "parse_count.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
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
    std::string features_out;
    std::string stats_out;
    std::string out_dir;
    std::string condition_out;
    std::vector<unsigned> num_frames;
    bool multi_prompt = false;
    unsigned transition_frames = 5;
    unsigned frames = 0;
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

[[nodiscard]] inline float parse_float_arg(const std::string &text, const char *what) {
    std::size_t consumed = 0;
    float value = 0.f;
    try {
        value = std::stof(text, &consumed);
    } catch (const std::exception &) {
        throw std::runtime_error(std::string("invalid ") + what + ": " + text);
    }
    if (consumed != text.size())
        throw std::runtime_error(std::string("invalid ") + what + ": " + text);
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
                parse_unsigned(need_value(index, "--num-transition-frames"),
                               "num-transition-frames");
        } else if (flag == "--embedding") {
            options.embedding_file = need_value(index, "--embedding");
        } else if (flag == "--frames") {
            options.frames = parse_unsigned(need_value(index, "--frames"), "frames");
        } else if (flag == "--num-frames") {
            const std::string list = need_value(index, "--num-frames");
            if (list.empty())
                throw std::runtime_error("invalid num-frames: empty value");
            for (const auto &field : split_comma(list))
                options.num_frames.push_back(parse_unsigned(field, "num-frames"));
        } else if (flag == "--num-samples") {
            options.num_samples = parse_unsigned(need_value(index, "--num-samples"), "num-samples");
        } else if (flag == "--steps" || flag == "--diffusion-steps") {
            options.steps = parse_unsigned(need_value(index, flag == "--steps" ? "--steps" : "--diffusion-steps"), "steps");
        } else if (flag == "--seed") {
            const std::string value = need_value(index, "--seed");
            options.seed = kimodo::detail::parse_count_or_throw<std::uint64_t>(value, "seed");
        } else if (flag == "--cfg-type") {
            auto parsed = kimodo::parse_cfg_type(need_value(index, "--cfg-type"));
            if (!parsed) throw std::runtime_error(parsed.error());
            options.cfg_type_given = true;
            options.cfg = *parsed;
        } else if (flag == "--cfg-weight") {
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
        } else if (flag == "--features-out") {
            options.features_out = need_value(index, "--features-out");
        } else if (flag == "--stats-out") {
            options.stats_out = need_value(index, "--stats-out");
        } else if (flag == "--out") {
            options.out_dir = need_value(index, "--out");
        } else if (flag == "--condition-out") {
            options.condition_out = need_value(index, "--condition-out");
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
    return options;
}

// Resolution rules mirror upstream kimodo/scripts/generate.py
// resolve_cfg_kwargs (M-13): weights are validated up front, including
// empty/extra lists, missing weights for an explicit type, and mutual
// exclusion of --cfg-weight with --text-cfg/--constraint-cfg.
[[nodiscard]] inline resolved_cfg resolve_cfg(const cli_options &options) {
    resolved_cfg result;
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

} // namespace kimodo_cli
