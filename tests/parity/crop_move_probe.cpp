// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T9 parity probe: exercise the library-level crop_move() API (the per-segment
// constraint cropping used by the multi-prompt path) against the vendored
// upstream Python <class>.crop_move(start, end).  kmd-constraint-dump only
// evaluates whole constraint lists, so the JSON case matrix of
// gen_reference.py cannot reach crop_move; this probe mirrors the production
// call sequence in src/model.cpp (load_constraints_lst -> crop_move for every
// constraint -> create_conditions on the cropped list) and writes the
// resulting raw and normalized observed/mask buffers for the Python driver to
// compare.
//
// compile (done by tests/parity/compare.py):
//   g++ -std=c++23 -O2 -I src/constraint -I third_party crop_move_probe.cpp
//       -L <build>/src/constraint -lkimodo_constraint -o <work>/crop_move_probe
//
// usage:
//   crop_move_probe --evaluate <skeleton> <constraints.json> <start> <end> <output-directory>
//                      [--mean mean.f32] [--std std.f32]
//   crop_move_probe --reject-cross-skeleton <resolved-skeleton> <constraints.json>
//                      <foreign-skeleton> <start> <end>
//
// --evaluate writes observed_raw.f32, mask_raw.f32, observed_norm.f32 and
// mask_norm.f32 (<frames * motion_dim> f32 each) into <output-directory>.
// Without --mean/--std the canonical statistics of kmd-constraint-dump are
// used.  Exit codes: 0 success, 2 usage error, 3 structured library error
// (message on stdout), 4 output failure.  --reject-cross-skeleton exits 3
// with the library error when the cross-skeleton crop is rejected (the
// expected outcome) and 0 with "UNEXPECTED_OK" when it is accepted.
//

#include <charconv>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "conditioning.hpp"
#include "skeleton_data.hpp"

namespace {

namespace fs = std::filesystem;

std::expected<std::int64_t, std::string> parse_integer(std::string_view text) {
    std::int64_t value = 0;
    const char* first = text.data();
    const char* last = first + text.size();
    const auto parsed = std::from_chars(first, last, value);
    if (parsed.ec != std::errc() || parsed.ptr != last) {
        return std::unexpected("invalid integer argument: " + std::string(text));
    }
    return value;
}

std::expected<std::vector<float>, std::string> read_float_buffer(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return std::unexpected("cannot open " + path.string());
    }
    std::string bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (bytes.size() % sizeof(float) != 0) {
        return std::unexpected("size of " + path.string() + " is not a multiple of four bytes");
    }
    std::vector<float> values(bytes.size() / sizeof(float));
    for (std::size_t index = 0; index < values.size(); ++index) {
        std::memcpy(&values[index], bytes.data() + index * sizeof(float), sizeof(float));
    }
    return values;
}

bool write_float_buffer(const fs::path& path, std::span<const float> values) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output.write(reinterpret_cast<const char*>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
    return static_cast<bool>(output);
}

std::string read_whole_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

void print_usage() {
    std::fprintf(
        stderr,
        "usage: crop_move_probe --evaluate <skeleton> <constraints.json> <start> <end> <output-directory>\n"
        "                      [--mean mean.f32] [--std std.f32]\n"
        "       crop_move_probe --reject-cross-skeleton <resolved-skeleton> <constraints.json> "
        "<foreign-skeleton> <start> <end>\n");
}

struct crop_window {
    std::int64_t start = 0;
    std::int64_t end = 0;
};

std::expected<crop_window, std::string> parse_crop_window(std::string_view start_text, std::string_view end_text) {
    const auto start = parse_integer(start_text);
    const auto end = parse_integer(end_text);
    if (!start) {
        return std::unexpected(start.error());
    }
    if (!end) {
        return std::unexpected(end.error());
    }
    if (*start < 0 || *end <= *start) {
        return std::unexpected("crop window must satisfy 0 <= start < end");
    }
    return crop_window{*start, *end};
}

const kimodo::detail::skeleton_data* require_skeleton(std::string_view key) {
    const auto* skeleton = kimodo::detail::find_skeleton_data(key);
    if (skeleton == nullptr) {
        std::fprintf(stderr, "unknown skeleton %.*s\n", static_cast<int>(key.size()), key.data());
    }
    return skeleton;
}

// Load the whole-sequence constraint document and crop every constraint to
// the requested window, exactly like the per-segment step of the multi-prompt
// generation loop.
std::expected<std::vector<kimodo::detail::constraint_set>, std::string>
load_and_crop(const kimodo::detail::skeleton_data& skeleton, const fs::path& constraints_path,
              const crop_window& window) {
    const std::string json_text = read_whole_file(constraints_path);
    if (json_text.empty()) {
        return std::unexpected("cannot read constraints JSON " + constraints_path.string());
    }
    auto constraints = kimodo::detail::load_constraints_lst(skeleton, json_text);
    if (!constraints) {
        return std::unexpected(constraints.error());
    }
    std::vector<kimodo::detail::constraint_set> cropped;
    cropped.reserve(constraints->size());
    for (const auto& constraint : *constraints) {
        auto one = kimodo::detail::crop_move(skeleton, constraint, window.start, window.end);
        if (!one) {
            return std::unexpected(one.error());
        }
        cropped.push_back(std::move(*one));
    }
    return cropped;
}

int evaluate(const std::vector<std::string_view>& arguments) {
    fs::path mean_path;
    fs::path std_path;
    std::size_t index = 6;
    while (index + 1 < arguments.size()) {
        if (arguments[index] == "--mean") {
            mean_path = arguments[index + 1];
        } else if (arguments[index] == "--std") {
            std_path = arguments[index + 1];
        } else {
            print_usage();
            return 2;
        }
        index += 2;
    }
    if (index != arguments.size() || !mean_path.empty() != !std_path.empty()) {
        print_usage();
        return 2;
    }
    const auto window = parse_crop_window(arguments[3], arguments[4]);
    if (!window) {
        std::fprintf(stderr, "%s\n", window.error().c_str());
        return 2;
    }
    const auto* skeleton = require_skeleton(arguments[1]);
    if (skeleton == nullptr) {
        return 2;
    }
    const fs::path constraints_path(arguments[2]);
    const fs::path output_directory(arguments[5]);

    auto cropped = load_and_crop(*skeleton, constraints_path, *window);
    if (!cropped) {
        std::printf("%s\n", cropped.error().c_str());
        return 3;
    }
    std::size_t selected_frames = 0;
    for (const auto& constraint : *cropped) {
        selected_frames += constraint.frame_indices.size();
    }

    const std::size_t motion_dim = kimodo::detail::make_motion_feature_layout(*skeleton).motion_dim;
    kimodo::detail::feature_stats stats = kimodo::detail::canonical_feature_stats(motion_dim);
    if (!mean_path.empty()) {
        auto mean = read_float_buffer(mean_path);
        if (!mean) {
            std::fprintf(stderr, "%s\n", mean.error().c_str());
            return 2;
        }
        auto deviation = read_float_buffer(std_path);
        if (!deviation) {
            std::fprintf(stderr, "%s\n", deviation.error().c_str());
            return 2;
        }
        if (auto valid = kimodo::detail::validate_feature_stats(*mean, *deviation, motion_dim); !valid) {
            std::fprintf(stderr, "%s\n", valid.error().c_str());
            return 2;
        }
        stats.mean = std::move(*mean);
        stats.std = std::move(*deviation);
    }
    if (window->end - window->start > static_cast<std::int64_t>(kimodo::detail::kMaxConditionFrames)) {
        std::fprintf(stderr, "crop window is longer than the condition frame limit\n");
        return 2;
    }
    const std::uint32_t segment_frames = static_cast<std::uint32_t>(window->end - window->start);
    const std::span<const kimodo::detail::constraint_set> constraint_view(*cropped);
    for (const bool is_normalized : {false, true}) {
        auto condition = kimodo::detail::create_conditions(
            *skeleton, constraint_view, segment_frames, is_normalized, stats.mean, stats.std);
        if (!condition) {
            std::printf("%s\n", condition.error().c_str());
            return 3;
        }
        const char* observed_name = is_normalized ? "observed_norm.f32" : "observed_raw.f32";
        const char* mask_name = is_normalized ? "mask_norm.f32" : "mask_raw.f32";
        if (!write_float_buffer(output_directory / observed_name, condition->observed) ||
            !write_float_buffer(output_directory / mask_name, condition->mask)) {
            std::fprintf(stderr, "cannot write the output buffers\n");
            return 4;
        }
        if (is_normalized) {
            std::printf("frames=%u motion_dim=%zu constraints=%zu selected_frames=%zu mask_true=%zu\n",
                        condition->frames, static_cast<std::size_t>(condition->motion_dim), cropped->size(),
                        selected_frames, condition->mask_true_count());
        }
    }
    return 0;
}

int reject_cross_skeleton(const std::vector<std::string_view>& arguments) {
    const auto window = parse_crop_window(arguments[4], arguments[5]);
    if (!window) {
        std::fprintf(stderr, "%s\n", window.error().c_str());
        return 2;
    }
    const auto* resolved_skeleton = require_skeleton(arguments[1]);
    const auto* foreign_skeleton = require_skeleton(arguments[3]);
    if (resolved_skeleton == nullptr || foreign_skeleton == nullptr) {
        return 2;
    }
    if (resolved_skeleton->key == foreign_skeleton->key) {
        std::fprintf(stderr, "the foreign skeleton must differ from the resolved skeleton\n");
        return 2;
    }
    auto constraints = load_and_crop(*resolved_skeleton, fs::path(arguments[2]), *window);
    if (!constraints) {
        std::printf("%s\n", constraints.error().c_str());
        return 3;
    }
    if (constraints->empty()) {
        std::printf("the constraint list is empty; nothing to crop against a foreign skeleton\n");
        return 3;
    }
    // Upstream binds every constraint set to its own skeleton and has no
    // cross-skeleton call; the C++ port must reject the reuse with a
    // structured error instead of indexing with a foreign joint stride.
    const auto cropped = kimodo::detail::crop_move(*foreign_skeleton, constraints->front(), window->start, window->end);
    if (!cropped) {
        std::printf("%s\n", cropped.error().c_str());
        return 3;
    }
    std::printf("UNEXPECTED_OK: cross-skeleton crop_move was accepted\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<std::string_view> arguments(argv + 1, argv + argc);
    if (arguments.size() >= 6 && arguments[0] == "--evaluate") {
        return evaluate(arguments);
    }
    if (arguments.size() == 6 && arguments[0] == "--reject-cross-skeleton") {
        return reject_cross_skeleton(arguments);
    }
    print_usage();
    return 2;
}
