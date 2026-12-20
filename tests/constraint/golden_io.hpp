// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-License-Identifier: Apache-2.0
//
// Tiny golden-data reader / comparison harness shared by the constraint module
// tests. Golden files are raw little-endian f32 / i32 buffers produced by
// tools/gen_fk_golden.py (see tests/constraint/data/manifest.json).

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kimodo::test {

namespace detail {

inline std::vector<unsigned char> read_file(const std::filesystem::path& path, std::size_t expected_bytes) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open golden file: " + path.string());
    }
    std::vector<unsigned char> bytes(expected_bytes);
    if (expected_bytes > 0) {
        stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(expected_bytes));
    }
    if (stream.gcount() != static_cast<std::streamsize>(expected_bytes)) {
        throw std::runtime_error("golden file shorter than expected: " + path.string() + " (expected " +
                                 std::to_string(expected_bytes) + " bytes)");
    }
    char extra = 0;
    if (stream.get(extra)) {
        throw std::runtime_error("golden file longer than expected: " + path.string());
    }
    return bytes;
}

} // namespace detail

// Exact mask comparison (L-026): masks are f32 0/1 values.  Require both sides
// to be finite exact 0/1 numbers and compare the raw bits, so a corrupt 0.5 or
// NaN value cannot compare equal after booleanization and -0.0 vs +0.0 is not
// silently treated as bit-identical.
inline std::size_t exact_mask_mismatches(std::span<const float> expected,
                                         std::span<const float> actual) {
    if (expected.size() != actual.size()) {
        return expected.size() > actual.size() ? expected.size() : actual.size() + 1;
    }
    std::size_t mismatches = 0;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const bool expected_valid = expected[index] == 0.0F || expected[index] == 1.0F;
        const bool actual_valid = actual[index] == 0.0F || actual[index] == 1.0F;
        const bool equal_bits = std::memcmp(&expected[index], &actual[index], sizeof(float)) == 0;
        if (!(expected_valid && actual_valid && equal_bits)) ++mismatches;
    }
    return mismatches;
}

class golden_dir {
  public:
    explicit golden_dir(std::filesystem::path root) : root_(std::move(root)) {}

    [[nodiscard]] const std::filesystem::path& root() const noexcept { return root_; }

    [[nodiscard]] std::vector<float> f32(const std::string& name, std::size_t expected_values) const {
        const std::vector<unsigned char> bytes = detail::read_file(root_ / name, expected_values * sizeof(float));
        std::vector<float> values(expected_values);
        for (std::size_t index = 0; index < expected_values; ++index) {
            std::uint32_t raw = 0;
            for (std::size_t byte = 0; byte < 4; ++byte) {
                raw |= static_cast<std::uint32_t>(bytes[index * 4 + byte]) << (8 * byte);
            }
            float value = 0.0F;
            static_assert(sizeof(float) == 4);
            std::memcpy(&value, &raw, sizeof(value));
            values[index] = value;
        }
        return values;
    }

    [[nodiscard]] std::vector<int> i32(const std::string& name, std::size_t expected_values) const {
        const std::vector<unsigned char> bytes = detail::read_file(root_ / name, expected_values * sizeof(std::int32_t));
        std::vector<int> values(expected_values);
        for (std::size_t index = 0; index < expected_values; ++index) {
            std::uint32_t raw = 0;
            for (std::size_t byte = 0; byte < 4; ++byte) {
                raw |= static_cast<std::uint32_t>(bytes[index * 4 + byte]) << (8 * byte);
            }
            std::int32_t value = 0;
            std::memcpy(&value, &raw, sizeof(value));
            values[index] = static_cast<int>(value);
        }
        return values;
    }

  // Reads every f32 / i32 value in the file (shape taken from the file size).
    [[nodiscard]] std::vector<float> f32_all(const std::string& name) const {
        const std::size_t bytes = file_size(name);
        if (bytes % 4 != 0) {
            throw std::runtime_error("golden file size is not a multiple of 4: " + name);
        }
        return f32(name, bytes / 4);
    }

    [[nodiscard]] std::vector<int> i32_all(const std::string& name) const {
        const std::size_t bytes = file_size(name);
        if (bytes % 4 != 0) {
            throw std::runtime_error("golden file size is not a multiple of 4: " + name);
        }
        return i32(name, bytes / 4);
    }

    [[nodiscard]] std::size_t file_size(const std::string& name) const {
        const std::filesystem::path path = root_ / name;
        std::error_code error;
        const std::uintmax_t bytes = std::filesystem::file_size(path, error);
        if (error) {
            throw std::runtime_error("cannot stat golden file: " + path.string());
        }
        return static_cast<std::size_t>(bytes);
    }

  private:
    std::filesystem::path root_;
};

struct float_diff {
    float max_abs = 0.0F;
    std::size_t max_index = 0;
    std::size_t count = 0;
    // Number of positions where either side is NaN or infinite.  A NaN
    // difference makes every comparison false, so a NaN-vs-finite regression
    // would otherwise look like max_abs == 0; callers must require zero here.
    std::size_t non_finite = 0;
};

[[nodiscard]] inline float_diff max_abs_diff(std::span<const float> actual, std::span<const float> expected) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error("max_abs_diff: size mismatch (" + std::to_string(actual.size()) + " vs " +
                                 std::to_string(expected.size()) + ")");
    }
    float_diff result;
    result.count = actual.size();
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual[index]) || !std::isfinite(expected[index])) {
            if (result.non_finite == 0) {
                result.max_index = index;
            }
            ++result.non_finite;
            continue;
        }
        const float difference = std::fabs(actual[index] - expected[index]);
        if (difference > result.max_abs) {
            result.max_abs = difference;
            result.max_index = index;
        }
    }
    if (result.non_finite != 0) {
        result.max_abs = std::numeric_limits<float>::infinity();
    }
    return result;
}

class test_reporter {
  public:
    void check(bool condition, const std::string& message) {
        ++checks_;
        if (condition) {
            std::printf("[ ok ] %s" "\n", message.c_str());
        } else {
            ++failures_;
            std::printf("[FAIL] %s" "\n", message.c_str());
        }
    }

    // Compares two f32 buffers, reports the max absolute error and records a
    // failure when it exceeds the tolerance.
    void check_close(std::span<const float> actual, std::span<const float> expected, float tolerance,
                     const std::string& label) {
        const float_diff diff = max_abs_diff(actual, expected);
        const bool ok = diff.non_finite == 0 && diff.max_abs <= tolerance;
        ++checks_;
        if (ok) {
            std::printf("[ ok ] %s: max_abs=%.3e non_finite=0 (index %zu, tolerance %.1e)" "\n", label.c_str(),
                        static_cast<double>(diff.max_abs), diff.max_index, static_cast<double>(tolerance));
        } else {
            ++failures_;
            std::printf("[FAIL] %s: max_abs=%.3e non_finite=%zu at index %zu (actual %.9g vs expected %.9g), "
                        "tolerance %.1e" "\n",
                        label.c_str(), static_cast<double>(diff.max_abs), diff.non_finite, diff.max_index,
                        static_cast<double>(actual[diff.max_index]), static_cast<double>(expected[diff.max_index]),
                        static_cast<double>(tolerance));
        }
    }

    void check_ints(std::span<const int> actual, std::span<const int> expected, const std::string& label) {
        ++checks_;
        if (actual.size() != expected.size()) {
            ++failures_;
            std::printf("[FAIL] %s: size mismatch %zu vs %zu" "\n", label.c_str(), actual.size(), expected.size());
            return;
        }
        for (std::size_t index = 0; index < actual.size(); ++index) {
            if (actual[index] != expected[index]) {
                ++failures_;
                std::printf("[FAIL] %s: index %zu actual %d expected %d" "\n", label.c_str(), index, actual[index],
                            expected[index]);
                return;
            }
        }
        std::printf("[ ok ] %s (%zu values)" "\n", label.c_str(), actual.size());
    }

    [[nodiscard]] int finish(const char* suite) const {
        if (failures_ == 0) {
            std::printf("%s: PASS (%d checks)" "\n", suite, checks_);
            return 0;
        }
        std::printf("%s: FAIL (%d/%d checks failed)" "\n", suite, failures_, checks_);
        return 1;
    }

    [[nodiscard]] int failures() const noexcept { return failures_; }
    [[nodiscard]] int checks() const noexcept { return checks_; }

  private:
    int checks_ = 0;
    int failures_ = 0;
};

inline std::filesystem::path data_dir_from_args(int argc, char** argv, const char* default_relative) {
    if (argc > 1) {
        return std::filesystem::path(argv[1]);
    }
    return std::filesystem::path(default_relative);
}

} // namespace kimodo::test
