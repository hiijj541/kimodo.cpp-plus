// SPDX-License-Identifier: Apache-2.0
#include "perturbation.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <expected>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace kimodo::detail {
namespace {

using json = nlohmann::json;

constexpr std::size_t kMaxJsonNestingDepth = 256;
constexpr std::size_t kMaxPerturbationEntries = maximum_perturbation_entries;
constexpr std::size_t kMaxSnapshotSteps = maximum_snapshot_steps;

// Iterative pre-scan so deeply nested hostile JSON cannot overflow the stack
// inside nlohmann::json::parse (same policy as constraints JSON).
std::expected<void, std::string> validate_json_nesting(std::string_view text) {
    std::size_t depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (const char character : text) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (character == '\\') {
                escaped = true;
            } else if (character == '"') {
                in_string = false;
            }
            continue;
        }
        if (character == '"') {
            in_string = true;
        } else if (character == '{' || character == '[') {
            ++depth;
            if (depth > kMaxJsonNestingDepth)
                return std::unexpected("perturbation plan JSON is nested too deeply");
        } else if (character == '}' || character == ']') {
            if (depth > 0) --depth;
        }
    }
    return {};
}

bool is_safe_token(std::string_view text) noexcept {
    if (text.empty()) return false;
    for (const char character : text) {
        const bool alpha = (character >= 'a' && character <= 'z') ||
                           (character >= 'A' && character <= 'Z');
        const bool digit = character >= '0' && character <= '9';
        if (!alpha && !digit && character != '_' && character != '-' && character != '.')
            return false;
    }
    return text != "." && text != "..";
}

std::expected<void, std::string> reject_unknown_keys(
    const json &object, std::initializer_list<std::string_view> allowed,
    const std::string &where) {
    for (auto iterator = object.begin(); iterator != object.end(); ++iterator) {
        const std::string &key = iterator.key();
        const bool known = std::any_of(
            allowed.begin(), allowed.end(),
            [&](std::string_view candidate) { return candidate == key; });
        if (!known)
            return std::unexpected(where + ": unknown field \"" + key + "\"");
    }
    return {};
}

std::expected<float, std::string> parse_finite_float(const json &value,
                                                     const std::string &where) {
    if (!value.is_number())
        return std::unexpected(where + " must be a finite number");
    const double widened = value.get<double>();
    if (!std::isfinite(widened))
        return std::unexpected(where + " must be a finite number");
    const float narrowed = static_cast<float>(widened);
    if (!std::isfinite(narrowed))
        return std::unexpected(where + " is outside the finite F32 range");
    return narrowed;
}

std::expected<std::vector<float>, std::string> parse_broadcast_parameter(
    const json &value, const std::string &where) {
    if (value.is_number()) {
        auto scalar = parse_finite_float(value, where);
        if (!scalar) return std::unexpected(scalar.error());
        return std::vector<float>{*scalar};
    }
    if (!value.is_array())
        return std::unexpected(where + " must be a number or an array of numbers");
    if (value.empty())
        return std::unexpected(where + " must not be empty");
    std::vector<float> result;
    result.reserve(value.size());
    for (std::size_t index = 0; index < value.size(); ++index) {
        const auto parsed = parse_finite_float(value[index],
                                               where + "[" + std::to_string(index) + "]");
        if (!parsed) return std::unexpected(parsed.error());
        result.push_back(*parsed);
    }
    return result;
}

std::expected<std::uint64_t, std::string> parse_unsigned_integer(
    const json &value, const std::string &where) {
    if (value.is_number_unsigned())
        return value.get<std::uint64_t>();
    if (value.is_number_integer()) {
        const auto signed_value = value.get<std::int64_t>();
        if (signed_value < 0)
            return std::unexpected(where + " must be a non-negative integer");
        return static_cast<std::uint64_t>(signed_value);
    }
    return std::unexpected(where + " must be a non-negative integer");
}

std::expected<unsigned, std::string> parse_step_index(const json &value,
                                                      const std::string &where,
                                                      unsigned steps) {
    auto parsed = parse_unsigned_integer(value, where);
    if (!parsed) return std::unexpected(parsed.error());
    if (*parsed >= static_cast<std::uint64_t>(steps))
        return std::unexpected(where + "=" + std::to_string(*parsed) +
                               " is out of range (must be in 0.." +
                               std::to_string(steps == 0 ? 0 : steps - 1) + ")");
    return static_cast<unsigned>(*parsed);
}

struct noise_file_stat {
    std::string path;
    std::size_t bytes = 0;
};

// Inspect a referenced noise file without allocating its payload.  Size is
// checked against the per-file and remaining aggregate budgets before any read
// so a tiny plan cannot trigger a giant allocation from a huge/sparse file.
std::expected<noise_file_stat, std::string> inspect_f32_noise_file(
    const std::string &path, const std::string &where,
    std::size_t remaining_total_bytes) {
    if (path.empty()) return std::unexpected(where + ": file path must not be empty");
    if (path.find('\0') != std::string::npos)
        return std::unexpected(where + ": file path contains a NUL byte");
    std::error_code status_error;
    const auto status = std::filesystem::status(path, status_error);
    if (!status_error && std::filesystem::is_directory(status))
        return std::unexpected(where + ": noise file is a directory: " + path);
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) return std::unexpected(where + ": cannot read noise file " + path);
    const auto bytes = input.tellg();
    if (bytes < 0)
        return std::unexpected(where + ": cannot determine size of noise file " + path);
    const std::uint64_t unsigned_bytes = static_cast<std::uint64_t>(bytes);
    if (unsigned_bytes > static_cast<std::uint64_t>(maximum_noise_file_bytes))
        return std::unexpected(where + ": noise file " + path + " is " +
                               std::to_string(unsigned_bytes) +
                               " bytes; the per-file limit is " +
                               std::to_string(maximum_noise_file_bytes) + " bytes");
    if (unsigned_bytes == 0)
        return std::unexpected(where + ": noise file is empty: " + path);
    if (unsigned_bytes % sizeof(float) != 0)
        return std::unexpected(where + ": invalid F32 noise file " + path +
                               " (size must be a positive multiple of 4 bytes)");
    if (unsigned_bytes > static_cast<std::uint64_t>(remaining_total_bytes))
        return std::unexpected(where + ": noise file " + path + " is " +
                               std::to_string(unsigned_bytes) +
                               " bytes; loading it would exceed the total plan noise "
                               "payload limit of " +
                               std::to_string(maximum_total_noise_bytes) + " bytes");
    return noise_file_stat{path, static_cast<std::size_t>(unsigned_bytes)};
}

std::expected<std::vector<float>, std::string> read_f32_noise_file(
    const noise_file_stat &file, const std::string &where) {
    std::ifstream input(file.path, std::ios::binary | std::ios::ate);
    if (!input) return std::unexpected(where + ": cannot read noise file " + file.path);
    const auto current = input.tellg();
    if (current < 0 || static_cast<std::uint64_t>(current) != file.bytes)
        return std::unexpected(where + ": noise file changed while reading: " + file.path);
    const std::size_t count = file.bytes / sizeof(float);
    std::vector<float> values(count);
    input.seekg(0);
    input.read(reinterpret_cast<char *>(values.data()),
               static_cast<std::streamsize>(file.bytes));
    if (!input)
        return std::unexpected(where + ": short read of noise file " + file.path);
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (!std::isfinite(values[index]))
            return std::unexpected(where + ": noise file " + file.path +
                                   " contains a non-finite value at index " +
                                   std::to_string(index));
    }
    return values;
}

std::expected<perturbation_target, std::string> parse_target_value(
    const json &value, const std::string &where) {
    if (!value.is_string())
        return std::unexpected(where + " must be a string");
    const std::string name = value.get<std::string>();
    if (name == "state") return perturbation_target::state;
    if (name == "clean") return perturbation_target::clean;
    if (name == "state_after") return perturbation_target::state_after;
    return std::unexpected(where + "=\"" + name +
                           "\" is unknown (expected state, clean or state_after)");
}

std::expected<perturbation_kind, std::string> parse_kind_value(
    const json &value, const std::string &where) {
    if (!value.is_string())
        return std::unexpected(where + " must be a string");
    const std::string name = value.get<std::string>();
    if (name == "noise_file") return perturbation_kind::noise_file;
    if (name == "gaussian") return perturbation_kind::gaussian;
    if (name == "bias") return perturbation_kind::bias;
    if (name == "scale") return perturbation_kind::scale;
    if (name == "affine") return perturbation_kind::affine;
    return std::unexpected(where + "=\"" + name +
                           "\" is unknown (expected noise_file, gaussian, bias, scale or affine)");
}

std::expected<perturbation_operation, std::string> parse_operation(
    const json &entry, std::size_t index, unsigned steps) {
    const std::string where = "perturbations[" + std::to_string(index) + "]";
    if (!entry.is_object())
        return std::unexpected(where + " must be an object");
    auto target = entry.contains("target")
                      ? parse_target_value(entry.at("target"), where + ".target")
                      : std::expected<perturbation_target, std::string>(
                            std::unexpected(where + ": missing target"));
    if (!target) return std::unexpected(target.error());
    auto kind = entry.contains("kind")
                    ? parse_kind_value(entry.at("kind"), where + ".kind")
                    : std::expected<perturbation_kind, std::string>(
                          std::unexpected(where + ": missing kind"));
    if (!kind) return std::unexpected(kind.error());
    auto step = entry.contains("step")
                    ? parse_step_index(entry.at("step"), where + ".step", steps)
                    : std::expected<unsigned, std::string>(
                          std::unexpected(where + ": missing step"));
    if (!step) return std::unexpected(step.error());

    perturbation_operation operation;
    operation.step = *step;
    operation.target = *target;
    operation.kind = *kind;
    switch (*kind) {
        case perturbation_kind::noise_file: {
            auto keys = reject_unknown_keys(
                entry, {"step", "target", "kind", "file", "scale", "bias"}, where);
            if (!keys) return std::unexpected(keys.error());
            if (!entry.contains("file"))
                return std::unexpected(where + ": kind noise_file requires file");
            if (!entry.at("file").is_string())
                return std::unexpected(where + ".file must be a string");
            // Resolved in a second pass after the whole plan (and its aggregate
            // noise payload budget) has been inspected without reading files.
            operation.noise_path = entry.at("file").get<std::string>();
            if (operation.noise_path.empty())
                return std::unexpected(where + ".file: file path must not be empty");
            if (operation.noise_path.find('\0') != std::string::npos)
                return std::unexpected(where + ".file: file path contains a NUL byte");
            if (entry.contains("scale")) {
                auto parsed = parse_broadcast_parameter(entry.at("scale"), where + ".scale");
                if (!parsed) return std::unexpected(parsed.error());
                operation.scale = std::move(*parsed);
            }
            if (entry.contains("bias")) {
                auto parsed = parse_broadcast_parameter(entry.at("bias"), where + ".bias");
                if (!parsed) return std::unexpected(parsed.error());
                operation.bias = std::move(*parsed);
            }
            break;
        }
        case perturbation_kind::gaussian: {
            auto keys = reject_unknown_keys(
                entry, {"step", "target", "kind", "seed", "scale", "bias"}, where);
            if (!keys) return std::unexpected(keys.error());
            if (!entry.contains("seed"))
                return std::unexpected(where + ": kind gaussian requires seed");
            auto seed = parse_unsigned_integer(entry.at("seed"), where + ".seed");
            if (!seed) return std::unexpected(seed.error());
            operation.seed = *seed;
            operation.has_seed = true;
            if (entry.contains("scale")) {
                auto parsed = parse_broadcast_parameter(entry.at("scale"), where + ".scale");
                if (!parsed) return std::unexpected(parsed.error());
                operation.scale = std::move(*parsed);
            }
            if (entry.contains("bias")) {
                auto parsed = parse_broadcast_parameter(entry.at("bias"), where + ".bias");
                if (!parsed) return std::unexpected(parsed.error());
                operation.bias = std::move(*parsed);
            }
            break;
        }
        case perturbation_kind::bias: {
            auto keys = reject_unknown_keys(entry, {"step", "target", "kind", "bias"}, where);
            if (!keys) return std::unexpected(keys.error());
            if (!entry.contains("bias"))
                return std::unexpected(where + ": kind bias requires bias");
            auto parsed = parse_broadcast_parameter(entry.at("bias"), where + ".bias");
            if (!parsed) return std::unexpected(parsed.error());
            operation.bias = std::move(*parsed);
            break;
        }
        case perturbation_kind::scale: {
            auto keys = reject_unknown_keys(entry, {"step", "target", "kind", "scale"}, where);
            if (!keys) return std::unexpected(keys.error());
            if (!entry.contains("scale"))
                return std::unexpected(where + ": kind scale requires scale");
            auto parsed = parse_broadcast_parameter(entry.at("scale"), where + ".scale");
            if (!parsed) return std::unexpected(parsed.error());
            operation.scale = std::move(*parsed);
            break;
        }
        case perturbation_kind::affine: {
            auto keys = reject_unknown_keys(
                entry, {"step", "target", "kind", "scale", "bias"}, where);
            if (!keys) return std::unexpected(keys.error());
            if (!entry.contains("scale") && !entry.contains("bias"))
                return std::unexpected(where + ": kind affine requires scale and/or bias");
            if (entry.contains("scale")) {
                auto parsed = parse_broadcast_parameter(entry.at("scale"), where + ".scale");
                if (!parsed) return std::unexpected(parsed.error());
                operation.scale = std::move(*parsed);
            }
            if (entry.contains("bias")) {
                auto parsed = parse_broadcast_parameter(entry.at("bias"), where + ".bias");
                if (!parsed) return std::unexpected(parsed.error());
                operation.bias = std::move(*parsed);
            }
            break;
        }
    }
    return operation;
}

std::expected<perturbation_snapshot_config, std::string> parse_snapshots(
    const json &snapshots, unsigned steps) {
    if (!snapshots.is_object())
        return std::unexpected("snapshots must be an object");
    auto keys = reject_unknown_keys(snapshots, {"steps", "dir", "stage", "prefix"},
                                    "snapshots");
    if (!keys) return std::unexpected(keys.error());
    perturbation_snapshot_config config;
    config.enabled = true;
    if (!snapshots.contains("steps"))
        return std::unexpected("snapshots: missing steps");
    const json &step_list = snapshots.at("steps");
    if (!step_list.is_array() || step_list.empty())
        return std::unexpected("snapshots.steps must be a non-empty array of step indices");
    if (step_list.size() > kMaxSnapshotSteps)
        return std::unexpected("snapshots.steps contains too many entries");
    for (std::size_t index = 0; index < step_list.size(); ++index) {
        auto parsed = parse_step_index(step_list[index],
                                       "snapshots.steps[" + std::to_string(index) + "]",
                                       steps);
        if (!parsed) return std::unexpected(parsed.error());
        if (std::find(config.steps.begin(), config.steps.end(), *parsed) !=
            config.steps.end())
            return std::unexpected("snapshots.steps contains duplicate step " +
                                   std::to_string(*parsed));
        config.steps.push_back(*parsed);
    }
    if (!snapshots.contains("dir") || !snapshots.at("dir").is_string())
        return std::unexpected("snapshots.dir must be a non-empty string");
    config.directory = snapshots.at("dir").get<std::string>();
    if (config.directory.empty())
        return std::unexpected("snapshots.dir must not be empty");
    if (config.directory.find('\0') != std::string::npos)
        return std::unexpected("snapshots.dir contains a NUL byte");
    if (snapshots.contains("prefix")) {
        if (!snapshots.at("prefix").is_string())
            return std::unexpected("snapshots.prefix must be a string");
        config.prefix = snapshots.at("prefix").get<std::string>();
        if (!config.prefix.empty() && !is_safe_token(config.prefix))
            return std::unexpected(
                "snapshots.prefix must contain only letters, digits, '_', '-' or '.'");
    }
    if (!snapshots.contains("stage")) {
        config.stage_state_after = true;
        return config;
    }
    const json &stage_value = snapshots.at("stage");
    std::vector<std::string> stage_names;
    if (stage_value.is_string()) {
        stage_names.push_back(stage_value.get<std::string>());
    } else if (stage_value.is_array() && !stage_value.empty()) {
        for (std::size_t index = 0; index < stage_value.size(); ++index) {
            if (!stage_value[index].is_string())
                return std::unexpected("snapshots.stage[" + std::to_string(index) +
                                       "] must be a string");
            stage_names.push_back(stage_value[index].get<std::string>());
        }
    } else {
        return std::unexpected(
            "snapshots.stage must be state, clean, state_after or a non-empty array of them");
    }
    for (const std::string &name : stage_names) {
        bool *flag = nullptr;
        if (name == "state") flag = &config.stage_state;
        else if (name == "clean") flag = &config.stage_clean;
        else if (name == "state_after") flag = &config.stage_state_after;
        else
            return std::unexpected("snapshots.stage=\"" + name +
                                   "\" is unknown (expected state, clean or state_after)");
        if (*flag)
            return std::unexpected("snapshots.stage contains duplicate \"" + name + "\"");
        *flag = true;
    }
    return config;
}

std::expected<void, std::string> validate_broadcast_length(
    const std::vector<float> &values, const char *label, const std::string &where,
    std::size_t dim, std::size_t total) {
    if (values.empty()) return {};
    if (values.size() == 1 || values.size() == dim || values.size() == total) return {};
    return std::unexpected(where + "." + label + " has " + std::to_string(values.size()) +
                           " values; expected 1, motion_dim (" + std::to_string(dim) +
                           ") or batch*frames*motion_dim (" + std::to_string(total) + ")");
}

inline float broadcast_value(const std::vector<float> &values, std::size_t index,
                             std::size_t dim) noexcept {
    if (values.size() == 1) return values[0];
    if (values.size() == dim) return values[index % dim];
    return values[index];
}

inline float broadcast_from(const float *values, std::size_t size, std::size_t index,
                            std::size_t dim) noexcept {
    if (size == 1) return values[0];
    if (size == dim) return values[index % dim];
    return values[index];
}

std::string operation_where(unsigned step, perturbation_target target,
                            perturbation_kind kind) {
    return "step " + std::to_string(step) + " target " +
           perturbation_target_name(target) + " kind " + perturbation_kind_name(kind);
}

std::expected<void, std::string> apply_operation(
    const bound_perturbation_operation &operation, unsigned step, float *values,
    std::size_t count, std::size_t dim) {
    const std::string where = operation_where(step, operation.target, operation.kind);
    const perturbation_operation *source = operation.source;
    if (!source || source->kind != operation.kind)
        return std::unexpected(where + ": missing operation payload");
    switch (operation.kind) {
        case perturbation_kind::noise_file:
        case perturbation_kind::gaussian: {
            std::vector<float> generated;
            const float *noise = source->noise.data();
            if (operation.kind == perturbation_kind::gaussian) {
                generated.resize(count);
                std::mt19937_64 rng(source->seed);
                std::normal_distribution<float> normal(0.f, 1.f);
                for (std::size_t index = 0; index < count; ++index)
                    generated[index] = normal(rng);
                noise = generated.data();
            }
            if (!noise) return std::unexpected(where + ": missing noise payload");
            const std::size_t noise_size =
                operation.kind == perturbation_kind::gaussian ? count : source->noise.size();
            const bool has_scale = !source->scale.empty();
            const bool has_bias = !source->bias.empty();
            for (std::size_t index = 0; index < count; ++index) {
                const float sample = broadcast_from(noise, noise_size, index, dim);
                float term = sample;
                if (has_scale)
                    term = broadcast_value(source->scale, index, dim) * sample;
                float updated = values[index] + term;
                if (has_bias)
                    updated = updated + broadcast_value(source->bias, index, dim);
                if (!std::isfinite(updated))
                    return std::unexpected(where + ": produced a non-finite value at index " +
                                           std::to_string(index));
                values[index] = updated;
            }
            return {};
        }
        case perturbation_kind::bias: {
            for (std::size_t index = 0; index < count; ++index) {
                const float updated =
                    values[index] + broadcast_value(source->bias, index, dim);
                if (!std::isfinite(updated))
                    return std::unexpected(where + ": produced a non-finite value at index " +
                                           std::to_string(index));
                values[index] = updated;
            }
            return {};
        }
        case perturbation_kind::scale: {
            for (std::size_t index = 0; index < count; ++index) {
                const float updated =
                    broadcast_value(source->scale, index, dim) * values[index];
                if (!std::isfinite(updated))
                    return std::unexpected(where + ": produced a non-finite value at index " +
                                           std::to_string(index));
                values[index] = updated;
            }
            return {};
        }
        case perturbation_kind::affine: {
            const bool has_scale = !source->scale.empty();
            const bool has_bias = !source->bias.empty();
            for (std::size_t index = 0; index < count; ++index) {
                float updated = values[index];
                if (has_scale)
                    updated = broadcast_value(source->scale, index, dim) * updated;
                if (has_bias)
                    updated = updated + broadcast_value(source->bias, index, dim);
                if (!std::isfinite(updated))
                    return std::unexpected(where + ": produced a non-finite value at index " +
                                           std::to_string(index));
                values[index] = updated;
            }
            return {};
        }
    }
    return std::unexpected(where + ": unsupported perturbation kind");
}

bool snapshot_stage_selected(const perturbation_snapshot_config &config,
                             perturbation_target stage) noexcept {
    switch (stage) {
        case perturbation_target::state: return config.stage_state;
        case perturbation_target::clean: return config.stage_clean;
        case perturbation_target::state_after: return config.stage_state_after;
    }
    return false;
}

std::atomic<std::uint64_t> snapshot_temp_counter{0};

// Write the raw payload to a unique temporary file in the target directory,
// fsync it, and atomically rename it over the target.  On POSIX the temporary
// file is opened with O_CREAT|O_EXCL so a pre-existing file/symlink at the
// generated temporary name is never followed or overwritten.
std::expected<void, std::string> write_snapshot_atomically(
    const std::filesystem::path &target, const float *values, std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        return std::unexpected("snapshot tensor is too large");
    const std::size_t bytes = count * sizeof(float);
    const char *data = reinterpret_cast<const char *>(values);
#if !defined(_WIN32)
    const auto pid = static_cast<unsigned long long>(::getpid());
    std::filesystem::path temporary;
    int fd = -1;
    for (int attempt = 0; attempt < 128; ++attempt) {
        const std::uint64_t serial =
            snapshot_temp_counter.fetch_add(1, std::memory_order_relaxed);
        temporary = std::filesystem::path(target.string() + ".tmp." +
                                          std::to_string(pid) + "." +
                                          std::to_string(serial));
        int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        fd = ::open(temporary.c_str(), flags, 0666);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            return std::unexpected("cannot create snapshot temporary file " +
                                   temporary.string() + ": " + std::strerror(errno));
        }
        fd = -1;
    }
    if (fd < 0)
        return std::unexpected("cannot create a unique temporary snapshot file for " +
                               target.string());
    const auto remove_temporary = [&]() {
        std::error_code remove_error;
        std::filesystem::remove(temporary, remove_error);
    };
    std::size_t written = 0;
    while (written < bytes) {
        const ::ssize_t result = ::write(fd, data + written, bytes - written);
        if (result < 0) {
            if (errno == EINTR) continue;
            const std::string message = std::strerror(errno);
            ::close(fd);
            remove_temporary();
            return std::unexpected("cannot write snapshot file " + temporary.string() +
                                   ": " + message);
        }
        if (result == 0) {
            ::close(fd);
            remove_temporary();
            return std::unexpected("short write of snapshot file " + temporary.string());
        }
        written += static_cast<std::size_t>(result);
    }
    if (::fsync(fd) != 0) {
        const std::string message = std::strerror(errno);
        ::close(fd);
        remove_temporary();
        return std::unexpected("cannot sync snapshot file " + temporary.string() + ": " +
                               message);
    }
    const int close_result = ::close(fd);
    fd = -1;
    if (close_result != 0) {
        remove_temporary();
        return std::unexpected("cannot close snapshot file " + temporary.string());
    }
    if (::rename(temporary.c_str(), target.c_str()) != 0) {
        const std::string message = std::strerror(errno);
        remove_temporary();
        return std::unexpected("cannot replace snapshot file " + target.string() +
                               ": " + message);
    }
    return {};
#else
    (void)data;
    std::filesystem::path temporary;
    for (int attempt = 0; attempt < 128; ++attempt) {
        const std::uint64_t serial =
            snapshot_temp_counter.fetch_add(1, std::memory_order_relaxed);
        temporary = std::filesystem::path(target.string() + ".tmp." +
                                          std::to_string(serial));
        if (!std::filesystem::exists(temporary)) break;
        temporary.clear();
    }
    if (temporary.empty())
        return std::unexpected("cannot create a unique temporary snapshot file for " +
                               target.string());
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output)
            return std::unexpected("cannot create snapshot file " + temporary.string());
        if (bytes != 0) {
            output.write(data, static_cast<std::streamsize>(bytes));
        }
        output.flush();
        if (!output) {
            output.close();
            std::error_code remove_error;
            std::filesystem::remove(temporary, remove_error);
            return std::unexpected("cannot write snapshot file " + temporary.string());
        }
        output.close();
        if (!output) {
            std::error_code remove_error;
            std::filesystem::remove(temporary, remove_error);
            return std::unexpected("cannot close snapshot file " + temporary.string());
        }
    }
    std::error_code rename_error;
    std::filesystem::rename(temporary, target, rename_error);
    if (rename_error) {
        std::error_code remove_error;
        std::filesystem::remove(temporary, remove_error);
        return std::unexpected("cannot replace snapshot file " + target.string() +
                               ": " + rename_error.message());
    }
    return {};
#endif
}

} // namespace

const char *perturbation_target_name(perturbation_target target) noexcept {
    switch (target) {
        case perturbation_target::state: return "state";
        case perturbation_target::clean: return "clean";
        case perturbation_target::state_after: return "state_after";
    }
    return "state";
}

const char *perturbation_kind_name(perturbation_kind kind) noexcept {
    switch (kind) {
        case perturbation_kind::noise_file: return "noise_file";
        case perturbation_kind::gaussian: return "gaussian";
        case perturbation_kind::bias: return "bias";
        case perturbation_kind::scale: return "scale";
        case perturbation_kind::affine: return "affine";
    }
    return "bias";
}

std::expected<diffusion_perturbation_plan, std::string>
parse_diffusion_perturbation_plan(std::string_view json_text, unsigned steps) {
    try {
        if (steps < 1 || steps > 1000)
            return std::unexpected("diffusion_steps must be in 1..1000");
        if (json_text.size() > maximum_perturbation_plan_bytes)
            return std::unexpected("perturbation plan JSON is " +
                                   std::to_string(json_text.size()) +
                                   " bytes; the limit is " +
                                   std::to_string(maximum_perturbation_plan_bytes) + " bytes");
        if (auto nesting = validate_json_nesting(json_text); !nesting)
            return std::unexpected(nesting.error());
        // nlohmann::json silently keeps the last duplicate object key.  The
        // plan schema is strict, so reject duplicate fields while parsing.
        std::vector<std::set<std::string>> seen_keys(kMaxJsonNestingDepth + 8);
        bool duplicate_key = false;
        std::string duplicate_key_name;
        const json::parser_callback_t callback =
            [&](int depth, json::parse_event_t event, json &parsed) -> bool {
            if (event == json::parse_event_t::object_start) {
                if (depth >= 0 && static_cast<std::size_t>(depth + 1) < seen_keys.size())
                    seen_keys[static_cast<std::size_t>(depth + 1)].clear();
            } else if (event == json::parse_event_t::key) {
                if (depth >= 0 && static_cast<std::size_t>(depth) < seen_keys.size()) {
                    const std::string key = parsed.get<std::string>();
                    if (!seen_keys[static_cast<std::size_t>(depth)].insert(key).second &&
                        !duplicate_key) {
                        duplicate_key = true;
                        duplicate_key_name = key;
                    }
                }
            }
            return true;
        };
        json document;
        try {
            document = json::parse(json_text, callback);
        } catch (const std::exception &error) {
            return std::unexpected(std::string("perturbation plan JSON is malformed: ") +
                                   error.what());
        }
        if (duplicate_key)
            return std::unexpected("perturbation plan JSON contains duplicate field \"" +
                                   duplicate_key_name + "\"");
        if (!document.is_object())
            return std::unexpected("perturbation plan must be a JSON object");
        auto keys = reject_unknown_keys(document, {"version", "perturbations", "snapshots"},
                                        "perturbation plan");
        if (!keys) return std::unexpected(keys.error());
        if (!document.contains("version"))
            return std::unexpected("perturbation plan: missing version");
        auto version = parse_unsigned_integer(document.at("version"), "version");
        if (!version) return std::unexpected(version.error());
        if (*version != 1)
            return std::unexpected("perturbation plan version=" + std::to_string(*version) +
                                   " is unsupported (expected 1)");
        diffusion_perturbation_plan plan;
        if (document.contains("perturbations")) {
            const json &entries = document.at("perturbations");
            if (!entries.is_array())
                return std::unexpected("perturbations must be an array");
            if (entries.size() > kMaxPerturbationEntries)
                return std::unexpected("perturbations contains too many entries");
            plan.operations.reserve(entries.size());
            for (std::size_t index = 0; index < entries.size(); ++index) {
                auto parsed = parse_operation(entries[index], index, steps);
                if (!parsed) return std::unexpected(parsed.error());
                plan.operations.push_back(std::move(*parsed));
            }
        }
        if (document.contains("snapshots")) {
            auto parsed = parse_snapshots(document.at("snapshots"), steps);
            if (!parsed) return std::unexpected(parsed.error());
            plan.snapshots = std::move(*parsed);
        }
        // Preflight every noise_file size against the per-file and aggregate
        // budgets without allocating payloads, then load only after all checks
        // pass.  This rejects huge/sparse files and repeated references before
        // the first large allocation.
        std::vector<std::size_t> noise_indices;
        std::vector<noise_file_stat> noise_stats;
        std::size_t total_noise_bytes = 0;
        for (std::size_t index = 0; index < plan.operations.size(); ++index) {
            const perturbation_operation &operation = plan.operations[index];
            if (operation.kind != perturbation_kind::noise_file) continue;
            const std::string where = "perturbations[" + std::to_string(index) + "].file";
            const std::size_t remaining =
                total_noise_bytes >= maximum_total_noise_bytes
                    ? 0
                    : maximum_total_noise_bytes - total_noise_bytes;
            auto stat = inspect_f32_noise_file(operation.noise_path, where, remaining);
            if (!stat) return std::unexpected(stat.error());
            total_noise_bytes += stat->bytes;
            noise_indices.push_back(index);
            noise_stats.push_back(std::move(*stat));
        }
        for (std::size_t item = 0; item < noise_indices.size(); ++item) {
            const std::size_t index = noise_indices[item];
            const std::string where = "perturbations[" + std::to_string(index) + "].file";
            auto noise = read_f32_noise_file(noise_stats[item], where);
            if (!noise) return std::unexpected(noise.error());
            plan.operations[index].noise = std::move(*noise);
        }
        return plan;
    } catch (const std::exception &error) {
        return std::unexpected(std::string("perturbation plan error: ") + error.what());
    }
}

std::expected<diffusion_perturbation_plan, std::string>
build_diffusion_perturbation_plan(std::string_view json_text, unsigned steps,
                                  const std::vector<unsigned> &snapshot_steps,
                                  const std::string &snapshot_stage,
                                  const std::string &snapshot_dir) {
    if (steps < 1 || steps > 1000)
        return std::unexpected("diffusion_steps must be in 1..1000");
    diffusion_perturbation_plan plan;
    if (!json_text.empty()) {
        auto parsed = parse_diffusion_perturbation_plan(json_text, steps);
        if (!parsed) return std::unexpected(parsed.error());
        plan = std::move(*parsed);
    }
    const bool any_snapshot_option =
        !snapshot_steps.empty() || !snapshot_stage.empty() || !snapshot_dir.empty();
    if (!any_snapshot_option) return plan;
    if (plan.snapshots.enabled)
        return std::unexpected("snapshots cannot be configured both in the perturbation "
                               "plan JSON and via snapshot options");
    if (snapshot_steps.empty() || snapshot_dir.empty()) {
        if (!snapshot_stage.empty())
            return std::unexpected(
                "snapshot_stage requires snapshot_steps and snapshot_dir");
        return std::unexpected("snapshot_steps and snapshot_dir must be supplied together");
    }
    if (snapshot_dir.find('\0') != std::string::npos)
        return std::unexpected("snapshot_dir contains a NUL byte");
    if (snapshot_steps.size() > kMaxSnapshotSteps)
        return std::unexpected("snapshot_steps contains too many entries");
    perturbation_snapshot_config config;
    config.enabled = true;
    config.directory = snapshot_dir;
    for (const unsigned step : snapshot_steps) {
        if (step >= steps)
            return std::unexpected("snapshot step " + std::to_string(step) +
                                   " is out of range (must be in 0.." +
                                   std::to_string(steps - 1) + ")");
        if (std::find(config.steps.begin(), config.steps.end(), step) != config.steps.end())
            return std::unexpected("snapshot_steps contains duplicate step " +
                                   std::to_string(step));
        config.steps.push_back(step);
    }
    const std::string stage = snapshot_stage.empty() ? "state_after" : snapshot_stage;
    if (stage == "state") config.stage_state = true;
    else if (stage == "clean") config.stage_clean = true;
    else if (stage == "state_after") config.stage_state_after = true;
    else
        return std::unexpected("invalid snapshot stage \"" + stage +
                               "\" (expected state, clean or state_after)");
    plan.snapshots = std::move(config);
    return plan;
}

std::expected<diffusion_perturbation_binding, std::string>
bind_diffusion_perturbation_plan(const diffusion_perturbation_plan &plan,
                                 unsigned steps, std::size_t batch, std::size_t frames,
                                 std::size_t dim, std::string_view snapshot_label) {
    if (steps < 1 || steps > 1000)
        return std::unexpected("diffusion_steps must be in 1..1000");
    if (batch == 0 || frames == 0 || dim == 0)
        return std::unexpected("invalid perturbation tensor shape");
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (batch > maximum / frames || batch * frames > maximum / dim)
        return std::unexpected("perturbation tensor shape is too large");
    diffusion_perturbation_binding binding;
    binding.batch = batch;
    binding.frames = frames;
    binding.dim = dim;
    binding.total = batch * frames * dim;
    if (!plan.operations.empty()) {
        binding.step_operations.resize(steps);
        for (std::size_t index = 0; index < plan.operations.size(); ++index) {
            const perturbation_operation &operation = plan.operations[index];
            const std::string where = "perturbations[" + std::to_string(index) + "]";
            if (operation.step >= steps)
                return std::unexpected(where + ".step=" + std::to_string(operation.step) +
                                       " is out of range (must be in 0.." +
                                       std::to_string(steps - 1) + ")");
            auto scale = validate_broadcast_length(operation.scale, "scale", where, dim,
                                                   binding.total);
            if (!scale) return std::unexpected(scale.error());
            auto bias = validate_broadcast_length(operation.bias, "bias", where, dim,
                                                  binding.total);
            if (!bias) return std::unexpected(bias.error());
            auto noise = validate_broadcast_length(operation.noise, "file", where, dim,
                                                   binding.total);
            if (!noise) return std::unexpected(noise.error());
            switch (operation.kind) {
                case perturbation_kind::noise_file:
                    if (operation.noise.empty())
                        return std::unexpected(where + ": kind noise_file requires file");
                    break;
                case perturbation_kind::gaussian:
                    if (!operation.has_seed)
                        return std::unexpected(where + ": kind gaussian requires seed");
                    if (!operation.noise.empty())
                        return std::unexpected(where + ": gaussian does not accept file");
                    break;
                case perturbation_kind::bias:
                    if (operation.bias.empty())
                        return std::unexpected(where + ": kind bias requires bias");
                    if (!operation.scale.empty())
                        return std::unexpected(where + ": bias does not accept scale");
                    break;
                case perturbation_kind::scale:
                    if (operation.scale.empty())
                        return std::unexpected(where + ": kind scale requires scale");
                    if (!operation.bias.empty())
                        return std::unexpected(where + ": scale does not accept bias");
                    break;
                case perturbation_kind::affine:
                    if (operation.scale.empty() && operation.bias.empty())
                        return std::unexpected(where +
                                               ": kind affine requires scale and/or bias");
                    if (!operation.noise.empty())
                        return std::unexpected(where + ": affine does not accept file");
                    break;
            }
            bound_perturbation_operation bound;
            bound.source = &operation;
            bound.target = operation.target;
            bound.kind = operation.kind;
            bound.seed = operation.seed;
            bound.has_seed = operation.has_seed;
            binding.step_operations[operation.step].push_back(std::move(bound));
        }
    }
    if (plan.snapshots.enabled) {
        const perturbation_snapshot_config &config = plan.snapshots;
        if (config.steps.empty())
            return std::unexpected("snapshots.steps must not be empty");
        for (std::size_t index = 0; index < config.steps.size(); ++index) {
            const unsigned step = config.steps[index];
            if (step >= steps)
                return std::unexpected("snapshot step " + std::to_string(step) +
                                       " is out of range (must be in 0.." +
                                       std::to_string(steps - 1) + ")");
            for (std::size_t earlier = 0; earlier < index; ++earlier)
                if (config.steps[earlier] == step)
                    return std::unexpected("snapshots.steps contains duplicate step " +
                                           std::to_string(step));
        }
        if (config.directory.empty())
            return std::unexpected("snapshots.dir must not be empty");
        if (config.directory.find('\0') != std::string::npos)
            return std::unexpected("snapshots.dir contains a NUL byte");
        if (!config.stage_state && !config.stage_clean && !config.stage_state_after)
            return std::unexpected("snapshots.stage must select at least one stage");
        if (!config.prefix.empty() && !is_safe_token(config.prefix))
            return std::unexpected(
                "snapshots.prefix must contain only letters, digits, '_', '-' or '.'");
        if (!snapshot_label.empty() && !is_safe_token(snapshot_label))
            return std::unexpected(
                "invalid snapshot label: must contain only letters, digits, '_', '-' or '.'");
        // Cheap early probe: reject a snapshot path (or existing ancestor) that
        // is not a directory before any weights are loaded / sampling starts.
        {
            std::error_code probe_error;
            std::filesystem::path probe(config.directory);
            while (!probe.empty()) {
                const auto status = std::filesystem::status(probe, probe_error);
                if (!probe_error && std::filesystem::exists(status)) {
                    if (!std::filesystem::is_directory(status))
                        return std::unexpected("snapshot directory path is not a directory: " +
                                               probe.string());
                    break;
                }
                const std::filesystem::path parent = probe.parent_path();
                if (parent == probe || parent.empty()) break;
                probe = parent;
            }
        }
        binding.snapshots = config;
        binding.snapshot_label = std::string(snapshot_label);
    }
    return binding;
}

std::expected<void, std::string>
apply_diffusion_perturbations(const diffusion_perturbation_binding &binding,
                              unsigned step, perturbation_target target, float *values,
                              std::size_t count) {
    try {
        if (binding.step_operations.empty()) return {};
        if (!values && count != 0)
            return std::unexpected("invalid perturbation tensor buffer");
        if (step >= binding.step_operations.size())
            return std::unexpected("perturbation step index " + std::to_string(step) +
                                   " is out of range");
        if (count != binding.total)
            return std::unexpected("perturbation tensor size mismatch");
        const auto &operations = binding.step_operations[step];
        bool any_matching = false;
        for (const bound_perturbation_operation &operation : operations) {
            if (operation.target == target) {
                any_matching = true;
                break;
            }
        }
        if (!any_matching) return {};
        // Stage the update so a non-finite result in a later operation cannot
        // leave the caller's state partially corrupted.
        std::vector<float> staged;
        if (count != 0) staged.assign(values, values + count);
        for (const bound_perturbation_operation &operation : operations) {
            if (operation.target != target) continue;
            auto applied =
                apply_operation(operation, step, staged.data(), count, binding.dim);
            if (!applied) return std::unexpected(applied.error());
        }
        if (count != 0) std::copy(staged.begin(), staged.end(), values);
        return {};
    } catch (const std::exception &error) {
        return std::unexpected(std::string("perturbation application failed: ") +
                               error.what());
    }
}

std::expected<void, std::string>
write_diffusion_snapshots(const diffusion_perturbation_binding &binding,
                          unsigned step, perturbation_target stage, const float *values,
                          std::size_t count) {
    try {
        if (!binding.snapshots.enabled) return {};
        const perturbation_snapshot_config &config = binding.snapshots;
        if (!snapshot_stage_selected(config, stage)) return {};
        if (std::find(config.steps.begin(), config.steps.end(), step) ==
            config.steps.end())
            return {};
        if (!values && count != 0)
            return std::unexpected("invalid snapshot tensor buffer");
        if (count != binding.total)
            return std::unexpected("snapshot tensor size mismatch");
        std::string filename;
        if (!config.prefix.empty()) {
            filename += config.prefix;
            filename += '_';
        }
        filename += perturbation_target_name(stage);
        if (!binding.snapshot_label.empty()) {
            filename += '_';
            filename += binding.snapshot_label;
        }
        filename += "_step_";
        filename += std::to_string(step);
        filename += ".f32";
        std::error_code error;
        const std::filesystem::path directory(config.directory);
        if (!directory.empty()) {
            std::filesystem::create_directories(directory, error);
            if (error)
                return std::unexpected("cannot create snapshot directory " +
                                       directory.string() + ": " + error.message());
        }
        const std::filesystem::path target = directory / filename;
        {
            std::error_code target_error;
            const auto target_status = std::filesystem::status(target, target_error);
            if (!target_error && std::filesystem::exists(target_status) &&
                std::filesystem::is_directory(target_status))
                return std::unexpected("snapshot target is an existing directory: " +
                                       target.string());
        }
        return write_snapshot_atomically(target, values, count);
    } catch (const std::exception &error) {
        return std::unexpected(std::string("snapshot export failed: ") + error.what());
    }
}

} // namespace kimodo::detail
