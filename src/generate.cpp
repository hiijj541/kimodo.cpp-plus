// Command-line bridge for the localhost demo and the plus pipeline.  It
// deliberately uses only the public C++ model API, so the demo exercises the
// same text route as embedders.
#include <kimodo/kimodo.hpp>

#include "cli_options.hpp"
#include "json_util.hpp"
#include "perturbation.hpp"
#include "progress.hpp"

using namespace kimodo_cli;

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <functional>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

// Installs a progress reporter as the thread-local active reporter for the
// duration of a generation call.  Null (disabled progress) means the library
// does no progress work at all.
class active_progress_scope {
public:
    explicit active_progress_scope(kimodo::detail::progress_reporter *reporter) noexcept
        : previous_(kimodo::detail::active_progress_reporter()) {
        kimodo::detail::set_active_progress_reporter(reporter);
    }
    ~active_progress_scope() {
        kimodo::detail::set_active_progress_reporter(previous_);
    }
    active_progress_scope(const active_progress_scope &) = delete;
    active_progress_scope &operator=(const active_progress_scope &) = delete;

private:
    kimodo::detail::progress_reporter *previous_;
};

[[nodiscard]] kimodo::detail::progress_mode environment_progress_mode(bool server_mode) noexcept {
    return kimodo::detail::progress_mode_from_env(std::getenv("KIMODO_PROGRESS"), server_mode);
}

std::string sample_suffix(unsigned sample, bool multi) {
    if (!multi) return {};
    char buffer[16];
    std::snprintf(buffer, sizeof(buffer), "_%02u", sample);
    return buffer;
}

// Write a temp file next to its target, fsync it, then rename over the target.
// On POSIX the temp file is opened with O_NOFOLLOW so a pre-planted symlink
// cannot redirect the write outside the output directory.  The caller owns the
// temp path and is responsible for removing it on failure.
void write_temp_file(const std::filesystem::path &temporary, const char *data,
                     std::size_t size) {
#if defined(__unix__) || defined(__APPLE__)
    int flags = O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    const int descriptor = ::open(temporary.c_str(), flags, 0666);
    if (descriptor < 0)
        throw std::runtime_error("cannot open " + temporary.string() + ": " +
                                 std::strerror(errno));
    std::size_t written = 0;
    while (written < size) {
        const std::size_t remaining = size - written;
        const std::size_t chunk = std::min<std::size_t>(remaining, 1u << 30);
        const ssize_t result = ::write(descriptor, data + written, chunk);
        if (result < 0) {
            if (errno == EINTR) continue;
            const int error = errno;
            ::close(descriptor);
            throw std::runtime_error("cannot write " + temporary.string() + ": " +
                                     std::strerror(error));
        }
        if (result == 0) {
            ::close(descriptor);
            throw std::runtime_error("cannot write " + temporary.string() + ": zero-length write");
        }
        written += static_cast<std::size_t>(result);
    }
    if (::fsync(descriptor) != 0) {
        const int error = errno;
        ::close(descriptor);
        if (error != EINVAL && error != ENOTSUP)
            throw std::runtime_error("cannot sync " + temporary.string() + ": " +
                                     std::strerror(error));
    }
    if (::close(descriptor) != 0)
        throw std::runtime_error("cannot close " + temporary.string() + ": " +
                                 std::strerror(errno));
#else
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open " + temporary.string());
    if (size != 0) {
        out.write(data, static_cast<std::streamsize>(size));
        if (!out) throw std::runtime_error("cannot write " + temporary.string());
    }
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + temporary.string());
    out.close();
    if (!out) throw std::runtime_error("cannot close " + temporary.string());
#endif
}

void sync_directory_best_effort(const std::filesystem::path &directory) {
#if defined(__unix__) || defined(__APPLE__)
    const std::filesystem::path target =
        directory.empty() ? std::filesystem::path(".") : directory;
    int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECTORY
    flags |= O_DIRECTORY;
#endif
    const int descriptor = ::open(target.c_str(), flags);
    if (descriptor < 0) return;
    (void)::fsync(descriptor);
    ::close(descriptor);
#else
    (void)directory;
#endif
}

struct staged_file_set {
    struct entry {
        std::filesystem::path target;
        std::filesystem::path temporary;
    };

    std::vector<entry> entries_;
    bool committed_ = false;

    staged_file_set() = default;
    staged_file_set(const staged_file_set &) = delete;
    staged_file_set &operator=(const staged_file_set &) = delete;

    ~staged_file_set() {
        if (committed_) return;
        for (const auto &item : entries_) {
            if (item.temporary.empty()) continue;
            std::error_code error;
            const auto status = std::filesystem::symlink_status(item.temporary, error);
            if (error || status.type() == std::filesystem::file_type::not_found) continue;
            // Only remove regular files we staged; never delete a pre-existing
            // directory or symlink that merely shares the temp name.
            if (status.type() != std::filesystem::file_type::regular) continue;
            std::error_code remove_error;
            std::filesystem::remove(item.temporary, remove_error);
        }
    }

    void stage(const std::filesystem::path &target, const char *data, std::size_t size) {
        for (const auto &existing : entries_)
            if (existing.target == target)
                throw std::runtime_error("duplicate output target " + target.string());
        const auto temporary = std::filesystem::path(target.string() + ".tmp");
        entries_.push_back({target, temporary});
        write_temp_file(temporary, data, size);
    }

    void commit() {
        // Verify every destination before the first rename: a structural
        // conflict (e.g. a directory at a target file path) must not leave a
        // partially replaced set of outputs behind.
        for (const auto &item : entries_) {
            std::error_code error;
            if (std::filesystem::is_directory(item.target, error))
                throw std::runtime_error("cannot write output " + item.target.string() +
                                         ": path is a directory");
        }
        for (auto &item : entries_) {
            std::error_code error;
            std::filesystem::rename(item.temporary, item.target, error);
            if (error)
                throw std::runtime_error("cannot replace " + item.target.string() + ": " +
                                         error.message());
            item.temporary.clear();
        }
        for (const auto &item : entries_) sync_directory_best_effort(item.target.parent_path());
        committed_ = true;
    }
};

void write_bytes_atomic(const std::filesystem::path &path, const char *data, std::size_t size) {
    staged_file_set staged;
    staged.stage(path, data, size);
    staged.commit();
}

void write_text(const std::filesystem::path &path, const std::string &text) {
    write_bytes_atomic(path, text.empty() ? nullptr : text.data(), text.size());
}

bool is_numbered_contract_name(const std::string &name, const std::string &prefix,
                               const std::string &suffix) {
    if (name.size() <= prefix.size() + suffix.size()) return false;
    if (name.compare(0, prefix.size(), prefix) != 0) return false;
    if (name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
    for (std::size_t index = prefix.size(); index < name.size() - suffix.size(); ++index)
        if (!std::isdigit(static_cast<unsigned char>(name[index]))) return false;
    return true;
}

bool is_contract_feature_output_name(const std::string &name) {
    if (name == "features.f32" || name == "meta.json") return true;
    return is_numbered_contract_name(name, "features_", ".f32") ||
           is_numbered_contract_name(name, "meta_", ".json") ||
           is_numbered_contract_name(name, "meta", ".json") ||
           is_numbered_contract_name(name, "features_", ".json");
}

bool is_contract_motion_output_name(const std::string &name) {
    if (name == "root_positions.f32" || name == "local_rotations_xyzw.f32") return true;
    return is_numbered_contract_name(name, "root_positions_", ".f32") ||
           is_numbered_contract_name(name, "local_rotations_xyzw_", ".f32");
}

bool is_contract_temp_name(const std::string &name, bool feature_output) {
    constexpr std::size_t suffix_size = 4;  // ".tmp"
    if (name.size() <= suffix_size ||
        name.compare(name.size() - suffix_size, suffix_size, ".tmp") != 0)
        return false;
    const std::string base = name.substr(0, name.size() - suffix_size);
    return feature_output ? is_contract_feature_output_name(base)
                          : is_contract_motion_output_name(base);
}

bool is_contract_feature_name_including_temp(const std::string &name) {
    return is_contract_feature_output_name(name) || is_contract_temp_name(name, true);
}

bool is_contract_motion_name_including_temp(const std::string &name) {
    return is_contract_motion_output_name(name) || is_contract_temp_name(name, false);
}

bool is_contract_condition_output_name(const std::string &name) {
    if (name == "observed.f32" || name == "mask.f32" || name == "meta.json") return true;
    constexpr std::size_t suffix_size = 4;  // ".tmp"
    if (name.size() > suffix_size &&
        name.compare(name.size() - suffix_size, suffix_size, ".tmp") == 0) {
        const std::string base = name.substr(0, name.size() - suffix_size);
        return base == "observed.f32" || base == "mask.f32" || base == "meta.json";
    }
    return false;
}

void remove_stale_contract_outputs(const std::filesystem::path &directory,
                                   bool (*matches)(const std::string &),
                                   const std::vector<std::string> &keep_names,
                                   const char *label) {
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error)) return;
    const std::unordered_set<std::string> keep(keep_names.begin(), keep_names.end());
    error.clear();
    std::filesystem::directory_iterator iterator(directory, error);
    const std::filesystem::directory_iterator end;
    while (!error && iterator != end) {
        const auto entry = *iterator;
        iterator.increment(error);
        std::error_code type_error;
        if (!entry.is_regular_file(type_error)) continue;
        const std::string name = entry.path().filename().string();
        if (!matches(name) || keep.count(name)) continue;
        std::error_code remove_error;
        std::filesystem::remove(entry.path(), remove_error);
        if (remove_error)
            throw std::runtime_error(std::string("cannot remove stale ") + label + " " +
                                     entry.path().string() + ": " + remove_error.message());
    }
    if (error)
        throw std::runtime_error(std::string("cannot list ") + label + " directory " +
                                 directory.string() + ": " + error.message());
}

// Remove stale contract-named feature/meta files from a reused output directory
// only after the new outputs have been fully committed; unrelated files are
// left untouched (M-15).
void remove_stale_feature_outputs(const std::filesystem::path &directory,
                                  const std::vector<std::string> &keep_names) {
    remove_stale_contract_outputs(directory, &is_contract_feature_output_name, keep_names,
                                  "feature output");
}

void remove_stale_motion_outputs(const std::filesystem::path &directory,
                                 const std::vector<std::string> &keep_names) {
    remove_stale_contract_outputs(directory, &is_contract_motion_output_name, keep_names,
                                  "motion output");
}

bool is_blank_text(std::string_view text) {
    for (const unsigned char character : text)
        if (!std::isspace(character)) return false;
    return true;
}

void ensure_output_directory(const std::filesystem::path &directory) {
    std::error_code error;
    const auto status = std::filesystem::status(directory, error);
    if (!error && std::filesystem::exists(status) && !std::filesystem::is_directory(status))
        throw std::runtime_error("output path exists and is not a directory: " +
                                 directory.string());
    error.clear();
    std::filesystem::create_directories(directory, error);
    if (error)
        throw std::runtime_error("cannot create output directory " + directory.string() + ": " +
                                 error.message());
    error.clear();
    if (!std::filesystem::is_directory(directory, error))
        throw std::runtime_error("output path is not a directory: " + directory.string());
}

void write_parent_directories(const std::filesystem::path &path) {
    if (!path.has_parent_path()) return;
    ensure_output_directory(path.parent_path());
}

void write_stats_file(const std::string &path_text, const kimodo::motion_stats &stats) {
    const std::filesystem::path path(path_text);
    write_parent_directories(path);
    write_text(path, kimodo::motion_stats_json(stats));
}

std::string read_text_file(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    return std::string(std::istreambuf_iterator<char>(input), {});
}

std::vector<float> read_f32_file(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    const auto bytes = input.tellg();
    if (bytes < 0 || bytes % static_cast<std::streamoff>(sizeof(float)) != 0)
        throw std::runtime_error("invalid F32 file " + path.string());
    std::vector<float> values(static_cast<std::size_t>(bytes) / sizeof(float));
    input.seekg(0);
    if (bytes > 0)
        input.read(reinterpret_cast<char *>(values.data()), bytes);
    if (!input) throw std::runtime_error("short F32 file " + path.string());
    return values;
}

struct perturbation_cli_inputs {
    std::string plan_json;
    bool plan_has_snapshots = false;
    std::string plan_snapshot_dir;
    std::string plan_snapshot_prefix;
    std::vector<unsigned> plan_snapshot_steps;
    std::vector<std::string> plan_snapshot_stages;
    std::vector<std::string> noise_files;
};

std::string read_text_file_limited(const std::filesystem::path &path,
                                   std::size_t max_bytes, const char *what) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    const auto bytes = input.tellg();
    if (bytes < 0) throw std::runtime_error("cannot determine size of " + path.string());
    if (static_cast<std::uint64_t>(bytes) > static_cast<std::uint64_t>(max_bytes))
        throw std::runtime_error(path.string() + " is " + std::to_string(bytes) +
                                 " bytes; the " + what + " limit is " +
                                 std::to_string(max_bytes) + " bytes");
    if (bytes == 0) return {};
    std::string text(static_cast<std::size_t>(bytes), '\0');
    input.seekg(0);
    input.read(text.data(), static_cast<std::streamsize>(bytes));
    if (!input) throw std::runtime_error("short read of " + path.string());
    return text;
}

// Read and validate the opt-in perturbation plan before any model/bundle load.
// Also rejects a conflict between plan-embedded snapshots and the CLI snapshot
// convenience flags.  Referenced noise files are size-capped before any large
// allocation; plan-supplied paths are treated as trusted local input (no path
// sandbox, mirroring --noise-file/--features-out).
perturbation_cli_inputs read_perturbation_cli_inputs(const cli_options &options) {
    perturbation_cli_inputs inputs;
    if (options.perturbation_plan_file.empty()) return inputs;
    inputs.plan_json =
        read_text_file_limited(options.perturbation_plan_file,
                               kimodo::detail::maximum_perturbation_plan_bytes,
                               "perturbation plan");
    auto summary =
        kimodo::validate_diffusion_perturbation_plan(inputs.plan_json, options.steps);
    if (!summary)
        throw std::runtime_error("--perturbation-plan " +
                                 options.perturbation_plan_file + ": " + summary.error());
    const bool cli_snapshots = !options.snapshot_steps.empty() ||
                               !options.snapshot_stage.empty() ||
                               !options.snapshot_out.empty();
    if (summary->has_snapshots && cli_snapshots)
        throw std::runtime_error(
            "--perturbation-plan snapshots conflict with "
            "--snapshot-steps/--snapshot-stage/--snapshot-out");
    inputs.plan_has_snapshots = summary->has_snapshots;
    inputs.plan_snapshot_dir = summary->snapshot_dir;
    inputs.plan_snapshot_prefix = summary->snapshot_prefix;
    inputs.plan_snapshot_steps = summary->snapshot_steps;
    inputs.plan_snapshot_stages = summary->snapshot_stages;
    inputs.noise_files = summary->noise_files;
    return inputs;
}

struct snapshot_cli_spec {
    bool enabled = false;
    std::filesystem::path directory;
    std::string prefix;
    std::vector<unsigned> steps;
    std::vector<std::string> stages;
    const char *flag = "--snapshot-out";
};

snapshot_cli_spec resolve_snapshot_cli_spec(const cli_options &options,
                                            const perturbation_cli_inputs &inputs) {
    snapshot_cli_spec spec;
    if (inputs.plan_has_snapshots) {
        spec.enabled = true;
        spec.directory = inputs.plan_snapshot_dir;
        spec.prefix = inputs.plan_snapshot_prefix;
        spec.steps = inputs.plan_snapshot_steps;
        spec.stages = inputs.plan_snapshot_stages;
        spec.flag = "--perturbation-plan snapshots.dir";
    } else if (!options.snapshot_out.empty() || !options.snapshot_steps.empty()) {
        spec.enabled = true;
        spec.directory = options.snapshot_out;
        spec.prefix.clear();
        spec.steps = options.snapshot_steps;
        spec.stages = {options.snapshot_stage.empty() ? "state_after"
                                                       : options.snapshot_stage};
        spec.flag = "--snapshot-out";
    }
    return spec;
}

void apply_perturbation_options(kimodo::feature_options &feature_options,
                                const cli_options &options,
                                const perturbation_cli_inputs &inputs) {
    feature_options.perturbation_plan_json = inputs.plan_json;
    feature_options.snapshot_steps = options.snapshot_steps;
    feature_options.snapshot_stage = options.snapshot_stage;
    feature_options.snapshot_dir = options.snapshot_out;
}

void stage_motion_output(const std::filesystem::path &output,
                         const kimodo::motion_data &motion, const std::string &suffix,
                         staged_file_set &staged) {
    ensure_output_directory(output);
    const auto &roots = motion.root_positions;
    const auto &rotations = motion.local_rotations_xyzw;
    staged.stage(output / ("root_positions" + suffix + ".f32"),
                 roots.empty() ? nullptr : reinterpret_cast<const char *>(roots.data()),
                 roots.size() * sizeof(float));
    staged.stage(output / ("local_rotations_xyzw" + suffix + ".f32"),
                 rotations.empty() ? nullptr : reinterpret_cast<const char *>(rotations.data()),
                 rotations.size() * sizeof(float));
}

void write_motion(const std::filesystem::path &output, const kimodo::motion_data &motion,
                  const std::string &suffix = {}) {
    staged_file_set staged;
    stage_motion_output(output, motion, suffix, staged);
    staged.commit();
}

std::vector<std::string> split_fields(const std::string &line) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream input(line);
    while (std::getline(input, field, '\t')) fields.push_back(field);
    return fields;
}

std::string protocol_error(std::string message) {
    for (char &c : message) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    return message;
}

/* ---- SHA-256 (constraints JSON provenance for meta.json; no dependencies) ---- */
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
std::uint32_t rotr(std::uint32_t value, unsigned bits) { return (value >> bits) | (value << (32u - bits)); }
void sha256_compress(sha256_state &state, const unsigned char *block) {
    std::uint32_t w[64];
    for (unsigned i = 0; i < 16; ++i)
        w[i] = (std::uint32_t(block[i * 4]) << 24) | (std::uint32_t(block[i * 4 + 1]) << 16) |
               (std::uint32_t(block[i * 4 + 2]) << 8) | std::uint32_t(block[i * 4 + 3]);
    for (unsigned i = 16; i < 64; ++i) {
        const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = state.h[0], b = state.h[1], c = state.h[2], d = state.h[3];
    std::uint32_t e = state.h[4], f = state.h[5], g = state.h[6], h = state.h[7];
    for (unsigned i = 0; i < 64; ++i) {
        const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const std::uint32_t choose = (e & f) ^ (~e & g);
        const std::uint32_t temp1 = h + s1 + choose + sha256_k[i] + w[i];
        const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t temp2 = s0 + majority;
        h = g; g = f; f = e; e = d + temp1; d = c; c = b; b = a; a = temp1 + temp2;
    }
    state.h[0] += a; state.h[1] += b; state.h[2] += c; state.h[3] += d;
    state.h[4] += e; state.h[5] += f; state.h[6] += g; state.h[7] += h;
}
void sha256_init(sha256_state &state) {
    state = sha256_state{};
    state.h[0] = 0x6a09e667u; state.h[1] = 0xbb67ae85u;
    state.h[2] = 0x3c6ef372u; state.h[3] = 0xa54ff53au;
    state.h[4] = 0x510e527fu; state.h[5] = 0x9b05688cu;
    state.h[6] = 0x1f83d9abu; state.h[7] = 0x5be0cd19u;
}
void sha256_update(sha256_state &state, const unsigned char *data, std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        state.block[state.used++] = data[i];
        if (state.used == 64) { sha256_compress(state, state.block); state.length += 512; state.used = 0; }
    }
}
std::string sha256_final_hex(sha256_state state) {
    const std::uint64_t bits = state.length + state.used * 8;
    state.block[state.used++] = 0x80;
    if (state.used > 56) {
        while (state.used < 64) state.block[state.used++] = 0;
        sha256_compress(state, state.block);
        state.used = 0;
    }
    while (state.used < 56) state.block[state.used++] = 0;
    for (int i = 7; i >= 0; --i) state.block[state.used++] = static_cast<unsigned char>((bits >> (i * 8)) & 0xffu);
    sha256_compress(state, state.block);
    char buffer[65];
    for (unsigned i = 0; i < 8; ++i)
        std::snprintf(buffer + i * 8, 9, "%08x", state.h[i]);
    return std::string(buffer, 64);
}
std::string sha256_file_hex(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    sha256_state state;
    sha256_init(state);
    std::array<char, 65536> buffer{};
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        if (count > 0) sha256_update(state, reinterpret_cast<const unsigned char *>(buffer.data()),
                                     static_cast<std::size_t>(count));
    }
    return sha256_final_hex(state);
}

std::string sha256_memory_hex(const void *data, std::size_t size) {
    sha256_state state;
    sha256_init(state);
    if (size != 0)
        sha256_update(state, reinterpret_cast<const unsigned char *>(data), size);
    return sha256_final_hex(state);
}

void print_usage(const char *program) {
    std::cerr
        << "usage: " << program << " MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR\n"
        << "   or: " << program << " --server MOTION.gguf TEXT_BUNDLE\n"
        << "   or: " << program << " MOTION.gguf TEXT_BUNDLE --sequence TRANSITION STEPS SEED OUTPUT_DIR FRAME PROMPT.txt [...]\n"
        << "   or: " << program << " MOTION.gguf TEXT_BUNDLE --prompt PROMPT.txt --frames N [options]\n"
        << "   or: " << program << " MOTION.gguf TEXT_BUNDLE --text T1 --text T2 --num-frames N1,N2 \\\n"
        << "          [--num-transition-frames 5] [--constraints C.json] ... --features-out DIR\n"
        << "       (TEXT_BUNDLE may be - for the precomputed-embedding path;\n"
        << "        --server confines client output/prompt paths to its working directory\n"
        << "        or $KIMODO_SERVER_ALLOWED_ROOT)\n"
        << "\n"
        << "feature generation options:\n"
        << "  --prompt FILE        prompt file; repeatable, one segment prompt per occurrence\n"
        << "  --text STRING        inline prompt; repeatable, one segment prompt per occurrence\n"
        << "  --prompts-file FILE  multi-prompt segments, one prompt per line\n"
        << "  --embedding FILE     4096-value F32 embedding (multi-prompt: same for every segment)\n"
        << "  --multi-prompt       force multi-prompt/segment mode (implied by >1 prompt source)\n"
        << "  --num-transition-frames N   segment blend length, default 5\n"
        << "  --frames N | --num-frames N[,N...]                 single mode: per-sample frame counts;\n"
        << "                                                     multi mode: per-SEGMENT frame counts\n"
        << "  --num-samples N --steps N --seed N\n"
        << "  --cfg-type nocfg|regular|separated\n"
        << "  --cfg-weight W[,W]   --text-cfg W   --constraint-cfg W\n"
        << "  --first-heading-angle RAD\n"
        << "  --constraints FILE   constraints JSON (constraint-conditioned generation)\n"
        << "  --constraint-conflict-policy upstream|priority\n"
        << "                         overlapping constraint target policy (default upstream; env\n"
        << "                         KIMODO_CONSTRAINT_CONFLICT_POLICY overrides the default; priority\n"
        << "                         applies the same order as Python post-processing)\n"
        << "  --observed FILE --mask FILE [--observed-normalized|--observed-raw]\n"
        << "  --headings-file FILE   per-sample F32 first-heading angles\n"
        << "  --noise-file FILE      deterministic [num_samples,max_frames,motion_dim] F32 noise\n"
        << "  --perturbation-plan FILE\n"
        << "                         opt-in diffusion perturbation/snapshot plan JSON (max 16 MiB;\n"
        << "                         noise files max 64 MiB each / 128 MiB total; plan paths are\n"
        << "                         trusted local input, see docs/USAGE.md section 9.5)\n"
        << "  --snapshot-steps LIST  comma-separated DDIM step indices (schedule index i,\n"
        << "                         0..steps-1; first executed step is steps-1) to export\n"
        << "  --snapshot-stage STAGE snapshot stage: state|clean|state_after (default state_after)\n"
        << "  --snapshot-out DIR     snapshot directory (conflicts with plan snapshots, inputs,\n"
        << "                         --features-out/--out/--condition-out/--stats-out rejected)\n"
        << "  --condition-out DIR    write the normalized observed.f32/mask.f32/meta.json\n"
        << "  --features-out DIR     write features_XX.f32 + meta_XX.json\n"
        << "  --stats-out FILE       write normalization statistics JSON\n"
        << "  --out DIR              write legacy root_positions/local_rotations_xyzw\n"
        << "  --progress[=auto|on|off]  real-time DDIM denoising progress on stderr\n"
        << "  --no-progress          disable the progress display\n"
        << "                         (default auto: on for a TTY stderr; KIMODO_PROGRESS=auto|on|off\n"
        << "                          env is overridden by --progress/--no-progress)\n";
}

} // namespace
namespace {

std::filesystem::path normalize_for_conflict(const std::filesystem::path &path) {
    if (path.empty()) return {};
    std::error_code error;
    const auto absolute = std::filesystem::absolute(path, error);
    if (error) return path.lexically_normal();
    std::error_code canonical_error;
    const auto canonical = std::filesystem::weakly_canonical(absolute, canonical_error);
    if (!canonical_error) return canonical;
    return absolute.lexically_normal();
}

bool path_within_or_equal_for_conflict(const std::filesystem::path &candidate,
                                       const std::filesystem::path &root) {
    auto root_part = root.begin();
    auto candidate_part = candidate.begin();
    for (; root_part != root.end(); ++root_part, ++candidate_part) {
        if (candidate_part == candidate.end() || *candidate_part != *root_part) return false;
    }
    return true;
}

void check_output_parent_directories(const std::filesystem::path &path, const char *label) {
    const auto target = normalize_for_conflict(path);
    if (target.empty()) return;
    auto parent = target.parent_path();
    while (!parent.empty()) {
        std::error_code error;
        const auto status = std::filesystem::status(parent, error);
        if (!error && std::filesystem::exists(status)) {
            if (!std::filesystem::is_directory(status))
                throw std::runtime_error(std::string("output path conflict: parent of ") + label +
                                         " is not a directory: " + path.string());
            break;
        }
        const auto next = parent.parent_path();
        if (next == parent) break;
        parent = next;
    }
}

void check_output_file_target(const std::filesystem::path &path, const char *label) {
    std::error_code error;
    const auto status = std::filesystem::status(path, error);
    if (error || !std::filesystem::exists(status)) return;
    if (std::filesystem::is_directory(status))
        throw std::runtime_error(std::string("output path conflict: ") + label +
                                 " is a directory: " + path.string());
    if (!std::filesystem::is_regular_file(status))
        throw std::runtime_error(std::string("output path conflict: ") + label +
                                 " is not a regular file: " + path.string());
}

struct named_input {
    const char *label;
    std::filesystem::path original;
    std::filesystem::path canonical;
};

std::vector<named_input> collect_named_inputs(const cli_options &options,
                                              const perturbation_cli_inputs &perturbation) {
    std::vector<named_input> inputs;
    const auto add_input = [&](const char *label, const std::string &value) {
        if (value.empty()) return;
        const std::filesystem::path original(value);
        inputs.push_back({label, original, normalize_for_conflict(original)});
    };
    add_input("motion model", options.model_path);
    add_input("text bundle", options.text_path);
    add_input("--constraints", options.constraints_file);
    add_input("--observed", options.observed_file);
    add_input("--mask", options.mask_file);
    add_input("--headings-file", options.headings_file);
    add_input("--noise-file", options.noise_file);
    add_input("--perturbation-plan", options.perturbation_plan_file);
    add_input("--embedding", options.embedding_file);
    add_input("--prompts-file", options.prompts_file);
    for (const auto &source : options.prompts)
        if (source.is_file) add_input("prompt file", source.value);
    for (const std::string &noise_file : perturbation.noise_files)
        add_input("perturbation noise file", noise_file);
    return inputs;
}

void validate_output_paths(const cli_options &options,
                           const perturbation_cli_inputs *perturbation = nullptr) {
    struct output_dir {
        const char *flag;
        std::filesystem::path original;
        std::filesystem::path canonical;
    };
    std::vector<output_dir> output_dirs;
    const auto add_output_dir = [&](const char *flag, const std::string &value) {
        if (value.empty()) return;
        const std::filesystem::path original(value);
        check_output_parent_directories(original, flag);
        std::error_code error;
        const auto status = std::filesystem::status(original, error);
        if (!error && std::filesystem::exists(status) &&
            !std::filesystem::is_directory(status))
            throw std::runtime_error(std::string("output path conflict: ") + flag +
                                     " exists and is not a directory: " + original.string());
        output_dirs.push_back({flag, original, normalize_for_conflict(original)});
    };
    add_output_dir("--condition-out", options.condition_out);
    add_output_dir("--features-out", options.features_out);
    add_output_dir("--out", options.out_dir);
    add_output_dir("--snapshot-out", options.snapshot_out);
    const bool has_plan_snapshots =
        perturbation != nullptr && perturbation->plan_has_snapshots;
    if (has_plan_snapshots)
        add_output_dir("--perturbation-plan snapshots.dir",
                       perturbation->plan_snapshot_dir);
    for (std::size_t i = 0; i < output_dirs.size(); ++i) {
        for (std::size_t j = i + 1; j < output_dirs.size(); ++j) {
            const auto &first = output_dirs[i];
            const auto &second = output_dirs[j];
            const bool overlap = first.canonical == second.canonical ||
                                 path_within_or_equal_for_conflict(first.canonical,
                                                                   second.canonical) ||
                                 path_within_or_equal_for_conflict(second.canonical,
                                                                   first.canonical);
            if (overlap)
                throw std::runtime_error(std::string("output path conflict: ") + first.flag +
                                         " and " + second.flag + " must not overlap (" +
                                         first.original.string() + " vs " +
                                         second.original.string() + ")");
        }
    }

    const bool has_condition = !options.condition_out.empty();
    const bool has_features = !options.features_out.empty();
    const bool has_out = !options.out_dir.empty();
    const std::filesystem::path condition_dir =
        has_condition ? normalize_for_conflict(options.condition_out) : std::filesystem::path{};
    const std::filesystem::path features_dir =
        has_features ? normalize_for_conflict(options.features_out) : std::filesystem::path{};
    const std::filesystem::path out_dir =
        has_out ? normalize_for_conflict(options.out_dir) : std::filesystem::path{};
    std::vector<std::filesystem::path> snapshot_dirs;
    if (!options.snapshot_out.empty())
        snapshot_dirs.push_back(normalize_for_conflict(options.snapshot_out));
    if (has_plan_snapshots && !perturbation->plan_snapshot_dir.empty())
        snapshot_dirs.push_back(normalize_for_conflict(perturbation->plan_snapshot_dir));

    const perturbation_cli_inputs empty_perturbation;
    const perturbation_cli_inputs &effective_perturbation =
        perturbation ? *perturbation : empty_perturbation;
    const std::vector<named_input> inputs =
        collect_named_inputs(options, effective_perturbation);

    // Output directories must not be an input path (file or directory).
    for (const auto &input : inputs) {
        for (const auto &dir : output_dirs) {
            if (input.canonical == dir.canonical)
                throw std::runtime_error(std::string("output path conflict: ") + dir.flag +
                                         " (" + dir.original.string() +
                                         ") conflicts with input " + input.label + " (" +
                                         input.original.string() + ")");
        }
        const auto parent = input.canonical.parent_path();
        const std::string filename = input.canonical.filename().string();
        if (has_condition && parent == condition_dir &&
            is_contract_condition_output_name(filename))
            throw std::runtime_error("output path conflict: input " +
                                     std::string(input.label) + " (" +
                                     input.original.string() +
                                     ") matches a file managed by --condition-out");
        if (has_features && parent == features_dir &&
            is_contract_feature_name_including_temp(filename))
            throw std::runtime_error("output path conflict: input " +
                                     std::string(input.label) + " (" +
                                     input.original.string() +
                                     ") matches a file managed by --features-out");
        if (has_out && parent == out_dir && is_contract_motion_name_including_temp(filename))
            throw std::runtime_error("output path conflict: input " +
                                     std::string(input.label) + " (" +
                                     input.original.string() +
                                     ") matches a file managed by --out");
    }

    if (has_condition) {
        for (const char *name : {"observed.f32", "mask.f32", "meta.json"}) {
            const std::filesystem::path target =
                std::filesystem::path(options.condition_out) / name;
            check_output_file_target(target, "--condition-out");
            check_output_parent_directories(target, "--condition-out");
            const auto target_canonical = normalize_for_conflict(target);
            for (const auto &input : inputs)
                if (target_canonical == input.canonical)
                    throw std::runtime_error("output path conflict: --condition-out/" +
                                             std::string(name) + " would overwrite input " +
                                             input.label + " (" + input.original.string() + ")");
        }
    }

    if (!options.stats_out.empty()) {
        const std::filesystem::path stats_original(options.stats_out);
        check_output_file_target(stats_original, "--stats-out");
        check_output_parent_directories(stats_original, "--stats-out");
        const auto stats_canonical = normalize_for_conflict(stats_original);
        if (has_condition &&
            path_within_or_equal_for_conflict(stats_canonical, condition_dir))
            throw std::runtime_error(
                "output path conflict: --stats-out must not be inside --condition-out: " +
                stats_original.string());
        if (has_features &&
            path_within_or_equal_for_conflict(stats_canonical, features_dir))
            throw std::runtime_error(
                "output path conflict: --stats-out must not be inside --features-out: " +
                stats_original.string());
        if (has_out) {
            if (path_within_or_equal_for_conflict(stats_canonical, out_dir))
                throw std::runtime_error(
                    "output path conflict: --stats-out must not be inside --out: " +
                    stats_original.string());
        }
        for (const auto &snapshot_dir : snapshot_dirs) {
            if (path_within_or_equal_for_conflict(stats_canonical, snapshot_dir))
                throw std::runtime_error(
                    "output path conflict: --stats-out must not be inside snapshot output "
                    "directory (" + snapshot_dir.string() + "): " +
                    stats_original.string());
        }
        for (const auto &input : inputs) {
            if (stats_canonical == input.canonical)
                throw std::runtime_error("output path conflict: --stats-out (" +
                                         stats_original.string() + ") would overwrite input " +
                                         input.label + " (" + input.original.string() + ")");
        }
        const auto stats_temp_canonical =
            normalize_for_conflict(std::filesystem::path(options.stats_out + ".tmp"));
        for (const auto &input : inputs) {
            if (stats_temp_canonical == input.canonical)
                throw std::runtime_error(
                    "output path conflict: --stats-out temporary file would overwrite input " +
                    std::string(input.label) + " (" + input.original.string() + ")");
        }
        for (const auto &snapshot_dir : snapshot_dirs) {
            if (path_within_or_equal_for_conflict(stats_temp_canonical, snapshot_dir))
                throw std::runtime_error(
                    "output path conflict: --stats-out temporary file must not be inside "
                    "snapshot output directory (" + snapshot_dir.string() + "): " +
                    stats_original.string() + ".tmp");
        }
    }
}

void validate_planned_output_targets(const cli_options &options, unsigned sample_count) {
    const bool multi = sample_count > 1;
    if (!options.condition_out.empty()) {
        const std::filesystem::path directory(options.condition_out);
        for (const char *name : {"observed.f32", "mask.f32", "meta.json"}) {
            const auto target = directory / name;
            check_output_file_target(target, "--condition-out");
            check_output_parent_directories(target, "--condition-out");
        }
    }
    if (!options.stats_out.empty()) {
        const std::filesystem::path target(options.stats_out);
        check_output_file_target(target, "--stats-out");
        check_output_parent_directories(target, "--stats-out");
    }
    if (!options.features_out.empty()) {
        const std::filesystem::path directory(options.features_out);
        for (unsigned sample = 0; sample < sample_count; ++sample) {
            const std::string suffix = sample_suffix(sample, multi);
            const auto feature_target = directory / ("features" + suffix + ".f32");
            const auto meta_target = directory / ("meta" + suffix + ".json");
            check_output_file_target(feature_target, "--features-out");
            check_output_file_target(meta_target, "--features-out");
            check_output_parent_directories(feature_target, "--features-out");
            check_output_parent_directories(meta_target, "--features-out");
        }
    }
    if (!options.out_dir.empty()) {
        const std::filesystem::path directory(options.out_dir);
        for (unsigned sample = 0; sample < sample_count; ++sample) {
            const std::string suffix = sample_suffix(sample, multi);
            const auto root_target = directory / ("root_positions" + suffix + ".f32");
            const auto rotation_target =
                directory / ("local_rotations_xyzw" + suffix + ".f32");
            check_output_file_target(root_target, "--out");
            check_output_file_target(rotation_target, "--out");
            check_output_parent_directories(root_target, "--out");
            check_output_parent_directories(rotation_target, "--out");
        }
    }
}

bool snapshot_filename_is_selected(std::string_view filename,
                                   const snapshot_cli_spec &spec,
                                   const std::unordered_set<std::string> &labels,
                                   const std::unordered_set<std::string> &step_tokens) {
    constexpr std::string_view suffix = ".f32";
    if (filename.size() <= suffix.size() ||
        filename.substr(filename.size() - suffix.size()) != suffix)
        return false;
    std::string_view stem = filename.substr(0, filename.size() - suffix.size());
    const auto step_pos = stem.rfind("_step_");
    if (step_pos == std::string_view::npos) return false;
    const std::string step_text(stem.substr(step_pos + 6));
    if (step_tokens.find(step_text) == step_tokens.end()) return false;
    stem = stem.substr(0, step_pos);
    if (!spec.prefix.empty()) {
        if (stem.size() <= spec.prefix.size()) return false;
        if (stem.substr(0, spec.prefix.size()) != spec.prefix) return false;
        if (stem[spec.prefix.size()] != '_') return false;
        stem.remove_prefix(spec.prefix.size() + 1);
    }
    for (const std::string &stage : spec.stages) {
        if (stem == stage) {
            if (labels.find("") != labels.end()) return true;
        } else if (stem.size() > stage.size() + 1 &&
                   stem.substr(0, stage.size()) == stage &&
                   stem[stage.size()] == '_') {
            const std::string label(stem.substr(stage.size() + 1));
            if (labels.find(label) != labels.end()) return true;
        }
    }
    return false;
}

// Early snapshot target validation (before model load): rejects a snapshot
// directory that is a file, inputs that would be overwritten by a generated
// snapshot file/temporary name, and existing directories at generated target
// names.  CLI/model still re-check at write time for races and new files.
void validate_snapshot_targets(const cli_options &options,
                               const perturbation_cli_inputs &perturbation,
                               bool multi_prompt, unsigned num_samples,
                               std::size_t segment_count) {
    const snapshot_cli_spec spec = resolve_snapshot_cli_spec(options, perturbation);
    if (!spec.enabled) return;
    if (spec.directory.empty())
        throw std::runtime_error(std::string(spec.flag) +
                                 ": snapshot output directory is empty");
    check_output_parent_directories(spec.directory, spec.flag);
    std::error_code status_error;
    const auto status = std::filesystem::status(spec.directory, status_error);
    const bool exists_as_directory =
        !status_error && std::filesystem::exists(status) &&
        std::filesystem::is_directory(status);
    if (!status_error && std::filesystem::exists(status) && !exists_as_directory)
        throw std::runtime_error(std::string("output path conflict: ") + spec.flag +
                                 " exists and is not a directory: " +
                                 spec.directory.string());
    std::unordered_set<std::string> labels;
    if (multi_prompt) {
        for (unsigned sample = 0; sample < num_samples; ++sample)
            for (std::size_t segment = 0; segment < segment_count; ++segment)
                labels.insert("sample" + std::to_string(sample) + "_segment" +
                              std::to_string(segment));
    } else {
        labels.insert("");
    }
    std::unordered_set<std::string> step_tokens;
    for (const unsigned step : spec.steps) step_tokens.insert(std::to_string(step));
    const std::filesystem::path directory_canonical =
        normalize_for_conflict(spec.directory);
    for (const auto &input : collect_named_inputs(options, perturbation)) {
        if (input.canonical.parent_path() != directory_canonical) continue;
        const std::string name = input.canonical.filename().string();
        if (snapshot_filename_is_selected(name, spec, labels, step_tokens))
            throw std::runtime_error("output path conflict: snapshot target " + name +
                                     " would overwrite input " + input.label + " (" +
                                     input.original.string() + ")");
        if (name.size() > 4 && name.ends_with(".tmp")) {
            const std::string base = name.substr(0, name.size() - 4);
            if (snapshot_filename_is_selected(base, spec, labels, step_tokens))
                throw std::runtime_error("output path conflict: snapshot temporary file " +
                                         name + " conflicts with input " + input.label +
                                         " (" + input.original.string() + ")");
        }
    }
    if (exists_as_directory) {
        std::error_code iterate_error;
        std::filesystem::directory_iterator iterator(spec.directory, iterate_error);
        if (iterate_error)
            throw std::runtime_error("cannot read snapshot output directory " +
                                     spec.directory.string() + ": " +
                                     iterate_error.message());
        for (const auto &entry : iterator) {
            std::error_code entry_error;
            if (!entry.is_directory(entry_error)) continue;
            const std::string name = entry.path().filename().string();
            if (snapshot_filename_is_selected(name, spec, labels, step_tokens))
                throw std::runtime_error(
                    "output path conflict: snapshot target is an existing directory: " +
                    entry.path().string());
        }
    }
}

struct external_condition_inputs {
    std::string constraints_json;
    std::vector<float> observed;
    std::vector<float> mask;
    std::vector<float> headings;
};

external_condition_inputs read_external_condition_inputs(
    const cli_options &options, const std::vector<unsigned> &frame_counts) {
    external_condition_inputs inputs;
    // Defensive duplicate of the run_flag_mode check: keep the helper safe for
    // any future caller that bypasses the CLI front end.
    if (!options.constraints_file.empty() &&
        (!options.observed_file.empty() || !options.mask_file.empty()))
        throw std::runtime_error("--constraints cannot be combined with --observed/--mask; "
                                 "supply exactly one conditioning source");
    if (!options.constraints_file.empty()) {
        if (std::adjacent_find(frame_counts.begin(), frame_counts.end(),
                               std::not_equal_to<unsigned>()) != frame_counts.end())
            throw std::runtime_error("--constraints requires one shared frame count per batch");
        inputs.constraints_json = read_text_file(options.constraints_file);
    }
    if (!options.observed_file.empty() || !options.mask_file.empty()) {
        if (options.observed_file.empty() || options.mask_file.empty())
            throw std::runtime_error("--observed and --mask must be supplied together");
        inputs.observed = read_f32_file(options.observed_file);
        inputs.mask = read_f32_file(options.mask_file);
    }
    if (!options.headings_file.empty()) {
        inputs.headings = read_f32_file(options.headings_file);
        if (inputs.headings.size() != frame_counts.size())
            throw std::runtime_error("--headings-file must contain one F32 value per sample");
    }
    return inputs;
}

std::optional<kimodo::motion_condition> build_external_condition(
    kimodo::model &model, const cli_options &options,
    external_condition_inputs &inputs, const std::vector<unsigned> &frame_counts,
    kimodo::constraint_conflict_policy conflict_policy) {
    const unsigned num_samples = static_cast<unsigned>(frame_counts.size());
    const unsigned max_frames = *std::max_element(frame_counts.begin(), frame_counts.end());
    const unsigned dim = model.info().motion_dim;
    kimodo::motion_condition condition;
    bool supplied = false;
    if (!options.constraints_file.empty()) {
        auto built = model.build_constraint_condition(inputs.constraints_json,
                                                      frame_counts.front(), num_samples,
                                                      conflict_policy);
        if (!built) throw std::runtime_error(built.error());
        condition = std::move(*built);
        supplied = true;
    }
    if (!options.observed_file.empty() || !options.mask_file.empty()) {
        const std::size_t expected = static_cast<std::size_t>(num_samples) * max_frames * dim;
        condition.observed = std::move(inputs.observed);
        condition.mask = std::move(inputs.mask);
        if (condition.observed.size() != expected || condition.mask.size() != expected)
            throw std::runtime_error("--observed/--mask must contain num_samples*max_frames*motion_dim F32 values");
        if (options.observed_raw) {
            auto stats = model.motion_statistics();
            if (!stats) throw std::runtime_error(stats.error());
            std::vector<float> mean(dim), stddev(dim);
            std::copy_n(stats->global_root_mean.begin(), 5, mean.begin());
            std::copy_n(stats->global_root_std.begin(), 5, stddev.begin());
            std::copy_n(stats->body_mean.begin(), model.info().body_dim, mean.begin() + 5);
            std::copy_n(stats->body_std.begin(), model.info().body_dim, stddev.begin() + 5);
            for (std::size_t i = 0; i < condition.observed.size(); ++i) {
                const std::size_t d = i % dim;
                // L-033/L-055: keep the square and eps addition separately
                // rounded (no FMA contraction on aarch64, matching torch).
                volatile float squared = stddev[d] * stddev[d];
                const float scale = std::sqrt(static_cast<float>(squared) +
                                              model.info().normalization_epsilon);
                condition.observed[i] = (condition.observed[i] - mean[d]) / scale;
            }
        }
        condition.frames = frame_counts;
        supplied = true;
    }
    if (!options.headings_file.empty()) {
        condition.first_heading = std::move(inputs.headings);
        supplied = true;
    }
    if (!supplied) return std::nullopt;
    return condition;
}

std::string json_float_array(const std::vector<float> &values) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) out += ", ";
        if (!std::isfinite(values[i])) {
            // Non-finite statistics have no JSON numeric literal; write null
            // instead of the invalid "nan.0"/"inf.0" token (L-049).
            out += "null";
            continue;
        }
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%.9g", static_cast<double>(values[i]));
        std::string text(buffer);
        if (text.find_first_of(".eE") == std::string::npos) text += ".0";
        out += text;
    }
    out += "]";
    return out;
}

void write_condition_output(kimodo::model &model, const kimodo::motion_condition &condition,
                            const cli_options &options,
                            const std::vector<unsigned> &frame_counts) {
    const std::filesystem::path directory(options.condition_out);
    // Build every byte of the contract before touching the filesystem so a
    // failure (stats, constraints hash, ...) leaves the previous outputs intact.
    auto stats = model.motion_statistics();
    if (!stats) throw std::runtime_error(stats.error());
    const std::string observed_sha =
        sha256_memory_hex(condition.observed.data(),
                          condition.observed.size() * sizeof(float));
    const std::string mask_sha =
        sha256_memory_hex(condition.mask.data(), condition.mask.size() * sizeof(float));
    const unsigned frames = *std::max_element(frame_counts.begin(), frame_counts.end());
    std::size_t mask_true = 0;
    for (const float value : condition.mask) mask_true += value > 0.5f ? 1 : 0;
    std::string meta = "{\n";
    meta += "  \"format\": \"kimodo-constraint-condition-v1\",\n";
    meta += "  \"skeleton\": \"" + model.info().skeleton + "\",\n";
    meta += "  \"joints\": " + std::to_string(model.info().joints) + ",\n";
    meta += "  \"motion_dim\": " + std::to_string(model.info().motion_dim) + ",\n";
    meta += "  \"frames\": " + std::to_string(frames) + ",\n";
    meta += "  \"batch\": " + std::to_string(frame_counts.size()) + ",\n";
    meta += "  \"normalized\": true,\n";
    meta += "  \"mask_true\": " + std::to_string(mask_true) + ",\n";
    // L-043: record the effective first-heading angles (condition headings
    // win over the scalar CLI angle, matching the model's priority).
    std::vector<float> effective_headings(frame_counts.size(), 0.f);
    if (!condition.first_heading.empty())
        effective_headings = condition.first_heading;
    else if (options.first_heading)
        std::fill(effective_headings.begin(), effective_headings.end(), *options.first_heading);
    meta += "  \"first_heading_angles\": " + json_float_array(effective_headings) + ",\n";
    meta += "  \"stats\": {\"global_root\": {\"mean\": " + json_float_array(stats->global_root_mean) +
            ", \"std\": " + json_float_array(stats->global_root_std) + "},";
    meta += "\"local_root\": {\"mean\": " + json_float_array(stats->local_root_mean) +
            ", \"std\": " + json_float_array(stats->local_root_std) + "},";
    meta += "\"body\": {\"mean\": " + json_float_array(stats->body_mean) +
            ", \"std\": " + json_float_array(stats->body_std) + "}},\n";
    if (!options.constraints_file.empty()) {
        // The path is a JSON string value; escape it so Windows backslashes and
        // quotes cannot produce an unparsable meta.json.
        meta += "  \"constraints\": {\"path\": \"" + kimodo::detail::json_escape(options.constraints_file) +
                "\", \"sha256\": \"" + sha256_file_hex(options.constraints_file) + "\"},\n";
    }
    meta += "  \"conflict_policy\": \"" +
            std::string(kimodo::constraint_conflict_policy_name(condition.conflict_policy)) +
            "\",\n";
    meta += "  \"constraint_warnings\": [";
    for (std::size_t index = 0; index < condition.warnings.size(); ++index) {
        const kimodo::constraint_warning &warning = condition.warnings[index];
        if (index != 0) meta += ", ";
        meta += "{\"code\": \"" + kimodo::detail::json_escape(warning.code) + "\", " +
                "\"feature\": \"" + kimodo::detail::json_escape(warning.feature) + "\", " +
                "\"field\": \"" + kimodo::detail::json_escape(warning.field) + "\", " +
                "\"frame\": " + std::to_string(warning.frame) + ", " +
                "\"winning_constraint\": " + std::to_string(warning.winning_constraint) + ", " +
                "\"postprocess_winning_constraint\": " +
                std::to_string(warning.postprocess_winning_constraint) + ", " +
                "\"conflict_policy\": \"" + kimodo::detail::json_escape(warning.conflict_policy) +
                "\", \"ambiguous\": " + (warning.ambiguous ? "true" : "false") + ", " +
                "\"consistent_with_postprocess\": " +
                (warning.consistent_with_postprocess ? "true" : "false") + ", " +
                "\"joints\": [";
        for (std::size_t joint = 0; joint < warning.joints.size(); ++joint) {
            if (joint != 0) meta += ", ";
            meta += std::to_string(warning.joints[joint]);
        }
        meta += "], \"constraint_indices\": [";
        for (std::size_t position = 0; position < warning.constraint_indices.size(); ++position) {
            if (position != 0) meta += ", ";
            meta += std::to_string(warning.constraint_indices[position]);
        }
        meta += "], \"message\": \"" + kimodo::detail::json_escape(warning.message) + "\"}";
    }
    meta += "],\n";
    meta += "  \"observed_sha256\": \"" + observed_sha + "\",\n";
    meta += "  \"mask_sha256\": \"" + mask_sha + "\"\n";
    meta += "}\n";

    ensure_output_directory(directory);
    staged_file_set staged;
    staged.stage(directory / "observed.f32",
                 condition.observed.empty()
                     ? nullptr
                     : reinterpret_cast<const char *>(condition.observed.data()),
                 condition.observed.size() * sizeof(float));
    staged.stage(directory / "mask.f32",
                 condition.mask.empty() ? nullptr
                                        : reinterpret_cast<const char *>(condition.mask.data()),
                 condition.mask.size() * sizeof(float));
    staged.stage(directory / "meta.json", meta.empty() ? nullptr : meta.data(), meta.size());
    staged.commit();
}

std::string read_prompt_source(const prompt_source &source) {
    return source.is_file ? read_text_file(source.value) : source.value;
}

// --prompts-file: one prompt per line, trailing CR stripped, blank lines skipped.
std::vector<std::string> read_prompt_lines(const std::string &path) {
    const std::string text = read_text_file(path);
    std::vector<std::string> lines;
    std::istringstream input(text);
    std::string line;
    while (std::getline(input, line)) {
        while (!line.empty() && line.back() == '\r') line.pop_back();
        if (is_blank_text(line)) continue;
        lines.push_back(line);
    }
    return lines;
}

struct multi_prompt_plan {
    std::vector<std::string> prompts;  // one per segment; empty for embedding mode
    std::vector<unsigned> segment_frames;
    unsigned num_samples = 1;
    unsigned transition_frames = 5;
    bool embedding_mode = false;
};

// Validate + resolve the multi-prompt CLI surface.  Runs before the model is
// loaded so argument errors never depend on weights.
multi_prompt_plan resolve_multi_prompt(const cli_options &options) {
    multi_prompt_plan plan;
    if (!options.observed_file.empty() || !options.mask_file.empty())
        throw std::runtime_error("--observed/--mask are not supported in multi-prompt mode "
                                 "(external conditions are single-prompt only)");
    if (!options.condition_out.empty())
        throw std::runtime_error("--condition-out is not supported in multi-prompt mode");
    if (!options.headings_file.empty())
        throw std::runtime_error("--headings-file is not supported in multi-prompt mode "
                                 "(one first heading applies to every sample)");
    if (!options.noise_file.empty())
        throw std::runtime_error("--noise-file is not supported in multi-prompt mode "
                                 "(noise is drawn per segment)");
    if (options.num_samples == 0 || options.num_samples > 256)
        throw std::runtime_error("--num-samples must be in 1..256");
    if (options.transition_frames > 60)
        throw std::runtime_error("--num-transition-frames must be in 0..60");
    plan.num_samples = options.num_samples;
    plan.transition_frames = options.transition_frames;
    plan.embedding_mode = !options.embedding_file.empty();
    if (!options.prompts_file.empty()) {
        if (!options.prompts.empty())
            throw std::runtime_error("--prompts-file cannot be combined with --text/--prompt");
        if (plan.embedding_mode)
            throw std::runtime_error("--prompts-file cannot be combined with --embedding");
        plan.prompts = read_prompt_lines(options.prompts_file);
    } else {
        for (const prompt_source &source : options.prompts)
            plan.prompts.push_back(read_prompt_source(source));
    }
    if (plan.embedding_mode) {
        if (!plan.prompts.empty())
            throw std::runtime_error("--embedding cannot be combined with --text/--prompt/--prompts-file");
        if (options.num_frames.empty())
            throw std::runtime_error("multi-prompt --embedding requires --num-frames "
                                     "with one entry per segment");
        plan.segment_frames = options.num_frames;
    } else {
        if (plan.prompts.empty())
            throw std::runtime_error("multi-prompt mode requires --text/--prompt/--prompts-file "
                                     "or --embedding (use --multi-prompt to force it)");
        for (const std::string &prompt : plan.prompts)
            if (is_blank_text(prompt))
                throw std::runtime_error("multi-prompt segments must contain a non-empty prompt");
        if (options.num_frames.empty()) {
            if (!options.frames_given)
                throw std::runtime_error("--frames or --num-frames is required");
            plan.segment_frames.assign(plan.prompts.size(), options.frames);
        } else {
            if (options.num_frames.size() != plan.prompts.size())
                throw std::runtime_error("--num-frames must contain one frame count per segment (" +
                                         std::to_string(plan.prompts.size()) + " segments)");
            plan.segment_frames = options.num_frames;
        }
    }
    if (plan.segment_frames.empty())
        throw std::runtime_error("multi-prompt mode requires at least one segment");
    if (plan.segment_frames.size() > 16)
        throw std::runtime_error("multi-prompt mode supports at most 16 segments");
    if (options.frames_given)
        for (const unsigned frames : plan.segment_frames)
            if (frames != options.frames)
                throw std::runtime_error("--frames contradicts the --num-frames list");
    if (plan.segment_frames.size() > 1 && plan.transition_frames == 0)
        throw std::runtime_error("--num-transition-frames must be in 1..60 for multi-segment runs");
    std::uint64_t total_frames = 0;
    for (std::size_t index = 0; index < plan.segment_frames.size(); ++index) {
        const unsigned frames = plan.segment_frames[index];
        if (frames < 2 || frames > 10000)
            throw std::runtime_error("each --num-frames segment length must be in 2..10000");
        if (plan.segment_frames.size() > 1 && plan.transition_frames >= frames)
            throw std::runtime_error("--num-transition-frames must be shorter than "
                                     "every sequence segment");
        total_frames += frames;
    }
    if (total_frames == 0 || total_frames > 10000)
        throw std::runtime_error("total sequence frames must be in 1..10000");
    return plan;
}

struct feature_output_context {
    std::string prompt;
    std::vector<std::string> prompts;
    std::vector<unsigned> segment_frames;
    unsigned transition_frames = 0;
    std::uint64_t seed = 42;
    unsigned diffusion_steps = 100;
    kimodo::cfg_type cfg = kimodo::cfg_type::separated;
    float text_cfg_weight = 2.f;
    float constraint_cfg_weight = 2.f;
    const std::vector<float> *first_headings = nullptr;
    std::optional<float> first_heading;
    std::string constraints_path;
    std::string constraints_sha256;
    std::string conflict_policy;
    const kimodo::motion_stats *stats = nullptr;
};

kimodo::motion_features_meta make_feature_output_meta(const feature_output_context &context,
                                                      unsigned sample) {
    kimodo::motion_features_meta meta;
    meta.prompt = context.prompt;
    meta.seed = context.seed;
    meta.diffusion_steps = context.diffusion_steps;
    meta.cfg = context.cfg;
    meta.text_cfg_weight = context.text_cfg_weight;
    meta.constraint_cfg_weight = context.constraint_cfg_weight;
    if (context.first_headings && !context.first_headings->empty())
        meta.first_heading_angle = (*context.first_headings)[sample];
    else if (context.first_heading)
        meta.first_heading_angle = *context.first_heading;
    meta.prompts = context.prompts;
    meta.segment_frames = context.segment_frames;
    meta.num_transition_frames = context.transition_frames;
    meta.constraints_path = context.constraints_path;
    meta.constraints_sha256 = context.constraints_sha256;
    meta.conflict_policy = context.conflict_policy;
    if (context.stats) {
        meta.include_stats = true;
        meta.stats = *context.stats;
    }
    return meta;
}

void write_features_output(const std::filesystem::path &directory,
                           const kimodo::motion_features &features,
                           const feature_output_context &context) {
    ensure_output_directory(directory);
    staged_file_set staged;
    std::vector<std::string> new_names;
    new_names.reserve(static_cast<std::size_t>(features.num_samples) * 2);
    const bool multi = features.num_samples > 1;
    for (unsigned sample = 0; sample < features.num_samples; ++sample) {
        auto slice = kimodo::motion_features_sample(features, sample);
        if (!slice) throw std::runtime_error(slice.error());
        const std::string suffix = sample_suffix(sample, multi);
        const std::string feature_name = "features" + suffix + ".f32";
        const std::string meta_name = "meta" + suffix + ".json";
        new_names.push_back(feature_name);
        new_names.push_back(meta_name);
        const kimodo::motion_features_meta meta = make_feature_output_meta(context, sample);
        const std::string meta_text = kimodo::motion_features_meta_json(*slice, meta);
        staged.stage(directory / feature_name,
                     slice->data.empty()
                         ? nullptr
                         : reinterpret_cast<const char *>(slice->data.data()),
                     slice->data.size() * sizeof(float));
        staged.stage(directory / meta_name,
                     meta_text.empty() ? nullptr : meta_text.data(), meta_text.size());
    }
    staged.commit();
    remove_stale_feature_outputs(directory, new_names);
}

void write_motion_features_output(const std::filesystem::path &directory, kimodo::model &model,
                                  const kimodo::motion_features &features) {
    staged_file_set staged;
    std::vector<std::string> new_names;
    new_names.reserve(static_cast<std::size_t>(features.num_samples) * 2);
    const bool multi = features.num_samples > 1;
    for (unsigned sample = 0; sample < features.num_samples; ++sample) {
        auto decoded = model.decode_features(features, sample);
        if (!decoded) throw std::runtime_error(decoded.error());
        const std::string suffix = sample_suffix(sample, multi);
        new_names.push_back("root_positions" + suffix + ".f32");
        new_names.push_back("local_rotations_xyzw" + suffix + ".f32");
        stage_motion_output(directory, *decoded, suffix, staged);
    }
    staged.commit();
    remove_stale_motion_outputs(directory, new_names);
}

// Upstream _multiprompt flag-mode path: one prompt/embedding per segment,
// optional full-sequence --constraints cropped per segment by the model API.
// This is upstream post_processing=False semantics (C++ has no
// post_process_motion); per-segment postprocessing remains a Python option.
void run_multi_prompt_mode(const cli_options &options, const resolved_cfg &cfg,
                           const perturbation_cli_inputs &perturbation_inputs) {
    const multi_prompt_plan plan = resolve_multi_prompt(options);
    const kimodo::constraint_conflict_policy conflict_policy = resolve_conflict_policy(options);
    validate_planned_output_targets(options, plan.num_samples);
    validate_snapshot_targets(options, perturbation_inputs, /*multi_prompt=*/true,
                              plan.num_samples, plan.segment_frames.size());
    std::optional<std::array<float, kimodo::embedding_width>> embedding;
    if (plan.embedding_mode) {
        const auto embedding_values = read_f32_file(options.embedding_file);
        if (embedding_values.size() != kimodo::embedding_width)
            throw std::runtime_error("--embedding must contain exactly 4096 F32 values");
        embedding.emplace();
        std::copy(embedding_values.begin(), embedding_values.end(), embedding->begin());
    }
    std::string constraints_json;
    if (!options.constraints_file.empty())
        constraints_json = read_text_file(options.constraints_file);
    auto loaded = kimodo::model::load(options.model_path, options.text_path);
    if (!loaded) throw std::runtime_error(loaded.error());
    kimodo::model &model = **loaded;
    kimodo::feature_options feature_options;
    feature_options.num_samples = plan.num_samples;
    feature_options.diffusion_steps = options.steps;
    feature_options.seed = options.seed;
    feature_options.cfg = cfg.type;
    feature_options.text_cfg_weight = cfg.text;
    feature_options.constraint_cfg_weight = cfg.constraint;
    feature_options.conflict_policy = conflict_policy;
    apply_perturbation_options(feature_options, options, perturbation_inputs);
    if (options.first_heading) {
        feature_options.has_first_heading_angle = true;
        feature_options.first_heading_angle = *options.first_heading;
    }
    kimodo::motion_features features;
    {
        kimodo::detail::progress_reporter progress(resolve_progress_mode(options));
        active_progress_scope progress_scope(progress.enabled() ? &progress : nullptr);
        if (plan.embedding_mode) {
            const std::vector<std::array<float, kimodo::embedding_width>> embeddings(
                plan.segment_frames.size(), *embedding);
            auto generated = model.generate_embedding_features_sequence(
                embeddings, plan.segment_frames, plan.transition_frames, feature_options,
                constraints_json);
            if (!generated) throw std::runtime_error(generated.error());
            features = std::move(*generated);
        } else {
            std::vector<kimodo::prompt_segment> segments;
            segments.reserve(plan.prompts.size());
            for (std::size_t index = 0; index < plan.prompts.size(); ++index)
                segments.push_back({plan.prompts[index], plan.segment_frames[index]});
            auto generated = model.generate_text_features_sequence(
                segments, plan.transition_frames, feature_options, constraints_json);
            if (!generated) throw std::runtime_error(generated.error());
            features = std::move(*generated);
        }
        progress.finish(true);
    }
    std::optional<kimodo::motion_stats> stats;
    if (!options.stats_out.empty() || !options.features_out.empty()) {
        auto value = model.motion_statistics();
        if (!value) throw std::runtime_error(value.error());
        stats = std::move(*value);
    }
    if (!options.stats_out.empty()) {
        write_stats_file(options.stats_out, *stats);
    }
    if (!options.features_out.empty()) {
        feature_output_context context;
        context.prompt = plan.prompts.empty() ? std::string() : plan.prompts.front();
        context.prompts = plan.prompts;
        context.segment_frames = plan.segment_frames;
        context.transition_frames = plan.transition_frames;
        context.seed = options.seed;
        context.diffusion_steps = options.steps;
        context.cfg = cfg.type;
        context.text_cfg_weight = cfg.text;
        context.constraint_cfg_weight = cfg.constraint;
        context.first_heading = options.first_heading;
        context.constraints_path = options.constraints_file;
        if (!options.constraints_file.empty())
            context.constraints_sha256 = sha256_file_hex(options.constraints_file);
        if (!options.constraints_file.empty() || options.conflict_policy_given)
            context.conflict_policy =
                kimodo::constraint_conflict_policy_name(conflict_policy);
        context.stats = stats ? &*stats : nullptr;
        write_features_output(options.features_out, features, context);
    }
    if (!options.out_dir.empty()) {
        write_motion_features_output(options.out_dir, model, features);
    }
    std::cout << "generated " << features.num_samples << " multi-prompt sample(s), frames "
              << features.max_frames << " (segments:";
    for (const unsigned frames : plan.segment_frames) std::cout << ' ' << frames;
    std::cout << "), motion_dim " << features.motion_dim << ", transition_frames "
              << plan.transition_frames << ", cfg " << kimodo::cfg_type_name(cfg.type) << '\n';
}

void run_flag_mode(int argc, char **argv) {
    const cli_options options = parse_flags(argc, argv);
    if (options.help) { print_usage(argv[0]); return; }
    // Read the opt-in plan (size/step/noise validated, bounded) first so
    // plan-embedded snapshot paths participate in the early output conflict
    // checks below.  All validation still happens before any weights are loaded.
    const perturbation_cli_inputs perturbation_inputs = read_perturbation_cli_inputs(options);
    // Reject output path conflicts (including plan-embedded snapshot dirs and
    // referenced noise files) before any other option handling, input reading,
    // weight loading, or file writes.
    validate_output_paths(options, &perturbation_inputs);
    // constraints_json and an external observed/mask both define the same
    // conditioning tensor.  build_external_condition used to let the external
    // buffers silently replace the constraint condition; reject the ambiguous
    // combination up front, before any weights are loaded, matching the C API
    // contract ("supply either ..., not both").
    if (!options.constraints_file.empty() &&
        (!options.observed_file.empty() || !options.mask_file.empty()))
        throw std::runtime_error("--constraints cannot be combined with --observed/--mask; "
                                 "supply exactly one conditioning source");
    // L-050: observed/mask pairing is validated in parse_flags before any model
    // load.  M-14: --condition-out requires an observed/mask-producing source;
    // --headings-file alone only supplies first-heading angles.
    if (!options.condition_out.empty() && options.constraints_file.empty() &&
        options.observed_file.empty())
        throw std::runtime_error("--condition-out requires --constraints or --observed/--mask "
                                 "(--headings-file alone does not provide observed/mask)");
    if (options.first_heading && !options.headings_file.empty())
        throw std::runtime_error("--first-heading-angle and --headings-file are mutually exclusive");
    const resolved_cfg cfg = resolve_cfg(options);
    const kimodo::constraint_conflict_policy conflict_policy = resolve_conflict_policy(options);
    // All numeric ranges/float finiteness were validated while parsing flags.
    // An empty/whitespace --text value is treated as no prompt source (upstream
    // zeroes an empty prompt; the C++ CLI keeps the legacy "missing prompt"
    // rejection).  More than one prompt source, --prompts-file, or an explicit
    // --multi-prompt switches to the segment (multi-prompt) path.
    std::size_t prompt_sources = options.prompts.size();
    if (options.prompts_file.empty() && prompt_sources == 1 &&
        !options.prompts[0].is_file && is_blank_text(options.prompts[0].value))
        prompt_sources = 0;
    if (options.multi_prompt || !options.prompts_file.empty() || prompt_sources > 1) {
        run_multi_prompt_mode(options, cfg, perturbation_inputs);
        return;
    }
    const int sources = (prompt_sources != 0 ? 1 : 0) +
                        (options.embedding_file.empty() ? 0 : 1);
    if (sources > 1)
        throw std::runtime_error("at most one of --prompt/--text/--embedding may be given");
    if (sources == 0 && options.condition_out.empty())
        throw std::runtime_error(
            "exactly one of --prompt/--text/--embedding is required (or use --condition-out)");
    if (sources == 0 &&
        (!perturbation_inputs.plan_json.empty() || !options.snapshot_steps.empty() ||
         !options.snapshot_stage.empty() || !options.snapshot_out.empty()))
        throw std::runtime_error(
            "--perturbation-plan and snapshot flags require generation "
            "(--text/--prompt/--embedding)");
    std::vector<unsigned> frame_counts;
    if (!options.num_frames.empty()) {
        frame_counts = options.num_frames;
        if (options.frames_given && options.frames != frame_counts.front())
            throw std::runtime_error("--frames contradicts the first --num-frames value");
        if (options.num_samples != 1 && options.num_samples != frame_counts.size())
            throw std::runtime_error("--num-samples contradicts the --num-frames list");
    } else {
        if (!options.frames_given)
            throw std::runtime_error("--frames or --num-frames is required");
        if (options.num_samples == 0 || options.num_samples > 256)
            throw std::runtime_error("--num-samples must be in 1..256");
        frame_counts.assign(options.num_samples, options.frames);
    }
    for (const unsigned value : frame_counts)
        if (value < 1 || value > 10000) throw std::runtime_error("frames must be in 1..10000");
    if (frame_counts.size() > 256)
        throw std::runtime_error("num_samples must be in 1..256");
    validate_planned_output_targets(options, static_cast<unsigned>(frame_counts.size()));
    validate_snapshot_targets(options, perturbation_inputs, /*multi_prompt=*/false,
                              static_cast<unsigned>(frame_counts.size()), 1);
    // Read and parse all inputs that do not need model dimensions before
    // loading the (potentially multi-GB) text bundle.
    external_condition_inputs external_inputs =
        read_external_condition_inputs(options, frame_counts);
    std::string prompt;
    if (sources != 0 && options.embedding_file.empty())
        prompt = read_prompt_source(options.prompts.front());
    std::optional<std::array<float, kimodo::embedding_width>> embedding;
    if (!options.embedding_file.empty()) {
        const auto embedding_values = read_f32_file(options.embedding_file);
        if (embedding_values.size() != kimodo::embedding_width)
            throw std::runtime_error("--embedding must contain exactly 4096 F32 values");
        embedding.emplace();
        std::copy(embedding_values.begin(), embedding_values.end(), embedding->begin());
    }
    std::vector<float> noise_values;
    if (!options.noise_file.empty()) noise_values = read_f32_file(options.noise_file);
    auto loaded = kimodo::model::load(options.model_path, options.text_path);
    if (!loaded) throw std::runtime_error(loaded.error());
    kimodo::model &model = **loaded;
    const unsigned num_samples = static_cast<unsigned>(frame_counts.size());
    auto condition =
        build_external_condition(model, options, external_inputs, frame_counts, conflict_policy);
    if (!options.condition_out.empty()) {
        if (!condition || condition->observed.empty())
            throw std::runtime_error("--condition-out requires --constraints or --observed/--mask");
        write_condition_output(model, *condition, options, frame_counts);
    }
    // L-048: --stats-out works in condition-only mode and creates its parent
    // directories; compute statistics once for both condition-only and
    // generated-feature runs.
    std::optional<kimodo::motion_stats> stats;
    if (!options.stats_out.empty() || !options.features_out.empty()) {
        auto value = model.motion_statistics();
        if (!value) throw std::runtime_error(value.error());
        stats = std::move(*value);
        if (!options.stats_out.empty()) write_stats_file(options.stats_out, *stats);
    }
    if (sources == 0) return;
    kimodo::feature_options feature_options;
    feature_options.frames_per_sample = frame_counts;
    feature_options.num_samples = num_samples;
    feature_options.diffusion_steps = options.steps;
    feature_options.seed = options.seed;
    feature_options.cfg = cfg.type;
    feature_options.text_cfg_weight = cfg.text;
    feature_options.constraint_cfg_weight = cfg.constraint;
    feature_options.conflict_policy = conflict_policy;
    apply_perturbation_options(feature_options, options, perturbation_inputs);
    if (options.first_heading) {
        feature_options.has_first_heading_angle = true;
        feature_options.first_heading_angle = *options.first_heading;
    }
    if (!noise_values.empty()) feature_options.initial_noise = std::move(noise_values);
    kimodo::motion_features features;
    {
        kimodo::detail::progress_reporter progress(resolve_progress_mode(options));
        active_progress_scope progress_scope(progress.enabled() ? &progress : nullptr);
        if (embedding) {
            const std::vector<std::array<float, kimodo::embedding_width>> embeddings(
                num_samples, *embedding);
            auto generated = model.generate_embedding_features(
                embeddings, feature_options, condition ? &*condition : nullptr);
            if (!generated) throw std::runtime_error(generated.error());
            features = std::move(*generated);
        } else {
            const std::string prompts[] = {prompt};
            auto generated = model.generate_text_features(
                prompts, feature_options, condition ? &*condition : nullptr);
            if (!generated) throw std::runtime_error(generated.error());
            features = std::move(*generated);
        }
        progress.finish(true);
    }
    if (!options.features_out.empty()) {
        feature_output_context context;
        context.prompt = prompt;
        context.seed = options.seed;
        context.diffusion_steps = options.steps;
        context.cfg = cfg.type;
        context.text_cfg_weight = cfg.text;
        context.constraint_cfg_weight = cfg.constraint;
        context.first_headings = condition ? &condition->first_heading : nullptr;
        context.first_heading = options.first_heading;
        context.constraints_path = options.constraints_file;
        if (!options.constraints_file.empty())
            context.constraints_sha256 = sha256_file_hex(options.constraints_file);
        if (!options.constraints_file.empty() || options.conflict_policy_given)
            context.conflict_policy =
                kimodo::constraint_conflict_policy_name(conflict_policy);
        context.stats = stats ? &*stats : nullptr;
        write_features_output(options.features_out, features, context);
    }
    if (!options.out_dir.empty()) {
        write_motion_features_output(options.out_dir, model, features);
    }
    std::cout << "generated " << features.num_samples << " sample(s), frames ";
    for (std::size_t i = 0; i < features.frames.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << features.frames[i];
    }
    std::cout << ", motion_dim " << features.motion_dim
              << ", cfg " << kimodo::cfg_type_name(cfg.type) << '\n';
}
} // namespace

int main(int argc, char **argv) try {
    if (argc >= 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        print_usage(argv[0]);
        return 0;
    }
    if (argc == 4 && std::string_view(argv[1]) == "--server") {
        const kimodo_cli::server_path_policy path_policy =
            kimodo_cli::server_path_policy::from_environment();
        const std::filesystem::path model_canonical = normalize_for_conflict(argv[2]);
        // Like the flag-mode positional TEXT_BUNDLE, "-" selects a motion-only
        // server (requests fail at text encoding until a bundle is supplied).
        const std::string text_argument =
            (std::string_view(argv[3]) == "-") ? std::string() : std::string(argv[3]);
        const std::filesystem::path text_canonical =
            text_argument.empty() ? std::filesystem::path{}
                                  : normalize_for_conflict(text_argument);
        auto model = kimodo::model::load(argv[2], text_argument);
        if (!model) throw std::runtime_error(model.error());
        // Server mode keeps stderr quiet by default (auto -> off); only an
        // explicit KIMODO_PROGRESS=on enables denoising progress here.
        const auto server_progress_mode = environment_progress_mode(true);
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                const auto fields = split_fields(line);
                if (fields.size() < 6 || (fields.size() - 4) % 2 != 0)
                    throw std::runtime_error("invalid server request");
                const std::size_t segment_count = (fields.size() - 4) / 2;
                if (segment_count < 1 || segment_count > 16)
                    throw std::runtime_error("sequence requires 1..16 prompt segments");
                const auto transition =
                    parse_bounded_unsigned(fields[0], "num-transition-frames", 1, 60);
                const auto steps = parse_bounded_unsigned(fields[1], "steps", 1, 1000);
                const auto seed =
                    kimodo::detail::parse_count_or_throw<std::uint64_t>(fields[2], "seed");
                const auto output_directory = path_policy.resolve_output_directory(fields[3]);
                if (output_directory == model_canonical ||
                    (!text_canonical.empty() && output_directory == text_canonical))
                    throw std::runtime_error(
                        "server output directory conflicts with a model input path");
                struct pending_segment {
                    unsigned frames;
                    std::filesystem::path prompt_path;
                };
                std::vector<pending_segment> pending;
                pending.reserve(segment_count);
                for (std::size_t index = 4, segment_index = 0; index < fields.size();
                     index += 2, ++segment_index) {
                    const auto frames = parse_bounded_unsigned(fields[index], "frames", 2, 300);
                    if (segment_index > 0 && transition >= frames)
                        throw std::runtime_error(
                            "transition must be shorter than every following segment");
                    const auto prompt_path = path_policy.resolve_prompt_file(fields[index + 1]);
                    if (prompt_path == model_canonical ||
                        (!text_canonical.empty() && prompt_path == text_canonical))
                        throw std::runtime_error(
                            "server prompt path conflicts with a model input path");
                    pending.push_back({frames, prompt_path});
                }
                std::vector<kimodo::prompt_segment> segments;
                segments.reserve(pending.size());
                for (const auto &item : pending) {
                    std::ifstream prompt_file(item.prompt_path);
                    const std::string prompt{std::istreambuf_iterator<char>(prompt_file), {}};
                    if (!prompt_file && prompt.empty())
                        throw std::runtime_error("cannot read sequence prompt");
                    segments.push_back({prompt, item.frames});
                }
                auto motion = [&]() {
                    kimodo::detail::progress_reporter progress(server_progress_mode);
                    active_progress_scope progress_scope(progress.enabled() ? &progress : nullptr);
                    auto generated = (*model)->generate_text_sequence(segments, transition, steps,
                                                                      seed, 2.F, 2.F);
                    progress.finish(generated.has_value());
                    return generated;
                }();
                if (!motion) throw std::runtime_error(motion.error());
                write_motion(output_directory, *motion);
                std::cout << "OK\t" << motion->frames << '\t' << motion->joints << '\n' << std::flush;
            } catch (const std::exception &error) {
                std::cout << "ERR\t" << protocol_error(error.what()) << '\n' << std::flush;
            }
        }
        return 0;
    }
    if (argc >= 10 && std::string_view(argv[3]) == "--sequence") {
        if ((argc - 8) % 2 != 0) throw std::runtime_error("sequence requires FRAME PROMPT.txt pairs");
        const std::size_t segment_count = static_cast<std::size_t>((argc - 8) / 2);
        if (segment_count < 1 || segment_count > 16)
            throw std::runtime_error("sequence requires 1..16 prompt segments");
        const auto transition =
            parse_bounded_unsigned(argv[4], "num-transition-frames", 1, 60);
        const auto steps = parse_bounded_unsigned(argv[5], "steps", 1, 1000);
        const auto seed =
            kimodo::detail::parse_count_or_throw<std::uint64_t>(argv[6], "seed");
        struct pending_segment {
            unsigned frames;
            std::string prompt_path;
        };
        std::vector<pending_segment> pending;
        pending.reserve(segment_count);
        for (int index = 8, segment_index = 0; index < argc; index += 2, ++segment_index) {
            const auto frames = parse_bounded_unsigned(argv[index], "frames", 2, 300);
            if (segment_index > 0 && transition >= frames)
                throw std::runtime_error(
                    "transition must be shorter than every following segment");
            pending.push_back({frames, argv[index + 1]});
        }
        cli_options output_options;
        output_options.model_path = argv[1];
        output_options.text_path = argv[2];
        for (const auto &item : pending)
            output_options.prompts.push_back({item.prompt_path, true});
        output_options.out_dir = argv[7];
        validate_output_paths(output_options);
        validate_planned_output_targets(output_options, 1);
        std::vector<kimodo::prompt_segment> segments;
        segments.reserve(pending.size());
        for (const auto &item : pending) {
            std::ifstream prompt_file(item.prompt_path);
            const std::string prompt{std::istreambuf_iterator<char>(prompt_file), {}};
            if (!prompt_file && prompt.empty())
                throw std::runtime_error("cannot read sequence prompt");
            segments.push_back({prompt, item.frames});
        }
        auto model = kimodo::model::load(argv[1], argv[2]);
        if (!model) throw std::runtime_error(model.error());
        auto motion = [&]() {
            kimodo::detail::progress_reporter progress(environment_progress_mode(false));
            active_progress_scope progress_scope(progress.enabled() ? &progress : nullptr);
            auto generated = (*model)->generate_text_sequence(segments, transition, steps, seed,
                                                             2.F, 2.F);
            progress.finish(generated.has_value());
            return generated;
        }();
        if (!motion) throw std::runtime_error(motion.error());
        write_motion(argv[7], *motion);
        std::cout << "generated " << motion->frames << " frames with " << motion->joints << " joints\n";
        return 0;
    }
    bool has_flags = false;
    for (int index = 3; index < argc; ++index)
        if (std::string_view(argv[index]).starts_with("--")) has_flags = true;
    if (has_flags) { run_flag_mode(argc, argv); return 0; }
    if (argc != 8) {
        print_usage(argv[0]);
        return 2;
    }
    const auto frames = parse_bounded_unsigned(argv[4], "frames", 1, 10000);
    const auto steps = parse_bounded_unsigned(argv[5], "steps", 1, 1000);
    const auto seed = kimodo::detail::parse_count_or_throw<std::uint64_t>(argv[6], "seed");
    cli_options output_options;
    output_options.model_path = argv[1];
    output_options.text_path = argv[2];
    output_options.prompts.push_back({argv[3], true});
    output_options.out_dir = argv[7];
    validate_output_paths(output_options);
    validate_planned_output_targets(output_options, 1);
    std::ifstream prompt_file(argv[3]);
    const std::string prompt{std::istreambuf_iterator<char>(prompt_file), {}};
    if (!prompt_file && prompt.empty()) throw std::runtime_error("cannot read prompt");
    auto model = kimodo::model::load(argv[1], argv[2]);
    if (!model) throw std::runtime_error(model.error());
    auto motion = [&]() {
        kimodo::detail::progress_reporter progress(environment_progress_mode(false));
        active_progress_scope progress_scope(progress.enabled() ? &progress : nullptr);
        auto generated = (*model)->generate_text(prompt, frames, steps, seed, 2.F, 2.F);
        progress.finish(generated.has_value());
        return generated;
    }();
    if (!motion) throw std::runtime_error(motion.error());
    write_motion(argv[7], *motion);
    std::cout << "generated " << motion->frames << " frames with " << motion->joints << " joints\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
