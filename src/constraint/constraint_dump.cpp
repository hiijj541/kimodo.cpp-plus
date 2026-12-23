// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// kmd-constraint-dump: parity / inspection tool for the Kimodo constraint
// conditioning path. Pure C++23, no GGML and no model weights: it parses a
// constraints JSON file, resolves it exactly like upstream kimodo
// constraints.load_constraints_lst + KimodoMotionRep.create_conditions, and
// writes the conditioning tensors (plus optional from_dict FK intermediates)
// as raw little-endian f32 buffers for golden-data comparison.
//
// Usage (see print_usage()):
//
//   kmd-constraint-dump --skeleton soma30 --constraints C.json --frames 135
//       --stats stats.json --out DIR [--to-normalize 0|1] [--fk-dump]
//       [--stats-recipe canonical]
//   kmd-constraint-dump --skeleton soma30 --constraints C.json
//       --batch lengths.txt --out DIR [options]     (--frames optional, ignored)
//
// Outputs:
//   DIR/observed.f32            [frames * motion_dim] f32, raw or normalized
//   DIR/mask.f32                [frames * motion_dim] f32 0/1
//   DIR/meta.json               self-describing metadata (incl. sha256)
//   DIR/fk/...                  with --fk-dump: per-constraint from_dict state
//   DIR/fk/meta.json            with --fk-dump: file inventory / EE indices
//
// With --batch FILE (one integer sequence length per line) the shared-batch
// variant is evaluated (upstream
// create_conditions_from_constraints_batched with one shared constraint list):
// T = max(lengths), outputs are [batch * T * motion_dim] and meta.json records
// the batch fields.
//
// Exit codes: 0 success, 1 runtime/data error, 2 usage error.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "conditioning.hpp"
#include "constraint_priority.hpp"
#include "constraint_dump_util.hpp"
#include "constraints_json.hpp"
#include "../parse_count.hpp"
#include "fk.hpp"
#include "math3d.hpp"
#include "skeleton_data.hpp"

namespace {

using nlohmann::json;
namespace detail = kimodo::detail;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), used for fixture-friendly metadata. Self-contained so
// the constraint module keeps zero dependencies beyond nlohmann/json.
// ---------------------------------------------------------------------------
class sha256_hasher {
  public:
    void update(const void* data, std::size_t length) {
        const auto* bytes = static_cast<const unsigned char*>(data);
        bit_count_ += static_cast<std::uint64_t>(length) * 8U;
        while (length > 0) {
            const std::size_t space = 64 - buffer_size_;
            const std::size_t take = length < space ? length : space;
            std::memcpy(buffer_.data() + buffer_size_, bytes, take);
            buffer_size_ += take;
            bytes += take;
            length -= take;
            if (buffer_size_ == 64) {
                transform(buffer_.data());
                buffer_size_ = 0;
            }
        }
    }

    [[nodiscard]] std::string hex_digest() {
        const std::uint64_t total_bits = bit_count_;
        const unsigned char pad = 0x80U;
        update(&pad, 1);
        const unsigned char zero = 0x00U;
        while (buffer_size_ != 56) {
            update(&zero, 1);
        }
        unsigned char length_bytes[8];
        for (std::size_t index = 0; index < 8; ++index) {
            length_bytes[index] = static_cast<unsigned char>((total_bits >> (56 - 8 * index)) & 0xffU);
        }
        update(length_bytes, 8);
        static constexpr char hex[] = "0123456789abcdef";
        std::string text;
        text.reserve(64);
        for (const std::uint32_t word : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                text.push_back(hex[(word >> static_cast<unsigned>(shift)) & 0xfU]);
            }
        }
        return text;
    }

  private:
    static constexpr std::array<std::uint32_t, 64> round_constants_{
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

    std::array<std::uint32_t, 8> state_{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    std::array<unsigned char, 64> buffer_{};
    std::size_t buffer_size_ = 0;
    std::uint64_t bit_count_ = 0;

    static constexpr std::uint32_t rotate_right(std::uint32_t value, unsigned amount) noexcept {
        return (value >> amount) | (value << (32U - amount));
    }

    void transform(const unsigned char* block) {
        std::array<std::uint32_t, 64> words{};
        for (std::size_t index = 0; index < 16; ++index) {
            words[index] = (static_cast<std::uint32_t>(block[index * 4]) << 24U) |
                           (static_cast<std::uint32_t>(block[index * 4 + 1]) << 16U) |
                           (static_cast<std::uint32_t>(block[index * 4 + 2]) << 8U) |
                           static_cast<std::uint32_t>(block[index * 4 + 3]);
        }
        for (std::size_t index = 16; index < 64; ++index) {
            const std::uint32_t s0 = rotate_right(words[index - 15], 7) ^ rotate_right(words[index - 15], 18) ^
                                     (words[index - 15] >> 3U);
            const std::uint32_t s1 = rotate_right(words[index - 2], 17) ^ rotate_right(words[index - 2], 19) ^
                                     (words[index - 2] >> 10U);
            words[index] = words[index - 16] + s0 + words[index - 7] + s1;
        }
        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];
        for (std::size_t index = 0; index < 64; ++index) {
            const std::uint32_t sigma1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
            const std::uint32_t choose = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = h + sigma1 + choose + round_constants_[index] + words[index];
            const std::uint32_t sigma0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = sigma0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }
};

[[nodiscard]] std::string sha256_hex(std::span<const unsigned char> bytes) {
    sha256_hasher hasher;
    hasher.update(bytes.data(), bytes.size());
    return hasher.hex_digest();
}

[[nodiscard]] std::string sha256_hex(std::string_view text) {
    return sha256_hex(std::span<const unsigned char>(reinterpret_cast<const unsigned char*>(text.data()), text.size()));
}

// ---------------------------------------------------------------------------
// Raw little-endian f32 / i32 encoding + file writing.
// ---------------------------------------------------------------------------
[[nodiscard]] std::vector<unsigned char> encode_f32_le(std::span<const float> values) {
    std::vector<unsigned char> bytes(values.size() * 4);
    for (std::size_t index = 0; index < values.size(); ++index) {
        std::uint32_t bits = 0;
        static_assert(sizeof(float) == 4);
        std::memcpy(&bits, &values[index], sizeof(bits));
        bytes[index * 4 + 0] = static_cast<unsigned char>(bits & 0xffU);
        bytes[index * 4 + 1] = static_cast<unsigned char>((bits >> 8U) & 0xffU);
        bytes[index * 4 + 2] = static_cast<unsigned char>((bits >> 16U) & 0xffU);
        bytes[index * 4 + 3] = static_cast<unsigned char>((bits >> 24U) & 0xffU);
    }
    return bytes;
}

[[nodiscard]] std::vector<unsigned char> encode_i32_le(std::span<const std::int32_t> values) {
    std::vector<unsigned char> bytes(values.size() * 4);
    for (std::size_t index = 0; index < values.size(); ++index) {
        const std::uint32_t bits = static_cast<std::uint32_t>(values[index]);
        bytes[index * 4 + 0] = static_cast<unsigned char>(bits & 0xffU);
        bytes[index * 4 + 1] = static_cast<unsigned char>((bits >> 8U) & 0xffU);
        bytes[index * 4 + 2] = static_cast<unsigned char>((bits >> 16U) & 0xffU);
        bytes[index * 4 + 3] = static_cast<unsigned char>((bits >> 24U) & 0xffU);
    }
    return bytes;
}

[[nodiscard]] bool write_file(const fs::path& path, std::span<const unsigned char> bytes, std::string& error) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        error = "cannot open output file: " + path.string();
        return false;
    }
    if (!bytes.empty()) {
        stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    if (!stream) {
        error = "cannot write output file: " + path.string();
        return false;
    }
    return true;
}

[[nodiscard]] bool write_f32_file(const fs::path& path, std::span<const float> values, std::string& error) {
    return write_file(path, encode_f32_le(values), error);
}

[[nodiscard]] bool write_i32_file(const fs::path& path, std::span<const std::int32_t> values, std::string& error) {
    return write_file(path, encode_i32_le(values), error);
}

[[nodiscard]] bool write_text_file(const fs::path& path, std::string_view text, std::string& error) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        error = "cannot open output file: " + path.string();
        return false;
    }
    stream.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!stream) {
        error = "cannot write output file: " + path.string();
        return false;
    }
    return true;
}

[[nodiscard]] std::expected<std::string, std::string> read_text_file(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return std::unexpected("cannot open file: " + path.string());
    }
    std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    if (stream.bad()) {
        return std::unexpected("cannot read file: " + path.string());
    }
    return text;
}

// ---------------------------------------------------------------------------
// Command-line parsing.
// ---------------------------------------------------------------------------
struct options {
    std::string skeleton;
    std::string constraints_path;
    std::string out_dir;
    std::string stats_path;
    std::string batch_path;
    std::uint32_t frames = 0;
    bool frames_given = false;
    bool to_normalize = false;
    bool fk_dump = false;
    bool canonical_stats = false;
    bool help = false;
    bool conflict_policy_given = false;
    kimodo::constraint_conflict_policy conflict_policy =
        kimodo::constraint_conflict_policy::upstream_last_wins;
};

void print_usage(std::ostream& out) {
    out << "Usage: kmd-constraint-dump --skeleton KEY --constraints FILE --frames N --out DIR [options]\n"
           "\n"
           "Builds the Kimodo constraint-conditioning tensors (observed/mask) from a constraints JSON\n"
           "file, exactly like upstream kimodo constraints.load_constraints_lst +\n"
           "KimodoMotionRep.create_conditions, and writes raw little-endian buffers for parity tests.\n"
           "No model weights and no GGML are required.\n"
           "\n"
           "Required:\n"
           "  --skeleton KEY        smplx22 | somaskel30 | somaskel77 | g1skel34 (aliases: soma30, soma77, g1)\n"
           "  --constraints FILE    constraints JSON (upstream schema, array of objects)\n"
           "  --frames N            number of frames T of the condition tensor; optional with --batch\n"
           "                        (--batch always uses T = max(lengths), --frames is then ignored)\n"
           "  --out DIR             output directory (created if missing)\n"
           "\n"
           "Options:\n"
           "  --stats FILE          stats.json: {global_root:{mean[5],std[5]}, body:{mean[D-5],std[D-5]}}\n"
           "                        (optional; defaults to the deterministic canonical recipe below)\n"
           "  --stats-recipe NAME   canonical (default when --stats is absent)\n"
           "  --to-normalize 0|1    normalize observed with the stats (default 0 = raw features)\n"
           "  --normalize           same as --to-normalize 1\n"
           "  --fk-dump             also write per-constraint from_dict FK intermediates to DIR/fk/\n"
           "  --constraint-conflict-policy upstream|priority\n"
           "                        overlapping constraint target policy (default upstream = upstream\n"
           "                        last-JSON-entry wins; priority = Python post-processing order\n"
           "                        end-effector < root2d < fullbody + name/joint_names/payload\n"
           "                        SHA-256 digest, independent of JSON list order; env\n"
           "                        KIMODO_CONSTRAINT_CONFLICT_POLICY overrides the default)\n"
           "  --batch FILE          shared-constraint batch lengths (one integer per line):\n"
           "                        T = max(lengths), output is [batch * T * motion_dim];\n"
           "                        --frames is optional and ignored in this mode\n"
           "  -h, --help            print this help\n"
           "\n"
           "Canonical stats recipe (used by the golden fixtures when no stats file is given):\n"
           "  mean[d] = 0.02 * ((d % 7) - 3)\n"
           "  std[d]  = 0.5 + 0.01 * (d % 11)\n"
           "\n"
           "Outputs:\n"
           "  DIR/observed.f32   [frames * motion_dim] row-major little-endian f32\n"
           "  DIR/mask.f32       [frames * motion_dim] 0/1 f32\n"
           "  DIR/meta.json      skeleton/dims/frames/normalized/mask counts/sha256/stats\n"
           "  DIR/fk/<i>/...     --fk-dump: frame_indices.i32, global_joints_rots.f32 [K*J*9],\n"
           "                     global_joints_positions.f32 [K*J*3], smooth_root_2d.f32 [K*2],\n"
           "                     root_y_pos.f32 [K], global_root_heading.f32 [K*2], heading.f32 [K]\n"
           "  DIR/fk/meta.json   --fk-dump: per-constraint inventory + EE indices\n";
}

[[nodiscard]] std::expected<std::pair<std::string, std::optional<std::string>>, std::string>
split_option(std::string_view argument) {
    const std::size_t equals = argument.find('=');
    if (equals == std::string_view::npos) {
        return std::pair<std::string, std::optional<std::string>>{std::string(argument), std::nullopt};
    }
    return std::pair<std::string, std::optional<std::string>>{
        std::string(argument.substr(0, equals)), std::string(argument.substr(equals + 1))};
}

[[nodiscard]] std::expected<std::uint32_t, std::string> parse_u32(std::string_view text, std::string_view option) {
    const auto parsed = kimodo::detail::parse_count<std::uint32_t>(text, option);
    if (!parsed)
        return std::unexpected("invalid integer for " + std::string(option) + ": '" +
                               std::string(text) + "'");
    return *parsed;
}

[[nodiscard]] std::expected<bool, std::string> parse_bool01(std::string_view text, std::string_view option) {
    if (text == "0" || text == "false") {
        return false;
    }
    if (text == "1" || text == "true") {
        return true;
    }
    return std::unexpected("invalid boolean for " + std::string(option) + ": '" + std::string(text) +
                           "' (expected 0 or 1)");
}

[[nodiscard]] std::expected<options, std::string> parse_arguments(int argc, char** argv) {
    options parsed;
    for (int index = 1; index < argc; ++index) {
        const std::expected<std::pair<std::string, std::optional<std::string>>, std::string> split =
            split_option(argv[index]);
        if (!split) {
            return std::unexpected(split.error());
        }
        const std::string& name = split->first;
        const std::optional<std::string>& inline_value = split->second;

        auto take_value = [&](std::string_view option) -> std::expected<std::string, std::string> {
            if (inline_value.has_value()) {
                return *inline_value;
            }
            if (index + 1 >= argc) {
                return std::unexpected("missing value for " + std::string(option));
            }
            ++index;
            return std::string(argv[index]);
        };

        if (name == "-h" || name == "--help") {
            parsed.help = true;
            return parsed;
        }
        if (name == "--skeleton") {
            std::expected<std::string, std::string> value = take_value(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            parsed.skeleton = std::move(*value);
            continue;
        }
        if (name == "--constraints") {
            std::expected<std::string, std::string> value = take_value(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            parsed.constraints_path = std::move(*value);
            continue;
        }
        if (name == "--out") {
            std::expected<std::string, std::string> value = take_value(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            parsed.out_dir = std::move(*value);
            continue;
        }
        if (name == "--stats") {
            std::expected<std::string, std::string> value = take_value(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            parsed.stats_path = std::move(*value);
            continue;
        }
        if (name == "--stats-recipe") {
            std::expected<std::string, std::string> value = take_value(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value != "canonical") {
                return std::unexpected("unknown --stats-recipe '" + *value + "' (supported: canonical)");
            }
            parsed.canonical_stats = true;
            continue;
        }
        if (name == "--batch") {
            std::expected<std::string, std::string> value = take_value(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            parsed.batch_path = std::move(*value);
            continue;
        }
        if (name == "--frames") {
            std::expected<std::string, std::string> value = take_value(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            std::expected<std::uint32_t, std::string> frames = parse_u32(*value, name);
            if (!frames) {
                return std::unexpected(frames.error());
            }
            parsed.frames = *frames;
            parsed.frames_given = true;
            continue;
        }
        if (name == "--to-normalize") {
            std::expected<std::string, std::string> value = take_value(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            std::expected<bool, std::string> normalize = parse_bool01(*value, name);
            if (!normalize) {
                return std::unexpected(normalize.error());
            }
            parsed.to_normalize = *normalize;
            continue;
        }
        if (name == "--normalize") {
            if (inline_value.has_value()) {
                std::expected<bool, std::string> normalize = parse_bool01(*inline_value, name);
                if (!normalize) {
                    return std::unexpected(normalize.error());
                }
                parsed.to_normalize = *normalize;
            } else {
                parsed.to_normalize = true;
            }
            continue;
        }
        if (name == "--fk-dump") {
            parsed.fk_dump = true;
            continue;
        }
        if (name == "--constraint-conflict-policy") {
            std::expected<std::string, std::string> value = take_value(name);
            if (!value) {
                return std::unexpected(value.error());
            }
            std::expected<kimodo::constraint_conflict_policy, std::string> policy =
                kimodo::parse_constraint_conflict_policy(*value);
            if (!policy) {
                return std::unexpected(policy.error());
            }
            parsed.conflict_policy = *policy;
            parsed.conflict_policy_given = true;
            continue;
        }
        return std::unexpected("unknown option '" + name + "'");
    }

    if (parsed.help) {
        return parsed;
    }
    if (!parsed.conflict_policy_given) {
        const char* environment_policy = std::getenv("KIMODO_CONSTRAINT_CONFLICT_POLICY");
        if (environment_policy != nullptr && environment_policy[0] != '\0') {
            std::expected<kimodo::constraint_conflict_policy, std::string> policy =
                kimodo::parse_constraint_conflict_policy(environment_policy);
            if (!policy) {
                return std::unexpected(std::string("KIMODO_CONSTRAINT_CONFLICT_POLICY: ") + policy.error());
            }
            parsed.conflict_policy = *policy;
        }
    }
    if (parsed.skeleton.empty()) {
        return std::unexpected("missing required option --skeleton");
    }
    if (parsed.constraints_path.empty()) {
        return std::unexpected("missing required option --constraints");
    }
    // A batch lengths file determines T = max(lengths); --frames is then
    // optional and ignored, mirroring the upstream batched wrapper.
    if (!parsed.frames_given && parsed.batch_path.empty()) {
        return std::unexpected("missing required option --frames (or --batch)");
    }
    if (parsed.out_dir.empty()) {
        return std::unexpected("missing required option --out");
    }
    // In batch mode --frames is ignored and T comes from max(lengths), so the
    // single-condition frame cap does not apply to the ignored option.
    if (parsed.batch_path.empty() && parsed.frames_given && parsed.frames > detail::kMaxConditionFrames) {
        return std::unexpected("--frames " + std::to_string(parsed.frames) +
                               " exceeds the supported maximum of " +
                               std::to_string(detail::kMaxConditionFrames));
    }
    if (!parsed.stats_path.empty() && parsed.canonical_stats) {
        return std::unexpected("use either --stats or --stats-recipe canonical, not both");
    }
    return parsed;
}

// ---------------------------------------------------------------------------
// stats.json parsing.
// ---------------------------------------------------------------------------
[[nodiscard]] std::expected<detail::feature_stats, std::string>
read_stats_json(const fs::path& path, std::size_t motion_dim) {
    std::expected<std::string, std::string> text = read_text_file(path);
    if (!text) {
        return std::unexpected(text.error());
    }
    std::expected<void, std::string> nesting = detail::validate_json_nesting(*text);
    if (!nesting) {
        return std::unexpected("invalid stats JSON: " + nesting.error());
    }
    json document;
    try {
        document = json::parse(*text);
    } catch (const json::exception& error) {
        // json::out_of_range covers numeric overflow (e.g. 1e400); it must not
        // escape the CLI as an uncaught exception.
        return std::unexpected("invalid stats JSON: " + std::string(error.what()));
    }
    if (!document.is_object()) {
        return std::unexpected("stats JSON must be an object");
    }
    auto read_block = [&](std::string_view block_name, std::size_t expected,
                          std::vector<float>& mean_out, std::vector<float>& std_out) -> std::expected<void, std::string> {
        const auto block = document.find(std::string(block_name));
        if (block == document.end() || !block->is_object()) {
            return std::unexpected("stats JSON is missing object '" + std::string(block_name) + "'");
        }
        auto read_vector = [&](std::string_view key, std::vector<float>& out) -> std::expected<void, std::string> {
            const auto node = block->find(std::string(key));
            if (node == block->end() || !node->is_array()) {
                return std::unexpected("stats JSON is missing array '" + std::string(block_name) + "." +
                                       std::string(key) + "'");
            }
            const std::size_t declared = expected;
            if (node->size() != declared) {
                return std::unexpected("stats JSON '" + std::string(block_name) + "." + std::string(key) +
                                       "' has " + std::to_string(node->size()) + " values, expected " +
                                       std::to_string(declared) + " (global_root=5, body=D-5)");
            }
            out.resize(declared);
            for (std::size_t index = 0; index < declared; ++index) {
                const json& value = (*node)[index];
                if (!value.is_number()) {
                    return std::unexpected("stats JSON '" + std::string(block_name) + "." + std::string(key) +
                                           "[" + std::to_string(index) + "]' is not a number");
                }
                out[index] = static_cast<float>(value.get<double>());
            }
            return {};
        };
        std::vector<float> mean;
        std::vector<float> deviation;
        std::expected<void, std::string> mean_result = read_vector("mean", mean);
        if (!mean_result) {
            return mean_result;
        }
        std::expected<void, std::string> std_result = read_vector("std", deviation);
        if (!std_result) {
            return std_result;
        }
        mean_out = std::move(mean);
        std_out = std::move(deviation);
        return {};
    };

    std::vector<float> global_mean;
    std::vector<float> global_std;
    std::vector<float> body_mean;
    std::vector<float> body_std;
    std::expected<void, std::string> global_block = read_block("global_root", 5, global_mean, global_std);
    if (!global_block) {
        return std::unexpected(global_block.error());
    }
    std::expected<void, std::string> body_block = read_block("body", motion_dim - 5, body_mean, body_std);
    if (!body_block) {
        return std::unexpected(body_block.error());
    }
    detail::feature_stats stats;
    stats.mean = std::move(global_mean);
    stats.mean.insert(stats.mean.end(), body_mean.begin(), body_mean.end());
    stats.std = std::move(global_std);
    stats.std.insert(stats.std.end(), body_std.begin(), body_std.end());
    return stats;
}

[[nodiscard]] std::expected<std::vector<std::uint32_t>, std::string> read_lengths_file(const fs::path& path) {
    std::expected<std::string, std::string> text = read_text_file(path);
    if (!text) {
        return std::unexpected(text.error());
    }
    // Keep the batch file small and bounded: the conditioning layer only
    // supports 1..256 samples of at most kMaxConditionFrames frames, so a giant
    // or malformed file must fail with a structured usage error.
    constexpr std::size_t kMaxBatchFileBytes = 64 * 1024;
    if (text->size() > kMaxBatchFileBytes) {
        return std::unexpected("--batch file is too large (" + std::to_string(text->size()) +
                               " bytes, maximum " + std::to_string(kMaxBatchFileBytes) + ")");
    }
    std::vector<std::uint32_t> lengths;
    std::size_t offset = 0;
    while (offset <= text->size()) {
        std::size_t end = text->find_first_of("\r\n", offset);
        if (end == std::string::npos) {
            end = text->size();
        }
        const std::string token = text->substr(offset, end - offset);
        if (!token.empty()) {
            std::expected<std::uint32_t, std::string> value = parse_u32(token, "--batch");
            if (!value) {
                return std::unexpected(value.error());
            }
            if (*value > detail::kMaxConditionFrames) {
                return std::unexpected("--batch length " + std::to_string(*value) +
                                       " exceeds the supported maximum of " +
                                       std::to_string(detail::kMaxConditionFrames));
            }
            if (lengths.size() >= detail::kMaxConditionBatch) {
                return std::unexpected("--batch contains more than " +
                                       std::to_string(detail::kMaxConditionBatch) + " lengths");
            }
            lengths.push_back(*value);
        }
        if (end == text->size()) {
            break;
        }
        offset = end + 1;
    }
    if (lengths.empty()) {
        return std::unexpected("--batch file contains no sequence lengths: " + path.string());
    }
    return lengths;
}

// ---------------------------------------------------------------------------
// Output helpers.
// ---------------------------------------------------------------------------
[[nodiscard]] std::string zero_padded(std::size_t value, unsigned width) {
    std::string text = std::to_string(value);
    if (text.size() < width) {
        text.insert(text.begin(), width - text.size(), '0');
    }
    return text;
}

void add_stats_to_meta(json& meta, const detail::feature_stats& stats, const std::string& source,
                       bool include_recipe) {
    json stats_json;
    stats_json["source"] = source;
    if (include_recipe) {
        stats_json["recipe"] = "canonical: mean[d]=0.02*((d%7)-3), std[d]=0.5+0.01*(d%11)";
    }
    json global_root;
    global_root["mean"] = std::vector<float>(stats.mean.begin(), stats.mean.begin() + 5);
    global_root["std"] = std::vector<float>(stats.std.begin(), stats.std.begin() + 5);
    json body;
    body["mean"] = std::vector<float>(stats.mean.begin() + 5, stats.mean.end());
    body["std"] = std::vector<float>(stats.std.begin() + 5, stats.std.end());
    stats_json["global_root"] = global_root;
    stats_json["body"] = body;
    meta["stats"] = stats_json;
}

struct fk_dump_writer {
    const detail::skeleton_data& skeleton;
    const std::vector<detail::constraint_set>& constraints;
    std::string error;
    json inventory = json::array();

    [[nodiscard]] bool write(const fs::path& fk_root) {
        std::error_code code;
        fs::create_directories(fk_root, code);
        if (code) {
            error = "cannot create directory: " + fk_root.string();
            return false;
        }
        for (std::size_t index = 0; index < constraints.size(); ++index) {
            const detail::constraint_set& constraint = constraints[index];
            const fs::path directory = fk_root / zero_padded(index, 3);
            fs::create_directories(directory, code);
            if (code) {
                error = "cannot create directory: " + directory.string();
                return false;
            }
            json entry;
            entry["index"] = index;
            entry["dir"] = zero_padded(index, 3);
            entry["type"] = std::string(constraint.type_name());
            entry["frames"] = constraint.frames();
            entry["json_joints"] = constraint.json_joints;
            entry["smooth_root_2d_was_3d"] = constraint.smooth_root_2d_was_3d;
            entry["smooth_root_2d_provided"] = constraint.has_smooth_root_2d;
            json files = json::array();

            std::expected<std::vector<std::int32_t>, std::string> frame_indices =
                kimodo::constraint_dump::frame_indices_to_i32(constraint.frame_indices);
            if (!frame_indices) {
                error = frame_indices.error();
                return false;
            }
            if (!write_i32_file(directory / "frame_indices.i32", *frame_indices, error)) {
                return false;
            }
            files.push_back("frame_indices.i32");

            bool has_fk = constraint.type != detail::constraint_type::root2d;
            entry["has_fk"] = has_fk;
            if (has_fk) {
                if (!write_f32_file(directory / "global_joints_rots.f32", constraint.global_joints_rots, error)) {
                    return false;
                }
                files.push_back("global_joints_rots.f32");
                if (!write_f32_file(directory / "global_joints_positions.f32",
                                    constraint.global_joints_positions, error)) {
                    return false;
                }
                files.push_back("global_joints_positions.f32");
                if (!write_f32_file(directory / "root_y_pos.f32", constraint.root_y_pos, error)) {
                    return false;
                }
                files.push_back("root_y_pos.f32");
                if (!write_f32_file(directory / "global_root_heading.f32", constraint.heading_cos_sin, error)) {
                    return false;
                }
                files.push_back("global_root_heading.f32");
                std::vector<float> heading_angles;
                try {
                    heading_angles = detail::compute_heading_angles(skeleton, constraint.global_joints_positions);
                } catch (const std::exception& exception) {
                    error = std::string("heading dump failed: ") + exception.what();
                    return false;
                }
                if (!write_f32_file(directory / "heading.f32", heading_angles, error)) {
                    return false;
                }
                files.push_back("heading.f32");
            }
            if (!write_f32_file(directory / "smooth_root_2d.f32", constraint.resolved_smooth_root_2d, error)) {
                return false;
            }
            files.push_back("smooth_root_2d.f32");
            if (constraint.type == detail::constraint_type::root2d && constraint.has_heading) {
                if (!write_f32_file(directory / "global_root_heading.f32", constraint.heading_cos_sin, error)) {
                    return false;
                }
                files.push_back("global_root_heading.f32");
            }
            entry["files"] = files;
            entry["pos_indices"] = constraint.pos_indices;
            entry["rot_indices"] = constraint.rot_indices;
            inventory.push_back(std::move(entry));
        }
        json meta;
        meta["format"] = "kimodo-constraint-fk-dump-v1";
        meta["tool"] = "kmd-constraint-dump";
        meta["skeleton"] = std::string(skeleton.key);
        meta["joints"] = skeleton.joints();
        meta["constraints"] = inventory;
        return write_text_file(fk_root / "meta.json", meta.dump(2) + "\n", error);
    }
};

int run(int argc, char** argv) {
    std::expected<options, std::string> parsed = parse_arguments(argc, argv);
    if (!parsed) {
        std::cerr << "kmd-constraint-dump: error: " << parsed.error() << "\n\n";
        print_usage(std::cerr);
        return 2;
    }
    if (parsed->help) {
        print_usage(std::cout);
        return 0;
    }
    const detail::skeleton_data* skeleton = detail::find_skeleton_data(parsed->skeleton);
    if (skeleton == nullptr) {
        std::cerr << "kmd-constraint-dump: error: unknown skeleton '" << parsed->skeleton
                  << "' (expected smplx22, somaskel30, somaskel77, g1skel34 or aliases soma30/soma77/g1)\n";
        return 2;
    }
    const detail::motion_feature_layout layout = detail::make_motion_feature_layout(*skeleton);
    const std::size_t motion_dim = layout.motion_dim;

    std::expected<std::string, std::string> constraints_text = read_text_file(parsed->constraints_path);
    if (!constraints_text) {
        std::cerr << "kmd-constraint-dump: error: " << constraints_text.error() << "\n";
        return 1;
    }

    detail::feature_stats stats;
    bool stats_from_file = !parsed->stats_path.empty();
    if (stats_from_file) {
        std::expected<detail::feature_stats, std::string> loaded =
            read_stats_json(parsed->stats_path, motion_dim);
        if (!loaded) {
            std::cerr << "kmd-constraint-dump: error: " << loaded.error() << "\n";
            return 1;
        }
        stats = std::move(*loaded);
    } else {
        stats = detail::canonical_feature_stats(motion_dim);
    }
    std::expected<void, std::string> validated = detail::validate_feature_stats(stats.mean, stats.std, motion_dim);
    if (!validated) {
        std::cerr << "kmd-constraint-dump: error: " << validated.error() << "\n";
        return 1;
    }

    // Resolve the constraints once. With --batch the batched wrapper defines
    // T = max(lengths) itself, so --frames is ignored in that mode (and is
    // optional on the command line).
    std::vector<detail::constraint_set> resolved_constraints;
    std::optional<detail::condition_tensors> single_condition;
    std::optional<detail::condition_batch> batch;
    std::vector<std::uint32_t> lengths;
    if (!parsed->batch_path.empty()) {
        std::expected<std::vector<std::uint32_t>, std::string> loaded_lengths = read_lengths_file(parsed->batch_path);
        if (!loaded_lengths) {
            std::cerr << "kmd-constraint-dump: error: " << loaded_lengths.error() << "\n";
            return 1;
        }
        lengths = std::move(*loaded_lengths);
        std::expected<std::vector<detail::constraint_set>, std::string> loaded =
            detail::load_constraints_lst(*skeleton, *constraints_text);
        if (!loaded) {
            std::cerr << "kmd-constraint-dump: error: " << loaded.error() << "\n";
            return 1;
        }
        resolved_constraints = std::move(*loaded);
        std::expected<detail::condition_batch, std::string> built_batch = detail::create_conditions_batched_shared(
            *skeleton, resolved_constraints, lengths, parsed->to_normalize, stats.mean, stats.std,
            parsed->conflict_policy);
        if (!built_batch) {
            std::cerr << "kmd-constraint-dump: error: " << built_batch.error() << "\n";
            return 1;
        }
        batch = std::move(*built_batch);
    } else {
        std::expected<detail::constraint_condition_build, std::string> build =
            detail::build_constraint_condition_detailed(*skeleton, *constraints_text, parsed->frames, stats.mean,
                                                        stats.std, parsed->to_normalize, parsed->conflict_policy);
        if (!build) {
            std::cerr << "kmd-constraint-dump: error: " << build.error() << "\n";
            return 1;
        }
        resolved_constraints = std::move(build->constraints);
        single_condition = std::move(build->tensors);
    }

    // The 3-component smooth_root_2d quirk is reproduced exactly (upstream keeps
    // columns [0,1], not [0,2]) and the tensors must stay upstream-identical.
    // Warn anyway: silently accepting a 3-component input usually hides a
    // caller-side mistake about which axes the smooth root carries.
    for (std::size_t index = 0; index < resolved_constraints.size(); ++index) {
        if (resolved_constraints[index].smooth_root_2d_was_3d) {
            std::cerr << "kmd-constraint-dump: warning: constraint[" << index << "] ("
                      << resolved_constraints[index].type_name()
                      << ") has a 3-component smooth_root_2d; columns [0,1] were kept exactly "
                         "like upstream\n";
        }
    }

    std::error_code directory_error;
    const fs::path out_root(parsed->out_dir);
    fs::create_directories(out_root, directory_error);
    if (directory_error) {
        std::cerr << "kmd-constraint-dump: error: cannot create output directory: " << out_root.string() << "\n";
        return 1;
    }

    std::string write_error;
    const std::span<const float> observed_span =
        batch.has_value() ? std::span<const float>(batch->observed)
                          : std::span<const float>(single_condition->observed);
    const std::span<const float> mask_span =
        batch.has_value() ? std::span<const float>(batch->mask) : std::span<const float>(single_condition->mask);
    const std::uint32_t output_frames = batch.has_value() ? batch->frames : single_condition->frames;
    const bool normalized = parsed->to_normalize;

    if (!write_f32_file(out_root / "observed.f32", observed_span, write_error) ||
        !write_f32_file(out_root / "mask.f32", mask_span, write_error)) {
        std::cerr << "kmd-constraint-dump: error: " << write_error << "\n";
        return 1;
    }
    const std::vector<unsigned char> observed_bytes = encode_f32_le(observed_span);
    const std::vector<unsigned char> mask_bytes = encode_f32_le(mask_span);

    std::size_t mask_true = 0;
    for (const float value : mask_span) {
        if (value != 0.0F) {
            ++mask_true;
        }
    }

    json meta;
    meta["format"] = "kimodo-constraint-condition-v1";
    meta["tool"] = "kmd-constraint-dump";
    meta["skeleton"] = std::string(skeleton->key);
    meta["skeleton_key_input"] = parsed->skeleton;
    meta["joints"] = skeleton->joints();
    meta["motion_dim"] = motion_dim;
    meta["frames"] = output_frames;
    meta["normalized"] = normalized;
    meta["to_normalize"] = normalized;
    meta["mask_true"] = mask_true;
    meta["masked_cells"] = mask_true;
    meta["batch"] = batch.has_value() ? json(batch->batch) : json(nullptr);
    if (batch.has_value()) {
        meta["lengths"] = lengths;
    }
    meta["constraints_count"] = resolved_constraints.size();
    meta["constraints"] = json{{"path", parsed->constraints_path},
                               {"sha256", sha256_hex(*constraints_text)}};
    meta["observed_sha256"] = sha256_hex(observed_bytes);
    meta["mask_sha256"] = sha256_hex(mask_bytes);
    meta["fk_dump"] = parsed->fk_dump;
    meta["conflict_policy"] =
        kimodo::constraint_conflict_policy_name(batch.has_value() ? batch->conflict_policy
                                                                  : single_condition->conflict_policy);
    const std::vector<detail::constraint_warning>& warnings =
        batch.has_value() ? batch->warnings : single_condition->warnings;
    json warnings_json = json::array();
    for (const detail::constraint_warning& warning : warnings) {
        json entry;
        entry["code"] = warning.code;
        entry["feature"] = warning.feature;
        entry["field"] = warning.field;
        entry["frame"] = warning.frame;
        entry["joints"] = warning.joints;
        entry["constraint_indices"] = warning.constraint_indices;
        entry["winning_constraint"] = warning.winning_constraint;
        entry["postprocess_winning_constraint"] = warning.postprocess_winning_constraint;
        entry["conflict_policy"] = warning.conflict_policy;
        entry["consistent_with_postprocess"] = warning.consistent_with_postprocess;
        entry["ambiguous"] = warning.ambiguous;
        entry["message"] = warning.message;
        warnings_json.push_back(std::move(entry));
    }
    meta["conflict_warnings"] = std::move(warnings_json);
    if (parsed->conflict_policy == kimodo::constraint_conflict_policy::deterministic_priority) {
        json order_json = json::array();
        for (const std::size_t index : detail::constraint_priority_order(resolved_constraints)) {
            const detail::constraint_priority_key key =
                detail::make_constraint_priority_key(resolved_constraints[index]);
            json entry;
            entry["index"] = index;
            entry["rank"] = key.rank;
            entry["name"] = key.name;
            entry["joint_names"] = key.joint_names.has_value() ? json(*key.joint_names) : json(nullptr);
            entry["digest"] = key.digest;
            order_json.push_back(std::move(entry));
        }
        meta["constraint_order"] = std::move(order_json);
    }
    add_stats_to_meta(meta, stats, stats_from_file ? "file" : "canonical", !stats_from_file);
    if (!write_text_file(out_root / "meta.json", meta.dump(2) + "\n", write_error)) {
        std::cerr << "kmd-constraint-dump: error: " << write_error << "\n";
        return 1;
    }

    if (parsed->fk_dump) {
        fk_dump_writer writer{*skeleton, resolved_constraints, {}, json::array()};
        if (!writer.write(out_root / "fk")) {
            std::cerr << "kmd-constraint-dump: error: " << writer.error << "\n";
            return 1;
        }
    }

    std::cout << "kmd-constraint-dump: skeleton=" << skeleton->key << " J=" << skeleton->joints()
              << " D=" << motion_dim << " T=" << output_frames << " constraints=" << resolved_constraints.size()
              << " normalized=" << (normalized ? "1" : "0") << " mask_true=" << mask_true
              << " conflict_policy=" << meta["conflict_policy"].get<std::string>()
              << " observed_sha256=" << meta["observed_sha256"].get<std::string>() << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::bad_alloc&) {
        // The conditioning layer reports oversized requests as structured
        // errors, so reaching this point means an unexpected allocation failed.
        // Report it like any other runtime error instead of an uncaught abort.
        std::cerr << "kmd-constraint-dump: error: out of memory while building the condition\n";
        return 1;
    } catch (const std::length_error& error) {
        std::cerr << "kmd-constraint-dump: error: request exceeds the supported size: " << error.what()
                  << "\n";
        return 1;
    } catch (const std::exception& exception) {
        std::cerr << "kmd-constraint-dump: fatal error: " << exception.what() << "\n";
        return 1;
    }
}