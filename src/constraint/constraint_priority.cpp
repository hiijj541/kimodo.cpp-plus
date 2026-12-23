// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-License-Identifier: Apache-2.0
//
// Deterministic constraint priority/digest implementation.  Keep the byte
// protocol in sync with python/kimodo/constraints.py (canonical payload) and
// python/kimodo/postprocess.py (digest/order key).  The exact digest vector is
// pinned by tests/constraint/conditioning_test.cpp and the cross-language
// parity check tests/parity/verify_pipeline.py.

#include "constraint_priority.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kimodo::detail {

namespace {

// ---------------------------------------------------------------------------
// Minimal self-contained SHA-256 (FIPS 180-4).  The constraint module must
// build without GGML or any external crypto dependency.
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

    void update(std::string_view text) { update(text.data(), text.size()); }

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
            length_bytes[index] =
                static_cast<unsigned char>((total_bits >> (56 - 8 * index)) & 0xffU);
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
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
        0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
        0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
        0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
        0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
        0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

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
            const std::uint32_t s0 = rotate_right(words[index - 15], 7) ^
                                     rotate_right(words[index - 15], 18) ^
                                     (words[index - 15] >> 3U);
            const std::uint32_t s1 = rotate_right(words[index - 2], 17) ^
                                     rotate_right(words[index - 2], 19) ^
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

void sha_update_le_f32(sha256_hasher& hasher, std::span<const float> values) {
    std::array<unsigned char, 4> bytes{};
    for (const float value : values) {
        std::uint32_t bits = 0;
        static_assert(sizeof(float) == sizeof(bits));
        std::memcpy(&bits, &value, sizeof(bits));
        bytes[0] = static_cast<unsigned char>(bits & 0xffU);
        bytes[1] = static_cast<unsigned char>((bits >> 8U) & 0xffU);
        bytes[2] = static_cast<unsigned char>((bits >> 16U) & 0xffU);
        bytes[3] = static_cast<unsigned char>((bits >> 24U) & 0xffU);
        hasher.update(bytes.data(), bytes.size());
    }
}

void sha_update_le_i64(sha256_hasher& hasher, std::span<const std::int64_t> values) {
    std::array<unsigned char, 8> bytes{};
    for (const std::int64_t value : values) {
        const std::uint64_t bits = static_cast<std::uint64_t>(value);
        for (std::size_t index = 0; index < 8; ++index) {
            bytes[index] = static_cast<unsigned char>((bits >> (8U * index)) & 0xffU);
        }
        hasher.update(bytes.data(), bytes.size());
    }
}

// Canonical tensor framing shared with Python:
//   field_name "\0" dtype_tag ":" dim0,dim1,... ":" raw_little_endian_bytes
void append_f32_field(sha256_hasher& hasher, std::string_view field, std::span<const std::size_t> shape,
                      std::span<const float> values) {
    hasher.update(field);
    const unsigned char separator = 0;
    hasher.update(&separator, 1);
    hasher.update(std::string_view("f32:"));
    std::string dimensions;
    for (std::size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) {
            dimensions += ",";
        }
        dimensions += std::to_string(shape[index]);
    }
    hasher.update(dimensions);
    hasher.update(std::string_view(":"));
    sha_update_le_f32(hasher, values);
}

void append_i64_field(sha256_hasher& hasher, std::string_view field, std::span<const std::size_t> shape,
                      std::span<const std::int64_t> values) {
    hasher.update(field);
    const unsigned char separator = 0;
    hasher.update(&separator, 1);
    hasher.update(std::string_view("i64:"));
    std::string dimensions;
    for (std::size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) {
            dimensions += ",";
        }
        dimensions += std::to_string(shape[index]);
    }
    hasher.update(dimensions);
    hasher.update(std::string_view(":"));
    sha_update_le_i64(hasher, values);
}

void append_header_fields(sha256_hasher& hasher, const constraint_set& constraint) {
    hasher.update(std::string_view("kimodo-constraint-content-v2\n"));
    const std::string_view name = constraint_type_name(constraint.type);
    hasher.update(name);
    const unsigned char separator = 0;
    hasher.update(&separator, 1);
    const std::optional<std::vector<std::string>> joint_names = canonical_constraint_joint_names(constraint);
    if (!joint_names.has_value()) {
        hasher.update(std::string_view("joint-names:none"));
        hasher.update(&separator, 1);
    } else {
        hasher.update(std::string_view("joint-names:"));
        hasher.update(std::to_string(joint_names->size()));
        hasher.update(&separator, 1);
        for (const std::string& joint_name : *joint_names) {
            hasher.update(joint_name);
            hasher.update(&separator, 1);
        }
    }
}

// Validates exact extents before hashing public struct fields so a malformed
// hand-built constraint_set can never trigger an out-of-bounds read here.
[[nodiscard]] bool raw_payload_sizes_valid(const constraint_set& constraint, std::size_t frames,
                                            std::size_t joints) {
    if (joints == 0) {
        return false;
    }
    const std::size_t rotation_values = frames * joints * 3;
    const std::size_t position_values = frames * 3;
    return constraint.local_joints_rot.size() == rotation_values &&
           constraint.root_positions.size() == position_values;
}

[[nodiscard]] bool resolved_frame_sizes_valid(const constraint_set& constraint, std::size_t frames,
                                              std::size_t joints) {
    return constraint.resolved_smooth_root_2d.size() == frames * 2 &&
           constraint.root_y_pos.size() == frames &&
           constraint.global_joints_positions.size() == frames * joints * 3 &&
           constraint.global_joints_rots.size() == frames * joints * 9 &&
           (!constraint.has_heading || constraint.heading_cos_sin.size() == frames * 2);
}

} // namespace

int constraint_priority_rank(constraint_type type) noexcept {
    switch (type) {
        case constraint_type::fullbody:
            return 2;
        case constraint_type::root2d:
            return 1;
        case constraint_type::left_hand:
        case constraint_type::right_hand:
        case constraint_type::left_foot:
        case constraint_type::right_foot:
        case constraint_type::end_effector:
            return 0;
    }
    return 0;
}

std::optional<std::vector<std::string>> canonical_constraint_joint_names(const constraint_set& constraint) {
    switch (constraint.type) {
        case constraint_type::root2d:
        case constraint_type::fullbody:
            return std::nullopt;
        case constraint_type::left_hand:
            return std::vector<std::string>{"LeftHand"};
        case constraint_type::right_hand:
            return std::vector<std::string>{"RightHand"};
        case constraint_type::left_foot:
            return std::vector<std::string>{"LeftFoot"};
        case constraint_type::right_foot:
            return std::vector<std::string>{"RightFoot"};
        case constraint_type::end_effector:
            return constraint.joint_names;
    }
    return std::nullopt;
}

std::string constraint_content_digest(const constraint_set& constraint) {
    if (!is_valid_constraint_type(constraint.type)) {
        return {};
    }
    const std::size_t frames = constraint.frame_indices.size();
    sha256_hasher hasher;
    append_header_fields(hasher, constraint);

    if (constraint.type == constraint_type::root2d) {
        if (constraint.resolved_smooth_root_2d.size() != frames * 2 ||
            (constraint.has_heading && constraint.heading_cos_sin.size() != frames * 2)) {
            return {};
        }
        const std::array<std::size_t, 1> frame_shape{frames};
        append_i64_field(hasher, "frame_indices", frame_shape, constraint.frame_indices);
        const std::array<std::size_t, 2> smooth_shape{frames, 2};
        append_f32_field(hasher, "smooth_root_2d", smooth_shape, constraint.resolved_smooth_root_2d);
        if (constraint.has_heading) {
            append_f32_field(hasher, "global_root_heading", smooth_shape, constraint.heading_cos_sin);
        }
        return hasher.hex_digest();
    }

    // fullbody / end-effector: prefer the canonical input payload (identical
    // to what the vendored Python loader retains from JSON); fall back to the
    // resolved state for programmatically built constraints without raw input.
    const std::size_t joints = constraint.json_joints;
    if (constraint.has_local_joints_rot && constraint.has_root_positions &&
        raw_payload_sizes_valid(constraint, frames, joints) &&
        constraint.resolved_smooth_root_2d.size() == frames * 2 &&
        constraint.root_y_pos.size() == frames) {
        const std::array<std::size_t, 1> frame_shape{frames};
        const std::array<std::size_t, 3> rotation_shape{frames, joints, 3};
        const std::array<std::size_t, 2> position_shape{frames, 3};
        const std::array<std::size_t, 2> smooth_shape{frames, 2};
        append_i64_field(hasher, "frame_indices", frame_shape, constraint.frame_indices);
        append_f32_field(hasher, "local_joints_rot", rotation_shape, constraint.local_joints_rot);
        append_f32_field(hasher, "root_positions", position_shape, constraint.root_positions);
        append_f32_field(hasher, "smooth_root_2d", smooth_shape, constraint.resolved_smooth_root_2d);
        append_f32_field(hasher, "root_y_pos", frame_shape, constraint.root_y_pos);
        return hasher.hex_digest();
    }

    std::size_t resolved_joints = constraint.resolved_joint_count;
    if (resolved_joints == 0 && frames > 0) {
        // A hand-built resolved constraint_set may leave resolved_joint_count
        // at its default; infer the joint count from the full FK arrays so the
        // fallback digest still distinguishes payloads deterministically.
        if (constraint.global_joints_rots.size() % (frames * 9) == 0) {
            const std::size_t inferred = constraint.global_joints_rots.size() / (frames * 9);
            if (inferred > 0 && constraint.global_joints_positions.size() == frames * inferred * 3) {
                resolved_joints = inferred;
            }
        }
    }
    if (resolved_joints == 0 || !resolved_frame_sizes_valid(constraint, frames, resolved_joints)) {
        return {};
    }
    const std::array<std::size_t, 1> frame_shape{frames};
    const std::array<std::size_t, 4> rotation_shape{frames, resolved_joints, 3, 3};
    const std::array<std::size_t, 3> position_shape{frames, resolved_joints, 3};
    const std::array<std::size_t, 2> smooth_shape{frames, 2};
    append_i64_field(hasher, "frame_indices", frame_shape, constraint.frame_indices);
    append_f32_field(hasher, "global_joints_rots", rotation_shape, constraint.global_joints_rots);
    append_f32_field(hasher, "global_joints_positions", position_shape,
                     constraint.global_joints_positions);
    append_f32_field(hasher, "smooth_root_2d", smooth_shape, constraint.resolved_smooth_root_2d);
    append_f32_field(hasher, "root_y_pos", frame_shape, constraint.root_y_pos);
    return hasher.hex_digest();
}

constraint_priority_key make_constraint_priority_key(const constraint_set& constraint) {
    constraint_priority_key key;
    key.rank = constraint_priority_rank(constraint.type);
    key.name = std::string(constraint_type_name(constraint.type));
    key.joint_names = canonical_constraint_joint_names(constraint);
    key.digest = constraint_content_digest(constraint);
    return key;
}

bool constraint_priority_key_less(const constraint_priority_key& left,
                                  const constraint_priority_key& right) noexcept {
    if (left.rank != right.rank) {
        return left.rank < right.rank;
    }
    if (left.name != right.name) {
        return left.name < right.name;
    }
    // Python compares tuples of (str, ...), where absent joint_names becomes
    // the empty tuple; an empty list is also the empty tuple.
    static const std::vector<std::string> empty_names;
    const std::vector<std::string>& left_names = left.joint_names ? *left.joint_names : empty_names;
    const std::vector<std::string>& right_names = right.joint_names ? *right.joint_names : empty_names;
    if (left_names != right_names) {
        // std::vector's lexicographic comparison matches Python tuple order:
        // element-wise, shorter prefix first.
        return left_names < right_names;
    }
    return left.digest < right.digest;
}

std::vector<std::size_t> constraint_priority_order(std::span<const constraint_set> constraints) {
    std::vector<std::size_t> order(constraints.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::vector<constraint_priority_key> keys;
    keys.reserve(constraints.size());
    for (const constraint_set& constraint : constraints) {
        keys.push_back(make_constraint_priority_key(constraint));
    }
    std::stable_sort(order.begin(), order.end(), [&keys](std::size_t left, std::size_t right) {
        return constraint_priority_key_less(keys[left], keys[right]);
    });
    return order;
}

} // namespace kimodo::detail
