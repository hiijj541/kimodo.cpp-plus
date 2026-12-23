// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-License-Identifier: Apache-2.0
//
// Deterministic constraint ordering shared with the Python post-processing
// target merge (python/kimodo/postprocess.py).
//
// The total order key is:
//
//   (priority rank, constraint name, joint_names tuple, payload SHA-256 digest)
//
// where rank is end-effector (0) < root2d (1) < fullbody (2), names match the
// upstream constraint type strings, joint_names is the Python class-level list
// for the end-effector subclasses and the JSON list for the base
// "end-effector" type (absent for root2d/fullbody), and the digest is the
// canonical v2 payload hash documented in docs/CONSTRAINT_INPUT_SPEC.md.
//
// Constraints loaded from JSON hash their canonical input payload
// (frame_indices, raw local_joints_rot/root_positions, effective
// smooth_root_2d, root_y_pos and root2d heading) in normalized f32/int64
// little-endian form.  This is exactly the payload the vendored Python loader
// attaches so both implementations produce byte-identical digests on every
// platform, independent of the FK floating-point implementation.  Constraints
// built directly through the C++ API (resolved state without raw inputs) use a
// deterministic resolved-state fallback hash; ordering remains deterministic
// and order-independent, but the fallback digest is not byte-compatible with
// the Python legacy digest for programmatically built Python objects.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "constraints_json.hpp"

namespace kimodo::detail {

[[nodiscard]] int constraint_priority_rank(constraint_type type) noexcept;

// The Python `getattr(constraint, "joint_names", None)` equivalent:
//   * root2d/fullbody -> std::nullopt (attribute absent)
//   * end-effector subclasses -> the class-level joint_names list
//   * base end-effector -> the JSON/instance joint_names list (possibly empty)
[[nodiscard]] std::optional<std::vector<std::string>>
canonical_constraint_joint_names(const constraint_set& constraint);

// Canonical v2 payload SHA-256 digest (lowercase hex) used as the final
// tie-break of the deterministic order.  Safe on inconsistent public structs:
// returns an empty string when the required resolved/raw arrays have
// unexpected sizes.
[[nodiscard]] std::string constraint_content_digest(const constraint_set& constraint);

struct constraint_priority_key {
    int rank = 0;
    std::string name;
    std::optional<std::vector<std::string>> joint_names;
    std::string digest;
};

[[nodiscard]] constraint_priority_key make_constraint_priority_key(const constraint_set& constraint);

// Lexicographic comparison of the Python `_constraint_order_key` tuples.
[[nodiscard]] bool constraint_priority_key_less(const constraint_priority_key& left,
                                                const constraint_priority_key& right) noexcept;

// Stable sorted processing order (ascending key; exact key ties keep the
// original list order, matching Python's stable `sorted`).
[[nodiscard]] std::vector<std::size_t>
constraint_priority_order(std::span<const constraint_set> constraints);

} // namespace kimodo::detail
