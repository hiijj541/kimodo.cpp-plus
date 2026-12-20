// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Constraints-JSON parsing and `from_dict` resolution for the Kimodo
// constraint-conditioning port.
//
// Reference: upstream kimodo/constraints.py (load_constraints_lst /
// Root2DConstraintSet / FullBodyConstraintSet / EndEffectorConstraintSet and
// its four subclasses). This header is the exact C++ counterpart of the
// upstream constraint-set construction path:
//
//   parse_constraints_json   -> json.load + per-type shape/field validation
//   resolve_constraint       -> <class>.from_dict(skeleton, dico):
//                                 axis_angle_to_matrix,
//                                 _convert_constraint_local_rots_to_skeleton
//                                 (SOMA 30<->77 only),
//                                 skeleton.fk(local_rots, root_positions),
//                                 smooth_root_2d fallback / 3-component quirk,
//                                 root_y_pos, global_root_heading
//   load_constraints_lst     -> convenience parse + resolve in list order
//   crop_move                -> <class>.crop_move(start, end) (multiprompt path)
//
// The parser is deliberately strict where upstream would raise a KeyError /
// AssertionError / ValueError: the C++ module returns std::expected with a
// human-readable message instead. Two intentional, documented divergences from
// Python behaviour (see docs/CONSTRAINT_INPUT_SPEC.md section 9.5):
//
//   * negative frame indices are rejected (upstream silently wraps them with
//     Python negative indexing);
//   * out-of-range frame indices are rejected by the conditioning layer
//     (upstream raises IndexError at the write step).
//
// All float data is f32, matching upstream torch.tensor(list-of-python-floats)
// and the f32 FK path. Skeleton-relative derived state after
// resolve_constraint() is laid out frame-major exactly like the upstream torch
// tensors: global_joints_positions [K*J*3], global_joints_rots [K*J*9]
// (row-major 3x3 per joint).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "skeleton_data.hpp"

namespace kimodo::detail {

// ---------------------------------------------------------------------------
// The seven constraint types (upstream TYPE_TO_CLASS).
// ---------------------------------------------------------------------------
enum class constraint_type : std::uint8_t {
    root2d = 0,
    fullbody = 1,
    left_hand = 2,
    right_hand = 3,
    left_foot = 4,
    right_foot = 5,
    end_effector = 6,
};

inline constexpr std::size_t constraint_type_count = 7;

// JSON "type" strings, in upstream TYPE_TO_CLASS order.
inline constexpr std::array<std::string_view, constraint_type_count> constraint_type_names{
    "root2d", "fullbody", "left-hand", "right-hand", "left-foot", "right-foot", "end-effector"};

[[nodiscard]] constexpr bool is_valid_constraint_type(constraint_type type) noexcept {
    return static_cast<std::size_t>(type) < constraint_type_count;
}

[[nodiscard]] constexpr std::string_view constraint_type_name(constraint_type type) noexcept {
    if (!is_valid_constraint_type(type)) {
        return "invalid";
    }
    return constraint_type_names[static_cast<std::size_t>(type)];
}

// Parses an upstream JSON "type" string. std::nullopt for unknown strings.
[[nodiscard]] std::optional<constraint_type> parse_constraint_type(std::string_view name) noexcept;

// True for the EndEffectorConstraintSet family (left-hand, right-hand,
// left-foot, right-foot, end-effector). Upstream models them all as subclasses
// of EndEffectorConstraintSet.
[[nodiscard]] constexpr bool is_end_effector_type(constraint_type type) noexcept {
    return type == constraint_type::left_hand || type == constraint_type::right_hand ||
           type == constraint_type::left_foot || type == constraint_type::right_foot ||
           type == constraint_type::end_effector;
}

// True for the base "end-effector" type only: the only EE type that reads
// joint_names from the JSON (subclasses use their class-level joint_names and
// silently ignore a JSON joint_names field; upstream get_save_info only writes
// it for the base class).
[[nodiscard]] constexpr bool requires_json_joint_names(constraint_type type) noexcept {
    return type == constraint_type::end_effector;
}

// ---------------------------------------------------------------------------
// One constraint set: raw JSON fields + resolved (post-from_dict) state.
//
// A constraint_set becomes usable by the conditioning layer only after
// resolve_constraint() has run (resolved == true).
// ---------------------------------------------------------------------------
struct constraint_set {
    constraint_type type = constraint_type::root2d;

    // ---- raw JSON fields -------------------------------------------------
    // frame_indices [K] (the upstream torch tensor is int64).
    std::vector<std::int64_t> frame_indices;

    // local_joints_rot [K * json_joints * 3] axis-angle vectors, upstream
    // torch.tensor(dico["local_joints_rot"]); empty for root2d.
    std::vector<float> local_joints_rot;
    std::size_t json_joints = 0; // J of the JSON rotation block (30/77/22/34)
    bool has_local_joints_rot = false;

    // root_positions [K * 3] (upstream fk root translations).
    std::vector<float> root_positions;
    bool has_root_positions = false;

    // smooth_root_2d [K * 2] AFTER the upstream 3-component quirk (columns
    // [0, 1] are kept when the JSON value has 3 components; see
    // smooth_root_2d_was_3d). Optional for fullbody/EE, required for root2d.
    std::vector<float> smooth_root_2d;
    bool has_smooth_root_2d = false;
    bool smooth_root_2d_was_3d = false;

    // global_root_heading [K * 2] cos/sin, only read for root2d (the other
    // types recompute it from the FK hip vector).
    std::vector<float> json_global_root_heading;
    bool has_json_global_root_heading = false;

    // joint_names for the base "end-effector" type only (subclasses have
    // compile-time names). Required in JSON for the base type.
    std::vector<std::string> joint_names;

    // ---- resolved (from_dict) state -------------------------------------
    bool resolved = false;

    // Skeleton and joint count this set was resolved against.  Recorded so
    // crop_move can reject a cross-skeleton call (upstream binds every
    // constraint set to "its" skeleton and never crosses them) instead of
    // indexing the derived arrays with the wrong joint stride.  The skeleton
    // key points at a static string owned by the skeleton tables, so it stays
    // valid when the set is copied.
    std::string_view resolved_skeleton_key{};
    std::size_t resolved_joint_count = 0; // J of the FK arrays (0 for root2d)

    // FK outputs, full J joints, frame-major: [K*J*3] positions (world),
    // [K*J*9] global rotations (row-major 3x3). Empty for root2d.
    std::vector<float> global_joints_positions;
    std::vector<float> global_joints_rots;

    // Effective smooth root [K*2]: JSON value when provided (after the quirk),
    // otherwise the FK root (x, z) fallback.
    std::vector<float> resolved_smooth_root_2d;

    // FK root y [K] (upstream root_y_pos).
    std::vector<float> root_y_pos;

    // (cos, sin) of the FK hip heading [K*2] (upstream global_root_heading).
    // For root2d this is the JSON-provided heading when present (upstream
    // root2d constraints can fix the heading explicitly).
    std::vector<float> heading_cos_sin;
    bool has_heading = false;

    // End-effector expansion (upstream SkeletonBase.expand_joint_names):
    // pos_indices = whole chains (proximal -> distal) for every requested EE
    // group; rot_indices = first joint of each chain. Always includes the
    // skeleton root for the "Hips" group. Empty for non-EE types.
    std::vector<std::int64_t> pos_indices;
    std::vector<std::int64_t> rot_indices;

    [[nodiscard]] std::size_t frames() const noexcept { return frame_indices.size(); }

    // Upstream JSON name of the type ("left-hand", ...).
    [[nodiscard]] std::string_view type_name() const noexcept { return constraint_type_name(type); }
};

// ---------------------------------------------------------------------------
// JSON hardening.
//
// nlohmann's DOM parser recurses once per array/object nesting level, so a
// hostile or accidental document nested thousands of levels deep would
// overflow the stack inside json::parse before any structured error can be
// produced. parse_constraints_json (and the kmd-constraint-dump stats parser)
// first run this cheap iterative pre-scan over the raw bytes and reject
// documents nested deeper than kMaxJsonNestingDepth. Brackets inside JSON
// strings are ignored.
// ---------------------------------------------------------------------------
inline constexpr std::size_t kMaxJsonNestingDepth = 256;

// Returns an error when the document nests brackets/braces deeper than
// max_depth. Iterative (no recursion), so it is safe on malicious input.
[[nodiscard]] std::expected<void, std::string>
validate_json_nesting(std::string_view json_text, std::size_t max_depth = kMaxJsonNestingDepth);

// ---------------------------------------------------------------------------
// JSON parsing (structure + per-type required fields + shape validation).
//
// Accepts exactly the upstream constraints.json schema: a JSON array of
// objects. Optional fields are presence-flagged; the 3-component
// smooth_root_2d quirk is applied here and recorded in
// smooth_root_2d_was_3d. The returned constraints are NOT resolved yet.
//
// Errors are std::unexpected strings of the form
//   "constraint[<i>] (<type>): <what is wrong>"
// or "constraints JSON <problem>" for document-level errors. Numeric payloads
// that are non-finite after conversion to f32 (for example JSON 1e39) are
// rejected with the field and frame index; strict JSON NaN/Infinity tokens are
// rejected by the parser as malformed JSON.
// ---------------------------------------------------------------------------
[[nodiscard]] std::expected<std::vector<constraint_set>, std::string>
parse_constraints_json(std::string_view json_text);

// Resolves one parsed constraint against the session skeleton (upstream
// <class>.from_dict). Performs:
//   * axis-angle -> rotation matrix,
//   * 30<->77 SOMA conversion when the JSON joint count differs,
//   * forward kinematics from the JSON local rotations + root positions,
//   * smooth-root fallback from the FK root when the JSON did not provide one,
//   * root_y_pos from the FK root,
//   * (cos, sin) heading from the FK hip vector (root2d: from JSON if present),
//   * end-effector index expansion for the EE family.
//
// On a joint-count mismatch that is not SOMA 30<->77 the error message is
// byte-for-byte upstream's:
//   "Constraint joint count (N) does not match skeleton joint count (M). Only
//    SOMA 30<->77 conversion is supported."
//
// Finiteness: all raw arrays, axis-angle/FK outputs and derived fields are
// validated before they enter resolved state or conditioning, so an overflowing
// payload returns a structured error instead of producing NaN/mask=1 values.
[[nodiscard]] std::expected<void, std::string> resolve_constraint(const skeleton_data& skeleton,
                                                                 constraint_set& constraint);

// Batch form of resolve_constraint; stops at the first error.
[[nodiscard]] std::expected<void, std::string> resolve_constraints(const skeleton_data& skeleton,
                                                                  std::span<constraint_set> constraints);

// Upstream load_constraints_lst: parse the JSON document and resolve every
// constraint against the session skeleton, preserving JSON list order.
[[nodiscard]] std::expected<std::vector<constraint_set>, std::string>
load_constraints_lst(const skeleton_data& skeleton, std::string_view json_text);

// Upstream <class>.crop_move(start, end): keep the entries whose
// frame_indices lie in [start, end), rebase them by -start, and rebuild the
// derived state exactly like the corresponding upstream constructor.
//
// The public API validates the derived array sizes and the resolved skeleton
// before touching them: a manually built or cross-skeleton-reused constraint
// set must produce a structured error, never an out-of-bounds read.
//
// Used by the multiprompt path (T8): user constraints authored for the whole
// sequence are cropped to a segment. root2d entries carry the JSON heading when
// present; fullbody/EE entries recompute root_y_pos and the heading from the
// cropped FK positions (identical values, as upstream does).
[[nodiscard]] std::expected<constraint_set, std::string> crop_move(const skeleton_data& skeleton,
                                                                  const constraint_set& constraint,
                                                                  std::int64_t start,
                                                                  std::int64_t end);

// ---------------------------------------------------------------------------
// Small shared helpers.
// ---------------------------------------------------------------------------

// Motion-representation dimension D = 9 + 12 * J (upstream FeatureLayout).
[[nodiscard]] constexpr std::size_t motion_rep_dim(std::size_t joints) noexcept { return 9 + 12 * joints; }

} // namespace kimodo::detail