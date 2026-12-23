// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Constraints-JSON parsing + upstream from_dict resolution. See
// constraints_json.hpp for the contract and docs/CONSTRAINT_INPUT_SPEC.md
// sections 6 and 9 for the verified upstream semantics this file reproduces.

#include "constraints_json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "fk.hpp"
#include "finite_check.hpp"
#include "math3d.hpp"
#include "skeleton_data.hpp"

namespace kimodo::detail {

namespace {

using json = nlohmann::json;

constexpr std::size_t kAxes = 3;
constexpr std::size_t kRotationElements = 9;

// ---------------------------------------------------------------------------
// Error / formatting helpers.
// ---------------------------------------------------------------------------
[[nodiscard]] std::string format_shape(std::span<const std::size_t> shape) {
    std::string text = "[";
    for (std::size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) {
            text += ", ";
        }
        text += std::to_string(shape[index]);
    }
    text += "]";
    return text;
}

[[nodiscard]] std::string prefix_for(std::size_t index, std::string_view type) {
    return "constraint[" + std::to_string(index) + "] (" + std::string(type) + "): ";
}

[[nodiscard]] const json* find_member(const json& object, std::string_view name) noexcept {
    const auto iterator = object.find(std::string(name));
    return iterator == object.end() ? nullptr : &(*iterator);
}

// ---------------------------------------------------------------------------
// Regular numeric-array reader.
//
// upstream torch.tensor(list) infers the shape itself and raises on ragged
// input; the C++ parser mirrors that by inferring the nested-array shape and
// rejecting ragged/ragged-like data with a clear message.
// ---------------------------------------------------------------------------
struct numeric_tensor {
    std::vector<std::size_t> shape;
    std::vector<float> data;
};

[[nodiscard]] std::expected<std::vector<std::size_t>, std::string>
infer_numeric_shape(const json& node, std::string_view field) {
    if (!node.is_array()) {
        // Leaf: a number is required; flatten_numeric reports the type error.
        return std::vector<std::size_t>{};
    }
    std::vector<std::size_t> child_shape;
    bool has_child = false;
    for (const json& child : node) {
        std::expected<std::vector<std::size_t>, std::string> child_result = infer_numeric_shape(child, field);
        if (!child_result) {
            return child_result;
        }
        if (!has_child) {
            child_shape = std::move(*child_result);
            has_child = true;
        } else if (*child_result != child_shape) {
            return std::unexpected("field '" + std::string(field) + "' must be a rectangular numeric array");
        }
    }
    std::vector<std::size_t> shape;
    shape.reserve(child_shape.size() + 1);
    shape.push_back(node.size());
    shape.insert(shape.end(), child_shape.begin(), child_shape.end());
    return shape;
}

[[nodiscard]] std::expected<void, std::string> flatten_numeric(const json& node,
                                                               std::span<const std::size_t> shape,
                                                               std::string_view field,
                                                               std::vector<float>& out) {
    if (shape.empty()) {
        if (!node.is_number()) {
            return std::unexpected("field '" + std::string(field) + "' must contain only numbers");
        }
        // JSON number -> double (nlohmann) -> f32: exactly Python json.load ->
        // torch.tensor(list-of-float) -> float32 (both round to nearest f32).
        out.push_back(static_cast<float>(node.get<double>()));
        return {};
    }
    if (!node.is_array() || node.size() != shape.front()) {
        return std::unexpected("field '" + std::string(field) + "' must be a rectangular numeric array");
    }
    const std::span<const std::size_t> rest = shape.subspan(1);
    for (const json& child : node) {
        std::expected<void, std::string> result = flatten_numeric(child, rest, field, out);
        if (!result) {
            return result;
        }
    }
    return {};
}

[[nodiscard]] std::expected<numeric_tensor, std::string> read_numeric_tensor(const json& node,
                                                                             std::string_view field) {
    if (!node.is_array()) {
        return std::unexpected("field '" + std::string(field) + "' must be an array");
    }
    std::expected<std::vector<std::size_t>, std::string> shape = infer_numeric_shape(node, field);
    if (!shape) {
        return std::unexpected(shape.error());
    }
    numeric_tensor tensor;
    tensor.shape = std::move(*shape);
    std::size_t element_count = 1;
    for (const std::size_t dimension : tensor.shape) {
        if (dimension != 0 && element_count > std::numeric_limits<std::size_t>::max() / dimension) {
            return std::unexpected("field '" + std::string(field) + "' is too large");
        }
        element_count *= dimension;
    }
    tensor.data.reserve(element_count);
    std::expected<void, std::string> flattened = flatten_numeric(node, tensor.shape, field, tensor.data);
    if (!flattened) {
        return std::unexpected(flattened.error());
    }
    return tensor;
}

// Integer frame indices. Upstream torch.tensor(JSON int list) is int64; a JSON
// float list would build a float tensor and fail later, so reject it here.
[[nodiscard]] std::expected<std::vector<std::int64_t>, std::string>
read_frame_indices(const json& node) {
    if (!node.is_array()) {
        return std::unexpected("field 'frame_indices' must be an array of integers");
    }
    std::vector<std::int64_t> values;
    values.reserve(node.size());
    for (const json& child : node) {
        if (child.is_number_integer()) {
            try {
                values.push_back(child.get<std::int64_t>());
            } catch (const json::exception&) {
                return std::unexpected("field 'frame_indices' contains an integer out of range");
            }
            continue;
        }
        // Upstream builds np.asarray(frame_indices, dtype=np.int64): Python
        // JSON floats such as 1.0 are accepted and converted, while JSON null
        // and strings still fail.  Only integral finite floats are accepted so
        // a value such as 1.5 is not silently truncated.
        if (child.is_number_float()) {
            const double value = child.get<double>();
            if (!std::isfinite(value) || std::floor(value) != value) {
                return std::unexpected("field 'frame_indices' must contain only integers (got a non-integral number)");
            }
            if (value < static_cast<double>(std::numeric_limits<std::int64_t>::min()) ||
                value > static_cast<double>(std::numeric_limits<std::int64_t>::max())) {
                return std::unexpected("field 'frame_indices' contains an integer out of range");
            }
            values.push_back(static_cast<std::int64_t>(value));
            continue;
        }
        return std::unexpected("field 'frame_indices' must contain only integers");
    }
    return values;
}

[[nodiscard]] std::expected<numeric_tensor, std::string>
require_float_tensor(const json& entry, std::string_view name, const std::string& prefix) {
    const json* node = find_member(entry, name);
    if (node == nullptr) {
        return std::unexpected(prefix + "missing required field '" + std::string(name) + "'");
    }
    std::expected<numeric_tensor, std::string> tensor = read_numeric_tensor(*node, name);
    if (!tensor) {
        return std::unexpected(prefix + tensor.error());
    }
    return tensor;
}

[[nodiscard]] std::expected<std::optional<numeric_tensor>, std::string>
optional_float_tensor(const json& entry, std::string_view name, const std::string& prefix) {
    const json* node = find_member(entry, name);
    if (node == nullptr) {
        return std::optional<numeric_tensor>{};
    }
    std::expected<numeric_tensor, std::string> tensor = read_numeric_tensor(*node, name);
    if (!tensor) {
        return std::unexpected(prefix + tensor.error());
    }
    return std::optional<numeric_tensor>{std::move(*tensor)};
}

// Validates a [K, 3] root_positions tensor.
[[nodiscard]] std::expected<void, std::string> check_root_positions_shape(const numeric_tensor& tensor,
                                                                          std::size_t frames,
                                                                          const std::string& prefix) {
    if (tensor.shape.size() != 2 || tensor.shape[1] != kAxes) {
        return std::unexpected(prefix + "field 'root_positions' must be a [K, 3] array (got shape " +
                               format_shape(tensor.shape) + ")");
    }
    if (tensor.shape[0] != frames) {
        return std::unexpected(prefix + "field 'root_positions' has " + std::to_string(tensor.shape[0]) +
                               " rows but frame_indices has " + std::to_string(frames) + " entries");
    }
    return {};
}

// Validates a [K, J, 3] local_joints_rot tensor and returns J.
[[nodiscard]] std::expected<std::size_t, std::string>
check_local_joints_rot_shape(const numeric_tensor& tensor, std::size_t frames, const std::string& prefix) {
    if (tensor.shape.size() != 3 || tensor.shape[2] != kAxes) {
        return std::unexpected(prefix + "field 'local_joints_rot' must be a [K, J, 3] axis-angle array (got shape " +
                               format_shape(tensor.shape) + ")");
    }
    if (tensor.shape[0] != frames) {
        return std::unexpected(prefix + "field 'local_joints_rot' has " + std::to_string(tensor.shape[0]) +
                               " rows but frame_indices has " + std::to_string(frames) + " entries");
    }
    if (tensor.shape[1] == 0) {
        return std::unexpected(prefix + "field 'local_joints_rot' must have at least one joint");
    }
    return tensor.shape[1];
}

// Applies the upstream 3-component smooth_root_2d quirk and validates shape.
//
// Upstream (constraints.py, three copies):
//   if smooth_root_2d.shape[-1] == 3:
//       smooth_root_2d = smooth_root_2d[..., [0, 1]]
// i.e. columns (x, y) are kept, NOT (x, z). This contradicts the fallback path
// (which uses the FK root (x, z)) and is a verified upstream bug that must be
// reproduced bit-for-bit. smooth_root_2d_was_3d lets the CLI warn about it.
[[nodiscard]] std::expected<std::vector<float>, std::string>
apply_smooth_root_quirk(numeric_tensor tensor, std::size_t frames, const std::string& prefix,
                        bool& was_3d) {
    if (tensor.shape.size() != 2) {
        return std::unexpected(prefix + "field 'smooth_root_2d' must be a [K, 2] or [K, 3] array (got shape " +
                               format_shape(tensor.shape) + ")");
    }
    if (tensor.shape[0] != frames) {
        return std::unexpected(prefix + "field 'smooth_root_2d' has " + std::to_string(tensor.shape[0]) +
                               " rows but frame_indices has " + std::to_string(frames) + " entries");
    }
    if (tensor.shape[1] != 1 && tensor.shape[1] != 2 && tensor.shape[1] != 3) {
        return std::unexpected(prefix + "field 'smooth_root_2d' must have 1, 2 or 3 columns (got " +
                               std::to_string(tensor.shape[1]) + ")");
    }
    // Validate every raw value before the 3-component quirk slices columns
    // away (a non-finite dropped column must still be rejected).
    if (auto finite = finite_check::validate_span(tensor.data, "smooth_root_2d", prefix, tensor.shape[1]);
        !finite) {
        return std::unexpected(finite.error());
    }
    if (tensor.shape[1] == 1) {
        // Upstream assigns a [K, 1] tensor into the two smooth-root columns and
        // therefore broadcasts the single value to both columns.
        was_3d = false;
        std::vector<float> broadcast(frames * 2);
        for (std::size_t frame = 0; frame < frames; ++frame) {
            broadcast[frame * 2 + 0] = tensor.data[frame];
            broadcast[frame * 2 + 1] = tensor.data[frame];
        }
        return broadcast;
    }
    if (tensor.shape[1] == 2) {
        was_3d = false;
        return std::move(tensor.data);
    }
    was_3d = true;
    std::vector<float> sliced(frames * 2);
    for (std::size_t frame = 0; frame < frames; ++frame) {
        sliced[frame * 2 + 0] = tensor.data[frame * 3 + 0];
        sliced[frame * 2 + 1] = tensor.data[frame * 3 + 1];
    }
    return sliced;
}

[[nodiscard]] std::expected<std::vector<float>, std::string>
apply_heading_shape(numeric_tensor tensor, std::size_t frames, const std::string& prefix) {
    if (tensor.shape.size() != 2 || (tensor.shape[1] != 1 && tensor.shape[1] != 2)) {
        return std::unexpected(prefix + "field 'global_root_heading' must be a [K, 2] array (got shape " +
                               format_shape(tensor.shape) + ")");
    }
    if (tensor.shape[0] != frames) {
        return std::unexpected(prefix + "field 'global_root_heading' has " + std::to_string(tensor.shape[0]) +
                               " rows but frame_indices has " + std::to_string(frames) + " entries");
    }
    if (auto finite = finite_check::validate_span(tensor.data, "global_root_heading", prefix, tensor.shape[1]);
        !finite) {
        return std::unexpected(finite.error());
    }
    if (tensor.shape[1] == 1) {
        // Upstream writes a [K, 1] heading into two columns and broadcasts it.
        std::vector<float> broadcast(frames * 2);
        for (std::size_t frame = 0; frame < frames; ++frame) {
            broadcast[frame * 2 + 0] = tensor.data[frame];
            broadcast[frame * 2 + 1] = tensor.data[frame];
        }
        return broadcast;
    }
    return std::move(tensor.data);
}

// ---------------------------------------------------------------------------
// Per-type entry parser.
// ---------------------------------------------------------------------------
[[nodiscard]] std::expected<constraint_set, std::string> parse_constraint_entry(const json& entry,
                                                                                std::size_t index) {
    if (!entry.is_object()) {
        return std::unexpected("constraint[" + std::to_string(index) + "]: each constraint must be a JSON object");
    }
    const json* type_node = find_member(entry, "type");
    if (type_node == nullptr) {
        return std::unexpected("constraint[" + std::to_string(index) + "]: missing required field 'type'");
    }
    if (!type_node->is_string()) {
        return std::unexpected("constraint[" + std::to_string(index) + "]: field 'type' must be a string");
    }
    const std::string type_string = type_node->get<std::string>();
    const std::optional<constraint_type> type = parse_constraint_type(type_string);
    if (!type.has_value()) {
        std::string expected;
        for (std::size_t type_index = 0; type_index < constraint_type_names.size(); ++type_index) {
            if (type_index != 0) {
                expected += ", ";
            }
            expected += "'" + std::string(constraint_type_names[type_index]) + "'";
        }
        return std::unexpected("constraint[" + std::to_string(index) + "]: unknown constraint type '" + type_string +
                               "' (expected one of " + expected + ")");
    }

    constraint_set constraint;
    constraint.type = *type;
    const std::string prefix = prefix_for(index, type_string);

    // frame_indices: always required.
    const json* frames_node = find_member(entry, "frame_indices");
    if (frames_node == nullptr) {
        return std::unexpected(prefix + "missing required field 'frame_indices'");
    }
    std::expected<std::vector<std::int64_t>, std::string> frames = read_frame_indices(*frames_node);
    if (!frames) {
        return std::unexpected(prefix + frames.error());
    }
    for (const std::int64_t frame : *frames) {
        if (frame < 0) {
            // Documented divergence from upstream (which Python-index-wraps
            // negative frames); the C++ module rejects them explicitly.
            return std::unexpected(prefix + "frame_indices must be non-negative (got " + std::to_string(frame) + ")");
        }
    }
    constraint.frame_indices = std::move(*frames);
    const std::size_t frame_count = constraint.frame_indices.size();

    // Empty-frame constraints are no-ops (upstream crop_move can produce them).
    // JSON cannot express the inner dimensions of empty arrays, so only the
    // presence of the required fields is checked in that case.
    if (frame_count == 0) {
        // JSON cannot express the inner dimensions ([0, J, 3]) of an empty
        // fullbody/end-effector rotation block, so upstream fails building the
        // constraint from such a document.  Root2d has no inner joint axis and
        // stays a valid empty selection.  (crop_move can still produce a
        // resolved zero-frame constraint directly without the JSON parser.)
        if (constraint.type != constraint_type::root2d) {
            return std::unexpected(prefix + "frame_indices must not be empty for a " +
                                   std::string(constraint.type_name()) + " constraint");
        }
        auto require_empty = [&](std::string_view name) -> std::expected<void, std::string> {
            const json* node = find_member(entry, name);
            if (node == nullptr) {
                return std::unexpected(prefix + "missing required field '" + std::string(name) + "'");
            }
            if (!node->is_array() || !node->empty()) {
                return std::unexpected(prefix + "field '" + std::string(name) +
                                       "' must be an empty array when frame_indices is empty");
            }
            return {};
        };
        auto require_optional_empty = [&](std::string_view name) -> std::expected<void, std::string> {
            const json* node = find_member(entry, name);
            if (node == nullptr) {
                return {};
            }
            if (!node->is_array() || !node->empty()) {
                return std::unexpected(prefix + "field '" + std::string(name) +
                                       "' must be an empty array when frame_indices is empty");
            }
            return {};
        };

        if (constraint.type == constraint_type::root2d) {
            std::expected<void, std::string> smooth = require_empty("smooth_root_2d");
            if (!smooth) {
                return std::unexpected(smooth.error());
            }
            constraint.has_smooth_root_2d = true;
            std::expected<void, std::string> heading = require_optional_empty("global_root_heading");
            if (!heading) {
                return std::unexpected(heading.error());
            }
            constraint.has_json_global_root_heading = find_member(entry, "global_root_heading") != nullptr;
        } else {
            std::expected<void, std::string> local = require_empty("local_joints_rot");
            if (!local) {
                return std::unexpected(local.error());
            }
            constraint.has_local_joints_rot = true;
            constraint.json_joints = 0;
            std::expected<void, std::string> roots = require_empty("root_positions");
            if (!roots) {
                return std::unexpected(roots.error());
            }
            constraint.has_root_positions = true;
            std::expected<void, std::string> smooth = require_optional_empty("smooth_root_2d");
            if (!smooth) {
                return std::unexpected(smooth.error());
            }
            constraint.has_smooth_root_2d = find_member(entry, "smooth_root_2d") != nullptr;
            if (requires_json_joint_names(constraint.type)) {
                const json* names_node = find_member(entry, "joint_names");
                if (names_node == nullptr) {
                    return std::unexpected(prefix + "missing required field 'joint_names'");
                }
                if (!names_node->is_array()) {
                    return std::unexpected(prefix + "field 'joint_names' must be an array of strings");
                }
                for (const json& name_node : *names_node) {
                    if (!name_node.is_string()) {
                        return std::unexpected(prefix + "field 'joint_names' must contain only strings");
                    }
                    constraint.joint_names.push_back(name_node.get<std::string>());
                }
            }
        }
        return constraint;
    }

    // Local rotations + root positions: required for fullbody and every EE type.
    if (constraint.type != constraint_type::root2d) {
        std::expected<numeric_tensor, std::string> local = require_float_tensor(entry, "local_joints_rot", prefix);
        if (!local) {
            return std::unexpected(local.error());
        }
        std::expected<std::size_t, std::string> joints = check_local_joints_rot_shape(*local, frame_count, prefix);
        if (!joints) {
            return std::unexpected(joints.error());
        }
        constraint.json_joints = *joints;
        if (auto finite = finite_check::validate_span(local->data, "local_joints_rot", prefix,
                                                      *joints * kAxes, kAxes);
            !finite) {
            return std::unexpected(finite.error());
        }
        constraint.local_joints_rot = std::move(local->data);
        constraint.has_local_joints_rot = true;

        std::expected<numeric_tensor, std::string> roots = require_float_tensor(entry, "root_positions", prefix);
        if (!roots) {
            return std::unexpected(roots.error());
        }
        std::expected<void, std::string> roots_shape = check_root_positions_shape(*roots, frame_count, prefix);
        if (!roots_shape) {
            return std::unexpected(roots_shape.error());
        }
        if (auto finite = finite_check::validate_span(roots->data, "root_positions", prefix, kAxes); !finite) {
            return std::unexpected(finite.error());
        }
        constraint.root_positions = std::move(roots->data);
        constraint.has_root_positions = true;

        if (is_end_effector_type(constraint.type)) {
            if (requires_json_joint_names(constraint.type)) {
                // Upstream base EndEffectorConstraintSet.from_dict reads
                // dico["joint_names"] unconditionally (KeyError when absent);
                // subclasses ignore a JSON joint_names field entirely.
                const json* names_node = find_member(entry, "joint_names");
                if (names_node == nullptr) {
                    return std::unexpected(prefix + "missing required field 'joint_names'");
                }
                if (!names_node->is_array()) {
                    return std::unexpected(prefix + "field 'joint_names' must be an array of strings");
                }
                for (const json& name_node : *names_node) {
                    if (!name_node.is_string()) {
                        return std::unexpected(prefix + "field 'joint_names' must contain only strings");
                    }
                    constraint.joint_names.push_back(name_node.get<std::string>());
                }
                if (constraint.joint_names.empty()) {
                    return std::unexpected(prefix + "field 'joint_names' must not be empty");
                }
            }
        }
    }

    // smooth_root_2d: required for root2d, optional for fullbody/EE.
    std::expected<std::optional<numeric_tensor>, std::string> smooth =
        optional_float_tensor(entry, "smooth_root_2d", prefix);
    if (!smooth) {
        return std::unexpected(smooth.error());
    }
    if (constraint.type == constraint_type::root2d && !smooth->has_value()) {
        return std::unexpected(prefix + "missing required field 'smooth_root_2d'");
    }
    if (smooth->has_value()) {
        std::expected<std::vector<float>, std::string> values =
            apply_smooth_root_quirk(std::move(**smooth), frame_count, prefix, constraint.smooth_root_2d_was_3d);
        if (!values) {
            return std::unexpected(values.error());
        }
        constraint.smooth_root_2d = std::move(*values);
        constraint.has_smooth_root_2d = true;
    }

    // global_root_heading: optional, only consumed by root2d.
    if (constraint.type == constraint_type::root2d) {
        std::expected<std::optional<numeric_tensor>, std::string> heading =
            optional_float_tensor(entry, "global_root_heading", prefix);
        if (!heading) {
            return std::unexpected(heading.error());
        }
        if (heading->has_value()) {
            std::expected<std::vector<float>, std::string> values =
                apply_heading_shape(std::move(**heading), frame_count, prefix);
            if (!values) {
                return std::unexpected(values.error());
            }
            constraint.json_global_root_heading = std::move(*values);
            constraint.has_json_global_root_heading = true;
        }
    }

    return constraint;
}

// ---------------------------------------------------------------------------
// End-effector name expansion (upstream SkeletonBase.expand_joint_names).
// ---------------------------------------------------------------------------
[[nodiscard]] std::expected<void, std::string>
expand_joint_names(const skeleton_data& skeleton, std::span<const std::string> names,
                   std::vector<std::int64_t>& pos_indices, std::vector<std::int64_t>& rot_indices) {
    for (const std::string& name : names) {
        const std::optional<end_effector> group = parse_end_effector(name);
        if (!group.has_value()) {
            std::string allowed;
            for (std::size_t index = 0; index < end_effector_names.size(); ++index) {
                if (index != 0) {
                    allowed += ", ";
                }
                allowed += std::string(end_effector_names[index]);
            }
            return std::unexpected("unknown end-effector joint name '" + name + "' (expected one of " + allowed + ")");
        }
        const std::span<const int> positions = end_effector_pos_indices(skeleton, *group);
        pos_indices.insert(pos_indices.end(), positions.begin(), positions.end());
        const std::span<const int> rotations = end_effector_rot_indices(skeleton, *group);
        rot_indices.insert(rot_indices.end(), rotations.begin(), rotations.end());
    }
    return {};
}

// The class-level joint_names of the four EE subclasses (upstream
// LeftHandConstraintSet.joint_names etc.); the base "end-effector" type takes
// them from the JSON instead.
[[nodiscard]] std::span<const std::string_view> subclass_joint_names(constraint_type type) noexcept {
    static constexpr std::array<std::string_view, 1> left_hand{"LeftHand"};
    static constexpr std::array<std::string_view, 1> right_hand{"RightHand"};
    static constexpr std::array<std::string_view, 1> left_foot{"LeftFoot"};
    static constexpr std::array<std::string_view, 1> right_foot{"RightFoot"};
    switch (type) {
    case constraint_type::left_hand:
        return left_hand;
    case constraint_type::right_hand:
        return right_hand;
    case constraint_type::left_foot:
        return left_foot;
    case constraint_type::right_foot:
        return right_foot;
    case constraint_type::root2d:
    case constraint_type::fullbody:
    case constraint_type::end_effector:
        break;
    }
    return {};
}

// End-effector expansion (upstream expand_joint_names + bone_index lookup),
// shared by the resolved and the empty-frame (no-op) constraint paths. The
// expansion itself does not depend on frames, so upstream validates the names
// even for a constraint with zero frames (crop_move can produce one).
[[nodiscard]] std::expected<void, std::string> resolve_end_effector_indices(const skeleton_data& skeleton,
                                                                          constraint_set& constraint) {
    std::vector<std::string> names;
    if (requires_json_joint_names(constraint.type)) {
        names = constraint.joint_names;
    } else {
        const std::span<const std::string_view> class_names = subclass_joint_names(constraint.type);
        names.reserve(class_names.size());
        for (const std::string_view name : class_names) {
            names.emplace_back(name);
        }
    }
    if (names.empty()) {
        return std::unexpected("end-effector constraint requires at least one joint name");
    }
    std::vector<std::int64_t> pos_indices;
    std::vector<std::int64_t> rot_indices;
    std::expected<void, std::string> expanded = expand_joint_names(skeleton, names, pos_indices, rot_indices);
    if (!expanded) {
        return expanded;
    }
    constraint.pos_indices = std::move(pos_indices);
    constraint.rot_indices = std::move(rot_indices);
    return {};
}

// Overflow-checked product for the public-API size validation below.  A
// manually built constraint_set can carry arbitrary extents, and a 32-bit
// size_t would silently wrap frames * per-frame width around zero and turn the
// subsequent copy into an out-of-bounds write.
[[nodiscard]] std::optional<std::size_t> checked_product(std::size_t left, std::size_t right) noexcept {
    if (left == 0 || right == 0) {
        return 0;
    }
    if (left > std::numeric_limits<std::size_t>::max() / right) {
        return std::nullopt;
    }
    return left * right;
}

// Compare one raw/derived array against its expected frame-major extent.
[[nodiscard]] std::expected<void, std::string> require_array_size(std::string_view array_name,
                                                                  std::size_t actual,
                                                                  std::size_t expected) {
    if (actual == expected) {
        return {};
    }
    return std::unexpected(std::string(array_name) + " has " + std::to_string(actual) +
                           " values, expected " + std::to_string(expected) +
                           " (frames x per-frame width)");
}

void clear_resolved_state(constraint_set& constraint) {
    constraint.resolved = false;
    constraint.resolved_skeleton_key = {};
    constraint.resolved_joint_count = 0;
    constraint.global_joints_positions.clear();
    constraint.global_joints_rots.clear();
    constraint.resolved_smooth_root_2d.clear();
    constraint.root_y_pos.clear();
    constraint.heading_cos_sin.clear();
    constraint.has_heading = false;
    constraint.pos_indices.clear();
    constraint.rot_indices.clear();
}

} // namespace

// ---------------------------------------------------------------------------
// Public API.
// ---------------------------------------------------------------------------
std::optional<constraint_type> parse_constraint_type(std::string_view name) noexcept {
    for (std::size_t index = 0; index < constraint_type_names.size(); ++index) {
        if (constraint_type_names[index] == name) {
            return static_cast<constraint_type>(index);
        }
    }
    return std::nullopt;
}

std::expected<void, std::string> validate_json_nesting(std::string_view json_text, std::size_t max_depth) {
    std::size_t depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (const char character : json_text) {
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
        } else if (character == '[' || character == '{') {
            ++depth;
            if (depth > max_depth) {
                return std::unexpected("JSON nesting depth exceeds the supported maximum of " +
                                       std::to_string(max_depth) + " levels");
            }
        } else if ((character == ']' || character == '}') && depth > 0) {
            --depth;
        }
    }
    return {};
}

std::expected<std::vector<constraint_set>, std::string> parse_constraints_json(std::string_view json_text) {
    // Reject hostile nesting before the recursive DOM parser runs (otherwise a
    // deeply nested document segfaults inside json::parse instead of producing
    // a structured error).
    std::expected<void, std::string> nesting = validate_json_nesting(json_text);
    if (!nesting) {
        return std::unexpected("invalid constraints JSON: " + nesting.error());
    }
    json document;
    try {
        document = json::parse(json_text.begin(), json_text.end());
        if (!document.is_array()) {
            return std::unexpected("constraints JSON must be an array of constraint objects");
        }
        std::vector<constraint_set> constraints;
        constraints.reserve(document.size());
        for (std::size_t index = 0; index < document.size(); ++index) {
            std::expected<constraint_set, std::string> constraint = parse_constraint_entry(document[index], index);
            if (!constraint) {
                return std::unexpected(constraint.error());
            }
            constraints.push_back(std::move(*constraint));
        }
        return constraints;
    } catch (const json::exception& error) {
        // json::parse_error / json::out_of_range / json::type_error: malformed
        // documents and numeric overflow (e.g. 1e400) must become a structured
        // error, never escape as an exception.
        return std::unexpected("invalid constraints JSON: " + std::string(error.what()));
    }
}

std::expected<void, std::string> resolve_constraint(const skeleton_data& skeleton, constraint_set& constraint) {
    if (!is_valid_constraint_type(constraint.type)) {
        return std::unexpected("constraint type value is out of range");
    }
    if (constraint.resolved) {
        if (constraint.resolved_skeleton_key != skeleton.key) {
            return std::unexpected("constraint was resolved against skeleton '" +
                                   std::string(constraint.resolved_skeleton_key) +
                                   "', cannot reuse it for skeleton '" + std::string(skeleton.key) + "'");
        }
        return {};
    }
    clear_resolved_state(constraint);
    const std::size_t frame_count = constraint.frames();
    const std::size_t joint_count = skeleton.joints();
    const std::string type_context = std::string(constraint.type_name()) + " constraint: ";

    // ------------------------------------------------------------------
    // root2d: no FK. Upstream Root2DConstraintSet stores the JSON smooth root
    // (quirk already applied) and the optional JSON heading.
    // ------------------------------------------------------------------
    if (constraint.type == constraint_type::root2d) {
        if (!constraint.has_smooth_root_2d) {
            return std::unexpected("root2d constraint is missing smooth_root_2d");
        }
        // Root2DConstraintSet reads the JSON arrays directly (no FK), so the
        // public API must validate their sizes before the copy below.
        const std::optional<std::size_t> expected_per_frame = checked_product(frame_count, 2);
        if (!expected_per_frame) {
            return std::unexpected("root2d constraint frame count overflows the array extent");
        }
        if (auto valid = require_array_size("smooth_root_2d", constraint.smooth_root_2d.size(),
                                            *expected_per_frame); !valid) {
            return valid;
        }
        if (constraint.has_json_global_root_heading) {
            if (auto valid = require_array_size("global_root_heading",
                                                constraint.json_global_root_heading.size(),
                                                *expected_per_frame); !valid) {
                return valid;
            }
        }
        // Root2DConstraintSet reads the JSON arrays directly, so validate
        // finiteness before they enter conditioning (hand-built sets included).
        if (auto finite = finite_check::validate_span(constraint.smooth_root_2d, "smooth_root_2d", type_context, 2);
            !finite) {
            return finite;
        }
        if (constraint.has_json_global_root_heading) {
            if (auto finite = finite_check::validate_span(constraint.json_global_root_heading,
                                                          "global_root_heading", type_context, 2);
                !finite) {
                return finite;
            }
        }
        constraint.resolved_smooth_root_2d = constraint.smooth_root_2d;
        if (constraint.has_json_global_root_heading) {
            constraint.heading_cos_sin = constraint.json_global_root_heading;
            constraint.has_heading = true;
        }
        constraint.resolved_skeleton_key = skeleton.key;
        constraint.resolved_joint_count = 0;
        constraint.resolved = true;
        return {};
    }

    if (frame_count == 0) {
        // Empty constraint (upstream crop_move can produce one): nothing to
        // derive; conditioning then writes nothing. fullbody/EE constraints
        // still append an (empty) heading write list upstream, so record the
        // heading as present with zero rows, and still validate/expand the
        // end-effector names (upstream expand_joint_names runs in the
        // constructor regardless of the frame count).
        constraint.has_heading = true;
        if (is_end_effector_type(constraint.type)) {
            std::expected<void, std::string> expanded = resolve_end_effector_indices(skeleton, constraint);
            if (!expanded) {
                return std::unexpected(expanded.error());
            }
        }
        constraint.resolved_skeleton_key = skeleton.key;
        constraint.resolved_joint_count = joint_count;
        constraint.resolved = true;
        return {};
    }
    if (!constraint.has_local_joints_rot || !constraint.has_root_positions) {
        return std::unexpected(std::string(constraint.type_name()) +
                               " constraint is missing local_joints_rot or root_positions");
    }
    if (constraint.json_joints == 0) {
        return std::unexpected(std::string(constraint.type_name()) + " constraint has an empty local_joints_rot block");
    }

    // ------------------------------------------------------------------
    // 0. Size validation of the caller-provided raw arrays.  These are
    //    public API fields, so a hand-built or truncated constraint_set must
    //    fail here instead of being read past its end below.
    // ------------------------------------------------------------------
    const std::optional<std::size_t> rotation_values_per_joint = checked_product(constraint.json_joints, kAxes);
    if (!rotation_values_per_joint) {
        return std::unexpected(std::string(constraint.type_name()) +
                               " constraint local_joints_rot layout overflows the supported size");
    }
    const std::optional<std::size_t> expected_rotation_values =
        checked_product(frame_count, *rotation_values_per_joint);
    if (!expected_rotation_values) {
        return std::unexpected(std::string(constraint.type_name()) +
                               " constraint local_joints_rot extent overflows the supported size");
    }
    if (auto valid = require_array_size("local_joints_rot", constraint.local_joints_rot.size(),
                                        *expected_rotation_values); !valid) {
        return valid;
    }
    const std::optional<std::size_t> expected_root_values = checked_product(frame_count, kAxes);
    if (!expected_root_values) {
        return std::unexpected(std::string(constraint.type_name()) +
                               " constraint root_positions extent overflows the supported size");
    }
    if (auto valid = require_array_size("root_positions", constraint.root_positions.size(),
                                        *expected_root_values); !valid) {
        return valid;
    }
    const std::optional<std::size_t> expected_smooth_root_values = checked_product(frame_count, 2);
    if (!expected_smooth_root_values) {
        return std::unexpected(std::string(constraint.type_name()) +
                               " constraint smooth_root_2d extent overflows the supported size");
    }
    if (constraint.has_smooth_root_2d) {
        if (auto valid = require_array_size("smooth_root_2d", constraint.smooth_root_2d.size(),
                                            *expected_smooth_root_values); !valid) {
            return valid;
        }
    }
    if (constraint.has_json_global_root_heading) {
        if (auto valid = require_array_size("global_root_heading",
                                            constraint.json_global_root_heading.size(),
                                            *expected_smooth_root_values); !valid) {
            return valid;
        }
    }

    // ------------------------------------------------------------------
    // 0b. Finiteness validation of every raw numeric payload before it enters
    //     FK / conditioning.  The JSON parser already checks these, but
    //     constraint_set is a public API type that callers can build directly;
    //     finite values that overflow float32 (e.g. a JSON literal 1e39) must
    //     produce a structured error instead of NaN observations.
    // ------------------------------------------------------------------
    const std::size_t json_joints = constraint.json_joints;
    if (auto finite = finite_check::validate_span(constraint.local_joints_rot, "local_joints_rot", type_context,
                                                  json_joints * kAxes, kAxes);
        !finite) {
        return finite;
    }
    if (auto finite =
            finite_check::validate_span(constraint.root_positions, "root_positions", type_context, kAxes);
        !finite) {
        return finite;
    }
    if (constraint.has_smooth_root_2d) {
        if (auto finite =
                finite_check::validate_span(constraint.smooth_root_2d, "smooth_root_2d", type_context, 2);
            !finite) {
            return finite;
        }
    }
    if (constraint.has_json_global_root_heading) {
        if (auto finite = finite_check::validate_span(constraint.json_global_root_heading,
                                                      "global_root_heading", type_context, 2);
            !finite) {
            return finite;
        }
    }

    // ------------------------------------------------------------------
    // 1. axis-angle -> rotation matrix (upstream axis_angle_to_matrix).
    // ------------------------------------------------------------------
    std::vector<float> local_rotations(frame_count * json_joints * kRotationElements);
    for (std::size_t joint_entry = 0; joint_entry < frame_count * json_joints; ++joint_entry) {
        const float* axis_angle = constraint.local_joints_rot.data() + joint_entry * kAxes;
        const mat3 rotation = axis_angle_to_matrix(vec3{axis_angle[0], axis_angle[1], axis_angle[2]});
        rotation.store_row_major(local_rotations.data() + joint_entry * kRotationElements);
    }
    // Finite axis-angle values can still overflow the norm/square in float32
    // (e.g. 1e30) and turn into a NaN rotation matrix: reject before FK.
    if (auto finite = finite_check::validate_span(local_rotations, "local_joints_rot", type_context,
                                                  json_joints * kRotationElements, kRotationElements,
                                                  "axis-angle conversion overflowed float32");
        !finite) {
        return finite;
    }

    // ------------------------------------------------------------------
    // 2. SOMA 30<->77 conversion when the JSON joint count differs from the
    //    session skeleton (upstream _convert_constraint_local_rots_to_skeleton;
    //    it operates on matrices, after the axis-angle conversion).
    // ------------------------------------------------------------------
    std::size_t effective_joints = json_joints;
    if (json_joints != joint_count) {
        if (json_joints == static_cast<std::size_t>(soma77_joint_count) && joint_count == static_cast<std::size_t>(soma30_joint_count) &&
            skeleton.is_soma30()) {
            std::vector<float> converted(frame_count * static_cast<std::size_t>(soma30_joint_count) *
                                         kRotationElements);
            soma77_to_soma30_rots_frames(local_rotations, frame_count, converted);
            local_rotations = std::move(converted);
            effective_joints = static_cast<std::size_t>(soma30_joint_count);
        } else if (json_joints == static_cast<std::size_t>(soma30_joint_count) &&
                   joint_count == static_cast<std::size_t>(soma77_joint_count) && skeleton.is_soma77()) {
            std::vector<float> converted(frame_count * static_cast<std::size_t>(soma77_joint_count) *
                                         kRotationElements);
            soma30_to_soma77_rots_frames(local_rotations, frame_count, converted);
            local_rotations = std::move(converted);
            effective_joints = static_cast<std::size_t>(soma77_joint_count);
        } else {
            // Byte-identical upstream ValueError message (note the U+2194
            // arrow: "30<->77" in the spec rendering is the literal two-way
            // arrow in the Python source).
            return std::unexpected("Constraint joint count (" + std::to_string(json_joints) +
                                   ") does not match skeleton joint count (" + std::to_string(joint_count) +
                                   "). Only SOMA 30\u219477 conversion is supported.");
        }
    }
    if (effective_joints != joint_count) {
        return std::unexpected("internal error: SOMA conversion produced " + std::to_string(effective_joints) +
                               " joints for a " + std::to_string(joint_count) + "-joint skeleton");
    }
    if (auto finite = finite_check::validate_span(local_rotations, "local_joints_rot", type_context,
                                                  joint_count * kRotationElements, kRotationElements,
                                                  "rotation conversion produced a non-finite value");
        !finite) {
        return finite;
    }

    // ------------------------------------------------------------------
    // 3. Forward kinematics (upstream SkeletonBase.fk with
    //    root_positions_is_global=True, the default used by from_dict).
    // ------------------------------------------------------------------
    fk_output kinematics;
    try {
        kinematics = forward_kinematics(skeleton, local_rotations, constraint.root_positions);
    } catch (const std::invalid_argument& error) {
        return std::unexpected(std::string("forward kinematics failed: ") + error.what());
    }
    // Never propagate a non-finite FK result into resolved state/observed:
    // a finite root position near FLT_MAX can overflow during FK addition.
    if (auto finite = finite_check::validate_span(kinematics.posed_joints, "global_joints_positions",
                                                  type_context, joint_count * kAxes, kAxes,
                                                  "forward kinematics produced a non-finite value");
        !finite) {
        return finite;
    }
    if (auto finite = finite_check::validate_span(kinematics.global_joint_rots, "global_joints_rots",
                                                  type_context, joint_count * kRotationElements,
                                                  kRotationElements,
                                                  "forward kinematics produced a non-finite value");
        !finite) {
        return finite;
    }
    constraint.global_joints_rots = std::move(kinematics.global_joint_rots);
    constraint.global_joints_positions = std::move(kinematics.posed_joints);

    const std::size_t root_index = static_cast<std::size_t>(skeleton.root_idx);

    // ------------------------------------------------------------------
    // 4. Smooth root: JSON value when given (quirk applied), otherwise the
    //    real FK root (x, z) (upstream constructor fallback).
    // ------------------------------------------------------------------
    if (constraint.has_smooth_root_2d) {
        constraint.resolved_smooth_root_2d = constraint.smooth_root_2d;
    } else {
        constraint.resolved_smooth_root_2d.resize(frame_count * 2);
        for (std::size_t frame = 0; frame < frame_count; ++frame) {
            const float* root_position =
                constraint.global_joints_positions.data() + (frame * joint_count + root_index) * kAxes;
            constraint.resolved_smooth_root_2d[frame * 2 + 0] = root_position[0];
            constraint.resolved_smooth_root_2d[frame * 2 + 1] = root_position[2];
        }
    }

    // ------------------------------------------------------------------
    // 5. root_y_pos = FK root y.
    // ------------------------------------------------------------------
    constraint.root_y_pos.resize(frame_count);
    for (std::size_t frame = 0; frame < frame_count; ++frame) {
        constraint.root_y_pos[frame] =
            constraint.global_joints_positions[(frame * joint_count + root_index) * kAxes + 1];
    }

    // ------------------------------------------------------------------
    // 6. global_root_heading = (cos, sin)(hip heading of the FK pose).
    // ------------------------------------------------------------------
    constraint.heading_cos_sin = compute_global_root_headings(skeleton, constraint.global_joints_positions);
    constraint.has_heading = true;
    if (auto finite =
            finite_check::validate_span(constraint.resolved_smooth_root_2d, "resolved_smooth_root_2d",
                                        type_context, 2);
        !finite) {
        return finite;
    }
    if (auto finite = finite_check::validate_span(constraint.root_y_pos, "root_y_pos", type_context, 1); !finite) {
        return finite;
    }
    if (auto finite = finite_check::validate_span(constraint.heading_cos_sin, "heading_cos_sin", type_context, 2,
                                                  0, "heading computation produced a non-finite value");
        !finite) {
        return finite;
    }

    // ------------------------------------------------------------------
    // 7. End-effector expansion (upstream expand_joint_names + bone_index
    //    lookup). Subclasses use their class-level joint_names and ignore a
    //    JSON joint_names field; the base type uses the JSON value.
    // ------------------------------------------------------------------
    if (is_end_effector_type(constraint.type)) {
        std::expected<void, std::string> expanded = resolve_end_effector_indices(skeleton, constraint);
        if (!expanded) {
            return std::unexpected(expanded.error());
        }
    }

    constraint.resolved_skeleton_key = skeleton.key;
    constraint.resolved_joint_count = joint_count;
    constraint.resolved = true;
    return {};
}

std::expected<void, std::string> resolve_constraints(const skeleton_data& skeleton,
                                                     std::span<constraint_set> constraints) {
    // Resolve into a scratch copy first so a failure on a later constraint
    // leaves the caller's span untouched (all-or-nothing rollback).
    std::vector<constraint_set> scratch(constraints.begin(), constraints.end());
    for (std::size_t index = 0; index < scratch.size(); ++index) {
        std::expected<void, std::string> resolved = resolve_constraint(skeleton, scratch[index]);
        if (!resolved) {
            return std::unexpected("constraint[" + std::to_string(index) + "]: " + resolved.error());
        }
    }
    for (std::size_t index = 0; index < scratch.size(); ++index) {
        constraints[index] = std::move(scratch[index]);
    }
    return {};
}

std::expected<std::vector<constraint_set>, std::string> load_constraints_lst(const skeleton_data& skeleton,
                                                                             std::string_view json_text) {
    std::expected<std::vector<constraint_set>, std::string> parsed = parse_constraints_json(json_text);
    if (!parsed) {
        return std::unexpected(parsed.error());
    }
    std::expected<void, std::string> resolved = resolve_constraints(skeleton, *parsed);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }
    return parsed;
}

std::expected<constraint_set, std::string> crop_move(const skeleton_data& skeleton,
                                                     const constraint_set& constraint,
                                                     std::int64_t start,
                                                     std::int64_t end) {
    if (!is_valid_constraint_type(constraint.type)) {
        return std::unexpected("crop_move: constraint type value is out of range");
    }
    if (!constraint.resolved) {
        return std::unexpected("crop_move: constraint must be resolved first");
    }
    const std::size_t frame_count = constraint.frames();

    // Upstream binds a constraint set to its skeleton (crop_move is a class
    // method), so a cross-skeleton call cannot occur there.  Enforce the same
    // invariant here and validate the derived array extents: the fields are
    // public, so a truncated or hand-built constraint set must produce an
    // error instead of an out-of-bounds read in the copy loops below.
    if (constraint.resolved_skeleton_key != skeleton.key) {
        return std::unexpected("crop_move: constraint was resolved against skeleton '" +
                               std::string(constraint.resolved_skeleton_key) +
                               "', cannot crop it for skeleton '" + std::string(skeleton.key) + "'");
    }
    const std::optional<std::size_t> expected_smooth_root_values = checked_product(frame_count, 2);
    if (!expected_smooth_root_values) {
        return std::unexpected("crop_move: constraint extent overflows the supported size");
    }
    if (auto valid = require_array_size("resolved_smooth_root_2d",
                                        constraint.resolved_smooth_root_2d.size(),
                                        *expected_smooth_root_values); !valid) {
        return std::unexpected("crop_move: " + valid.error());
    }
    if (constraint.type == constraint_type::root2d &&
        constraint.has_heading) {
        if (auto valid = require_array_size("heading_cos_sin", constraint.heading_cos_sin.size(),
                                            *expected_smooth_root_values); !valid) {
            return std::unexpected("crop_move: " + valid.error());
        }
    }
    // Defensive: a manually assembled resolved constraint must not propagate
    // non-finite targets into the cropped set (which later conditions writes).
    if (auto finite = finite_check::validate_span(constraint.resolved_smooth_root_2d,
                                                  "resolved_smooth_root_2d", "crop_move: ", 2);
        !finite) {
        return std::unexpected(finite.error());
    }
    if (constraint.type == constraint_type::root2d && constraint.has_heading) {
        if (auto finite = finite_check::validate_span(constraint.heading_cos_sin, "heading_cos_sin",
                                                      "crop_move: ", 2);
            !finite) {
            return std::unexpected(finite.error());
        }
    }
    std::size_t joint_count = 0;
    if (constraint.type != constraint_type::root2d) {
        joint_count = constraint.resolved_joint_count;
        if (joint_count == 0 || joint_count != skeleton.joints()) {
            return std::unexpected("crop_move: constraint FK arrays cover " +
                                   std::to_string(constraint.resolved_joint_count) +
                                   " joints but skeleton '" + std::string(skeleton.key) + "' has " +
                                   std::to_string(skeleton.joints()) + " joints");
        }
        const std::optional<std::size_t> position_values_per_frame = checked_product(joint_count, kAxes);
        const std::optional<std::size_t> rotation_values_per_frame =
            checked_product(joint_count, kRotationElements);
        if (!position_values_per_frame || !rotation_values_per_frame) {
            return std::unexpected("crop_move: constraint extent overflows the supported size");
        }
        const std::optional<std::size_t> expected_position_values =
            checked_product(frame_count, *position_values_per_frame);
        const std::optional<std::size_t> expected_rotation_values =
            checked_product(frame_count, *rotation_values_per_frame);
        if (!expected_position_values || !expected_rotation_values) {
            return std::unexpected("crop_move: constraint extent overflows the supported size");
        }
        if (auto valid = require_array_size("global_joints_positions",
                                            constraint.global_joints_positions.size(),
                                            *expected_position_values); !valid) {
            return std::unexpected("crop_move: " + valid.error());
        }
        if (auto valid = require_array_size("global_joints_rots",
                                            constraint.global_joints_rots.size(),
                                            *expected_rotation_values); !valid) {
            return std::unexpected("crop_move: " + valid.error());
        }
        if (auto valid = require_array_size("root_y_pos", constraint.root_y_pos.size(),
                                            frame_count); !valid) {
            return std::unexpected("crop_move: " + valid.error());
        }
        if (auto finite = finite_check::validate_span(constraint.global_joints_positions,
                                                      "global_joints_positions", "crop_move: ",
                                                      joint_count * kAxes, kAxes);
            !finite) {
            return std::unexpected(finite.error());
        }
        if (auto finite = finite_check::validate_span(constraint.global_joints_rots, "global_joints_rots",
                                                      "crop_move: ", joint_count * kRotationElements,
                                                      kRotationElements);
            !finite) {
            return std::unexpected(finite.error());
        }
        if (auto finite = finite_check::validate_span(constraint.root_y_pos, "root_y_pos", "crop_move: ", 1);
            !finite) {
            return std::unexpected(finite.error());
        }
    }

    // Upstream masked selection: mask = (frame_indices >= start) & (< end).
    std::vector<std::size_t> selected;
    selected.reserve(frame_count);
    for (std::size_t frame = 0; frame < frame_count; ++frame) {
        const std::int64_t index = constraint.frame_indices[frame];
        if (index >= start && index < end) {
            selected.push_back(frame);
        }
    }

    constraint_set out;
    out.type = constraint.type;
    out.json_joints = constraint.json_joints;
    out.joint_names = constraint.joint_names;
    out.frame_indices.reserve(selected.size());
    for (const std::size_t frame : selected) {
        out.frame_indices.push_back(constraint.frame_indices[frame] - start);
    }

    auto select_2 = [&](const std::vector<float>& values) {
        std::vector<float> result(selected.size() * 2, 0.0F);
        for (std::size_t row = 0; row < selected.size(); ++row) {
            result[row * 2 + 0] = values[selected[row] * 2 + 0];
            result[row * 2 + 1] = values[selected[row] * 2 + 1];
        }
        return result;
    };
    auto select_1 = [&](const std::vector<float>& values) {
        std::vector<float> result(selected.size(), 0.0F);
        for (std::size_t row = 0; row < selected.size(); ++row) {
            result[row] = values[selected[row]];
        }
        return result;
    };

    if (constraint.type == constraint_type::root2d) {
        out.has_smooth_root_2d = constraint.has_smooth_root_2d;
        out.smooth_root_2d = select_2(constraint.resolved_smooth_root_2d);
        out.resolved_smooth_root_2d = out.smooth_root_2d;
        out.has_heading = constraint.has_heading;
        if (constraint.has_heading) {
            out.heading_cos_sin = select_2(constraint.heading_cos_sin);
        }
        out.resolved_skeleton_key = skeleton.key;
        out.resolved_joint_count = 0;
        out.resolved = true;
        return out;
    }

    // fullbody / end-effector: crop the full FK arrays and rebuild the
    // constructor-derived fields exactly like upstream crop_move (which calls
    // the constraint constructor again on the cropped arrays).  joint_count was
    // validated above against the resolved skeleton.
    out.global_joints_positions.resize(selected.size() * joint_count * kAxes);
    out.global_joints_rots.resize(selected.size() * joint_count * kRotationElements);
    for (std::size_t row = 0; row < selected.size(); ++row) {
        const std::size_t source = selected[row] * joint_count;
        std::copy_n(constraint.global_joints_positions.begin() + static_cast<std::ptrdiff_t>(source * kAxes),
                    static_cast<std::ptrdiff_t>(joint_count * kAxes),
                    out.global_joints_positions.begin() + static_cast<std::ptrdiff_t>(row * joint_count * kAxes));
        std::copy_n(constraint.global_joints_rots.begin() + static_cast<std::ptrdiff_t>(source * kRotationElements),
                    static_cast<std::ptrdiff_t>(joint_count * kRotationElements),
                    out.global_joints_rots.begin() +
                        static_cast<std::ptrdiff_t>(row * joint_count * kRotationElements));
    }
    out.has_smooth_root_2d = true;
    out.smooth_root_2d = select_2(constraint.resolved_smooth_root_2d);
    out.resolved_smooth_root_2d = out.smooth_root_2d;
    out.root_y_pos = select_1(constraint.root_y_pos);
    out.heading_cos_sin = compute_global_root_headings(skeleton, out.global_joints_positions);
    out.has_heading = true;
    out.pos_indices = constraint.pos_indices;
    out.rot_indices = constraint.rot_indices;
    // Preserve the raw JSON input payload across crop_move so the canonical
    // deterministic-priority digest (constraint_priority.cpp) remains
    // identical to the vendored Python crop payload.  resolve_constraint has
    // already validated these arrays for resolved constraints built from raw
    // input; re-check the extents defensively for hand-built public structs.
    if (constraint.has_local_joints_rot) {
        const std::optional<std::size_t> per_frame = checked_product(constraint.json_joints, kAxes);
        const std::optional<std::size_t> expected_rows = checked_product(frame_count, per_frame.value_or(0));
        if (per_frame && expected_rows && constraint.local_joints_rot.size() == *expected_rows) {
            out.local_joints_rot.resize(selected.size() * *per_frame);
            for (std::size_t row = 0; row < selected.size(); ++row) {
                const std::size_t source = selected[row] * *per_frame;
                std::copy_n(constraint.local_joints_rot.begin() + static_cast<std::ptrdiff_t>(source),
                            static_cast<std::ptrdiff_t>(*per_frame),
                            out.local_joints_rot.begin() + static_cast<std::ptrdiff_t>(row * *per_frame));
            }
            out.has_local_joints_rot = true;
        }
    }
    if (constraint.has_root_positions) {
        const std::optional<std::size_t> expected_rows = checked_product(frame_count, kAxes);
        if (expected_rows && constraint.root_positions.size() == *expected_rows) {
            out.root_positions.resize(selected.size() * kAxes);
            for (std::size_t row = 0; row < selected.size(); ++row) {
                const std::size_t source = selected[row] * kAxes;
                std::copy_n(constraint.root_positions.begin() + static_cast<std::ptrdiff_t>(source),
                            static_cast<std::ptrdiff_t>(kAxes),
                            out.root_positions.begin() + static_cast<std::ptrdiff_t>(row * kAxes));
            }
            out.has_root_positions = true;
        }
    }
    out.resolved_skeleton_key = skeleton.key;
    out.resolved_joint_count = joint_count;
    out.resolved = true;
    return out;
}

} // namespace kimodo::detail