// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Conditioning implementation. See conditioning.hpp for the contract and
// docs/CONSTRAINT_INPUT_SPEC.md section 7 for the verified upstream semantics.

#include "conditioning.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <limits>
#include <map>
#include <set>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "constraint_priority.hpp"
#include "constraints_json.hpp"
#include "finite_check.hpp"
#include "math3d.hpp"
#include "skeleton_data.hpp"

namespace kimodo::detail {

namespace {

constexpr std::size_t kAxes = 3;
constexpr std::size_t kRotationElements = 9;
constexpr std::size_t kMaxWriteWidth = 9;

// Overflow-checked product for the public-API allocation bounds below: a
// wrapped size_t product would resize the buffers too small and the following
// writes would run past their end.
[[nodiscard]] std::optional<std::size_t> checked_multiply(std::size_t left, std::size_t right) noexcept {
    if (left == 0 || right == 0) {
        return 0;
    }
    if (left > std::numeric_limits<std::size_t>::max() / right) {
        return std::nullopt;
    }
    return left * right;
}

// One pending write, in "data_dict index_dict" terms: a target key (frame or
// (frame, joint)) and the value row. Rows are appended in upstream
// concatenation order (constraint list order, then each constraint's own
// update order), so the vector index is the concatenation ordinal.
struct write_row {
    std::int64_t frame = 0;
    std::int64_t joint = 0; // always 0 for per-frame features
    std::size_t constraint_index = 0;
    std::array<float, kMaxWriteWidth> value{};
    std::uint8_t width = 0;
};

struct write_list {
    std::vector<write_row> rows;
};

void append_frame_rows(write_list& list, std::span<const std::int64_t> frames, std::span<const float> values,
                       std::size_t width, std::size_t constraint_index) {
    list.rows.reserve(list.rows.size() + frames.size());
    for (std::size_t row = 0; row < frames.size(); ++row) {
        write_row entry;
        entry.frame = frames[row];
        entry.joint = 0;
        entry.constraint_index = constraint_index;
        entry.width = static_cast<std::uint8_t>(width);
        for (std::size_t component = 0; component < width; ++component) {
            entry.value[component] = values[row * width + component];
        }
        list.rows.push_back(entry);
    }
}

void append_joint_rows(write_list& list, std::span<const std::int64_t> frames,
                       std::span<const std::int64_t> joints, std::span<const float> values, std::size_t width,
                       std::size_t constraint_index) {
    list.rows.reserve(list.rows.size() + frames.size() * joints.size());
    for (std::size_t frame_index = 0; frame_index < frames.size(); ++frame_index) {
        for (std::size_t joint_index = 0; joint_index < joints.size(); ++joint_index) {
            write_row entry;
            entry.frame = frames[frame_index];
            entry.joint = joints[joint_index];
            entry.constraint_index = constraint_index;
            entry.width = static_cast<std::uint8_t>(width);
            const std::size_t source = (frame_index * joints.size() + joint_index) * width;
            for (std::size_t component = 0; component < width; ++component) {
                entry.value[component] = values[source + component];
            }
            list.rows.push_back(entry);
        }
    }
}

// Result of the upstream ConditionWriters.gather():
//   indices = cat(index_dict[fname]); data = cat(data_dict[fname])
//   unique, inverse = torch.unique(indices, dim=0, return_inverse=True)
//   first_idx.scatter_(0, inverse, arange(N))   -> LAST occurrence wins on CPU
// Output rows are in torch.unique order: ascending lexicographic key
// (frame ascending for per-frame features, (frame, joint) ascending for pairs).
struct gathered_rows {
    std::vector<std::int64_t> frames;
    std::vector<std::int64_t> joints;
    std::vector<std::size_t> source_constraints;
    std::vector<float> values;
    std::size_t width = 0;
    std::size_t count() const noexcept { return frames.size(); }
};

[[nodiscard]] std::optional<gathered_rows> gather(const write_list& list, std::size_t width) {
    if (list.rows.empty()) {
        return std::nullopt;
    }
    std::vector<std::size_t> order(list.rows.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    // Stable sort by key: for equal keys the concatenation order is kept, so
    // the last element of every equal-key run is the last concatenated
    // occurrence (the scatter winner).
    std::stable_sort(order.begin(), order.end(), [&list](std::size_t first, std::size_t second) {
        const write_row& a = list.rows[first];
        const write_row& b = list.rows[second];
        if (a.frame != b.frame) {
            return a.frame < b.frame;
        }
        return a.joint < b.joint;
    });

    gathered_rows result;
    result.width = width;
    for (std::size_t begin = 0; begin < order.size();) {
        std::size_t end = begin;
        const write_row& first_row = list.rows[order[begin]];
        while (end + 1 < order.size()) {
            const write_row& next_row = list.rows[order[end + 1]];
            if (next_row.frame != first_row.frame || next_row.joint != first_row.joint) {
                break;
            }
            ++end;
        }
        const write_row& winner = list.rows[order[end]];
        result.frames.push_back(winner.frame);
        result.joints.push_back(winner.joint);
        result.source_constraints.push_back(winner.constraint_index);
        result.values.insert(result.values.end(), winner.value.begin(),
                             winner.value.begin() + static_cast<std::ptrdiff_t>(width));
        begin = end + 1;
    }
    return result;
}

// ---------------------------------------------------------------------------
// Overlapping-target diagnostics.
//
// In upstream_last_wins mode the conditioning writer keeps the last JSON entry
// for duplicate feature cells (upstream gather semantics) while Python
// post-processing applies deterministic priority end-effector < root2d <
// fullbody, so every conflicting group is reported as a warning with the
// chosen winner, the participating constraints and how to enable the unified
// policy.
//
// In deterministic_priority mode rows are appended in the same total
// (rank, name, joint_names, digest) order as Python post-processing, so cleanly
// resolved overlaps agree by construction and are not warned.  Residual
// warnings are emitted only for genuine ambiguity/inconsistency:
//   * identical priority keys (a stable JSON-order tie; order-sensitive), and
//   * rotation target scope mismatches (upstream conditioning writes global
//     rotations only for end-effector chains, while Python post-processing
//     applies fullbody rotations to all joints and end-effector rotations to
//     their ancestor scope).
// ---------------------------------------------------------------------------
[[nodiscard]] bool row_values_differ(const write_row& left, const write_row& right) {
    const std::size_t width = std::min(left.width, right.width);
    for (std::size_t component = 0; component < width; ++component) {
        if (left.value[component] != right.value[component]) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::string constraint_label(const std::span<const constraint_set> constraints,
                                           std::size_t index) {
    std::string label = "constraint[" + std::to_string(index) + "]";
    if (index < constraints.size()) {
        label += " (" + std::string(constraint_type_name(constraints[index].type)) + ")";
    }
    return label;
}

[[nodiscard]] bool priority_keys_equal(const constraint_priority_key& left,
                                       const constraint_priority_key& right) noexcept {
    return !constraint_priority_key_less(left, right) && !constraint_priority_key_less(right, left);
}

[[nodiscard]] std::string format_joint_list(const std::vector<std::int64_t>& joints) {
    std::string text = "[";
    for (std::size_t position = 0; position < joints.size(); ++position) {
        if (position != 0) {
            text += ", ";
        }
        text += std::to_string(joints[position]);
    }
    text += "]";
    return text;
}

[[nodiscard]] std::string build_overlap_message(const constraint_warning& warning,
                                                const std::span<const constraint_set> constraints) {
    std::string message = "overlapping constraint targets: ";
    for (std::size_t position = 0; position < warning.constraint_indices.size(); ++position) {
        if (position != 0) {
            message += (position + 1 == warning.constraint_indices.size()) ? " and " : ", ";
        }
        message += constraint_label(constraints, warning.constraint_indices[position]);
    }
    message += " write conflicting " + warning.feature + " values (field '" + warning.field +
               "') at frame " + std::to_string(warning.frame);
    if (!warning.joints.empty()) {
        message += " (joints " + format_joint_list(warning.joints) + ")";
    }
    const std::string winner = constraint_label(constraints, warning.winning_constraint);
    if (warning.ambiguous) {
        message += "; the conflicting constraints have identical deterministic priority keys "
                   "(rank, name, joint_names and payload digest), so the winner " +
                   winner +
                   " is selected only by JSON list order (stable sort) in both C++ conditioning "
                   "and Python post-processing and remains order-sensitive; change one payload or "
                   "split the frames to remove the tie";
        return message;
    }
    message += "; C++ conditioning keeps the last JSON entry " + winner +
               ", while Python post-processing applies deterministic priority "
               "end-effector < root2d < fullbody (then name, joint_names and payload SHA-256 "
               "digest); the two paths may disagree for this constraints file; "
               "enable --constraint-conflict-policy priority "
               "(KIMODO_CONSTRAINT_CONFLICT_POLICY=priority or "
               "constraint_conflict_policy::deterministic_priority) to apply the same "
               "deterministic order in C++ conditioning";
    return message;
}

void collect_overlap_warnings(const write_list& list, std::string_view feature, std::string_view field,
                              bool joint_feature, std::span<const constraint_set> constraints,
                              constraint_conflict_policy policy,
                              const std::vector<constraint_priority_key>* priority_keys,
                              std::vector<constraint_warning>& warnings) {
    if (list.rows.size() < 2) {
        return;
    }
    std::vector<std::size_t> order(list.rows.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&list](std::size_t first, std::size_t second) {
        const write_row& a = list.rows[first];
        const write_row& b = list.rows[second];
        if (a.frame != b.frame) {
            return a.frame < b.frame;
        }
        return a.joint < b.joint;
    });

    std::map<std::pair<std::int64_t, std::size_t>, constraint_warning> groups;
    for (std::size_t begin = 0; begin < order.size();) {
        std::size_t end = begin;
        const write_row& first_row = list.rows[order[begin]];
        while (end + 1 < order.size()) {
            const write_row& next_row = list.rows[order[end + 1]];
            if (next_row.frame != first_row.frame || next_row.joint != first_row.joint) {
                break;
            }
            ++end;
        }
        if (end > begin) {
            const write_row& winner = list.rows[order[end]];
            std::vector<std::size_t> participants;
            for (std::size_t position = begin; position <= end; ++position) {
                const write_row& row = list.rows[order[position]];
                if (row_values_differ(row, winner)) {
                    participants.push_back(row.constraint_index);
                }
            }
            if (!participants.empty()) {
                participants.push_back(winner.constraint_index);
                std::sort(participants.begin(), participants.end());
                participants.erase(std::unique(participants.begin(), participants.end()), participants.end());
                bool ambiguous = false;
                if (policy == constraint_conflict_policy::deterministic_priority) {
                    // A conflict is only warned in unified mode when two
                    // conflicting constraints have an identical total-order
                    // key (the stable tie still depends on JSON order).
                    if (priority_keys != nullptr) {
                        for (std::size_t left = 0; left < participants.size() && !ambiguous; ++left) {
                            const std::size_t left_index = participants[left];
                            if (left_index >= priority_keys->size()) {
                                continue;
                            }
                            for (std::size_t right = left + 1; right < participants.size(); ++right) {
                                const std::size_t right_index = participants[right];
                                if (right_index < priority_keys->size() &&
                                    priority_keys_equal((*priority_keys)[left_index],
                                                        (*priority_keys)[right_index])) {
                                    ambiguous = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!ambiguous) {
                        begin = end + 1;
                        continue;
                    }
                }
                if (participants.size() >= 2) {
                    const auto key = std::make_pair(winner.frame, winner.constraint_index);
                    auto [entry, inserted] = groups.emplace(key, constraint_warning{});
                    constraint_warning& warning = entry->second;
                    if (inserted) {
                        warning.code = ambiguous ? "ambiguous_constraint_priority_tie"
                                                 : "overlapping_constraint_targets";
                        warning.feature = std::string(feature);
                        warning.field = std::string(field);
                        warning.frame = winner.frame;
                        warning.winning_constraint = winner.constraint_index;
                        warning.constraint_indices = participants;
                        warning.conflict_policy = constraint_conflict_policy_name(policy);
                        warning.ambiguous = ambiguous;
                        warning.consistent_with_postprocess = false;
                    } else {
                        if (ambiguous) {
                            warning.code = "ambiguous_constraint_priority_tie";
                            warning.ambiguous = true;
                        }
                        warning.constraint_indices.insert(warning.constraint_indices.end(),
                                                          participants.begin(), participants.end());
                        std::sort(warning.constraint_indices.begin(), warning.constraint_indices.end());
                        warning.constraint_indices.erase(
                            std::unique(warning.constraint_indices.begin(), warning.constraint_indices.end()),
                            warning.constraint_indices.end());
                    }
                    if (joint_feature) {
                        warning.joints.push_back(winner.joint);
                    }
                }
            }
        }
        begin = end + 1;
    }
    for (auto& [key, warning] : groups) {
        (void)key;
        if (joint_feature) {
            std::sort(warning.joints.begin(), warning.joints.end());
            warning.joints.erase(std::unique(warning.joints.begin(), warning.joints.end()), warning.joints.end());
        }
        warning.message = build_overlap_message(warning, constraints);
        warnings.push_back(std::move(warning));
    }
}

// ---------------------------------------------------------------------------
// Rotation write-scope consistency (deterministic_priority mode).
//
// Python post-processing target extraction writes local rotations for:
//   * fullbody constraints: every joint, and
//   * end-effector constraints: rot_indices + pos_indices plus all skeleton
//     ancestors of those joints (upstream MotionCorrection evaluates the limb
//     target with FK, so ancestors are needed).
// C++ conditioning follows upstream ConditionWriters: global_rot_data is only
// written for end-effector rot_indices; fullbody constraints never write
// rotations.  For every rotation cell the conditioning writes, compare the
// constraint selected by the deterministic order (C++ writer) with the
// constraint selected by Python's rotation scope and effective local rotation.
// A mismatch is a genuine residual inconsistency that the ordering policy
// cannot remove, so it is warned in unified mode.
// ---------------------------------------------------------------------------
[[nodiscard]] std::vector<std::uint8_t> python_rotation_scope_mask(const skeleton_data& skeleton,
                                                                  const constraint_set& constraint) {
    const std::size_t joints = skeleton.joints();
    std::vector<std::uint8_t> mask(joints, 0);
    if (constraint.type == constraint_type::fullbody) {
        std::fill(mask.begin(), mask.end(), 1);
        return mask;
    }
    if (!is_end_effector_type(constraint.type)) {
        return mask;
    }
    std::vector<std::int64_t> seeds;
    seeds.insert(seeds.end(), constraint.rot_indices.begin(), constraint.rot_indices.end());
    seeds.insert(seeds.end(), constraint.pos_indices.begin(), constraint.pos_indices.end());
    if (seeds.empty()) {
        seeds.push_back(skeleton.root_idx);
    }
    std::set<std::int64_t> scope;
    for (const std::int64_t seed : seeds) {
        std::int64_t current = seed;
        while (current >= 0 && static_cast<std::size_t>(current) < joints &&
               scope.find(current) == scope.end()) {
            scope.insert(current);
            current = skeleton.parents[static_cast<std::size_t>(current)];
        }
    }
    for (const std::int64_t joint : scope) {
        if (joint >= 0 && static_cast<std::size_t>(joint) < joints) {
            mask[static_cast<std::size_t>(joint)] = 1;
        }
    }
    return mask;
}

[[nodiscard]] std::optional<std::size_t> last_frame_row(const constraint_set& constraint,
                                                         std::int64_t frame) {
    for (std::size_t row = constraint.frame_indices.size(); row > 0; --row) {
        if (constraint.frame_indices[row - 1] == frame) {
            return row - 1;
        }
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<std::array<float, 9>>
local_rotation_at(const skeleton_data& skeleton, const constraint_set& constraint, std::int64_t frame,
                  std::int64_t joint) {
    const std::size_t joints = skeleton.joints();
    if (joint < 0 || static_cast<std::size_t>(joint) >= joints || constraint.global_joints_rots.empty()) {
        return std::nullopt;
    }
    const std::optional<std::size_t> row = last_frame_row(constraint, frame);
    if (!row.has_value()) {
        return std::nullopt;
    }
    const std::size_t row_offset = *row * joints * kRotationElements;
    const std::size_t joint_offset = row_offset + static_cast<std::size_t>(joint) * kRotationElements;
    if (joint_offset + kRotationElements > constraint.global_joints_rots.size()) {
        return std::nullopt;
    }
    const mat3 global = mat3::from_row_major(constraint.global_joints_rots.data() + joint_offset);
    const int parent = skeleton.parents[static_cast<std::size_t>(joint)];
    mat3 parent_rotation = mat3::identity();
    if (parent >= 0 && static_cast<std::size_t>(parent) < joints) {
        const std::size_t parent_offset =
            row_offset + static_cast<std::size_t>(parent) * kRotationElements;
        if (parent_offset + kRotationElements > constraint.global_joints_rots.size()) {
            return std::nullopt;
        }
        parent_rotation = mat3::from_row_major(constraint.global_joints_rots.data() + parent_offset);
    }
    std::array<float, 9> local{};
    mat3_mul(transpose(parent_rotation), global).store_row_major(local.data());
    return local;
}

// Global rotation of `joint` at `frame` from a constraint's resolved FK state.
[[nodiscard]] std::optional<std::array<float, 9>>
global_rotation_at(const skeleton_data& skeleton, const constraint_set& constraint, std::int64_t frame,
                   std::int64_t joint) {
    const std::size_t joints = skeleton.joints();
    if (joint < 0 || static_cast<std::size_t>(joint) >= joints) {
        return std::nullopt;
    }
    const std::optional<std::size_t> row = last_frame_row(constraint, frame);
    if (!row.has_value()) {
        return std::nullopt;
    }
    const std::size_t offset =
        (*row * joints + static_cast<std::size_t>(joint)) * kRotationElements;
    if (offset + kRotationElements > constraint.global_joints_rots.size()) {
        return std::nullopt;
    }
    std::array<float, 9> value{};
    for (std::size_t component = 0; component < kRotationElements; ++component) {
        value[component] = constraint.global_joints_rots[offset + component];
    }
    return value;
}

// deterministic_priority mode: make the rotation targets actually conditioned
// by C++ match the winning targets of Python post-processing.
//
// Upstream conditioning writes global_rot_data only for end-effector
// rot_indices (the mask cells are kept exactly as upstream).  Python target
// extraction additionally writes fullbody rotations (all joints) and
// end-effector rotations over the limb ancestor scope.  For every rotation
// cell the conditioning exposes, select the same winner as Python's
// deterministic order over those scopes; when that winner is a constraint
// which upstream conditioning does not write for this cell (for example a
// fullbody constraint beating an end-effector constraint, or an end-effector
// ancestor-scope winner), use the winner's resolved global rotation for the
// cell.  Cells where the winner is the original writer keep their exact
// upstream value, so single-constraint and non-conflicting overlaps remain
// bit-identical to upstream conditioning.
[[nodiscard]] write_list
effective_rotation_writes(const skeleton_data& skeleton, std::span<const constraint_set> constraints,
                          const write_list& upstream_writes,
                          const std::vector<std::size_t>& processing_order) {
    if (upstream_writes.rows.empty()) {
        return {};
    }
    std::map<std::pair<std::int64_t, std::int64_t>, std::size_t> cells;
    for (std::size_t index = 0; index < upstream_writes.rows.size(); ++index) {
        const write_row& row = upstream_writes.rows[index];
        cells[{row.frame, row.joint}] = index; // last append = deterministic EE winner
    }
    std::vector<std::vector<std::uint8_t>> scopes;
    scopes.reserve(constraints.size());
    for (const constraint_set& constraint : constraints) {
        scopes.push_back(python_rotation_scope_mask(skeleton, constraint));
    }
    write_list effective;
    effective.rows.reserve(cells.size());
    for (const auto& [cell, row_index] : cells) {
        const std::int64_t frame = cell.first;
        const std::int64_t joint = cell.second;
        write_row row = upstream_writes.rows[row_index];
        std::int64_t python_winner = -1;
        for (auto iterator = processing_order.rbegin(); iterator != processing_order.rend(); ++iterator) {
            const std::size_t candidate = *iterator;
            if (candidate >= constraints.size()) {
                continue;
            }
            const std::vector<std::uint8_t>& scope = scopes[candidate];
            if (joint < 0 || static_cast<std::size_t>(joint) >= scope.size() ||
                scope[static_cast<std::size_t>(joint)] == 0) {
                continue;
            }
            if (last_frame_row(constraints[candidate], frame).has_value()) {
                python_winner = static_cast<std::int64_t>(candidate);
                break;
            }
        }
        if (python_winner >= 0 && static_cast<std::size_t>(python_winner) != row.constraint_index &&
            static_cast<std::size_t>(python_winner) < constraints.size()) {
            const std::optional<std::array<float, 9>> winner_rotation =
                global_rotation_at(skeleton, constraints[static_cast<std::size_t>(python_winner)], frame,
                                   joint);
            if (winner_rotation.has_value()) {
                row.constraint_index = static_cast<std::size_t>(python_winner);
                row.width = static_cast<std::uint8_t>(kRotationElements);
                for (std::size_t component = 0; component < kRotationElements; ++component) {
                    row.value[component] = (*winner_rotation)[component];
                }
            }
        }
        effective.rows.push_back(row);
    }
    return effective;
}

// deterministic_priority mode: align conditioned position targets with the
// Python target pose when the winning smooth root comes from a different
// constraint than the winning position writer (the root2d + end-effector
// case).  Python post-processing places the writer's root-relative pose at the
// merged hip/smooth-root target: world = (G_writer - R_writer) + H_target.
// Upstream conditioning instead stores G_writer - observed_smooth_root, which
// decodes to G_writer.  For rows whose position writer is also the smooth-root
// winner (all single-constraint and fullbody-winner cases) the upstream value
// is kept bit-identically; for rows where a root2d (or higher-priority) smooth
// root won, the row is rewritten to the Python world target so the existing
// local-reference subtraction produces the same root-relative local positions
// and the decoded world position matches Python post-processing.  The mask is
// unchanged.
void align_python_position_targets(const skeleton_data& skeleton, std::span<const constraint_set> constraints,
                                   const std::vector<std::size_t>& processing_order,
                                   write_list& position_writes) {
    if (position_writes.rows.empty()) {
        return;
    }
    const std::size_t joints = skeleton.joints();
    const std::size_t root = static_cast<std::size_t>(skeleton.root_idx);
    std::map<std::int64_t, std::size_t> smooth_winners;
    std::map<std::int64_t, std::size_t> root_y_winners;
    for (const std::size_t index : processing_order) {
        if (index >= constraints.size()) {
            continue;
        }
        const constraint_set& constraint = constraints[index];
        for (const std::int64_t frame : constraint.frame_indices) {
            smooth_winners[frame] = index;
            if (constraint.type != constraint_type::root2d) {
                root_y_winners[frame] = index;
            }
        }
    }
    for (write_row& row : position_writes.rows) {
        const std::size_t writer = row.constraint_index;
        if (writer >= constraints.size()) {
            continue;
        }
        const auto smooth_entry = smooth_winners.find(row.frame);
        if (smooth_entry == smooth_winners.end() || smooth_entry->second == writer ||
            smooth_entry->second >= constraints.size()) {
            continue;
        }
        const constraint_set& writer_constraint = constraints[writer];
        const constraint_set& smooth_constraint = constraints[smooth_entry->second];
        const std::optional<std::size_t> writer_row = last_frame_row(writer_constraint, row.frame);
        const std::optional<std::size_t> smooth_row = last_frame_row(smooth_constraint, row.frame);
        if (!writer_row.has_value() || !smooth_row.has_value() ||
            writer_constraint.global_joints_positions.size() < joints * 3) {
            continue;
        }
        const std::size_t root_offset = (*writer_row * joints + root) * 3;
        if (root_offset + 3 > writer_constraint.global_joints_positions.size()) {
            continue;
        }
        const float root_x = writer_constraint.global_joints_positions[root_offset + 0];
        const float root_y = writer_constraint.global_joints_positions[root_offset + 1];
        const float root_z = writer_constraint.global_joints_positions[root_offset + 2];
        // Python hip x/z: root2d writes smooth root x/z; fullbody writes root
        // positions; end-effector without Hips writes smooth root x/z, with
        // Hips writes root positions.  The smooth-root winner is the same
        // constraint that writes hip x/z (all constraint types write both).
        float target_x = smooth_constraint.resolved_smooth_root_2d[*smooth_row * 2 + 0];
        float target_z = smooth_constraint.resolved_smooth_root_2d[*smooth_row * 2 + 1];
        bool hip_uses_root_positions = false;
        if (smooth_constraint.type == constraint_type::fullbody) {
            hip_uses_root_positions = true;
        } else if (is_end_effector_type(smooth_constraint.type)) {
            const std::optional<std::vector<std::string>> names =
                canonical_constraint_joint_names(smooth_constraint);
            if (names.has_value()) {
                hip_uses_root_positions =
                    std::find(names->begin(), names->end(), std::string("Hips")) != names->end();
            }
        }
        if (hip_uses_root_positions && smooth_constraint.global_joints_positions.size() >= joints * 3) {
            const std::size_t smooth_root_offset = (*smooth_row * joints + root) * 3;
            if (smooth_root_offset + 3 <= smooth_constraint.global_joints_positions.size()) {
                target_x = smooth_constraint.global_joints_positions[smooth_root_offset + 0];
                target_z = smooth_constraint.global_joints_positions[smooth_root_offset + 2];
            }
        }
        float target_y = root_y;
        const auto root_y_entry = root_y_winners.find(row.frame);
        if (root_y_entry != root_y_winners.end() && root_y_entry->second < constraints.size()) {
            const constraint_set& root_y_constraint = constraints[root_y_entry->second];
            if (const std::optional<std::size_t> root_y_row = last_frame_row(root_y_constraint, row.frame);
                root_y_row.has_value() && *root_y_row < root_y_constraint.root_y_pos.size()) {
                target_y = root_y_constraint.root_y_pos[*root_y_row];
            }
        }
        // Only rewrite when the Python hip target actually differs from the
        // writer's own root; identical roots keep the upstream value exactly.
        if (target_x == root_x && target_z == root_z && target_y == root_y) {
            continue;
        }
        row.value[0] = row.value[0] - root_x + target_x;
        row.value[1] = row.value[1] - root_y + target_y;
        row.value[2] = row.value[2] - root_z + target_z;
    }
}

void collect_rotation_scope_warnings(const skeleton_data& skeleton,
                                     std::span<const constraint_set> constraints,
                                     const write_list& rotation_writes,
                                     const std::vector<std::size_t>& processing_order,
                                     constraint_conflict_policy policy,
                                     std::vector<constraint_warning>& warnings) {
    if (rotation_writes.rows.empty()) {
        return;
    }
    // Last row per (frame, joint) in append order is the conditioning winner.
    std::map<std::pair<std::int64_t, std::int64_t>, std::size_t> conditioning_winners;
    for (std::size_t index = 0; index < rotation_writes.rows.size(); ++index) {
        const write_row& row = rotation_writes.rows[index];
        conditioning_winners[{row.frame, row.joint}] = index;
    }
    std::vector<std::vector<std::uint8_t>> scopes;
    scopes.reserve(constraints.size());
    for (const constraint_set& constraint : constraints) {
        scopes.push_back(python_rotation_scope_mask(skeleton, constraint));
    }
    std::map<std::tuple<std::int64_t, std::int64_t, std::int64_t>, constraint_warning> groups;
    for (const auto& [cell, row_index] : conditioning_winners) {
        const write_row& row = rotation_writes.rows[row_index];
        const std::int64_t frame = cell.first;
        const std::int64_t joint = cell.second;
        if (joint < 0 || static_cast<std::size_t>(joint) >= skeleton.joints()) {
            continue;
        }
        const std::size_t conditioning_winner = row.constraint_index;
        std::int64_t postprocess_winner = -1;
        for (auto iterator = processing_order.rbegin(); iterator != processing_order.rend(); ++iterator) {
            const std::size_t candidate = *iterator;
            if (candidate >= constraints.size()) {
                continue;
            }
            const std::vector<std::uint8_t>& scope = scopes[candidate];
            if (joint >= static_cast<std::int64_t>(scope.size()) ||
                scope[static_cast<std::size_t>(joint)] == 0) {
                continue;
            }
            if (last_frame_row(constraints[candidate], frame).has_value()) {
                postprocess_winner = static_cast<std::int64_t>(candidate);
                break;
            }
        }
        if (postprocess_winner < 0 || static_cast<std::size_t>(postprocess_winner) == conditioning_winner) {
            continue;
        }
        if (conditioning_winner >= constraints.size()) {
            continue;
        }
        const std::optional<std::array<float, 9>> conditioning_local =
            local_rotation_at(skeleton, constraints[conditioning_winner], frame, joint);
        const std::optional<std::array<float, 9>> postprocess_local =
            local_rotation_at(skeleton, constraints[static_cast<std::size_t>(postprocess_winner)], frame, joint);
        if (!conditioning_local.has_value() || !postprocess_local.has_value() ||
            *conditioning_local == *postprocess_local) {
            continue;
        }
        const auto key = std::make_tuple(frame, static_cast<std::int64_t>(conditioning_winner),
                                         postprocess_winner);
        auto [entry, inserted] = groups.emplace(key, constraint_warning{});
        constraint_warning& warning = entry->second;
        if (inserted) {
            warning.code = "rotation_target_scope_mismatch";
            warning.feature = "global_rot_data";
            warning.field = "global_joints_rots";
            warning.frame = frame;
            warning.winning_constraint = conditioning_winner;
            warning.postprocess_winning_constraint = postprocess_winner;
            warning.conflict_policy = constraint_conflict_policy_name(policy);
            warning.consistent_with_postprocess = false;
            warning.ambiguous = false;
            warning.constraint_indices = {conditioning_winner, static_cast<std::size_t>(postprocess_winner)};
            std::sort(warning.constraint_indices.begin(), warning.constraint_indices.end());
            warning.constraint_indices.erase(
                std::unique(warning.constraint_indices.begin(), warning.constraint_indices.end()),
                warning.constraint_indices.end());
        }
        warning.joints.push_back(joint);
    }
    for (auto& [key, warning] : groups) {
        (void)key;
        std::sort(warning.joints.begin(), warning.joints.end());
        warning.joints.erase(std::unique(warning.joints.begin(), warning.joints.end()), warning.joints.end());
        const std::string cpp_label = constraint_label(constraints, warning.winning_constraint);
        const std::string python_label =
            constraint_label(constraints, static_cast<std::size_t>(warning.postprocess_winning_constraint));
        warning.message =
            "rotation target differs between C++ conditioning and Python post-processing at frame " +
            std::to_string(warning.frame) + " (joints " + format_joint_list(warning.joints) +
            "): C++ conditioning global_rot_data winner is " + cpp_label +
            ", while Python post-processing rotation target winner is " + python_label +
            "; upstream conditioning writes global rotations only for end-effector chains "
            "(fullbody rotations are never conditioned), while Python post-processing applies "
            "fullbody rotations to every joint and end-effector rotations to their limb ancestor "
            "scope; the deterministic priority order cannot change this write-scope difference; "
            "make the constraints' rotations agree on overlapping frames or avoid mixing fullbody "
            "and end-effector constraints on the same frame";
        warnings.push_back(std::move(warning));
    }
}

// Validation used by create_conditions before any write list or digest is
// built.  Runs in original JSON list order so error precedence and messages
// are identical regardless of the conflict policy.
[[nodiscard]] std::expected<void, std::string>
validate_constraint_for_conditioning(const skeleton_data& skeleton, std::size_t joint_count,
                                     const constraint_set& constraint, std::size_t constraint_index,
                                     std::uint32_t frame_count) {
    const std::string constraint_label =
        "constraint[" + std::to_string(constraint_index) + "] (" +
        std::string(constraint.type_name()) + "): ";
    if (!constraint.resolved) {
        return std::unexpected(constraint_label + "constraint is not resolved (call resolve_constraint first)");
    }
    if (!is_valid_constraint_type(constraint.type)) {
        return std::unexpected(constraint_label + "constraint type value is out of range");
    }
    if (constraint.resolved_skeleton_key != skeleton.key) {
        return std::unexpected(constraint_label + "constraint was resolved against skeleton '" +
                               std::string(constraint.resolved_skeleton_key) +
                               "', not the conditioning skeleton '" + std::string(skeleton.key) + "'");
    }
    const std::size_t k = constraint.frames();
    for (const std::int64_t frame : constraint.frame_indices) {
        if (frame < 0 || static_cast<std::uint64_t>(frame) >= static_cast<std::uint64_t>(frame_count)) {
            return std::unexpected(constraint_label + "frame index " + std::to_string(frame) +
                                   " is out of range for T=" + std::to_string(frame_count) + " frames");
        }
    }
    if (constraint.type == constraint_type::root2d) {
        if (constraint.resolved_smooth_root_2d.size() != k * 2) {
            return std::unexpected(constraint_label + "resolved smooth root has the wrong size");
        }
        if (auto finite = finite_check::validate_span(constraint.resolved_smooth_root_2d,
                                                      "resolved_smooth_root_2d", constraint_label, 2);
            !finite) {
            return std::unexpected(finite.error());
        }
        if (constraint.has_heading) {
            if (constraint.heading_cos_sin.size() != k * 2) {
                return std::unexpected(constraint_label + "resolved heading has the wrong size");
            }
            if (auto finite =
                    finite_check::validate_span(constraint.heading_cos_sin, "heading_cos_sin",
                                                constraint_label, 2);
                !finite) {
                return std::unexpected(finite.error());
            }
        }
        return {};
    }
    if (constraint.resolved_smooth_root_2d.size() != k * 2 ||
        constraint.root_y_pos.size() != k ||
        constraint.global_joints_positions.size() != k * joint_count * kAxes ||
        constraint.global_joints_rots.size() != k * joint_count * kRotationElements ||
        !constraint.has_heading || constraint.heading_cos_sin.size() != k * 2) {
        return std::unexpected(constraint_label + "resolved constraint state has the wrong size");
    }
    if (auto finite = finite_check::validate_span(constraint.resolved_smooth_root_2d,
                                                  "resolved_smooth_root_2d", constraint_label, 2);
        !finite) {
        return std::unexpected(finite.error());
    }
    if (auto finite = finite_check::validate_span(constraint.root_y_pos, "root_y_pos", constraint_label, 1);
        !finite) {
        return std::unexpected(finite.error());
    }
    if (auto finite = finite_check::validate_span(constraint.heading_cos_sin, "heading_cos_sin",
                                                  constraint_label, 2);
        !finite) {
        return std::unexpected(finite.error());
    }
    if (auto finite = finite_check::validate_span(constraint.global_joints_positions,
                                                  "global_joints_positions", constraint_label,
                                                  joint_count * kAxes, kAxes);
        !finite) {
        return std::unexpected(finite.error());
    }
    if (auto finite = finite_check::validate_span(constraint.global_joints_rots,
                                                  "global_joints_rots", constraint_label,
                                                  joint_count * kRotationElements, kRotationElements);
        !finite) {
        return std::unexpected(finite.error());
    }
    if (is_end_effector_type(constraint.type)) {
        for (const std::int64_t joint : constraint.pos_indices) {
            if (joint < 0 || static_cast<std::size_t>(joint) >= joint_count) {
                return std::unexpected(constraint_label + "end-effector position joint index " +
                                       std::to_string(joint) + " is out of range for " +
                                       std::to_string(joint_count) + " joints");
            }
        }
        for (const std::int64_t joint : constraint.rot_indices) {
            if (joint < 0 || static_cast<std::size_t>(joint) >= joint_count) {
                return std::unexpected(constraint_label + "end-effector rotation joint index " +
                                       std::to_string(joint) + " is out of range for " +
                                       std::to_string(joint_count) + " joints");
            }
        }
    }
    return {};
}

} // namespace

// ---------------------------------------------------------------------------
// Layout / tensors.
// ---------------------------------------------------------------------------
motion_feature_layout make_motion_feature_layout(const skeleton_data& skeleton) noexcept {
    motion_feature_layout layout;
    layout.joints = skeleton.joints();
    layout.motion_dim = motion_rep_dim(skeleton.joints());
    layout.global_root_dim = 5;
    layout.body_dim = layout.motion_dim - layout.global_root_dim;
    layout.smooth_root_pos_begin = 0;
    layout.global_root_heading_begin = 3;
    layout.local_joints_positions_begin = 5;
    layout.global_rot_data_begin = 5 + 3 * layout.joints;
    layout.velocities_begin = 5 + 9 * layout.joints;
    layout.foot_contacts_begin = 5 + 12 * layout.joints;
    return layout;
}

std::span<const float> condition_tensors::observed_frame(std::size_t frame) const {
    if (frame >= static_cast<std::size_t>(frames)) {
        return {};
    }
    const std::size_t offset = frame * motion_dim;
    if (offset > observed.size() || observed.size() - offset < motion_dim) {
        return {};
    }
    return std::span<const float>(observed).subspan(offset, motion_dim);
}

std::span<const float> condition_tensors::mask_frame(std::size_t frame) const {
    if (frame >= static_cast<std::size_t>(frames)) {
        return {};
    }
    const std::size_t offset = frame * motion_dim;
    if (offset > mask.size() || mask.size() - offset < motion_dim) {
        return {};
    }
    return std::span<const float>(mask).subspan(offset, motion_dim);
}

std::size_t condition_tensors::mask_true_count() const {
    std::size_t count = 0;
    for (const float value : mask) {
        if (value != 0.0F) {
            ++count;
        }
    }
    return count;
}

std::span<const float> condition_batch::observed_sample(std::size_t sample) const {
    if (sample >= static_cast<std::size_t>(batch)) {
        return {};
    }
    const std::size_t stride = static_cast<std::size_t>(frames) * motion_dim;
    const std::size_t offset = sample * stride;
    if (offset > observed.size() || observed.size() - offset < stride) {
        return {};
    }
    return std::span<const float>(observed).subspan(offset, stride);
}

std::span<const float> condition_batch::mask_sample(std::size_t sample) const {
    if (sample >= static_cast<std::size_t>(batch)) {
        return {};
    }
    const std::size_t stride = static_cast<std::size_t>(frames) * motion_dim;
    const std::size_t offset = sample * stride;
    if (offset > mask.size() || mask.size() - offset < stride) {
        return {};
    }
    return std::span<const float>(mask).subspan(offset, stride);
}

// ---------------------------------------------------------------------------
// Normalization statistics.
// ---------------------------------------------------------------------------
feature_stats canonical_feature_stats(std::size_t motion_dim) {
    feature_stats stats;
    stats.mean.resize(motion_dim);
    stats.std.resize(motion_dim);
    for (std::size_t dimension = 0; dimension < motion_dim; ++dimension) {
        // Computed in double and rounded to f32, exactly like
        // np.asarray([...], dtype=np.float32) in docs/ref_conditioning.py.
        stats.mean[dimension] = static_cast<float>(0.02 * static_cast<double>(static_cast<std::int64_t>(dimension % 7) - 3));
        stats.std[dimension] = static_cast<float>(0.5 + 0.01 * static_cast<double>(dimension % 11));
    }
    return stats;
}

std::expected<void, std::string> validate_feature_stats(std::span<const float> mean,
                                                       std::span<const float> std_deviation,
                                                       std::size_t motion_dim) {
    if (mean.size() != motion_dim) {
        return std::unexpected("normalization mean has " + std::to_string(mean.size()) + " values, expected " +
                               std::to_string(motion_dim) + " (motion_rep_dim = 9 + 12 * joints)");
    }
    if (std_deviation.size() != motion_dim) {
        return std::unexpected("normalization std has " + std::to_string(std_deviation.size()) + " values, expected " +
                               std::to_string(motion_dim) + " (motion_rep_dim = 9 + 12 * joints)");
    }
    for (std::size_t dimension = 0; dimension < motion_dim; ++dimension) {
        if (!std::isfinite(mean[dimension])) {
            return std::unexpected("normalization mean[" + std::to_string(dimension) + "] is not finite");
        }
        if (!std::isfinite(std_deviation[dimension])) {
            return std::unexpected("normalization std[" + std::to_string(dimension) + "] is not finite");
        }
    }
    return {};
}

std::vector<float> normalization_std_eps(std::span<const float> std_deviation) {
    std::vector<float> result(std_deviation.size());
    for (std::size_t dimension = 0; dimension < std_deviation.size(); ++dimension) {
        const float value = std_deviation[dimension];
        // volatile prevents FMA contraction of value * value + eps: upstream
        // computes std**2 (mul) and + eps as two separately rounded f32 ops.
        volatile float squared = value * value;
        result[dimension] = std::sqrt(static_cast<float>(squared) + kNormalizeEpsilon);
    }
    return result;
}

std::expected<void, std::string> normalize_observed(std::span<float> data, std::span<const float> mean,
                                                    std::span<const float> std_eps, std::size_t motion_dim) {
    if (motion_dim == 0 || data.size() % motion_dim != 0) {
        return std::unexpected("normalize_observed: data size is not a multiple of motion_dim");
    }
    if (mean.size() != motion_dim) {
        return std::unexpected("normalize_observed: mean size does not match motion_dim");
    }
    if (std_eps.size() != motion_dim) {
        return std::unexpected("normalize_observed: std_eps size does not match motion_dim");
    }
    const std::size_t rows = data.size() / motion_dim;
    for (std::size_t row = 0; row < rows; ++row) {
        float* values = data.data() + row * motion_dim;
        for (std::size_t dimension = 0; dimension < motion_dim; ++dimension) {
            const float normalized = (values[dimension] - mean[dimension]) / std_eps[dimension];
            if (!std::isfinite(normalized)) {
                return std::unexpected("normalize_observed: row " + std::to_string(row) + " dimension " +
                                       std::to_string(dimension) +
                                       " is not finite after normalization (float32 overflow)");
            }
            values[dimension] = normalized;
        }
    }
    return {};
}

std::expected<void, std::string> validate_global_positions_have_smooth_root(
    std::span<const std::int64_t> position_frames, std::span<const float> mask, std::size_t frames,
    std::size_t motion_dim) {
    if (mask.size() != frames * motion_dim) {
        return std::unexpected("validate_global_positions_have_smooth_root: mask size does not match frames * motion_dim");
    }
    for (const std::int64_t frame : position_frames) {
        if (frame < 0 || static_cast<std::uint64_t>(frame) >= static_cast<std::uint64_t>(frames)) {
            return std::unexpected("validate_global_positions_have_smooth_root: position frame index " +
                                   std::to_string(frame) + " is out of range for T=" + std::to_string(frames));
        }
        const std::size_t base = static_cast<std::size_t>(frame) * motion_dim;
        if (mask[base + 0] == 0.0F || mask[base + 2] == 0.0F) {
            return std::unexpected("For constraining global positions, the smooth root should also be constrained.");
        }
    }
    return {};
}

// ---------------------------------------------------------------------------
// create_conditions (upstream KimodoMotionRep.create_conditions).
// ---------------------------------------------------------------------------
std::expected<condition_tensors, std::string>
create_conditions(const skeleton_data& skeleton, std::span<const constraint_set> constraints,
                  std::uint32_t frames, bool to_normalize, std::span<const float> mean,
                  std::span<const float> std_deviation,
                  constraint_conflict_policy conflict_policy) {
    const motion_feature_layout layout = make_motion_feature_layout(skeleton);
    const std::size_t joint_count = layout.joints;
    const std::size_t motion_dim = layout.motion_dim;
    const std::size_t frame_count = frames;

    if (!is_valid_constraint_conflict_policy(conflict_policy)) {
        return std::unexpected("create_conditions: invalid constraint conflict policy value " +
                               std::to_string(static_cast<int>(conflict_policy)));
    }
    if (frames > kMaxConditionFrames) {
        return std::unexpected("create_conditions: frames T=" + std::to_string(frames) +
                               " exceeds the supported maximum of " +
                               std::to_string(kMaxConditionFrames));
    }
    const std::optional<std::size_t> condition_values = checked_multiply(frame_count, motion_dim);
    if (!condition_values) {
        return std::unexpected("create_conditions: frames x motion_dim overflows the supported size");
    }
    condition_tensors result;
    result.frames = frames;
    result.motion_dim = static_cast<std::uint32_t>(motion_dim);
    result.normalized = to_normalize;
    result.conflict_policy = conflict_policy;
    result.observed.assign(*condition_values, 0.0F);
    result.mask.assign(*condition_values, 0.0F);

    // ------------------------------------------------------------------
    // Validate every constraint in original JSON list order before any write
    // list or digest is built.  Error precedence/messages therefore do not
    // depend on the conflict policy.
    // ------------------------------------------------------------------
    for (std::size_t constraint_index = 0; constraint_index < constraints.size(); ++constraint_index) {
        if (auto valid = validate_constraint_for_conditioning(skeleton, joint_count, constraints[constraint_index],
                                                              constraint_index, frames);
            !valid) {
            return std::unexpected(valid.error());
        }
    }

    // Deterministic priority mode processes constraints in the same total
    // order as Python post-processing (rank, name, joint_names, digest);
    // upstream mode keeps JSON list order (last occurrence wins).
    std::vector<std::size_t> processing_order(constraints.size());
    std::iota(processing_order.begin(), processing_order.end(), std::size_t{0});
    std::optional<std::vector<constraint_priority_key>> priority_keys;
    if (conflict_policy == constraint_conflict_policy::deterministic_priority) {
        priority_keys.emplace();
        priority_keys->reserve(constraints.size());
        for (const constraint_set& constraint : constraints) {
            priority_keys->push_back(make_constraint_priority_key(constraint));
        }
        const std::vector<constraint_priority_key>& keys = *priority_keys;
        std::stable_sort(processing_order.begin(), processing_order.end(),
                         [&keys](std::size_t left, std::size_t right) {
                             return constraint_priority_key_less(keys[left], keys[right]);
                         });
    }

    // ------------------------------------------------------------------
    // Build the upstream data_dict / index_dict write lists.  Per-feature
    // entries appended here correspond one-to-one to the upstream
    // update_constraints appends; in deterministic_priority mode the
    // append/processing order is the Python total order.
    // ------------------------------------------------------------------
    write_list smooth_root_writes;
    write_list root_y_writes;
    write_list heading_writes;
    write_list position_writes;
    write_list rotation_writes;

    for (const std::size_t constraint_index : processing_order) {
        const constraint_set& constraint = constraints[constraint_index];
        const std::size_t k = constraint.frames();

        // Per-frame smooth root: root2d always; fullbody/EE always (resolved
        // fallback guarantees a value). root2d has no root_y / heading unless
        // the JSON provided a heading.
        if (constraint.type == constraint_type::root2d) {
            append_frame_rows(smooth_root_writes, constraint.frame_indices, constraint.resolved_smooth_root_2d, 2,
                              constraint_index);
            if (constraint.has_heading) {
                append_frame_rows(heading_writes, constraint.frame_indices, constraint.heading_cos_sin, 2,
                                  constraint_index);
            }
            continue;
        }

        // fullbody and end-effector.
        append_frame_rows(smooth_root_writes, constraint.frame_indices, constraint.resolved_smooth_root_2d, 2,
                          constraint_index);
        append_frame_rows(root_y_writes, constraint.frame_indices, constraint.root_y_pos, 1, constraint_index);
        append_frame_rows(heading_writes, constraint.frame_indices, constraint.heading_cos_sin, 2,
                          constraint_index);

        if (constraint.type == constraint_type::fullbody) {
            // update_constraints: positions.reshape(-1, 3) with
            // create_pairs(frame_indices, arange(J)) -> frame-major, all joints.
            std::vector<std::int64_t> all_joints(joint_count);
            std::iota(all_joints.begin(), all_joints.end(), std::int64_t{0});
            append_joint_rows(position_writes, constraint.frame_indices, all_joints,
                              constraint.global_joints_positions, kAxes, constraint_index);
        } else {
            // EE: only the expanded position chain / rotation chain heads.
            // Index bounds were validated above.
            const std::span<const std::int64_t> pos_indices(constraint.pos_indices);
            const std::span<const std::int64_t> rot_indices(constraint.rot_indices);
            std::vector<float> selected_positions;
            selected_positions.reserve(k * pos_indices.size() * kAxes);
            for (std::size_t frame = 0; frame < k; ++frame) {
                for (const std::int64_t joint : pos_indices) {
                    const std::size_t source = (frame * joint_count + static_cast<std::size_t>(joint)) * kAxes;
                    selected_positions.insert(selected_positions.end(),
                                              constraint.global_joints_positions.begin() +
                                                  static_cast<std::ptrdiff_t>(source),
                                              constraint.global_joints_positions.begin() +
                                                  static_cast<std::ptrdiff_t>(source + kAxes));
                }
            }
            append_joint_rows(position_writes, constraint.frame_indices, pos_indices, selected_positions, kAxes,
                              constraint_index);

            std::vector<float> selected_rotations;
            selected_rotations.reserve(k * rot_indices.size() * kRotationElements);
            for (std::size_t frame = 0; frame < k; ++frame) {
                for (const std::int64_t joint : rot_indices) {
                    const std::size_t source =
                        (frame * joint_count + static_cast<std::size_t>(joint)) * kRotationElements;
                    selected_rotations.insert(selected_rotations.end(),
                                              constraint.global_joints_rots.begin() +
                                                  static_cast<std::ptrdiff_t>(source),
                                              constraint.global_joints_rots.begin() +
                                                  static_cast<std::ptrdiff_t>(source + kRotationElements));
                }
            }
            append_joint_rows(rotation_writes, constraint.frame_indices, rot_indices, selected_rotations,
                              kRotationElements, constraint_index);
        }
    }

    if (conflict_policy == constraint_conflict_policy::deterministic_priority) {
        align_python_position_targets(skeleton, constraints, processing_order, position_writes);
        rotation_writes =
            effective_rotation_writes(skeleton, constraints, rotation_writes, processing_order);
    }

    // Detect overlapping constraints whose targets disagree for the same
    // feature cells.  Upstream mode reports every group (last JSON entry
    // wins); deterministic mode reports only residual priority-key ties.
    const std::vector<constraint_priority_key>* keys_ptr =
        priority_keys.has_value() ? &*priority_keys : nullptr;
    collect_overlap_warnings(smooth_root_writes, "smooth_root_pos", "smooth_root_2d", false, constraints,
                             conflict_policy, keys_ptr, result.warnings);
    collect_overlap_warnings(root_y_writes, "smooth_root_pos", "root_y_pos", false, constraints,
                             conflict_policy, keys_ptr, result.warnings);
    collect_overlap_warnings(heading_writes, "global_root_heading", "global_root_heading", false, constraints,
                             conflict_policy, keys_ptr, result.warnings);
    collect_overlap_warnings(position_writes, "local_joints_positions", "global_joints_positions", true,
                             constraints, conflict_policy, keys_ptr, result.warnings);
    collect_overlap_warnings(rotation_writes, "global_rot_data", "global_joints_rots", true, constraints,
                             conflict_policy, keys_ptr, result.warnings);
    if (conflict_policy == constraint_conflict_policy::deterministic_priority) {
        collect_rotation_scope_warnings(skeleton, constraints, rotation_writes, processing_order,
                                        conflict_policy, result.warnings);
    }

    // ------------------------------------------------------------------
    // Write helpers (upstream ConditionWriters.write_frames / write_joints).
    // ------------------------------------------------------------------
    auto write_frame_block = [&](std::size_t begin, const gathered_rows& gathered,
                                 std::span<const std::size_t> components) {
        for (std::size_t row = 0; row < gathered.count(); ++row) {
            const std::size_t base = static_cast<std::size_t>(gathered.frames[row]) * motion_dim;
            for (std::size_t component = 0; component < components.size(); ++component) {
                const std::size_t column = begin + components[component];
                result.observed[base + column] = gathered.values[row * gathered.width + component];
                result.mask[base + column] = 1.0F;
            }
        }
    };
    auto write_joint_block = [&](std::size_t begin, std::size_t stride, const gathered_rows& gathered) {
        for (std::size_t row = 0; row < gathered.count(); ++row) {
            const std::size_t base = static_cast<std::size_t>(gathered.frames[row]) * motion_dim;
            const std::size_t joint = static_cast<std::size_t>(gathered.joints[row]);
            for (std::size_t component = 0; component < stride; ++component) {
                const std::size_t column = begin + joint * stride + component;
                result.observed[base + column] = gathered.values[row * gathered.width + component];
                result.mask[base + column] = 1.0F;
            }
        }
    };

    // 1. smooth_root_2d -> smooth_root_pos components [0, 2].
    if (const std::optional<gathered_rows> gathered = gather(smooth_root_writes, 2); gathered.has_value()) {
        constexpr std::array<std::size_t, 2> components{0, 2};
        write_frame_block(layout.smooth_root_pos_begin, *gathered, components);
    }
    // 2. root_y_pos -> smooth_root_pos component [1].
    if (const std::optional<gathered_rows> gathered = gather(root_y_writes, 1); gathered.has_value()) {
        constexpr std::array<std::size_t, 1> components{1};
        write_frame_block(layout.smooth_root_pos_begin, *gathered, components);
    }
    // 3. global_root_heading -> full block.
    if (const std::optional<gathered_rows> gathered = gather(heading_writes, 2); gathered.has_value()) {
        constexpr std::array<std::size_t, 2> components{0, 1};
        write_frame_block(layout.global_root_heading_begin, *gathered, components);
    }
    // 4. global_joints_rots -> global_rot_data (cont6d).
    if (const std::optional<gathered_rows> gathered = gather(rotation_writes, kRotationElements);
        gathered.has_value()) {
        gathered_rows cont6d;
        cont6d.width = 6;
        cont6d.frames = gathered->frames;
        cont6d.joints = gathered->joints;
        cont6d.values.resize(gathered->count() * 6);
        for (std::size_t row = 0; row < gathered->count(); ++row) {
            const mat3 rotation = mat3::from_row_major(gathered->values.data() + row * kRotationElements);
            const std::array<float, 6> cont = matrix_to_cont6d(rotation);
            for (std::size_t component = 0; component < 6; ++component) {
                cont6d.values[row * 6 + component] = cont[component];
            }
        }
        write_joint_block(layout.global_rot_data_begin, 6, cont6d);
    }
    // 5. global_joints_positions -> local_joints_positions.
    if (const std::optional<gathered_rows> gathered = gather(position_writes, kAxes); gathered.has_value()) {
        // Upstream validation: the smooth root (x, z) must be constrained for
        // every frame that constrains global positions.
        std::expected<void, std::string> has_smooth_root = validate_global_positions_have_smooth_root(
            gathered->frames, result.mask, frame_count, motion_dim);
        if (!has_smooth_root) {
            return std::unexpected(has_smooth_root.error());
        }
        gathered_rows local_positions;
        local_positions.width = kAxes;
        local_positions.frames = gathered->frames;
        local_positions.joints = gathered->joints;
        local_positions.values.resize(gathered->count() * kAxes);
        for (std::size_t row = 0; row < gathered->count(); ++row) {
            const std::size_t base = static_cast<std::size_t>(gathered->frames[row]) * motion_dim;
            const std::size_t smooth_begin = layout.smooth_root_pos_begin;
            // local_reference = observed[frame, smooth_root_pos].clone(); y = 0
            const float reference_x = result.observed[base + smooth_begin + 0];
            const float reference_z = result.observed[base + smooth_begin + 2];
            const std::array<float, kAxes> local_values{
                gathered->values[row * kAxes + 0] - reference_x,
                gathered->values[row * kAxes + 1],
                gathered->values[row * kAxes + 2] - reference_z,
            };
            for (std::size_t component = 0; component < kAxes; ++component) {
                if (std::isfinite(local_values[component])) {
                    continue;
                }
                const std::size_t source =
                    row < gathered->source_constraints.size() ? gathered->source_constraints[row] : 0;
                const std::string row_label =
                    "constraint[" + std::to_string(source) + "] (" +
                    (source < constraints.size()
                         ? std::string(constraint_type_name(constraints[source].type))
                         : std::string("unknown")) +
                    "): ";
                return std::unexpected(row_label + "field 'local_joints_positions' frame " +
                                       std::to_string(gathered->frames[row]) + " joint " +
                                       std::to_string(gathered->joints[row]) + " component " +
                                       std::to_string(component) +
                                       " is not finite (local position subtraction overflowed float32)");
            }
            for (std::size_t component = 0; component < kAxes; ++component) {
                local_positions.values[row * kAxes + component] = local_values[component];
            }
        }
        write_joint_block(layout.local_joints_positions_begin, kAxes, local_positions);
    }

    // 6. Normalize the WHOLE buffer (including never-written cells).
    if (to_normalize) {
        std::expected<void, std::string> stats = validate_feature_stats(mean, std_deviation, motion_dim);
        if (!stats) {
            return std::unexpected(stats.error());
        }
        const std::vector<float> std_eps = normalization_std_eps(std_deviation);
        std::expected<void, std::string> normalized =
            normalize_observed(result.observed, mean, std_eps, motion_dim);
        if (!normalized) {
            return std::unexpected(normalized.error());
        }
    }
    // Surface overlapping-target diagnostics (and keep them on the result for
    // programmatic callers).  This is a warning only: observed/mask remain
    // byte-identical to upstream last-wins conditioning.
    for (const constraint_warning& warning : result.warnings) {
        std::fprintf(stderr, "kimodo: warning: %s\n", warning.message.c_str());
    }
    return result;
}

std::expected<condition_batch, std::string>
create_conditions_batched_shared(const skeleton_data& skeleton, std::span<const constraint_set> constraints,
                                 std::span<const std::uint32_t> lengths, bool to_normalize,
                                 std::span<const float> mean, std::span<const float> std_deviation,
                                 constraint_conflict_policy conflict_policy) {
    if (lengths.empty()) {
        return std::unexpected("create_conditions_batched_shared: lengths must not be empty");
    }
    if (lengths.size() > kMaxConditionBatch) {
        return std::unexpected("create_conditions_batched_shared: batch size " +
                               std::to_string(lengths.size()) + " exceeds the supported maximum of " +
                               std::to_string(kMaxConditionBatch));
    }
    for (const std::uint32_t length : lengths) {
        if (length > kMaxConditionFrames) {
            return std::unexpected("create_conditions_batched_shared: sample length " +
                                   std::to_string(length) + " exceeds the supported maximum of " +
                                   std::to_string(kMaxConditionFrames));
        }
    }
    const std::uint32_t max_length = *std::max_element(lengths.begin(), lengths.end());
    std::expected<condition_tensors, std::string> single =
        create_conditions(skeleton, constraints, max_length, to_normalize, mean, std_deviation, conflict_policy);
    if (!single) {
        return std::unexpected(single.error());
    }
    condition_batch batch;
    batch.batch = static_cast<std::uint32_t>(lengths.size());
    batch.frames = single->frames;
    batch.motion_dim = single->motion_dim;
    batch.normalized = single->normalized;
    batch.warnings = single->warnings;
    batch.conflict_policy = single->conflict_policy;
    const std::size_t sample_size = single->observed.size();
    const std::optional<std::size_t> total_values = checked_multiply(sample_size, lengths.size());
    if (!total_values) {
        return std::unexpected("create_conditions_batched_shared: batch x frames x motion_dim "
                               "overflows the supported size");
    }
    batch.observed.resize(*total_values);
    batch.mask.resize(*total_values);
    for (std::size_t sample = 0; sample < lengths.size(); ++sample) {
        std::copy(single->observed.begin(), single->observed.end(),
                  batch.observed.begin() + static_cast<std::ptrdiff_t>(sample * sample_size));
        std::copy(single->mask.begin(), single->mask.end(),
                  batch.mask.begin() + static_cast<std::ptrdiff_t>(sample * sample_size));
    }
    return batch;
}

// ---------------------------------------------------------------------------
// End-to-end convenience API.
// ---------------------------------------------------------------------------
std::expected<constraint_condition_build, std::string>
build_constraint_condition_detailed(const skeleton_data& skeleton, std::string_view constraints_json,
                                    std::uint32_t frames, std::span<const float> mean,
                                    std::span<const float> std_deviation, bool to_normalize,
                                    constraint_conflict_policy conflict_policy) {
    std::expected<std::vector<constraint_set>, std::string> constraints =
        load_constraints_lst(skeleton, constraints_json);
    if (!constraints) {
        return std::unexpected(constraints.error());
    }
    std::expected<condition_tensors, std::string> tensors =
        create_conditions(skeleton, *constraints, frames, to_normalize, mean, std_deviation, conflict_policy);
    if (!tensors) {
        return std::unexpected(tensors.error());
    }
    constraint_condition_build build;
    build.constraints = std::move(*constraints);
    build.tensors = std::move(*tensors);
    return build;
}

std::expected<constraint_condition_build, std::string>
build_constraint_condition_detailed(std::string_view skeleton_key, std::string_view constraints_json,
                                    std::uint32_t frames, std::span<const float> mean,
                                    std::span<const float> std_deviation, bool to_normalize,
                                    constraint_conflict_policy conflict_policy) {
    const skeleton_data* skeleton = find_skeleton_data(skeleton_key);
    if (skeleton == nullptr) {
        return std::unexpected("unknown skeleton key '" + std::string(skeleton_key) +
                               "' (expected one of smplx22, somaskel30, somaskel77, g1skel34 or the aliases "
                               "soma30, soma77, g1)");
    }
    return build_constraint_condition_detailed(*skeleton, constraints_json, frames, mean, std_deviation,
                                               to_normalize, conflict_policy);
}

std::expected<condition_tensors, std::string>
build_constraint_condition(const skeleton_data& skeleton, std::span<const float> feature_mean,
                           std::span<const float> feature_std, std::string_view constraints_json,
                           std::uint32_t frames, bool to_normalize,
                           constraint_conflict_policy conflict_policy) {
    std::expected<constraint_condition_build, std::string> build = build_constraint_condition_detailed(
        skeleton, constraints_json, frames, feature_mean, feature_std, to_normalize, conflict_policy);
    if (!build) {
        return std::unexpected(build.error());
    }
    return std::move(build->tensors);
}

std::expected<condition_tensors, std::string>
build_constraint_condition(std::string_view skeleton_key, std::span<const float> feature_mean,
                           std::span<const float> feature_std, std::string_view constraints_json,
                           std::uint32_t frames, bool to_normalize,
                           constraint_conflict_policy conflict_policy) {
    const skeleton_data* skeleton = find_skeleton_data(skeleton_key);
    if (skeleton == nullptr) {
        return std::unexpected("unknown skeleton key '" + std::string(skeleton_key) +
                               "' (expected one of smplx22, somaskel30, somaskel77, g1skel34 or the aliases "
                               "soma30, soma77, g1)");
    }
    return build_constraint_condition(*skeleton, feature_mean, feature_std, constraints_json, frames,
                                      to_normalize, conflict_policy);
}

std::expected<condition_batch, std::string>
build_constraint_condition_batched(std::string_view skeleton_key, std::span<const float> feature_mean,
                                   std::span<const float> feature_std, std::string_view constraints_json,
                                   std::span<const std::uint32_t> lengths, bool to_normalize,
                                   constraint_conflict_policy conflict_policy) {
    const skeleton_data* skeleton = find_skeleton_data(skeleton_key);
    if (skeleton == nullptr) {
        return std::unexpected("unknown skeleton key '" + std::string(skeleton_key) +
                               "' (expected one of smplx22, somaskel30, somaskel77, g1skel34 or the aliases "
                               "soma30, soma77, g1)");
    }
    std::expected<std::vector<constraint_set>, std::string> constraints =
        load_constraints_lst(*skeleton, constraints_json);
    if (!constraints) {
        return std::unexpected(constraints.error());
    }
    return create_conditions_batched_shared(*skeleton, *constraints, lengths, to_normalize, feature_mean,
                                            feature_std, conflict_policy);
}

} // namespace kimodo::detail