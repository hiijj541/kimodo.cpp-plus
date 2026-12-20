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
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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
// The conditioning writer keeps the last JSON entry for duplicate feature
// cells (upstream gather semantics).  When two constraints write different
// values to the same cells, Python post-processing instead applies its
// deterministic priority end-effector < root2d < fullbody, so the two paths
// can disagree.  Detect those conflicts from the same write rows used for
// conditioning without changing any written value.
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

[[nodiscard]] std::string build_overlap_message(const constraint_warning& warning,
                                                const std::span<const constraint_set> constraints) {
    std::string message = "overlapping constraint targets: ";
    for (std::size_t position = 0; position < warning.constraint_indices.size(); ++position) {
        if (position != 0) {
            message += (position + 1 == warning.constraint_indices.size()) ? " and " : ", ";
        }
        message += constraint_label(constraints, warning.constraint_indices[position]);
    }
    message += " write conflicting " + warning.feature + " values (field '" + warning.field + "') at frame " +
               std::to_string(warning.frame);
    if (!warning.joints.empty()) {
        message += " (joints [";
        for (std::size_t position = 0; position < warning.joints.size(); ++position) {
            if (position != 0) {
                message += ", ";
            }
            message += std::to_string(warning.joints[position]);
        }
        message += "])";
    }
    message += "; C++ conditioning keeps the last JSON entry " +
               constraint_label(constraints, warning.winning_constraint) +
               ", while Python post-processing applies deterministic priority "
               "end-effector < root2d < fullbody";
    return message;
}

void collect_overlap_warnings(const write_list& list, std::string_view feature, std::string_view field,
                              bool joint_feature, std::span<const constraint_set> constraints,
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
                if (participants.size() >= 2) {
                    const auto key = std::make_pair(winner.frame, winner.constraint_index);
                    auto [entry, inserted] = groups.emplace(key, constraint_warning{});
                    constraint_warning& warning = entry->second;
                    if (inserted) {
                        warning.code = "overlapping_constraint_targets";
                        warning.feature = std::string(feature);
                        warning.field = std::string(field);
                        warning.frame = winner.frame;
                        warning.winning_constraint = winner.constraint_index;
                        warning.constraint_indices = participants;
                    } else {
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
                  std::span<const float> std_deviation) {
    const motion_feature_layout layout = make_motion_feature_layout(skeleton);
    const std::size_t joint_count = layout.joints;
    const std::size_t motion_dim = layout.motion_dim;
    const std::size_t frame_count = frames;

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
    result.observed.assign(*condition_values, 0.0F);
    result.mask.assign(*condition_values, 0.0F);

    // ------------------------------------------------------------------
    // Build the upstream data_dict / index_dict write lists in constraint
    // list order. Per-feature entries appended here correspond one-to-one to
    // the upstream update_constraints appends.
    // ------------------------------------------------------------------
    write_list smooth_root_writes;
    write_list root_y_writes;
    write_list heading_writes;
    write_list position_writes;
    write_list rotation_writes;

    for (std::size_t constraint_index = 0; constraint_index < constraints.size(); ++constraint_index) {
        const constraint_set& constraint = constraints[constraint_index];
        const std::string constraint_label =
            "constraint[" + std::to_string(constraint_index) + "] (" + std::string(constraint.type_name()) + "): ";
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

        // Per-frame smooth root: root2d always; fullbody/EE always (resolved
        // fallback guarantees a value). root2d has no root_y / heading unless
        // the JSON provided a heading.
        if (constraint.type == constraint_type::root2d) {
            if (constraint.resolved_smooth_root_2d.size() != k * 2) {
                return std::unexpected(constraint_label + "resolved smooth root has the wrong size");
            }
            if (auto finite = finite_check::validate_span(constraint.resolved_smooth_root_2d,
                                                          "resolved_smooth_root_2d", constraint_label, 2);
                !finite) {
                return std::unexpected(finite.error());
            }
            append_frame_rows(smooth_root_writes, constraint.frame_indices, constraint.resolved_smooth_root_2d, 2,
                              constraint_index);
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
                append_frame_rows(heading_writes, constraint.frame_indices, constraint.heading_cos_sin, 2,
                                  constraint_index);
            }
            continue;
        }

        // fullbody and end-effector.
        if (constraint.resolved_smooth_root_2d.size() != k * 2 ||
            constraint.root_y_pos.size() != k ||
            constraint.global_joints_positions.size() != k * joint_count * kAxes ||
            constraint.global_joints_rots.size() != k * joint_count * kRotationElements ||
            !constraint.has_heading || constraint.heading_cos_sin.size() != k * 2) {
            return std::unexpected(constraint_label + "resolved constraint state has the wrong size");
        }
        // Never write NaN/Inf observations with mask=1: validate every resolved
        // numeric payload before it enters conditioning (public constraint_set
        // fields can be mutated or built directly).
        if (auto finite = finite_check::validate_span(constraint.resolved_smooth_root_2d,
                                                      "resolved_smooth_root_2d", constraint_label, 2);
            !finite) {
            return std::unexpected(finite.error());
        }
        if (auto finite =
                finite_check::validate_span(constraint.root_y_pos, "root_y_pos", constraint_label, 1);
            !finite) {
            return std::unexpected(finite.error());
        }
        if (auto finite =
                finite_check::validate_span(constraint.heading_cos_sin, "heading_cos_sin", constraint_label, 2);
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
            // Defensive validation of the public index lists: a hand-built or
            // deserialized constraint_set must not index outside the skeleton
            // (otherwise the selected-value loops below would read/write OOB).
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

    // Detect overlapping constraints whose targets disagree for the same
    // feature cells.  The written tensors are unchanged (upstream last-wins);
    // warnings report the split from Python post-processing precedence.
    collect_overlap_warnings(smooth_root_writes, "smooth_root_pos", "smooth_root_2d", false, constraints,
                             result.warnings);
    collect_overlap_warnings(root_y_writes, "smooth_root_pos", "root_y_pos", false, constraints,
                             result.warnings);
    collect_overlap_warnings(heading_writes, "global_root_heading", "global_root_heading", false, constraints,
                             result.warnings);
    collect_overlap_warnings(position_writes, "local_joints_positions", "global_joints_positions", true,
                             constraints, result.warnings);
    collect_overlap_warnings(rotation_writes, "global_rot_data", "global_joints_rots", true, constraints,
                             result.warnings);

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
                                 std::span<const float> mean, std::span<const float> std_deviation) {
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
        create_conditions(skeleton, constraints, max_length, to_normalize, mean, std_deviation);
    if (!single) {
        return std::unexpected(single.error());
    }
    condition_batch batch;
    batch.batch = static_cast<std::uint32_t>(lengths.size());
    batch.frames = single->frames;
    batch.motion_dim = single->motion_dim;
    batch.normalized = single->normalized;
    batch.warnings = single->warnings;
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
                                    std::span<const float> std_deviation, bool to_normalize) {
    std::expected<std::vector<constraint_set>, std::string> constraints =
        load_constraints_lst(skeleton, constraints_json);
    if (!constraints) {
        return std::unexpected(constraints.error());
    }
    std::expected<condition_tensors, std::string> tensors =
        create_conditions(skeleton, *constraints, frames, to_normalize, mean, std_deviation);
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
                                    std::span<const float> std_deviation, bool to_normalize) {
    const skeleton_data* skeleton = find_skeleton_data(skeleton_key);
    if (skeleton == nullptr) {
        return std::unexpected("unknown skeleton key '" + std::string(skeleton_key) +
                               "' (expected one of smplx22, somaskel30, somaskel77, g1skel34 or the aliases "
                               "soma30, soma77, g1)");
    }
    return build_constraint_condition_detailed(*skeleton, constraints_json, frames, mean, std_deviation,
                                               to_normalize);
}

std::expected<condition_tensors, std::string>
build_constraint_condition(const skeleton_data& skeleton, std::span<const float> feature_mean,
                           std::span<const float> feature_std, std::string_view constraints_json,
                           std::uint32_t frames, bool to_normalize) {
    std::expected<constraint_condition_build, std::string> build = build_constraint_condition_detailed(
        skeleton, constraints_json, frames, feature_mean, feature_std, to_normalize);
    if (!build) {
        return std::unexpected(build.error());
    }
    return std::move(build->tensors);
}

std::expected<condition_tensors, std::string>
build_constraint_condition(std::string_view skeleton_key, std::span<const float> feature_mean,
                           std::span<const float> feature_std, std::string_view constraints_json,
                           std::uint32_t frames, bool to_normalize) {
    const skeleton_data* skeleton = find_skeleton_data(skeleton_key);
    if (skeleton == nullptr) {
        return std::unexpected("unknown skeleton key '" + std::string(skeleton_key) +
                               "' (expected one of smplx22, somaskel30, somaskel77, g1skel34 or the aliases "
                               "soma30, soma77, g1)");
    }
    return build_constraint_condition(*skeleton, feature_mean, feature_std, constraints_json, frames,
                                      to_normalize);
}

std::expected<condition_batch, std::string>
build_constraint_condition_batched(std::string_view skeleton_key, std::span<const float> feature_mean,
                                   std::span<const float> feature_std, std::string_view constraints_json,
                                   std::span<const std::uint32_t> lengths, bool to_normalize) {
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
                                            feature_std);
}

} // namespace kimodo::detail