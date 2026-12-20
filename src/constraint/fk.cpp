// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Exact C++ port of the upstream Kimodo skeleton forward kinematics.
// See fk.hpp for the reference mapping.

#include "fk.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

#include "math3d.hpp"

namespace kimodo::detail {
namespace {

using joint_count_t = std::size_t;

static constexpr std::size_t kRotationStride = 9;
static constexpr std::size_t kPositionStride = 3;

[[noreturn]] void throw_rotation_size_error(const char* function, const char* what,
                                            std::size_t rotation_stride, std::size_t actual) {
    // L-011: report the actual [frames * J * 9] layout requirement (the old
    // modulus-based "expected" value collapsed to 0 for short buffers).
    throw std::invalid_argument(std::string(function) + ": " + what +
                                " must be [frames * J * 9] (" + std::to_string(rotation_stride) +
                                " floats per frame), got " + std::to_string(actual) + " floats");
}

// Heading helpers index posed joints through skeleton.hip_indices; reject
// malformed hand-built tables before touching the posed-joint buffer.
void validate_hip_indices(const skeleton_data& skeleton, const char* function) {
    const joint_count_t joints = skeleton.joints();
    if (joints == 0 ||
        skeleton.hip_indices[0] < 0 || static_cast<joint_count_t>(skeleton.hip_indices[0]) >= joints ||
        skeleton.hip_indices[1] < 0 || static_cast<joint_count_t>(skeleton.hip_indices[1]) >= joints) {
        throw std::invalid_argument(std::string(function) + ": malformed hip indices");
    }
}

// L-015: validate only the fields each entry point consumes, matching the
// upstream access surface instead of forcing the full FK table validation on
// inversion and heading helpers.
void validate_parent_hierarchy(const skeleton_data& skeleton, const char* function) {
    const joint_count_t joints = skeleton.joints();
    if (joints == 0 || skeleton.parents.size() != joints) {
        throw std::invalid_argument(std::string(function) + ": malformed skeleton parents");
    }
    if (skeleton.root_idx != 0 || skeleton.parents[0] != -1) {
        throw std::invalid_argument(std::string(function) + ": requires the root to be joint 0");
    }
    for (joint_count_t joint = 1; joint < joints; ++joint) {
        const int parent = skeleton.parents[joint];
        if (parent < 0 || static_cast<joint_count_t>(parent) >= joint) {
            throw std::invalid_argument(std::string(function) + ": skeleton hierarchy is not topologically ordered");
        }
    }
}

void validate_fk_skeleton(const skeleton_data& skeleton) {
    validate_parent_hierarchy(skeleton, "forward_kinematics");
    const joint_count_t joints = skeleton.joints();
    if (skeleton.neutral_joints.size() != joints * kPositionStride) {
        throw std::invalid_argument("forward_kinematics: malformed skeleton neutral joints");
    }
}

// Per-skeleton scratch: the neutral joints (optionally recentered) and the
// parent-relative bone offsets, both as the upstream FK computes them:
//   neutral = neutral_joints - neutral_joints[root]      (root_positions_is_global)
//   rel[j]  = neutral[j] - neutral[parents[j]];  rel[root] = neutral[root]
// Both are computed in f32 in that exact order to match upstream rounding.
class fk_scratch {
  public:
    fk_scratch(const skeleton_data& skeleton, fk_options options) : joints_(skeleton.joints()) {
        neutral_.resize(joints_ * kPositionStride);
        rel_.resize(joints_ * kPositionStride);
        const std::size_t root = static_cast<std::size_t>(skeleton.root_idx);
        for (joint_count_t joint = 0; joint < joints_; ++joint) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                neutral_[joint * 3 + axis] = skeleton.neutral_joints[joint * 3 + axis];
            }
        }
        if (options.root_positions_is_global) {
            const float root_x = skeleton.neutral_joints[root * 3 + 0];
            const float root_y = skeleton.neutral_joints[root * 3 + 1];
            const float root_z = skeleton.neutral_joints[root * 3 + 2];
            for (joint_count_t joint = 0; joint < joints_; ++joint) {
                neutral_[joint * 3 + 0] -= root_x;
                neutral_[joint * 3 + 1] -= root_y;
                neutral_[joint * 3 + 2] -= root_z;
            }
        }
        for (joint_count_t joint = 0; joint < joints_; ++joint) {
            const int parent = skeleton.parents[joint];
            for (std::size_t axis = 0; axis < 3; ++axis) {
                const float value = neutral_[joint * 3 + axis];
                rel_[joint * 3 + axis] =
                    (parent < 0) ? value : (value - neutral_[static_cast<std::size_t>(parent) * 3 + axis]);
            }
        }
        global_rots_.resize(joints_);
        translations_.resize(joints_);
    }

    [[nodiscard]] std::span<const float> relative_offsets() const noexcept {
        return std::span<const float>(rel_.data(), rel_.size());
    }

    // Run one frame. Output pointers must address joints*9, joints*3, joints*3 floats.
    void run(const skeleton_data& skeleton,
             std::span<const float> local_joint_rots,
             std::span<const float> root_position,
             float* global_joint_rots_out,
             float* posed_joints_out,
             float* posed_joints_norootpos_out) {
        const vec3 root_translation{root_position[0], root_position[1], root_position[2]};
        for (joint_count_t joint = 0; joint < joints_; ++joint) {
            const mat3 local = mat3::from_row_major(local_joint_rots.data() + joint * kRotationStride);
            const int parent = skeleton.parents[joint];
            if (parent < 0) {
                global_rots_[joint] = local;
                translations_[joint] =
                    vec3{rel_[joint * 3 + 0], rel_[joint * 3 + 1], rel_[joint * 3 + 2]};
            } else {
                const std::size_t parent_index = static_cast<std::size_t>(parent);
                const mat3& parent_rotation = global_rots_[parent_index];
                global_rots_[joint] = mat3_mul(parent_rotation, local);
                const vec3 offset{rel_[joint * 3 + 0], rel_[joint * 3 + 1], rel_[joint * 3 + 2]};
                translations_[joint] = mat3_vec3_mul(parent_rotation, offset) + translations_[parent_index];
            }
            global_rots_[joint].store_row_major(global_joint_rots_out + joint * kRotationStride);
            const vec3 noroot_position = translations_[joint];
            const vec3 world_position = noroot_position + root_translation;
            posed_joints_out[joint * 3 + 0] = world_position.x;
            posed_joints_out[joint * 3 + 1] = world_position.y;
            posed_joints_out[joint * 3 + 2] = world_position.z;
            posed_joints_norootpos_out[joint * 3 + 0] = noroot_position.x;
            posed_joints_norootpos_out[joint * 3 + 1] = noroot_position.y;
            posed_joints_norootpos_out[joint * 3 + 2] = noroot_position.z;
        }
    }

  private:
    joint_count_t joints_;
    std::vector<float> neutral_;
    std::vector<float> rel_;
    std::vector<mat3> global_rots_;
    std::vector<vec3> translations_;
};

} // namespace

fk_output forward_kinematics(const skeleton_data& skeleton,
                             std::span<const float> local_joint_rots,
                             std::span<const float> root_positions,
                             fk_options options) {
    validate_fk_skeleton(skeleton);
    const joint_count_t joints = skeleton.joints();
    const std::size_t rotation_stride = joints * kRotationStride;
    const std::size_t position_stride = joints * kPositionStride;
    if (rotation_stride == 0 || local_joint_rots.size() % rotation_stride != 0) {
        throw_rotation_size_error("forward_kinematics", "local_joint_rots", rotation_stride,
                                  local_joint_rots.size());
    }
    const std::size_t frames = local_joint_rots.size() / rotation_stride;
    if (root_positions.size() != frames * kPositionStride) {
        throw std::invalid_argument("forward_kinematics: root_positions must be [frames * 3]");
    }

    fk_output output;
    output.global_joint_rots.resize(frames * rotation_stride);
    output.posed_joints.resize(frames * position_stride);
    output.posed_joints_norootpos.resize(frames * position_stride);

    fk_scratch scratch(skeleton, options);
    for (std::size_t frame = 0; frame < frames; ++frame) {
        scratch.run(skeleton,
                    local_joint_rots.subspan(frame * rotation_stride, rotation_stride),
                    root_positions.subspan(frame * kPositionStride, kPositionStride),
                    output.global_joint_rots.data() + frame * rotation_stride,
                    output.posed_joints.data() + frame * position_stride,
                    output.posed_joints_norootpos.data() + frame * position_stride);
    }
    return output;
}

fk_output forward_kinematics_from_axis_angle(const skeleton_data& skeleton,
                                             std::span<const float> local_axis_angle,
                                             std::span<const float> root_positions,
                                             fk_options options) {
    const joint_count_t joints = skeleton.joints();
    const std::size_t axis_stride = joints * kPositionStride;
    if (axis_stride == 0 || local_axis_angle.size() % axis_stride != 0) {
        throw std::invalid_argument("forward_kinematics_from_axis_angle: local_axis_angle must be [frames * J * 3]");
    }
    const std::size_t frames = local_axis_angle.size() / axis_stride;
    std::vector<float> local_joint_rots(frames * joints * kRotationStride);
    for (std::size_t index = 0; index < frames * joints; ++index) {
        const vec3 axis_angle{
            local_axis_angle[index * 3 + 0],
            local_axis_angle[index * 3 + 1],
            local_axis_angle[index * 3 + 2],
        };
        axis_angle_to_matrix(axis_angle).store_row_major(local_joint_rots.data() + index * kRotationStride);
    }
    return forward_kinematics(skeleton, local_joint_rots, root_positions, options);
}

void forward_kinematics_frame(const skeleton_data& skeleton,
                              std::span<const float> local_joint_rots,
                              std::span<const float> root_position,
                              float* global_joint_rots_out,
                              float* posed_joints_out,
                              float* posed_joints_norootpos_out,
                              fk_options options) {
    validate_fk_skeleton(skeleton);
    const joint_count_t joints = skeleton.joints();
    if (local_joint_rots.size() != joints * kRotationStride) {
        throw std::invalid_argument("forward_kinematics_frame: local_joint_rots must be [J * 9]");
    }
    if (root_position.size() != kPositionStride) {
        throw std::invalid_argument("forward_kinematics_frame: root_position must be [3]");
    }
    if (global_joint_rots_out == nullptr || posed_joints_out == nullptr || posed_joints_norootpos_out == nullptr) {
        throw std::invalid_argument("forward_kinematics_frame: null output pointer");
    }
    fk_scratch scratch(skeleton, options);
    scratch.run(skeleton, local_joint_rots, root_position, global_joint_rots_out, posed_joints_out,
                posed_joints_norootpos_out);
}

void global_rots_to_local_rots(const skeleton_data& skeleton,
                               std::span<const float> global_joint_rots,
                               std::span<float> local_joint_rots_out) {
    validate_parent_hierarchy(skeleton, "global_rots_to_local_rots");
    const joint_count_t joints = skeleton.joints();
    const std::size_t rotation_stride = joints * kRotationStride;
    if (global_joint_rots.size() % rotation_stride != 0 || local_joint_rots_out.size() != global_joint_rots.size()) {
        throw std::invalid_argument("global_rots_to_local_rots: expected matching [frames * J * 9] buffers");
    }
    const std::size_t frames = global_joint_rots.size() / rotation_stride;
    for (std::size_t frame = 0; frame < frames; ++frame) {
        const float* frame_global = global_joint_rots.data() + frame * rotation_stride;
        float* frame_local = local_joint_rots_out.data() + frame * rotation_stride;
        for (joint_count_t joint = 0; joint < joints; ++joint) {
            const mat3 global = mat3::from_row_major(frame_global + joint * kRotationStride);
            const int parent = skeleton.parents[joint];
            mat3 parent_rotation = mat3::identity();
            if (parent >= 0) {
                parent_rotation =
                    mat3::from_row_major(frame_global + static_cast<std::size_t>(parent) * kRotationStride);
            }
            mat3_mul(transpose(parent_rotation), global).store_row_major(frame_local + joint * kRotationStride);
        }
    }
}

float compute_heading_angle(const skeleton_data& skeleton, std::span<const float> posed_joints_one_frame) {
    validate_hip_indices(skeleton, "compute_heading_angle");
    const joint_count_t joints = skeleton.joints();
    if (posed_joints_one_frame.size() != joints * kPositionStride) {
        throw std::invalid_argument("compute_heading_angle: posed_joints must be [J * 3]");
    }
    const std::size_t right = static_cast<std::size_t>(skeleton.hip_indices[0]);
    const std::size_t left = static_cast<std::size_t>(skeleton.hip_indices[1]);
    const vec3 right_hip{
        posed_joints_one_frame[right * 3 + 0],
        posed_joints_one_frame[right * 3 + 1],
        posed_joints_one_frame[right * 3 + 2],
    };
    const vec3 left_hip{
        posed_joints_one_frame[left * 3 + 0],
        posed_joints_one_frame[left * 3 + 1],
        posed_joints_one_frame[left * 3 + 2],
    };
    return heading_angle(right_hip, left_hip);
}

std::vector<float> compute_heading_angles(const skeleton_data& skeleton, std::span<const float> posed_joints) {
    validate_hip_indices(skeleton, "compute_heading_angles");
    const joint_count_t joints = skeleton.joints();
    const std::size_t position_stride = joints * kPositionStride;
    if (position_stride == 0 || posed_joints.size() % position_stride != 0) {
        throw std::invalid_argument("compute_heading_angles: posed_joints must be [frames * J * 3]");
    }
    const std::size_t frames = posed_joints.size() / position_stride;
    std::vector<float> headings(frames);
    for (std::size_t frame = 0; frame < frames; ++frame) {
        headings[frame] = compute_heading_angle(skeleton, posed_joints.subspan(frame * position_stride, position_stride));
    }
    return headings;
}

std::vector<float> compute_global_root_headings(const skeleton_data& skeleton, std::span<const float> posed_joints) {
    validate_hip_indices(skeleton, "compute_global_root_headings");
    const std::vector<float> headings = compute_heading_angles(skeleton, posed_joints);
    std::vector<float> cos_sin(headings.size() * 2);
    for (std::size_t frame = 0; frame < headings.size(); ++frame) {
        cos_sin[frame * 2 + 0] = std::cos(headings[frame]);
        cos_sin[frame * 2 + 1] = std::sin(headings[frame]);
    }
    return cos_sin;
}

} // namespace kimodo::detail
