// SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
// SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Exact C++ port of the upstream Kimodo skeleton forward kinematics.
//
// Reference: upstream kimodo/skeleton/kinematics.py fk(),
// batch_rigid_transform(), forward_kinematics() (and base.py SkeletonBase.fk),
// plus upstream kimodo/skeleton/transforms.py global_rots_to_local_rots() and
// kimodo/motion_rep/feature_utils.py compute_heading_angle().
//
// The port follows the upstream code as it actually executes, including the
// upstream quirk that the optional rest-pose local rotations are never applied
// (kinematics.fk reads skeleton.rest_local_rots, which SkeletonBase never sets;
// the g1 asset is registered as rest_pose_local_rot instead). The golden tests
// in tests/constraint/ prove this against the real upstream implementation.
//
// Data layout: all rotation buffers are row-major 3x3 matrices flattened to 9
// floats per joint, matching upstream torch tensors. All math is f32.

#pragma once

#include <span>
#include <vector>

#include "skeleton_data.hpp"

namespace kimodo::detail {

// Upstream fk(local_joint_rots, root_positions, skeleton, root_positions_is_global=True).
struct fk_options {
    // When true (the constraints path): neutral joints are recentered so that the
    // root joint sits at the origin and root_positions is a world-space translation.
    // When false, the root keeps its neutral position and root_positions is an
    // additional offset (upstream non-default mode).
    bool root_positions_is_global = true;
};

// Result of a batch forward-kinematics evaluation. Frame-major, then joint:
// element (frame, joint) of a rotation buffer starts at (frame * joints + joint) * 9.
struct fk_output {
    std::vector<float> global_joint_rots;       // [frames * J * 9] row-major 3x3
    std::vector<float> posed_joints;            // [frames * J * 3] world positions (root translated)
    std::vector<float> posed_joints_norootpos;  // [frames * J * 3] root at origin (or at its neutral position)
};

// Forward kinematics from local rotation matrices.
//
//   local_joint_rots: [frames * J * 9] row-major local 3x3 rotations.
//   root_positions:   [frames * 3].
//
// Throws std::invalid_argument on a size mismatch or a malformed hierarchy.
[[nodiscard]] fk_output forward_kinematics(const skeleton_data& skeleton,
                                           std::span<const float> local_joint_rots,
                                           std::span<const float> root_positions,
                                           fk_options options = {});

// Same, for local rotations given as axis-angle vectors [frames * J * 3], i.e.
// the constraints-JSON representation. Each vector is converted with the
// upstream Rodrigues conversion (math3d.hpp axis_angle_to_matrix) before FK.
[[nodiscard]] fk_output forward_kinematics_from_axis_angle(const skeleton_data& skeleton,
                                                           std::span<const float> local_axis_angle,
                                                           std::span<const float> root_positions,
                                                           fk_options options = {});

// Single-frame variant (no allocation for the outputs, scratch is heap-allocated
// internally). Pointers must address J*9 / J*3 / J*3 floats.
void forward_kinematics_frame(const skeleton_data& skeleton,
                              std::span<const float> local_joint_rots,
                              std::span<const float> root_position,
                              float* global_joint_rots_out,
                              float* posed_joints_out,
                              float* posed_joints_norootpos_out,
                              fk_options options = {});

// Exact port of upstream transforms.global_rots_to_local_rots():
//   parent = (root ? identity : global_rots[joint_parents[j]])
//   local  = transpose(parent) @ global
// global_joint_rots: [frames * J * 9], local_joint_rots_out: [frames * J * 9].
void global_rots_to_local_rots(const skeleton_data& skeleton,
                               std::span<const float> global_joint_rots,
                               std::span<float> local_joint_rots_out);

// Upstream feature_utils.compute_heading_angle() for one posed frame:
//   diff = posed[right_hip] - posed[left_hip]; heading = atan2(diff.z, -diff.x)
[[nodiscard]] float compute_heading_angle(const skeleton_data& skeleton,
                                          std::span<const float> posed_joints_one_frame);

// Batched heading angles, one per frame: [frames] radians.
// posed_joints: [frames * J * 3].
[[nodiscard]] std::vector<float> compute_heading_angles(const skeleton_data& skeleton,
                                                        std::span<const float> posed_joints);

// Same, in the upstream feature representation (cos, sin): [frames * 2].
[[nodiscard]] std::vector<float> compute_global_root_headings(const skeleton_data& skeleton,
                                                              std::span<const float> posed_joints);

} // namespace kimodo::detail
