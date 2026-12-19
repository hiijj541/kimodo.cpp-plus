"""Regression tests for multi-constraint post-processing target extraction.

The vendored upstream ``extract_input_motion_from_constraints`` used to write the
complete joint pose of every end-effector constraint into the target buffers.
When two constraints addressed the same frames, the later constraint replaced
the other constraint's limb target.  These tests build small synthetic
end-effector and full-body constraints on top of an upstream demo motion and
verify that targets merge by limb scope and deterministic priority.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import load_demo_motion
from kimodo.constraints import (
    EndEffectorConstraintSet,
    FullBodyConstraintSet,
    LeftFootConstraintSet,
    LeftHandConstraintSet,
    RightFootConstraintSet,
    RightHandConstraintSet,
    Root2DConstraintSet,
)
from kimodo.geometry import axis_angle_to_matrix, matrix_to_quaternion
from kimodo.optional_deps import motion_correction_available
from kimodo.postprocess import (
    _constraint_order_key,
    extract_input_motion_from_constraints,
    post_process_motion,
)
from kimodo.skeleton import build_skeleton

NUM_FRAMES = 64
KEY_FRAMES = [8, 25, 42, 55]


@pytest.fixture(scope="module")
def base_soma_motion():
    motion = load_demo_motion("kimodo-soma-rp/01_single_text_prompt/motion.npz")
    skeleton_30 = motion["skeleton"]
    skeleton_77 = build_skeleton(77)
    local_rotations_77 = skeleton_30.to_SOMASkeleton77(
        motion["local_rot_mats"][:NUM_FRAMES].clone()
    )
    return {
        "skeleton": skeleton_77,
        "local_rot_mats": local_rotations_77,
        "root_positions": motion["root_positions"][:NUM_FRAMES].clone(),
        "foot_contacts": motion["foot_contacts"][:NUM_FRAMES].clone(),
    }


def _axis_rotation(angle: float) -> torch.Tensor:
    axis_angle = torch.tensor([[0.0, 0.0, angle]], dtype=torch.float32)
    return axis_angle_to_matrix(axis_angle)[0]


def _modify_local_rotations(
    base_local_rotations: torch.Tensor,
    frames: list[int],
    joint_indices: list[int],
    angles: list[float],
) -> torch.Tensor:
    local_rotations = base_local_rotations.clone()
    for frame, angle in zip(frames, angles):
        rotation = _axis_rotation(angle)
        for joint_index in joint_indices:
            local_rotations[frame, joint_index] = rotation @ local_rotations[frame, joint_index]
    return local_rotations


def _build_end_effector_constraint(
    constraint_class,
    skeleton,
    frames: list[int],
    local_rotations: torch.Tensor,
    root_positions: torch.Tensor,
    smooth_root_2d: torch.Tensor,
    *,
    joint_names: list[str] | None = None,
):
    global_rots, posed_joints, _ = skeleton.fk(local_rotations, root_positions)
    frame_tensor = torch.tensor(frames, dtype=torch.long)
    kwargs = {}
    if joint_names is not None:
        kwargs["joint_names"] = joint_names
    return constraint_class(
        skeleton,
        frame_tensor,
        global_joints_positions=posed_joints[frame_tensor],
        global_joints_rots=global_rots[frame_tensor],
        smooth_root_2d=smooth_root_2d[frame_tensor],
        **kwargs,
    )


def _build_arm_constraints(base_soma_motion):
    skeleton = base_soma_motion["skeleton"]
    local_rotations = base_soma_motion["local_rot_mats"]
    root_positions = base_soma_motion["root_positions"]
    smooth_root_2d = root_positions[:, [0, 2]]
    left_local = _modify_local_rotations(
        local_rotations, KEY_FRAMES, [12, 13], [0.9 * (-1) ** index for index in range(len(KEY_FRAMES))]
    )
    right_local = _modify_local_rotations(
        local_rotations, KEY_FRAMES, [40, 41], [-0.9 * (-1) ** index for index in range(len(KEY_FRAMES))]
    )
    left_constraint = _build_end_effector_constraint(
        LeftHandConstraintSet, skeleton, KEY_FRAMES, left_local, root_positions, smooth_root_2d
    )
    right_constraint = _build_end_effector_constraint(
        RightHandConstraintSet, skeleton, KEY_FRAMES, right_local, root_positions, smooth_root_2d
    )
    return {
        "skeleton": skeleton,
        "left_constraint": left_constraint,
        "right_constraint": right_constraint,
        "left_local_rotations": left_local,
        "right_local_rotations": right_local,
        "smooth_root_2d": smooth_root_2d,
    }


def _local_quaternions(skeleton, constraint) -> torch.Tensor:
    local_rotations = skeleton.global_rots_to_local_rots(constraint.global_joints_rots)
    return matrix_to_quaternion(local_rotations)


def test_extract_end_effector_targets_preserves_both_arms_independent_of_order(base_soma_motion):
    fixture = _build_arm_constraints(base_soma_motion)
    skeleton = fixture["skeleton"]
    left_constraint = fixture["left_constraint"]
    right_constraint = fixture["right_constraint"]

    hip_forward, rotations_forward = extract_input_motion_from_constraints(
        [left_constraint, right_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    hip_reverse, rotations_reverse = extract_input_motion_from_constraints(
        [right_constraint, left_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    assert torch.equal(hip_forward, hip_reverse)
    assert torch.equal(rotations_forward, rotations_reverse)

    left_quaternions = _local_quaternions(skeleton, left_constraint)
    right_quaternions = _local_quaternions(skeleton, right_constraint)
    assert not torch.allclose(left_quaternions[:, 12], right_quaternions[:, 12], atol=1e-4)
    assert not torch.allclose(left_quaternions[:, 40], right_quaternions[:, 40], atol=1e-4)

    frames = torch.tensor(KEY_FRAMES, dtype=torch.long)
    for joint_index in (11, 12, 13, 14):
        assert torch.allclose(
            rotations_forward[frames, joint_index], left_quaternions[:, joint_index], atol=1e-6
        )
    for joint_index in (39, 40, 41, 42):
        assert torch.allclose(
            rotations_forward[frames, joint_index], right_quaternions[:, joint_index], atol=1e-6
        )


def test_single_end_effector_writes_only_its_limb_ancestors(base_soma_motion):
    fixture = _build_arm_constraints(base_soma_motion)
    skeleton = fixture["skeleton"]
    left_constraint = fixture["left_constraint"]
    hip_translations, rotations = extract_input_motion_from_constraints(
        [left_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    frames = torch.tensor(KEY_FRAMES, dtype=torch.long)
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=rotations.dtype)
    for joint_index in (39, 40, 41, 42):
        assert torch.equal(rotations[frames, joint_index], identity.expand(len(KEY_FRAMES), 4))
    left_quaternions = _local_quaternions(skeleton, left_constraint)
    assert torch.allclose(rotations[frames, 12], left_quaternions[:, 12], atol=1e-6)
    root_positions = left_constraint.global_joints_positions[:, skeleton.root_idx]
    assert torch.equal(hip_translations[frames], root_positions)


def test_empty_constraint_list_returns_zero_translation_and_identity_rotation(base_soma_motion):
    skeleton = base_soma_motion["skeleton"]
    hip_translations, rotations = extract_input_motion_from_constraints(
        [], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    assert torch.count_nonzero(hip_translations) == 0
    assert torch.equal(rotations[..., 0], torch.ones(NUM_FRAMES, skeleton.nbjoints))
    assert torch.count_nonzero(rotations[..., 1:]) == 0


@pytest.mark.skipif(not motion_correction_available(), reason="motion_correction extension not installed")
def test_post_process_keeps_both_arm_targets_and_is_order_independent(base_soma_motion):
    fixture = _build_arm_constraints(base_soma_motion)
    skeleton = fixture["skeleton"]
    left_constraint = fixture["left_constraint"]
    right_constraint = fixture["right_constraint"]
    base_motion = base_soma_motion

    forward = post_process_motion(
        base_motion["local_rot_mats"][None],
        base_motion["root_positions"][None],
        base_motion["foot_contacts"][None],
        skeleton,
        [left_constraint, right_constraint],
    )
    reverse = post_process_motion(
        base_motion["local_rot_mats"][None],
        base_motion["root_positions"][None],
        base_motion["foot_contacts"][None],
        skeleton,
        [right_constraint, left_constraint],
    )
    for key in ("local_rot_mats", "root_positions", "posed_joints", "global_rot_mats"):
        assert torch.equal(forward[key], reverse[key]), key

    for frame_position, frame in enumerate(KEY_FRAMES):
        left_error = float(
            (
                forward["posed_joints"][0, frame, 14]
                - left_constraint.global_joints_positions[frame_position, 14]
            ).norm()
        )
        right_error = float(
            (
                forward["posed_joints"][0, frame, 42]
                - right_constraint.global_joints_positions[frame_position, 42]
            ).norm()
        )
        assert left_error < 0.12, (frame, left_error)
        assert right_error < 0.12, (frame, right_error)


@pytest.mark.skipif(not motion_correction_available(), reason="motion_correction extension not installed")
def test_single_arm_constraint_still_enforces_its_target(base_soma_motion):
    fixture = _build_arm_constraints(base_soma_motion)
    skeleton = fixture["skeleton"]
    left_constraint = fixture["left_constraint"]
    output = post_process_motion(
        base_soma_motion["local_rot_mats"][None],
        base_soma_motion["root_positions"][None],
        base_soma_motion["foot_contacts"][None],
        skeleton,
        [left_constraint],
    )
    for frame_position, frame in enumerate(KEY_FRAMES):
        error = float(
            (
                output["posed_joints"][0, frame, 14]
                - left_constraint.global_joints_positions[frame_position, 14]
            ).norm()
        )
        assert error < 0.12, (frame, error)


def test_extract_foot_constraints_preserves_both_legs_independent_of_order(base_soma_motion):
    skeleton = base_soma_motion["skeleton"]
    local_rotations = base_soma_motion["local_rot_mats"]
    root_positions = base_soma_motion["root_positions"]
    smooth_root_2d = root_positions[:, [0, 2]]
    left_local = _modify_local_rotations(
        local_rotations, KEY_FRAMES, [67, 68], [0.6] * len(KEY_FRAMES)
    )
    right_local = _modify_local_rotations(
        local_rotations, KEY_FRAMES, [72, 73], [-0.6] * len(KEY_FRAMES)
    )
    left_constraint = _build_end_effector_constraint(
        LeftFootConstraintSet, skeleton, KEY_FRAMES, left_local, root_positions, smooth_root_2d
    )
    right_constraint = _build_end_effector_constraint(
        RightFootConstraintSet, skeleton, KEY_FRAMES, right_local, root_positions, smooth_root_2d
    )

    hip_forward, rotations_forward = extract_input_motion_from_constraints(
        [left_constraint, right_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    hip_reverse, rotations_reverse = extract_input_motion_from_constraints(
        [right_constraint, left_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    assert torch.equal(hip_forward, hip_reverse)
    assert torch.equal(rotations_forward, rotations_reverse)

    left_quaternions = _local_quaternions(skeleton, left_constraint)
    right_quaternions = _local_quaternions(skeleton, right_constraint)
    frames = torch.tensor(KEY_FRAMES, dtype=torch.long)
    for joint_index in (67, 68, 69):
        assert torch.allclose(
            rotations_forward[frames, joint_index], left_quaternions[:, joint_index], atol=1e-6
        )
    for joint_index in (72, 73, 74):
        assert torch.allclose(
            rotations_forward[frames, joint_index], right_quaternions[:, joint_index], atol=1e-6
        )


def test_generic_end_effector_subset_uses_the_same_merge_scope(base_soma_motion):
    fixture = _build_arm_constraints(base_soma_motion)
    skeleton = fixture["skeleton"]
    base_motion = base_soma_motion
    smooth_root_2d = fixture["smooth_root_2d"]
    generic_constraint = _build_end_effector_constraint(
        EndEffectorConstraintSet,
        skeleton,
        KEY_FRAMES,
        fixture["left_local_rotations"],
        base_motion["root_positions"],
        smooth_root_2d,
        joint_names=["LeftHand"],
    )
    hip_generic, rotations_generic = extract_input_motion_from_constraints(
        [generic_constraint, fixture["right_constraint"]], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    hip_typed, rotations_typed = extract_input_motion_from_constraints(
        [fixture["left_constraint"], fixture["right_constraint"]],
        skeleton,
        NUM_FRAMES,
        skeleton.nbjoints,
    )
    assert torch.equal(hip_generic, hip_typed)
    assert torch.equal(rotations_generic, rotations_typed)


def test_root_path_and_end_effector_merge_with_explicit_precedence(base_soma_motion):
    fixture = _build_arm_constraints(base_soma_motion)
    skeleton = fixture["skeleton"]
    left_constraint = fixture["left_constraint"]
    frames = torch.tensor(KEY_FRAMES, dtype=torch.long)
    root_offset = torch.tensor([0.25, 0.0, -0.1], dtype=torch.float32)
    smooth_root_2d = fixture["smooth_root_2d"][frames] + root_offset[[0, 2]]
    root_constraint = Root2DConstraintSet(skeleton, frames, smooth_root_2d)

    hip_a, rotations_a = extract_input_motion_from_constraints(
        [left_constraint, root_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    hip_b, rotations_b = extract_input_motion_from_constraints(
        [root_constraint, left_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    assert torch.equal(hip_a, hip_b)
    assert torch.equal(rotations_a, rotations_b)
    assert torch.equal(hip_a[frames, 0], smooth_root_2d[:, 0])
    assert torch.equal(hip_a[frames, 2], smooth_root_2d[:, 1])
    left_root_y = left_constraint.global_joints_positions[:, skeleton.root_idx, 1]
    assert torch.equal(hip_a[frames, 1], left_root_y)
    left_quaternions = _local_quaternions(skeleton, left_constraint)
    assert torch.allclose(rotations_a[frames, 12], left_quaternions[:, 12], atol=1e-6)


def test_full_body_and_end_effector_merge_with_explicit_precedence(base_soma_motion):
    fixture = _build_arm_constraints(base_soma_motion)
    skeleton = fixture["skeleton"]
    left_constraint = fixture["left_constraint"]
    frames = torch.tensor(KEY_FRAMES, dtype=torch.long)
    local_rotations = _modify_local_rotations(
        base_soma_motion["local_rot_mats"], KEY_FRAMES, [2], [0.5] * len(KEY_FRAMES)
    )
    shifted_root = base_soma_motion["root_positions"].clone()
    shifted_root[:, 1] = shifted_root[:, 1] + 0.2
    smooth_root_2d = shifted_root[:, [0, 2]]
    global_rots, posed_joints, _ = skeleton.fk(local_rotations, shifted_root)
    full_body_constraint = FullBodyConstraintSet(
        skeleton,
        frames,
        global_joints_positions=posed_joints[frames],
        global_joints_rots=global_rots[frames],
        smooth_root_2d=smooth_root_2d[frames],
    )

    hip_a, rotations_a = extract_input_motion_from_constraints(
        [left_constraint, full_body_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    hip_b, rotations_b = extract_input_motion_from_constraints(
        [full_body_constraint, left_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    assert torch.equal(hip_a, hip_b)
    assert torch.equal(rotations_a, rotations_b)
    full_body_quaternions = _local_quaternions(skeleton, full_body_constraint)
    assert torch.equal(hip_a[frames], posed_joints[frames, skeleton.root_idx])
    assert torch.allclose(rotations_a[frames], full_body_quaternions, atol=1e-6)
    assert not torch.allclose(rotations_a[frames, 12], _local_quaternions(skeleton, left_constraint)[:, 12], atol=1e-4)


def test_conflicting_shared_ancestors_and_same_side_duplicates_resolve_deterministically(
    base_soma_motion,
):
    skeleton = base_soma_motion["skeleton"]
    local_rotations = base_soma_motion["local_rot_mats"]
    root_positions = base_soma_motion["root_positions"]
    smooth_root_2d = root_positions[:, [0, 2]]
    frames = torch.tensor(KEY_FRAMES, dtype=torch.long)

    left_local = _modify_local_rotations(
        local_rotations, KEY_FRAMES, [12, 13], [0.9] * len(KEY_FRAMES)
    )
    left_local = _modify_local_rotations(
        left_local, KEY_FRAMES, [1], [0.35] * len(KEY_FRAMES)
    )
    right_local = _modify_local_rotations(
        local_rotations, KEY_FRAMES, [40, 41], [-0.9] * len(KEY_FRAMES)
    )
    right_local = _modify_local_rotations(
        right_local, KEY_FRAMES, [1], [-0.35] * len(KEY_FRAMES)
    )
    left_constraint = _build_end_effector_constraint(
        LeftHandConstraintSet, skeleton, KEY_FRAMES, left_local, root_positions, smooth_root_2d
    )
    right_constraint = _build_end_effector_constraint(
        RightHandConstraintSet, skeleton, KEY_FRAMES, right_local, root_positions, smooth_root_2d
    )
    hip_forward, rotations_forward = extract_input_motion_from_constraints(
        [left_constraint, right_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    hip_reverse, rotations_reverse = extract_input_motion_from_constraints(
        [right_constraint, left_constraint], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    assert torch.equal(hip_forward, hip_reverse)
    assert torch.equal(rotations_forward, rotations_reverse)
    left_quaternions = _local_quaternions(skeleton, left_constraint)
    right_quaternions = _local_quaternions(skeleton, right_constraint)
    assert not torch.allclose(left_quaternions[:, 1], right_quaternions[:, 1], atol=1e-4)
    # right-hand sorts after left-hand, so it supplies the shared ancestor values.
    assert torch.allclose(rotations_forward[frames, 1], right_quaternions[:, 1], atol=1e-6)
    assert torch.allclose(rotations_forward[frames, 12], left_quaternions[:, 12], atol=1e-6)
    assert torch.allclose(rotations_forward[frames, 40], right_quaternions[:, 40], atol=1e-6)

    duplicate_a_local = _modify_local_rotations(
        local_rotations, KEY_FRAMES, [12], [0.4] * len(KEY_FRAMES)
    )
    duplicate_b_local = _modify_local_rotations(
        local_rotations, KEY_FRAMES, [12], [-0.4] * len(KEY_FRAMES)
    )
    duplicate_a = _build_end_effector_constraint(
        LeftHandConstraintSet,
        skeleton,
        KEY_FRAMES,
        duplicate_a_local,
        root_positions,
        smooth_root_2d,
    )
    duplicate_b = _build_end_effector_constraint(
        LeftHandConstraintSet,
        skeleton,
        KEY_FRAMES,
        duplicate_b_local,
        root_positions,
        smooth_root_2d,
    )
    _, duplicates_forward = extract_input_motion_from_constraints(
        [duplicate_a, duplicate_b], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    _, duplicates_reverse = extract_input_motion_from_constraints(
        [duplicate_b, duplicate_a], skeleton, NUM_FRAMES, skeleton.nbjoints
    )
    assert torch.equal(duplicates_forward, duplicates_reverse)
    winner = sorted([duplicate_a, duplicate_b], key=_constraint_order_key)[-1]
    winner_quaternions = _local_quaternions(skeleton, winner)
    assert torch.allclose(duplicates_forward[frames, 12], winner_quaternions[:, 12], atol=1e-6)
