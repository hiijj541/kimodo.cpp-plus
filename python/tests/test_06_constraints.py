"""Smoke test 06: all 7 upstream constraint types -> conditioning tensors.

This is the reference behaviour downstream C++ conditioning / parity work must match:
  load_constraints_lst -> ConstraintWriters -> KimodoMotionRep.create_conditions.
"""
import json

import numpy as np
import pytest
import torch

from kimodo.constraints import (
    TYPE_TO_CLASS,
    EndEffectorConstraintSet,
    FullBodyConstraintSet,
    Root2DConstraintSet,
    create_pairs,
    load_constraints_lst,
    save_constraints_lst,
)
from kimodo.geometry import matrix_to_cont6d
from kimodo.motion_rep import KimodoMotionRep

SOMA_EE = "kimodo-soma-rp/04_ee_constraint/constraints.json"
SOMA_FULLBODY = "kimodo-soma-rp/03_full_body_keyframes/constraints.json"
SOMA_ROOT2D = "kimodo-soma-rp/05_root_path/constraints.json"
SOMA_MIXED = "kimodo-soma-rp/07_mixed_constraints/constraints.json"
G1_EE = "kimodo-g1-rp/04_ee_constraint/constraints.json"


def _load(demo_root, rel, skeleton):
    return load_constraints_lst(str(demo_root / rel), skeleton)


def _expected_mask_blocks(constraint, num_frames):
    """Expected number of masked cells per feature block for one constraint."""
    num_key = len(constraint.frame_indices)
    counts = {}
    if isinstance(constraint, (FullBodyConstraintSet, EndEffectorConstraintSet)):
        counts["smooth_root_pos"] = 3 * num_key  # x/z from smooth root + y from root_y_pos
        counts["global_root_heading"] = 2 * num_key
    elif isinstance(constraint, Root2DConstraintSet):
        counts["smooth_root_pos"] = 2 * num_key  # only x/z
        if constraint.global_root_heading is not None:
            counts["global_root_heading"] = 2 * num_key
    if isinstance(constraint, FullBodyConstraintSet):
        counts["local_joints_positions"] = 3 * num_key * constraint.skeleton.nbjoints
    elif isinstance(constraint, EndEffectorConstraintSet):
        counts["local_joints_positions"] = 3 * num_key * len(constraint.pos_indices)
        counts["global_rot_data"] = 6 * num_key * len(constraint.rot_indices)
    return counts


def _check_observed(constraint, observed, mask, rep):
    """Verify the observed cells and mask for a single constraint (upstream semantics)."""
    slices = rep.slice_dict
    frames = constraint.frame_indices
    assert frames.dtype in (torch.int64, torch.int32)
    assert int(mask.sum()) == sum(_expected_mask_blocks(constraint, None).values())

    smooth = observed[frames, slices["smooth_root_pos"]]
    xz = smooth[:, [0, 2]]
    assert torch.allclose(xz, constraint.smooth_root_2d.float(), atol=1e-6)
    assert mask[frames, slices["smooth_root_pos"]][:, [0, 2]].all()

    if isinstance(constraint, Root2DConstraintSet):
        if constraint.global_root_heading is None:
            assert not mask[frames, slices["global_root_heading"]].any()
            assert torch.equal(smooth[:, 1], torch.zeros(len(frames)))
        else:
            heading = observed[frames, slices["global_root_heading"]]
            assert torch.allclose(heading, constraint.global_root_heading.float(), atol=1e-6)
            assert mask[frames, slices["global_root_heading"]].all()
        return

    # FullBodyConstraintSet / EndEffectorConstraintSet share these fields
    assert torch.allclose(smooth[:, 1], constraint.root_y_pos.float(), atol=1e-6)
    heading = observed[frames, slices["global_root_heading"]]
    assert torch.allclose(heading, constraint.global_root_heading.float(), atol=1e-6)
    assert mask[frames, slices["global_root_heading"]].all()

    # local joint positions: global positions minus the observed smooth root (y=0)
    reference = torch.stack([constraint.smooth_root_2d[:, 0], torch.zeros(len(frames)), constraint.smooth_root_2d[:, 1]], -1)
    if isinstance(constraint, FullBodyConstraintSet):
        pos_indices = torch.arange(constraint.skeleton.nbjoints)
    else:
        pos_indices = constraint.pos_indices
    stride = 3
    cols = []
    for joint in pos_indices.tolist():
        cols += [slices["local_joints_positions"].start + joint * stride + k for k in range(stride)]
    got = observed[frames][:, cols]
    expected = (constraint.global_joints_positions[:, pos_indices] - reference[:, None, :]).reshape(len(frames), -1)
    assert torch.allclose(got, expected, atol=1e-5), float((got - expected).abs().max())

    if isinstance(constraint, EndEffectorConstraintSet):
        stride_rot = 6
        cols_rot = []
        for joint in constraint.rot_indices.tolist():
            cols_rot += [slices["global_rot_data"].start + joint * stride_rot + k for k in range(stride_rot)]
        got_rot = observed[frames][:, cols_rot]
        expected_rot = matrix_to_cont6d(constraint.global_joints_rots[:, constraint.rot_indices]).reshape(len(frames), -1)
        assert torch.allclose(got_rot, expected_rot, atol=1e-5), float((got_rot - expected_rot).abs().max())
    else:
        assert not mask[:, slices["global_rot_data"]].any()


def test_demo_constraints_load(demo_root, sk30, sk34):
    for rel, skeleton in (
        (SOMA_EE, sk30),
        (SOMA_FULLBODY, sk30),
        (SOMA_ROOT2D, sk30),
        (SOMA_MIXED, sk30),
        (G1_EE, sk34),
    ):
        constraints = _load(demo_root, rel, skeleton)
        assert constraints, rel
        for constraint in constraints:
            assert type(constraint) is TYPE_TO_CLASS[constraint.name]
            assert constraint.frame_indices.numel() > 0
            assert torch.isfinite(constraint.smooth_root_2d).all()
            if hasattr(constraint, "global_joints_positions"):
                assert torch.isfinite(constraint.global_joints_positions).all()
                assert torch.isfinite(constraint.global_joints_rots).all()


def test_all_seven_constraint_types(demo_root, sk30):
    """root2d, fullbody, left/right-hand, left/right-foot, end-effector."""
    rep = KimodoMotionRep(sk30, fps=30)
    loaded = _load(demo_root, SOMA_EE, sk30)
    single = {c.name: c for c in loaded}
    fullbody = _load(demo_root, SOMA_FULLBODY, sk30)[0]
    root2d = _load(demo_root, SOMA_ROOT2D, sk30)[0]
    # base EndEffectorConstraintSet: re-label a loaded hand constraint dict
    with open(demo_root / SOMA_EE, encoding="utf-8") as handle:
        raw = json.load(handle)
    ee_dict = dict(raw[2])  # left-hand
    ee_dict["type"] = "end-effector"
    ee_dict["joint_names"] = ["LeftHand"]
    ee = EndEffectorConstraintSet.from_dict(sk30, ee_dict)

    constraints = {
        "root2d": root2d,
        "fullbody": fullbody,
        "left-hand": single["left-hand"],
        "right-hand": single["right-hand"],
        "left-foot": single["left-foot"],
        "right-foot": single["right-foot"],
        "end-effector": ee,
    }
    assert set(constraints) == set(TYPE_TO_CLASS)
    for name, constraint in constraints.items():
        assert constraint.name == name
        num_frames = int(constraint.frame_indices.max()) + 1
        observed, mask = rep.create_conditions_from_constraints(
            [constraint], num_frames, to_normalize=False, device="cpu"
        )
        assert tuple(observed.shape) == (num_frames, rep.motion_rep_dim)
        assert mask.dtype == torch.bool
        _check_observed(constraint, observed, mask, rep)
        # no rows outside the constrained frames are touched
        unconstrained = mask.clone()
        unconstrained[constraint.frame_indices] = False
        assert not unconstrained.any(), name


def test_demo_list_combined(demo_root, sk30):
    rep = KimodoMotionRep(sk30, fps=30)
    constraints = _load(demo_root, SOMA_EE, sk30)
    observed, mask = rep.create_conditions_from_constraints(constraints, 151, to_normalize=False, device="cpu")
    # frames 28 and 94 are constrained by all four EE constraints
    assert set(torch.where(mask.any(-1))[0].tolist()) == {28, 94}
    # expected union of the four single-constraint masks (deduplicated cells)
    union = torch.zeros_like(mask)
    for constraint in constraints:
        _, single_mask = rep.create_conditions_from_constraints([constraint], 151, to_normalize=False, device="cpu")
        union |= single_mask
    assert torch.equal(mask, union)


def test_global_positions_without_smooth_root_raises(sk30):
    """Upstream guard: constraining global positions requires the smooth root too."""
    rep = KimodoMotionRep(sk30, fps=30)
    num_frames, frames = 10, torch.tensor([3, 4])
    positions = torch.randn(len(frames), sk30.nbjoints, 3)
    pairs = create_pairs(frames, torch.arange(sk30.nbjoints))
    index_dict = {"global_joints_positions": [pairs]}
    data_dict = {"global_joints_positions": [positions.reshape(-1, 3)]}
    with pytest.raises(ValueError, match="smooth root should also be constrained"):
        rep.create_conditions(index_dict, data_dict, num_frames, to_normalize=False, device="cpu")


def test_save_load_roundtrip(demo_root, sk30, sk34, tmp_path):
    for rel, skeleton in ((SOMA_EE, sk30), (SOMA_MIXED, sk30), (G1_EE, sk34)):
        constraints = _load(demo_root, rel, skeleton)
        path = tmp_path / "constraints.json"
        assert save_constraints_lst(str(path), constraints) is not None
        reloaded = load_constraints_lst(str(path), skeleton)
        assert len(reloaded) == len(constraints)
        for original, again in zip(constraints, reloaded):
            assert torch.equal(original.frame_indices, again.frame_indices)
            assert torch.allclose(original.smooth_root_2d, again.smooth_root_2d, atol=1e-6)
            if hasattr(original, "global_joints_positions"):
                assert torch.allclose(original.global_joints_positions, again.global_joints_positions, atol=1e-4)
                assert torch.allclose(original.global_joints_rots, again.global_joints_rots, atol=1e-4)


def test_soma30_constraints_on_soma77(demo_root, sk77):
    constraints = _load(demo_root, SOMA_EE, sk77)
    rep = KimodoMotionRep(sk77, fps=30)
    observed, mask = rep.create_conditions_from_constraints(constraints, 151, to_normalize=False, device="cpu")
    assert tuple(observed.shape) == (151, rep.motion_rep_dim)
    assert int(observed.shape[1]) == 9 + 12 * 77
    # per frame: smooth root 3 + heading 2 + 2 feet*(3 joints*3 pos + 6 rot) + 2 hands*(25 joints*3 + 6)
    per_frame = 3 + 2 + 2 * (3 * 3 + 6) + 2 * (25 * 3 + 6)
    expected = 2 * per_frame
    assert int(mask.sum()) == expected, (int(mask.sum()), expected)
    for constraint in constraints:
        assert constraint.skeleton.nbjoints == 77
        assert int(constraint.global_joints_positions.shape[1]) == 77


def test_crop_move(demo_root, sk30):
    constraints = _load(demo_root, SOMA_EE, sk30)
    constraint = constraints[0]
    cropped = constraint.crop_move(0, 50)
    assert cropped.frame_indices.tolist() == [28]
    assert tuple(cropped.global_joints_positions.shape)[0] == 1
    assert tuple(cropped.smooth_root_2d.shape) == (1, 2)
    cropped_all = constraint.crop_move(0, 1000)
    assert torch.equal(cropped_all.frame_indices, constraint.frame_indices)
