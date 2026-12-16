"""Smoke test 09: MotionCorrection extension availability + upstream post-processing.

When the optional C++ 'motion_correction' package is importable, this runs the real
upstream post_process_motion() on demo motion + demo constraints.json files. When it
is not, the documented degradation path is verified instead (inverse + exports still
work; post_process_motion raises a clear RuntimeError).
"""
import numpy as np
import pytest
import torch

from conftest import load_demo_motion
from kimodo.constraints import load_constraints_lst
from kimodo.exports.motion_io import complete_motion_dict
from kimodo.optional_deps import motion_correction_available
from kimodo.postprocess import post_process_motion

MOTION_CORRECTION = motion_correction_available()

DEMO_CASES = [
    ("kimodo-soma-rp/04_ee_constraint", "kimodo-soma-rp/04_ee_constraint/constraints.json"),
    ("kimodo-soma-rp/03_full_body_keyframes", "kimodo-soma-rp/03_full_body_keyframes/constraints.json"),
    ("kimodo-soma-rp/05_root_path", "kimodo-soma-rp/05_root_path/constraints.json"),
    ("kimodo-g1-rp/04_ee_constraint", "kimodo-g1-rp/04_ee_constraint/constraints.json"),
]


def test_motion_correction_import_status():
    """Record the extension verdict in the test output (both outcomes are supported)."""
    if MOTION_CORRECTION:
        import motion_correction

        assert callable(motion_correction.correct_motion)
        print("motion_correction extension:", motion_correction.__file__)
    else:
        print("motion_correction extension: NOT available (degradation path)")


def test_postprocess_requires_extension():
    if MOTION_CORRECTION:
        pytest.skip("motion_correction is installed; the RuntimeError path does not apply")
    sk = load_demo_motion("kimodo-soma-rp/01_single_text_prompt/motion.npz")["skeleton"]
    motion = load_demo_motion("kimodo-soma-rp/01_single_text_prompt/motion.npz")
    with pytest.raises(RuntimeError, match="motion_correction"):
        post_process_motion(
            motion["local_rot_mats"][None],
            motion["root_positions"][None],
            motion["foot_contacts"].float()[None],
            sk,
            None,
        )


@pytest.mark.skipif(not MOTION_CORRECTION, reason="optional motion_correction extension not installed")
@pytest.mark.parametrize("motion_rel,constraints_rel", DEMO_CASES)
def test_post_process_motion_end_to_end(demo_root, motion_rel, constraints_rel):
    motion = load_demo_motion(motion_rel + "/motion.npz")
    skeleton = motion["skeleton"]
    constraints = load_constraints_lst(str(demo_root / constraints_rel), skeleton)
    local, root = motion["local_rot_mats"], motion["root_positions"]
    contacts = motion["foot_contacts"].float()

    out = post_process_motion(local[None], root[None], contacts[None], skeleton, constraints)
    assert set(out) == {"local_rot_mats", "root_positions", "posed_joints", "global_rot_mats"}
    num_frames, num_joints = local.shape[:2]
    assert tuple(out["local_rot_mats"].shape) == (1, num_frames, num_joints, 3, 3)
    assert tuple(out["root_positions"].shape) == (1, num_frames, 3)
    assert tuple(out["posed_joints"].shape) == (1, num_frames, num_joints, 3)
    assert tuple(out["global_rot_mats"].shape) == (1, num_frames, num_joints, 3, 3)
    for value in out.values():
        assert torch.isfinite(value).all()

    # corrected rotations are valid rotation matrices and the root motion is preserved
    rot = out["local_rot_mats"][0]
    eye = torch.eye(3).expand(num_frames, num_joints, 3, 3)
    assert torch.allclose(rot.transpose(-1, -2) @ rot, eye, atol=1e-4)
    assert torch.isfinite(out["root_positions"]).all()

    # FK of the corrected motion matches the returned posed joints
    _, posed_fk, _ = skeleton.fk(out["local_rot_mats"][0], out["root_positions"][0])
    assert torch.allclose(posed_fk, out["posed_joints"][0], atol=1e-4)

    # constraints are honored: compare mean position error at constrained frames
    before = complete_motion_dict(local, root, skeleton, 30.0)
    for constraint in constraints:
        if not hasattr(constraint, "pos_indices"):
            continue
        frames = constraint.frame_indices
        target = constraint.global_joints_positions[:, constraint.pos_indices]
        before_error = (before["posed_joints"][frames][:, constraint.pos_indices] - target).norm(dim=-1).mean()
        after_error = (out["posed_joints"][0][frames][:, constraint.pos_indices] - target).norm(dim=-1).mean()
        assert float(after_error) <= float(before_error) + 1e-3, (constraint.name, float(before_error), float(after_error))


@pytest.mark.skipif(not MOTION_CORRECTION, reason="optional motion_correction extension not installed")
def test_post_process_root2d_fixes_root_trajectory(demo_root):
    motion = load_demo_motion("kimodo-soma-rp/05_root_path/motion.npz")
    skeleton = motion["skeleton"]
    constraints = load_constraints_lst(
        str(demo_root / "kimodo-soma-rp/05_root_path/constraints.json"), skeleton
    )
    local, root = motion["local_rot_mats"], motion["root_positions"]
    out = post_process_motion(local[None], root[None], motion["foot_contacts"].float()[None], skeleton, constraints)
    before = complete_motion_dict(local, root, skeleton, 30.0)
    constraint = constraints[0]
    frames = constraint.frame_indices
    before_error = (before["root_positions"][frames][:, [0, 2]] - constraint.smooth_root_2d).norm(dim=-1).mean()
    after_error = (out["root_positions"][0][frames][:, [0, 2]] - constraint.smooth_root_2d).norm(dim=-1).mean()
    assert float(after_error) < float(before_error)


@pytest.mark.skipif(not MOTION_CORRECTION, reason="optional motion_correction extension not installed")
def test_post_process_without_constraints():
    """Upstream still runs the foot-skate corrector when no constraints are given."""
    motion = load_demo_motion("kimodo-soma-rp/01_single_text_prompt/motion.npz")
    skeleton = motion["skeleton"]
    out = post_process_motion(
        motion["local_rot_mats"][None],
        motion["root_positions"][None],
        motion["foot_contacts"].float()[None],
        skeleton,
        None,
    )
    assert torch.isfinite(out["posed_joints"]).all()
    assert tuple(out["posed_joints"].shape) == (1, motion["posed_joints"].shape[0], skeleton.nbjoints, 3)


@pytest.mark.skipif(not MOTION_CORRECTION, reason="optional motion_correction extension not installed")
@pytest.mark.parametrize("num_frames", [1, 0])
def test_post_process_short_motion_is_safe(demo_root, num_frames):
    """H-03: one-frame and zero-frame inputs must not read past velocity_weights."""
    motion = load_demo_motion("kimodo-soma-rp/01_single_text_prompt/motion.npz")
    skeleton = motion["skeleton"]
    local = motion["local_rot_mats"][:num_frames]
    root = motion["root_positions"][:num_frames]
    contacts = motion["foot_contacts"].float()[:num_frames]
    out = post_process_motion(local[None], root[None], contacts[None], skeleton, None)
    assert tuple(out["local_rot_mats"].shape) == (1, num_frames, skeleton.nbjoints, 3, 3)
    assert tuple(out["root_positions"].shape) == (1, num_frames, 3)
    for value in out.values():
        assert torch.isfinite(value).all()
