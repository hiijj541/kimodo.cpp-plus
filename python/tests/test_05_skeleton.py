"""Smoke test 05: skeleton definitions, FK, SOMA 30<->77 expansion, BVH parsing."""
import numpy as np
import pytest
import torch

from kimodo.geometry import axis_angle_to_matrix
from kimodo.skeleton import build_skeleton
from kimodo.skeleton.bvh import parse_bvh_motion


def _random_local_rots(skeleton, num_frames, seed=0, scale=0.6):
    g = torch.Generator().manual_seed(seed)
    aa = torch.randn(num_frames, skeleton.nbjoints, 3, generator=g) * scale
    return axis_angle_to_matrix(aa)


def test_build_all_skeletons(sk22, sk30, sk34, sk77):
    for skeleton, expected in ((sk22, 22), (sk30, 30), (sk34, 34), (sk77, 77)):
        assert skeleton.nbjoints == expected
        assert skeleton.root_idx == 0
        assert tuple(skeleton.joint_parents.shape) == (expected,)
        assert int(skeleton.joint_parents[0]) == -1
        assert tuple(skeleton.neutral_joints.shape) == (expected, 3)


def test_fk_identity_matches_neutral(sk30):
    num_frames = 3
    local = torch.eye(3).expand(num_frames, sk30.nbjoints, 3, 3).contiguous()
    root = torch.zeros(num_frames, 3)
    global_rots, posed, posed_noroot = sk30.fk(local, root)
    assert tuple(global_rots.shape) == (num_frames, sk30.nbjoints, 3, 3)
    assert tuple(posed.shape) == (num_frames, sk30.nbjoints, 3)
    eye = torch.eye(3).expand(num_frames, sk30.nbjoints, 3, 3)
    assert torch.allclose(global_rots, eye, atol=1e-6)
    neutral = sk30.neutral_joints.float()
    expected = (neutral - neutral[sk30.root_idx])[None].expand(num_frames, -1, -1)
    assert torch.allclose(posed.float(), expected, atol=1e-5)
    assert torch.allclose(posed_noroot.float(), expected, atol=1e-5)


def test_fk_global_local_roundtrip(sk30):
    skew = build_skeleton(30)
    local = _random_local_rots(skew, 5, seed=11)
    root = torch.randn(5, 3, generator=torch.Generator().manual_seed(12))
    global_rots, posed, _ = skew.fk(local, root)
    local2 = skew.global_rots_to_local_rots(global_rots)
    assert torch.allclose(local2, local, atol=2e-5), float((local2 - local).abs().max())
    global_rots2, posed2, _ = skew.fk(local2, root)
    assert torch.allclose(posed2, posed, atol=1e-5)
    # float32 recomposition of the hierarchy can drift slightly; the pose is what matters
    assert torch.allclose(global_rots2, global_rots, atol=1e-4), float((global_rots2 - global_rots).abs().max())


def test_fk_root_translation_is_additive(sk34):
    local = _random_local_rots(sk34, 4, seed=21)
    root_zero = torch.zeros(4, 3)
    root = torch.randn(4, 3, generator=torch.Generator().manual_seed(22))
    _, posed0, noroot0 = sk34.fk(local, root_zero)
    _, posed1, noroot1 = sk34.fk(local, root)
    assert torch.allclose(noroot0, noroot1, atol=1e-5)
    assert torch.allclose(posed1, noroot1 + root[:, None], atol=1e-5)


def test_soma30_to_77_roundtrip(sk30, sk77):
    local30 = _random_local_rots(sk30, 3, seed=31)
    local77 = sk30.to_SOMASkeleton77(local30)
    assert tuple(local77.shape) == (3, 77, 3, 3)
    back = sk30.from_SOMASkeleton77(local77)
    assert torch.allclose(back, local30, atol=1e-6)
    # non-subset joints take the relaxed hands rest pose
    relaxed = sk77.relaxed_hands_rest_pose.float()
    subset = sk30.get_skel_slice(sk77)
    mask = torch.ones(77, dtype=torch.bool)
    mask[torch.tensor(subset)] = False
    assert torch.allclose(local77[:, mask], relaxed[None, mask].expand(3, -1, -1, -1), atol=1e-6)
    assert sk30.get_skel_slice(sk77) == [sk77.bone_index[name] for name in sk30.bone_order_names]


def test_output_to_SOMASkeleton77(sk30):
    num_frames = 4
    root = torch.randn(num_frames, 3, generator=torch.Generator().manual_seed(41))
    local = _random_local_rots(sk30, num_frames, seed=42)
    contacts = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=torch.float32)
    out = {"local_rot_mats": local, "root_positions": root, "foot_contacts": contacts}
    out77 = sk30.output_to_SOMASkeleton77(out)
    assert tuple(out77["local_rot_mats"].shape) == (num_frames, 77, 3, 3)
    assert tuple(out77["global_rot_mats"].shape) == (num_frames, 77, 3, 3)
    assert tuple(out77["posed_joints"].shape) == (num_frames, 77, 3)
    assert tuple(out77["foot_contacts"].shape) == (num_frames, 6)
    # 6-channel contacts: [L_heel, L_toe, L_toe_end, R_heel, R_toe, R_toe_end]
    expected = torch.cat([contacts[:, :2], contacts[:, 1:2], contacts[:, 2:4], contacts[:, 3:4]], dim=-1)
    assert torch.equal(out77["foot_contacts"], expected)
    # FK of the 77-joint local rotations matches the returned global data
    global_rots, posed, _ = sk30.somaskel77.fk(out77["local_rot_mats"], root)
    assert torch.allclose(global_rots, out77["global_rot_mats"], atol=1e-5)
    assert torch.allclose(posed, out77["posed_joints"], atol=1e-5)


def test_expand_joint_names(sk22, sk30, sk34, sk77):
    expected = {
        "somaskel30": {"LeftFoot": (["LeftFoot", "LeftToeBase"], ["LeftFoot"])},
        "somaskel77": {
            "LeftFoot": (["LeftFoot", "LeftToeBase", "LeftToeEnd"], ["LeftFoot"]),
            "LeftHand": (
                ["LeftHand"] + [n for n in sk77.left_hand_joint_names[1:]],
                ["LeftHand"],
            ),
        },
        "g1skel34": {
            "LeftFoot": (["left_ankle_roll_skel", "left_toe_base"], ["left_ankle_roll_skel"]),
            "RightHand": (["right_wrist_yaw_skel", "right_hand_roll_skel"], ["right_wrist_yaw_skel"]),
            "Hips": (["pelvis_skel"], ["pelvis_skel"]),
        },
        "smplx22": {"LeftFoot": (["left_ankle", "left_foot"], ["left_ankle"]), "RightHand": (["right_wrist"], ["right_wrist"])},
    }
    for skeleton in (sk30, sk77, sk34, sk22):
        for joint_name, (pos_names, rot_names) in expected[skeleton.name].items():
            rot, pos = skeleton.expand_joint_names([joint_name])
            assert pos == pos_names, (skeleton.name, joint_name, pos)
            assert rot == rot_names, (skeleton.name, joint_name, rot)
    # unknown base EE name raises
    with pytest.raises(ValueError):
        sk30.expand_joint_names(["LeftEyebrow"])


def test_standard_tpose_roundtrip(sk77):
    local = _random_local_rots(sk77, 3, seed=51)
    local_std, global_std = sk77.to_standard_tpose(local)
    assert tuple(local_std.shape) == tuple(local.shape)
    assert tuple(global_std.shape) == tuple(local.shape)
    # from_standard_tpose also returns (local_rot_mats, global_rot_mats)
    back, _ = sk77.from_standard_tpose(local_std)
    assert torch.allclose(back, local, atol=2e-4), float((back - local).abs().max())


def test_parse_bvh(skeleton_assets_root):
    path = skeleton_assets_root / "somaskel77" / "somaskel77_standard_tpose.bvh"
    local, root, fps = parse_bvh_motion(str(path))
    assert tuple(local.shape) == (1, 77, 3, 3)
    assert tuple(root.shape) == (1, 3)
    assert fps == pytest.approx(30.0)
    assert torch.isfinite(local).all() and torch.isfinite(root).all()
