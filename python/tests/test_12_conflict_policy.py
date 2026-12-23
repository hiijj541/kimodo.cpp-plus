"""Deterministic constraint-conflict ordering shared with C++ conditioning.

The canonical v2 payload digest is byte-identical to
src/constraint/constraint_priority.cpp; JSON-loaded constraints get the same
rank -> name -> joint_names -> digest order in Python post-processing and C++
conditioning (opt-in deterministic_priority policy).  These tests pin the
digest vectors, verify the order/winner selection for mixed and same-type
conflicts in both JSON orders/permutations, and optionally cross-check the C++
CLI when KMD_CONSTRAINT_DUMP is set.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from kimodo.constraints import load_constraints_lst
from kimodo.geometry import axis_angle_to_matrix, matrix_to_quaternion, quaternion_to_matrix
from kimodo.postprocess import (
    _constraint_content_digest,
    _constraint_order_key,
    extract_input_motion_from_constraints,
)
from kimodo.skeleton import build_skeleton

NUM_FRAMES = 6
FRAMES = [1, 3]
KEY_FRAMES_1 = [2]
JOINTS = 30


@pytest.fixture(scope="module")
def skeleton():
    return build_skeleton(30)


def _zero_aa(frames):
    return [[[0.0, 0.0, 0.0] for _ in range(JOINTS)] for _ in frames]


def _make(type_, frames, *, angle=0.0, root=(0.0, 0.9, 0.0), smooth=(0.0, 0.0),
          joint=13, joint_names=None, smooth_override=None, heading=None):
    data = {
        "type": type_,
        "frame_indices": list(frames),
        "smooth_root_2d": smooth_override
        if smooth_override is not None
        else [list(smooth)] * len(frames),
    }
    if type_ != "root2d":
        aa = _zero_aa(frames)
        if joint is not None:
            aa[0][joint] = [0.0, 0.0, angle]
        data["local_joints_rot"] = aa
        data["root_positions"] = [list(root)] * len(frames)
    if joint_names is not None:
        data["joint_names"] = list(joint_names)
    if heading is not None:
        data["global_root_heading"] = [list(heading)] * len(frames)
    return data


def _load(tmp_path, entries, skeleton, name="constraints.json"):
    path = tmp_path / name
    path.write_text(json.dumps(entries))
    return load_constraints_lst(str(path), skeleton)


def _local_quaternions(skeleton, constraint):
    local = skeleton.global_rots_to_local_rots(constraint.global_joints_rots)
    return matrix_to_quaternion(local)


def test_canonical_v2_digest_matches_cpp_pinned_vectors(tmp_path, skeleton):
    fixtures = [
        (
            _make("left-hand", KEY_FRAMES_1, angle=0.5, root=(0.0, 0.9, 0.0), smooth=(0.0, 0.0), joint=13),
            "6e9730e9d2f17c8bb6d52554ce67c82c55e901f7bbcaa9f0afeaf783af8feb8e",
        ),
        (
            _make("left-hand", KEY_FRAMES_1, angle=-0.5, root=(0.0, 0.9, 0.0), smooth=(0.0, 0.0), joint=13),
            "c8817f22fab72c1e45a5034350931edb500ea46b4cd292e1969de2469a9e0e3b",
        ),
        (
            _make("fullbody", KEY_FRAMES_1, angle=0.5, root=(0.0, 0.9, 0.0), smooth=(0.0, 0.0), joint=13),
            "2667018ddc4b2956f58c41da8e0a6189927f66ad650309c50bf97b581ddb9268",
        ),
        (
            {"type": "root2d", "frame_indices": [0, 2], "smooth_root_2d": [[0.0, 0.0], [1.0, 2.0]]},
            "fe6016306f1e917343de587ae5cbc2db72472498414a0acae66ba7a34954b6ea",
        ),
        (
            {
                "type": "root2d",
                "frame_indices": [0, 2],
                "smooth_root_2d": [[0.0, 0.0], [1.0, 2.0]],
                "global_root_heading": [[1.0, 0.0], [0.5, 0.5]],
            },
            "f190507ec1ffd31537824e4c9bc44955fed5a24f7e322b8852c88ce82e831d27",
        ),
        (
            {"type": "root2d", "frame_indices": [1], "smooth_root_2d": [[0.75]]},
            "2eee63ea4507db4ecd6854fa88e960a7ead3181992ae2d31099fbd169bb9abe7",
        ),
        (
            {"type": "root2d", "frame_indices": [1], "smooth_root_2d": [[0.4, 0.5, 0.6]]},
            "0ffa7b417028c654d71ea35a52e690d0340a0d57ed67cc747325c7c0c55b25e7",
        ),
        (
            _make("end-effector", KEY_FRAMES_1, angle=0.5, joint=13, joint_names=["LeftHand"]),
            "89d4a56192392e57de6bc4094b8401fe8b230198c92986b7f51538603e0186ea",
        ),
        (
            dict(
                _make("left-foot", KEY_FRAMES_1, angle=0.5, joint=28, smooth=(0.0, 0.0)),
                local_joints_rot=[
                    [[0.0, 0.0, 0.0] if joint != 28 else [0.5, 0.0, 0.0]
                     for joint in range(JOINTS)]
                ],
            ),
            "441754d0aa9161fbe5e5286bca5438b525b8c93a14fde4e9b202b5da3927c777",
        ),
    ]
    for index, (entry, expected) in enumerate(fixtures):
        loaded = _load(tmp_path, [entry], skeleton, f"case_{index}.json")
        assert _constraint_content_digest(loaded[0]) == expected
        assert hasattr(loaded[0], "_kimodo_canonical_digest_payload")

    # Smooth-root fallback equals the explicit root x/z payload on the digest.
    explicit = _make("fullbody", KEY_FRAMES_1, angle=0.5, smooth=(0.0, 0.0))
    implicit = dict(explicit)
    del implicit["smooth_root_2d"]
    assert (
        _constraint_content_digest(_load(tmp_path, [explicit], skeleton, "explicit.json")[0])
        == _constraint_content_digest(_load(tmp_path, [implicit], skeleton, "implicit.json")[0])
    )


def test_crop_move_preserves_canonical_payload(tmp_path, skeleton):
    source = {
        "type": "root2d",
        "frame_indices": [0, 1, 2],
        "smooth_root_2d": [[0.0, 0.0], [0.5, 0.5], [1.0, 2.0]],
    }
    constraint = _load(tmp_path, [source], skeleton, "crop_source.json")[0]
    cropped = constraint.crop_move(1, 2)
    assert _constraint_content_digest(cropped) == (
        "3409f3d1a2df56622e14e9bee2bb12326ce26f5ba059b57842cb77a0fc6de943"
    )
    # Re-loading the equivalent cropped JSON yields the same digest.
    equivalent = _load(
        tmp_path,
        [{"type": "root2d", "frame_indices": [0], "smooth_root_2d": [[0.5, 0.5]]}],
        skeleton,
        "crop_equivalent.json",
    )[0]
    assert _constraint_content_digest(cropped) == _constraint_content_digest(equivalent)

    full = _make("fullbody", [0, 2], angle=0.5, joint=13)
    full["local_joints_rot"][1][13] = [0.0, 0.0, 0.5]
    loaded = _load(tmp_path, [full], skeleton, "crop_fullbody_source.json")[0]
    cropped_full = loaded.crop_move(2, 3)
    equivalent_full = _make("fullbody", [0], angle=0.5, joint=13)
    reloaded = _load(tmp_path, [equivalent_full], skeleton, "crop_fullbody_equiv.json")[0]
    assert _constraint_content_digest(cropped_full) == _constraint_content_digest(reloaded)
    assert _constraint_content_digest(cropped_full) == (
        "5a01e4b2798f28cdf21b88a76d56f3c752e76a35513d4545b7094bf087f5de79"
    )


def test_order_key_and_winner_across_json_orders(tmp_path, skeleton):
    fb = _make("fullbody", KEY_FRAMES_1, angle=0.3, root=(0.0, 0.9, 0.0), smooth=(0.1, 0.2), joint=13)
    lh = _make("left-hand", KEY_FRAMES_1, angle=-0.5, root=(1.0, 1.0, 1.0), smooth=(1.1, 1.2), joint=13)
    lh2 = _make("left-hand", KEY_FRAMES_1, angle=0.8, root=(1.0, 1.0, 1.0), smooth=(1.1, 1.2), joint=13)
    r2 = {
        "type": "root2d",
        "frame_indices": list(KEY_FRAMES_1),
        "smooth_root_2d": [[6.1, 6.2]],
    }

    cases = [
        [fb, lh],
        [lh, fb],
        [fb, lh, r2],
        [r2, fb, lh],
        [lh, lh2],
        [lh2, lh],
        [r2, _make("root2d", KEY_FRAMES_1, smooth_override=[[7.1, 7.2]])],
        [_make("end-effector", KEY_FRAMES_1, angle=0.5, joint=13, joint_names=["LeftHand", "RightHand"]), lh],
        [_make("left-foot", KEY_FRAMES_1, angle=0.5, joint=28), _make("right-foot", KEY_FRAMES_1, angle=-0.5, joint=22)],
    ]
    for case_index, entries in enumerate(cases):
        import itertools

        reference_hip = None
        reference_rot = None
        reference_keys = None
        for perm_index, permutation in enumerate(itertools.permutations(range(len(entries)))):
            permuted = [entries[i] for i in permutation]
            loaded = _load(tmp_path, permuted, skeleton, f"order_{case_index}_{perm_index}.json")
            keys = [_constraint_order_key(c) for c in loaded]
            assert sorted(keys) == sorted(_constraint_order_key(c) for c in _load(
                tmp_path, entries, skeleton, f"order_ref_{case_index}.json"))
            if reference_keys is None:
                reference_keys = keys
            else:
                # Same sorted total order regardless of input list permutation.
                sorted_keys = [keys[i] for i in sorted(range(len(keys)), key=lambda i: keys[i])]
                reference_sorted = [
                    reference_keys[i]
                    for i in sorted(range(len(reference_keys)), key=lambda i: reference_keys[i])
                ]
                assert sorted_keys == reference_sorted
            hip, rotations = extract_input_motion_from_constraints(
                loaded, skeleton, NUM_FRAMES, JOINTS
            )
            if reference_hip is None:
                reference_hip, reference_rot = hip, rotations
            else:
                assert torch.equal(hip, reference_hip)
                assert torch.equal(rotations, reference_rot)

    # Concrete fullbody(A) + left_hand(B) example: both JSON orders select
    # fullbody for hip translation, every position/rotation target and the hand.
    loaded_forward = _load(tmp_path, [fb, lh], skeleton, "concrete_forward.json")
    loaded_reverse = _load(tmp_path, [lh, fb], skeleton, "concrete_reverse.json")
    fb_first = loaded_forward[0]
    fb_second = loaded_reverse[1]
    expected_local = _local_quaternions(skeleton, fb_first)
    for loaded in (loaded_forward, loaded_reverse):
        hip, rotations = extract_input_motion_from_constraints(loaded, skeleton, NUM_FRAMES, JOINTS)
        frames = torch.tensor(KEY_FRAMES_1, dtype=torch.long)
        root_positions = fb_first.global_joints_positions[:, skeleton.root_idx]
        assert torch.equal(hip[frames], root_positions)
        assert torch.allclose(rotations[frames], expected_local, atol=1e-6)
    # Sanity: the fullbody constraint really differs from the left-hand one.
    lh_local = _local_quaternions(skeleton, loaded_forward[1])
    assert not torch.allclose(lh_local[:, 13], expected_local[:, 13], atol=1e-3)
    assert torch.equal(fb_second.global_joints_positions, fb_first.global_joints_positions)


def test_root2d_fullbody_ee_precedence(tmp_path, skeleton):
    r2 = {"type": "root2d", "frame_indices": list(KEY_FRAMES_1), "smooth_root_2d": [[6.1, 6.2]]}
    fb = _make("fullbody", KEY_FRAMES_1, angle=0.3, root=(0.0, 0.9, 0.0), smooth=(0.1, 0.2), joint=13)
    lh = _make("left-hand", KEY_FRAMES_1, angle=-0.5, root=(1.0, 1.0, 1.0), smooth=(1.1, 1.2), joint=13)
    frames = torch.tensor(KEY_FRAMES_1, dtype=torch.long)

    # root2d (rank 1) overwrites the hip x/z written by the end-effector (rank 0),
    # while the end-effector root y and limb rotations remain.
    hip, rotations = extract_input_motion_from_constraints(
        _load(tmp_path, [r2, lh], skeleton, "r2_lh.json"), skeleton, NUM_FRAMES, JOINTS
    )
    assert torch.equal(hip[frames, 0], torch.full((len(KEY_FRAMES_1),), 6.1))
    assert torch.equal(hip[frames, 2], torch.full((len(KEY_FRAMES_1),), 6.2))
    lh_loaded = _load(tmp_path, [lh], skeleton, "lh_alone.json")[0]
    assert torch.equal(hip[frames, 1], lh_loaded.global_joints_positions[:, skeleton.root_idx, 1])
    lh_local = _local_quaternions(skeleton, lh_loaded)
    assert torch.allclose(rotations[frames, 13], lh_local[:, 13], atol=1e-6)

    # root2d + fullbody: fullbody (rank 2) supplies hip/root/rotations.
    fb_loaded = _load(tmp_path, [fb], skeleton, "fb_alone.json")[0]
    hip2, rotations2 = extract_input_motion_from_constraints(
        _load(tmp_path, [r2, fb], skeleton, "r2_fb.json"), skeleton, NUM_FRAMES, JOINTS
    )
    assert torch.equal(hip2[frames], fb_loaded.global_joints_positions[:, skeleton.root_idx])
    assert torch.allclose(rotations2[frames], _local_quaternions(skeleton, fb_loaded), atol=1e-6)


def test_same_type_conflicts_use_payload_digest(tmp_path, skeleton):
    a = _make("left-hand", KEY_FRAMES_1, angle=0.4, root=(1.0, 1.0, 1.0), smooth=(1.1, 1.2), joint=13)
    b = _make("left-hand", KEY_FRAMES_1, angle=-0.4, root=(1.0, 1.0, 1.0), smooth=(1.1, 1.2), joint=13)
    loaded_a = _load(tmp_path, [a], skeleton, "same_a.json")[0]
    loaded_b = _load(tmp_path, [b], skeleton, "same_b.json")[0]
    winner_constraint = max((loaded_a, loaded_b), key=_constraint_order_key)
    loser_constraint = loaded_b if winner_constraint is loaded_a else loaded_a
    expected_local = _local_quaternions(skeleton, winner_constraint)
    loser_local = _local_quaternions(skeleton, loser_constraint)
    assert not torch.allclose(expected_local[:, 13], loser_local[:, 13], atol=1e-3)

    forward = _load(tmp_path, [a, b], skeleton, "same_forward.json")
    reverse = _load(tmp_path, [b, a], skeleton, "same_reverse.json")
    hip_f, rot_f = extract_input_motion_from_constraints(forward, skeleton, NUM_FRAMES, JOINTS)
    hip_r, rot_r = extract_input_motion_from_constraints(reverse, skeleton, NUM_FRAMES, JOINTS)
    assert torch.equal(hip_f, hip_r)
    assert torch.equal(rot_f, rot_r)
    # Both JSON orders select the same higher-digest constraint for the hand.
    assert _constraint_order_key(forward[0])[3] == _constraint_order_key(reverse[1])[3]
    assert _constraint_order_key(forward[1])[3] == _constraint_order_key(reverse[0])[3]
    frames = torch.tensor(KEY_FRAMES_1, dtype=torch.long)
    assert torch.allclose(rot_f[frames], expected_local, atol=1e-6)
    assert _constraint_order_key(forward[0])[:3] == _constraint_order_key(reverse[1])[:3]


def test_programmatic_constraints_keep_legacy_digest(skeleton):
    frames = torch.tensor(KEY_FRAMES_1, dtype=torch.long)
    root = torch.tensor([[1.0, 1.0, 1.0]] * NUM_FRAMES)
    smooth = root[:, [0, 2]]
    from kimodo.constraints import LeftHandConstraintSet

    def build(angle):
        aa = torch.zeros(NUM_FRAMES, JOINTS, 3)
        aa[:, 13, 2] = angle
        rots = axis_angle_to_matrix(aa)
        global_rots, positions, _ = skeleton.fk(rots, root)
        return LeftHandConstraintSet(
            skeleton,
            frames,
            global_joints_positions=positions[frames],
            global_joints_rots=global_rots[frames],
            smooth_root_2d=smooth[frames],
        )

    first = build(0.4)
    second = build(-0.4)
    assert not hasattr(first, "_kimodo_canonical_digest_payload")
    assert _constraint_content_digest(first) != _constraint_content_digest(second)
    assert _constraint_content_digest(first) == _constraint_content_digest(build(0.4))
    # Order-independent extraction still holds for same-type programmatic cues.
    hip_f, rot_f = extract_input_motion_from_constraints([first, second], skeleton, NUM_FRAMES, JOINTS)
    hip_r, rot_r = extract_input_motion_from_constraints([second, first], skeleton, NUM_FRAMES, JOINTS)
    assert torch.equal(hip_f, hip_r) and torch.equal(rot_f, rot_r)


def test_cpp_cli_cross_check(tmp_path, skeleton):
    binary = os.environ.get("KMD_CONSTRAINT_DUMP")
    if not binary or not Path(binary).is_file():
        pytest.skip("KMD_CONSTRAINT_DUMP not set; C++ cross-check runs in tests/parity")
    fb = _make("fullbody", KEY_FRAMES_1, angle=0.3, root=(0.0, 0.9, 0.0), smooth=(0.1, 0.2), joint=13)
    lh = _make("left-hand", KEY_FRAMES_1, angle=-0.5, root=(1.0, 1.0, 1.0), smooth=(1.1, 1.2), joint=13)
    r2 = {"type": "root2d", "frame_indices": list(KEY_FRAMES_1), "smooth_root_2d": [[6.1, 6.2]]}
    lh2 = _make("left-hand", KEY_FRAMES_1, angle=0.8, root=(1.0, 1.0, 1.0), smooth=(1.1, 1.2), joint=13)
    for case_index, entries in enumerate(([fb, lh], [lh, fb], [fb, lh, r2], [lh, lh2])):
        path = tmp_path / f"cli_case_{case_index}.json"
        path.write_text(json.dumps(entries))
        out = tmp_path / f"cli_out_{case_index}"
        subprocess.run(
            [
                binary,
                "--skeleton",
                "somaskel30",
                "--constraints",
                str(path),
                "--frames",
                str(NUM_FRAMES),
                "--out",
                str(out),
                "--constraint-conflict-policy",
                "priority",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        meta = json.loads((out / "meta.json").read_text())
        loaded = load_constraints_lst(str(path), skeleton)
        keys = [_constraint_order_key(c) for c in loaded]
        python_order = sorted(range(len(loaded)), key=lambda i: keys[i])
        cpp_order = [entry["index"] for entry in meta["constraint_order"]]
        assert cpp_order == python_order
        for entry in meta["constraint_order"]:
            key = keys[entry["index"]]
            assert entry["rank"] == key[0]
            assert entry["name"] == key[1]
            assert tuple(entry["joint_names"] or ()) == tuple(key[2])
            assert entry["digest"] == key[3]
