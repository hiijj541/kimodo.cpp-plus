"""Smoke test 02: asset integrity for every skeleton/demo asset the pipeline needs."""
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import EXPECTED_SKELETONS

PLACEHOLDER_MARKERS = [b"Package size exceeded", b"This is a placeholder", b"404: Not Found"]


def _describe_data_file(path: Path):
    """Load a data asset and return (ok, detail)."""
    raw = path.read_bytes()[:64]
    for marker in PLACEHOLDER_MARKERS:
        if marker in raw:
            return False, "placeholder/corrupt content"
    try:
        if path.suffix == ".p":
            obj = torch.load(path, map_location="cpu", weights_only=False)
            shape = tuple(obj.shape) if hasattr(obj, "shape") else type(obj).__name__
            return True, f"torch tensor {shape} {getattr(obj, 'dtype', '')}"
        if path.suffix == ".npy":
            obj = np.load(path)
            return True, f"npy {tuple(obj.shape)} {obj.dtype}"
        if path.suffix == ".npz":
            with np.load(path) as z:
                info = {k: tuple(z[k].shape) for k in z.files}
            return True, f"npz keys={sorted(info)}"
        if path.suffix in (".bvh", ".xml"):
            text = path.read_text(encoding="utf-8", errors="replace")
            return True, f"{path.suffix} {len(text)} chars"
    except Exception as exc:  # noqa: BLE001 - report any loader failure
        return False, f"{type(exc).__name__}: {exc}"
    return True, f"unchecked {path.suffix}"


def test_skeleton_assets_integrity(skeleton_assets_root):
    """Every skeleton asset loads; per-skeleton shapes match the vendored definitions."""
    expected_joints = {"smplx22": 22, "somaskel30": 30, "g1skel34": 34, "somaskel77": 77}
    checked = 0
    for name, num_joints in expected_joints.items():
        folder = skeleton_assets_root / name
        assert folder.is_dir(), name
        joints_path = folder / "joints.p"
        ok, detail = _describe_data_file(joints_path)
        assert ok, f"{joints_path}: {detail}"
        joints = torch.load(joints_path, map_location="cpu", weights_only=False)
        assert tuple(joints.shape) == (num_joints, 3), (name, joints.shape)
        checked += 1

    extra_expected = {
        "somaskel77/relaxed_hands_rest_pose.npy": (77, 3, 3),
        "somaskel77/bvh_joints.p": (77, 3),
        "somaskel77/standard_t_pose_global_offsets_rots.p": (77, 3, 3),
        "g1skel34/rest_pose_local_rot.p": (34, 3, 3),
    }
    for rel, shape in extra_expected.items():
        path = skeleton_assets_root / rel
        assert path.is_file(), rel
        ok, detail = _describe_data_file(path)
        assert ok, f"{path}: {detail}"
        obj = torch.load(path, map_location="cpu", weights_only=False) if path.suffix == ".p" else np.load(path)
        assert tuple(obj.shape) == shape, (rel, obj.shape)
        checked += 1

    # all remaining skeleton data files must at least be loadable
    for path in sorted(skeleton_assets_root.rglob("*")):
        if not path.is_file() or path.name in ("README.md",):
            continue
        checked_before = checked
        ok, detail = _describe_data_file(path)
        assert ok, f"{path}: {detail}"
        checked += 1
    assert checked >= 13


def test_demo_assets_integrity(demo_root):
    """Every demo motion.npz loads with the canonical Kimodo output keys."""
    motion_files = sorted(demo_root.rglob("motion.npz"))
    assert len(motion_files) == 16, f"expected 16 demo motion files, got {len(motion_files)}"
    meta_files = sorted(demo_root.rglob("meta.json"))
    assert len(meta_files) == 16
    constraint_files = sorted(demo_root.rglob("constraints.json"))
    assert len(constraint_files) >= 10

    for path in motion_files:
        ok, detail = _describe_data_file(path)
        assert ok, f"{path}: {detail}"
        with np.load(path) as z:
            keys = set(z.files)
            assert {"posed_joints", "global_rot_mats", "foot_contacts"} <= keys, (path, keys)
            num_frames, num_joints = z["posed_joints"].shape[:2]
            assert z["global_rot_mats"].shape[:2] == (num_frames, num_joints)
            assert z["foot_contacts"].shape[0] == num_frames
            assert num_joints in (30, 34)
            assert z["posed_joints"].dtype == np.float32


def test_skeleton_assets_build_all_skeletons(skeleton_assets_root):
    """build_skeleton() for all four skeletons, verifying neutral pose basics."""
    from kimodo.skeleton import build_skeleton

    for name, num_joints in EXPECTED_SKELETONS.items():
        skeleton = build_skeleton(num_joints)
        assert skeleton.nbjoints == num_joints
        assert skeleton.name == name
        # single root at index 0; the neutral root may carry a pelvis offset (smplx22),
        # which fk() removes internally when root_positions_is_global=True.
        assert int((skeleton.joint_parents == -1).sum()) == 1
        assert skeleton.root_idx == 0
        assert skeleton.neutral_joints.shape == (num_joints, 3)
        assert torch.isfinite(skeleton.neutral_joints).all()
        assert skeleton.left_foot_joint_idx and skeleton.right_foot_joint_idx
        assert len(skeleton.hip_joint_idx) == 2
