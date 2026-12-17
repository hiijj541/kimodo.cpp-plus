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


def test_asset_helpers_do_not_check_existence(monkeypatch, tmp_path):
    from kimodo import assets

    missing = tmp_path / "missing-assets"
    monkeypatch.setattr(assets, "SKELETONS_ROOT", missing / "skeletons")
    monkeypatch.setattr(assets, "DEMO_ASSETS_ROOT", missing / "demo")
    assert assets.skeleton_asset_path("smplx22", "beta.npy") == (
        missing / "skeletons" / "smplx22" / "beta.npy"
    )
    assert assets.demo_asset_path("example") == missing / "demo" / "example"
    with pytest.raises(FileNotFoundError, match="Kimodo asset not found"):
        assets.require_skeleton_asset("smplx22", "beta.npy")
    with pytest.raises(FileNotFoundError, match="KIMODO_ASSETS_DIR"):
        assets.require_demo_asset("example")


def test_exports_import_with_empty_assets_override_and_keep_zero_fallback(tmp_path):
    import os
    import subprocess
    import sys

    empty_assets = tmp_path / "empty-assets"
    empty_assets.mkdir()
    environment = dict(os.environ)
    environment["KIMODO_ASSETS_DIR"] = str(empty_assets)
    code = (
        "import numpy as np\n"
        "from kimodo.assets import skeleton_asset_path, require_skeleton_asset\n"
        "assert str(skeleton_asset_path('smplx22', 'beta.npy')).startswith("
        + repr(str(empty_assets))
        + ")\n"
        "try:\n"
        "    require_skeleton_asset('smplx22', 'beta.npy')\n"
        "except FileNotFoundError as error:\n"
        "    assert 'KIMODO_ASSETS_DIR' in str(error)\n"
        "else:\n"
        "    raise AssertionError('expected missing asset error')\n"
        "from kimodo.exports.smplx import AMASSConverter\n"
        "from kimodo.exports.mujoco import MujocoQposConverter\n"
        "converter = AMASSConverter(fps=30, skeleton=None)\n"
        "assert converter.output_dict_base['betas'].shape == (16,)\n"
        "assert np.all(converter.output_dict_base['betas'] == 0)\n"
        "assert converter.default_frame_params['pose_hand'].shape == (90,)\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=environment, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
