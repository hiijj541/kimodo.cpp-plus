"""Smoke test 08: upstream export formats + motion conversion round trips.

Covers Kimodo NPZ, AMASS/SMPL-X NPZ, SOMA BVH, G1 MuJoCo CSV/qpos, the
convert_motion_files library API, load_motion_file, and the motion_convert CLI.
BVH tests are skipped when the optional bvhio dependency is unavailable.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import load_demo_motion, max_abs_diff
from kimodo.exports import (
    AMASSConverter,
    MujocoQposConverter,
    amass_npz_to_bytes,
    apply_g1_real_robot_projection,
    bvh_to_kimodo_motion,
    complete_motion_dict,
    convert_motion_files,
    g1_csv_to_bytes,
    infer_npz_kind,
    infer_source_format_from_path,
    infer_target_format_from_path,
    kimodo_npz_to_bytes,
    load_g1_csv,
    load_kimodo_npz,
    load_kimodo_npz_as_torch,
    load_motion_file,
    save_kimodo_npz,
    save_kimodo_npz_at_target_fps,
    save_motion_bvh,
)
from kimodo.geometry import axis_angle_to_matrix
from kimodo.skeleton import build_skeleton

try:
    import bvhio  # noqa: F401

    HAVE_BVHIO = True
except Exception:  # noqa: BLE001
    HAVE_BVHIO = False

requires_bvhio = pytest.mark.skipif(not HAVE_BVHIO, reason="optional dependency bvhio is not installed")


def _synthetic_smplx_motion(sk22, num_frames=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    local = axis_angle_to_matrix(torch.randn(num_frames, sk22.nbjoints, 3, generator=g) * 0.4)
    root = torch.cumsum(torch.randn(num_frames, 3, generator=g) * 0.02, dim=0)
    return local, root


# ------------------------------------------------------------------ Kimodo NPZ
def test_kimodo_npz_roundtrip(soma_demo, sk30, tmp_path):
    local, root = soma_demo["local_rot_mats"], soma_demo["root_positions"]
    motion = complete_motion_dict(local, root, sk30, 30.0)
    expected_keys = {
        "posed_joints",
        "global_rot_mats",
        "local_rot_mats",
        "foot_contacts",
        "smooth_root_pos",
        "root_positions",
        "global_root_heading",
    }
    assert set(motion) == expected_keys
    assert max_abs_diff(motion["posed_joints"], soma_demo["posed_joints"]) < 2e-4
    assert max_abs_diff(motion["local_rot_mats"], local) < 1e-6

    path = tmp_path / "motion.npz"
    save_kimodo_npz(str(path), motion)
    raw = load_kimodo_npz(str(path))
    assert set(raw) == expected_keys

    tensors, num_joints = load_kimodo_npz_as_torch(str(path))
    assert num_joints == 30
    assert max_abs_diff(tensors["local_rot_mats"], local) < 1e-6

    through_file, num_joints = load_motion_file(str(path))
    assert num_joints == 30
    assert set(through_file) == expected_keys
    assert max_abs_diff(through_file["local_rot_mats"], local) < 1e-6
    assert infer_npz_kind(str(path)) == "kimodo"

    # bytes helpers
    payload = kimodo_npz_to_bytes(motion)
    assert payload[:2] == b"PK"
    with np.load(__import__("io").BytesIO(payload)) as z:
        assert set(z.files) == expected_keys


def test_load_motion_file_demo_npz(demo_root):
    """Demo motion.npz only carries model-output keys; loader keeps them verbatim."""
    path = demo_root / "kimodo-soma-rp" / "01_single_text_prompt" / "motion.npz"
    motion, num_joints = load_motion_file(str(path))
    assert num_joints == 30
    assert {"posed_joints", "global_rot_mats", "foot_contacts"} <= set(motion)


# ------------------------------------------------------------- AMASS / SMPL-X
@pytest.mark.parametrize("z_up", [True, False])
def test_amass_roundtrip(sk22, tmp_path, z_up):
    local, root = _synthetic_smplx_motion(sk22)
    converter = AMASSConverter(fps=30, skeleton=sk22)
    path = tmp_path / "amass.npz"
    converter.convert_save_npz({"local_rot_mats": local, "root_positions": root}, str(path), z_up=z_up)
    with np.load(path) as z:
        assert {"trans", "root_orient", "pose_body"} <= set(z.files)
        assert z["trans"].shape == (40, 3)
        assert z["pose_body"].shape == (40, 63)
        assert float(z["mocap_frame_rate"]) == 30.0
        assert z["betas"].shape == (16,)
    assert infer_npz_kind(str(path)) == "amass"

    motion, num_joints = load_motion_file(str(path), z_up=z_up)
    assert num_joints == 22
    assert max_abs_diff(motion["local_rot_mats"], local) < 1e-4
    assert max_abs_diff(motion["root_positions"], root) < 1e-4

    payload = amass_npz_to_bytes({"local_rot_mats": local, "root_positions": root}, sk22, 30.0)
    assert payload[:2] == b"PK"


# ----------------------------------------------------------------------- BVH
@requires_bvhio
@pytest.mark.parametrize("standard_tpose", [True, False])
def test_bvh_roundtrip(soma_demo, tmp_path, standard_tpose):
    local30, root = soma_demo["local_rot_mats"], soma_demo["root_positions"]
    sk30 = soma_demo["skeleton"]
    path = tmp_path / "motion.bvh"
    save_motion_bvh(str(path), local30, root, skeleton=sk30, fps=30.0, standard_tpose=standard_tpose)
    assert path.read_bytes()[:7] == b"HIERARC"
    motion, fps = bvh_to_kimodo_motion(str(path), skeleton=build_skeleton(77), standard_tpose=standard_tpose)
    assert fps == pytest.approx(30.0)
    local77_expected = sk30.to_SOMASkeleton77(local30)
    assert max_abs_diff(motion["local_rot_mats"], local77_expected) < 2e-4
    assert max_abs_diff(motion["root_positions"], root) < 1e-4
    assert infer_source_format_from_path(str(path)) == "soma-bvh"


# --------------------------------------------------------------- G1 CSV/qpos
def test_g1_csv_roundtrip(g1_demo, sk34, tmp_path):
    local, root = g1_demo["local_rot_mats"], g1_demo["root_positions"]
    converter = MujocoQposConverter(sk34)
    qpos = converter.dict_to_qpos({"local_rot_mats": local, "root_positions": root}, numpy=True)
    assert qpos.shape == (local.shape[0], 36)
    assert np.isfinite(qpos).all()

    path = tmp_path / "g1.csv"
    converter.save_csv(qpos, str(path))
    motion = {k: v.float() for k, v in load_g1_csv(str(path)).items() if isinstance(v, torch.Tensor)}
    assert motion["local_rot_mats"].shape[1] == 34
    qpos2 = converter.dict_to_qpos(
        {"local_rot_mats": motion["local_rot_mats"], "root_positions": motion["root_positions"]}, numpy=True
    )
    # single-DoF hinge extraction is lossy for arbitrary 3D rotations; the re-encoded
    # qpos must be stable and the root trajectory exact.
    assert np.abs(qpos - qpos2).max() < 0.01
    assert np.abs(qpos[:, :3] - qpos2[:, :3]).max() < 1e-6
    assert infer_source_format_from_path(str(path)) == "g1-csv"

    payload = g1_csv_to_bytes({"local_rot_mats": local, "root_positions": root}, sk34, "cpu")
    assert len(payload) > 0


def test_mujoco_qpos_variants(g1_demo, sk34):
    local, root = g1_demo["local_rot_mats"], g1_demo["root_positions"]
    converter = MujocoQposConverter(sk34)
    batched = converter.to_qpos(local[None], root[None])
    assert tuple(batched.shape) == (1, local.shape[0], 36)
    rest_zero = converter.dict_to_qpos(
        {"local_rot_mats": local, "root_positions": root}, numpy=True, mujoco_rest_zero=True
    )
    assert rest_zero.shape == (local.shape[0], 36)
    projected = converter.project_to_real_robot_rotations(local[None], root[None], clamp_to_limits=True)
    assert set(projected) == {"local_rot_mats", "global_rot_mats", "posed_joints", "root_positions"}
    assert torch.isfinite(projected["posed_joints"]).all()

    motion = complete_motion_dict(local, root, sk34, 30.0)
    posed, global_rots = apply_g1_real_robot_projection(sk34, motion["posed_joints"], motion["global_rot_mats"])
    assert posed.shape == motion["posed_joints"].shape
    assert global_rots.shape == motion["global_rot_mats"].shape
    assert torch.isfinite(posed).all() and torch.isfinite(global_rots).all()


# ----------------------------------------------- conversion library + CLI
def test_convert_motion_files(soma_demo, g1_demo, sk22, sk34, tmp_path):
    sk30 = soma_demo["skeleton"]
    kimodo_path = tmp_path / "soma.npz"
    save_kimodo_npz(str(kimodo_path), complete_motion_dict(
        soma_demo["local_rot_mats"], soma_demo["root_positions"], sk30, 30.0
    ))
    g1_path = tmp_path / "g1_kimodo.npz"
    save_kimodo_npz(str(g1_path), complete_motion_dict(
        g1_demo["local_rot_mats"], g1_demo["root_positions"], sk34, 30.0
    ))
    amass_path = tmp_path / "amass.npz"
    local22, root22 = _synthetic_smplx_motion(sk22)
    AMASSConverter(fps=30, skeleton=sk22).convert_save_npz(
        {"local_rot_mats": local22, "root_positions": root22}, str(amass_path)
    )

    # non-BVH conversions (no optional bvhio dependency)
    convert_motion_files(str(g1_path), str(tmp_path / "g1_out.csv"))
    assert infer_source_format_from_path(str(tmp_path / "g1_out.csv")) == "g1-csv"
    convert_motion_files(str(tmp_path / "g1_out.csv"), str(tmp_path / "g1_back.npz"))
    convert_motion_files(str(amass_path), str(tmp_path / "amass_kimodo.npz"))
    convert_motion_files(str(tmp_path / "amass_kimodo.npz"), str(tmp_path / "amass_back.npz"))
    with np.load(tmp_path / "g1_back.npz") as z:
        assert z["local_rot_mats"].shape[1] == 34
    with np.load(tmp_path / "amass_back.npz") as z:
        assert z["pose_body"].shape[1] == 63

    if HAVE_BVHIO:
        convert_motion_files(str(kimodo_path), str(tmp_path / "soma.bvh"))
        assert infer_source_format_from_path(str(tmp_path / "soma.bvh")) == "soma-bvh"
        convert_motion_files(str(tmp_path / "soma.bvh"), str(tmp_path / "soma_back.npz"))
        with np.load(tmp_path / "soma_back.npz") as z:
            assert z["local_rot_mats"].shape[1] == 77


def test_motion_format_inference():
    assert infer_target_format_from_path("out.bvh", "kimodo") == "soma-bvh"
    assert infer_target_format_from_path("out.csv", "kimodo") == "g1-csv"
    assert infer_target_format_from_path("out.npz", "kimodo") == "amass"
    assert infer_target_format_from_path("out.npz", "amass") == "kimodo"
    assert infer_target_format_from_path("out.npz", "g1-csv") == "kimodo"
    assert infer_source_format_from_path("in.bvh") == "soma-bvh"
    assert infer_source_format_from_path("in.csv") == "g1-csv"


def test_motion_convert_cli(soma_demo, sk30, tmp_path):
    kimodo_path = tmp_path / "soma.npz"
    save_kimodo_npz(str(kimodo_path), complete_motion_dict(
        soma_demo["local_rot_mats"], soma_demo["root_positions"], sk30, 30.0
    ))
    # --help works
    help_run = subprocess.run(
        [sys.executable, "-m", "kimodo.scripts.motion_convert", "--help"], capture_output=True, text=True
    )
    assert help_run.returncode == 0
    assert "--from" in help_run.stdout and "--to" in help_run.stdout

    out_csv = tmp_path / "out.csv"
    from_g1 = tmp_path / "g1.npz"
    g1_motion = load_demo_motion("kimodo-g1-rp/01_single_text_prompt/motion.npz")
    save_kimodo_npz(str(from_g1), complete_motion_dict(
        g1_motion["local_rot_mats"], g1_motion["root_positions"], g1_motion["skeleton"], 30.0
    ))
    run = subprocess.run(
        [sys.executable, "-m", "kimodo.scripts.motion_convert", str(from_g1), str(out_csv), "--to", "g1-csv"],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert out_csv.is_file() and out_csv.stat().st_size > 0


def test_kimodo_npz_at_target_fps(soma_demo, sk30, tmp_path):
    path = tmp_path / "resampled.npz"
    motion = complete_motion_dict(soma_demo["local_rot_mats"], soma_demo["root_positions"], sk30, 30.0)
    save_kimodo_npz_at_target_fps(motion, sk30, 30.0, str(path))
    with np.load(path) as z:
        assert z["local_rot_mats"].shape[0] == motion["local_rot_mats"].shape[0]
