"""Shared fixtures/helpers for the vendored-kimodo smoke tests (pytest).

Run from the repository root:
    python -m pytest python/tests -q
or:
    python python/tests/run_all.py

PYTHONPATH: the package must be importable ('pip install -e python/' or
'PYTHONPATH=python'). Assets are resolved through kimodo.assets (default:
<repo>/assets; override with KIMODO_ASSETS_DIR).
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from kimodo.assets import ASSETS_ROOT, DEMO_EXAMPLES_ROOT, SKELETONS_ROOT
from kimodo.skeleton import build_skeleton

TESTS_DIR = Path(__file__).resolve().parent
PYTHON_DIR = TESTS_DIR.parent
REPO_ROOT = PYTHON_DIR.parent

EXPECTED_SKELETONS = {"smplx22": 22, "somaskel30": 30, "g1skel34": 34, "somaskel77": 77}

try:
    import bvhio  # noqa: F401

    HAVE_BVHIO = True
except Exception:  # noqa: BLE001
    HAVE_BVHIO = False

requires_bvhio = pytest.mark.skipif(not HAVE_BVHIO, reason="optional dependency bvhio is not installed")


def npz_to_torch(path):
    """Load every array of a Kimodo demo .npz as torch tensors."""
    with np.load(path) as z:
        return {k: torch.from_numpy(np.asarray(z[k])) for k in z.files}


def load_demo_motion(rel_path):
    """Load a demo motion.npz and reconstruct the motion-rep inputs.

    Demo NPZ files contain posed_joints / global_rot_mats / foot_contacts only
    (they are model outputs). The upstream motion representation consumes
    local_rot_mats + root_positions, so derive them with the vendored
    SkeletonBase.global_rots_to_local_rots and re-check FK consistency.
    """
    path = DEMO_EXAMPLES_ROOT / rel_path
    data = npz_to_torch(path)
    num_joints = int(data["posed_joints"].shape[1])
    skeleton = build_skeleton(num_joints)

    local_rot_mats = skeleton.global_rots_to_local_rots(data["global_rot_mats"])
    root_positions = data["posed_joints"][:, skeleton.root_idx, :].clone()
    global_rot_mats, posed_joints, _ = skeleton.fk(local_rot_mats, root_positions)

    data.update(
        {
            "path": str(path),
            "skeleton": skeleton,
            "local_rot_mats": local_rot_mats,
            "root_positions": root_positions,
            "fk_posed_joints": posed_joints,
            "fk_global_rot_mats": global_rot_mats,
        }
    )
    return data


def make_synthetic_stats(root: Path, skeleton, seed: int = 1234) -> Path:
    """Write a deterministic split-layout stats folder (global_root/, local_root/, body/).

    Layout matches the upstream checkpoint stats: the motion representation's
    [global_root | body] stats plus the separate local_root block used by
    global_root_to_local_root. Dims: global_root=5, local_root=4, body=D-5.
    """
    root = Path(root)
    dim_body = 9 + 12 * skeleton.nbjoints - 5
    dims = {"global_root": 5, "local_root": 4, "body": dim_body}
    rng = np.random.default_rng(seed)
    for name, dim in dims.items():
        sub = root / name
        sub.mkdir(parents=True, exist_ok=True)
        mean = (0.02 * rng.standard_normal(dim)).astype(np.float32)
        std = (1.0 + 0.1 * rng.random(dim)).astype(np.float32)
        np.save(sub / "mean.npy", mean)
        np.save(sub / "std.npy", std)
    return root


def max_abs_diff(a, b) -> float:
    """Max absolute elementwise difference between two array-likes (torch/np)."""
    a = a if isinstance(a, torch.Tensor) else torch.as_tensor(np.asarray(a))
    b = b if isinstance(b, torch.Tensor) else torch.as_tensor(np.asarray(b))
    return float((a.float() - b.float()).abs().max())


def tensor_stats(t: torch.Tensor) -> str:
    """Compact 'shape dtype finite(min,max)' description for test output."""
    t = t.detach()
    finite = torch.isfinite(t).all().item() if t.is_floating_point() else True
    lo = float(t.min()) if t.numel() and t.is_floating_point() else float("nan")
    hi = float(t.max()) if t.numel() and t.is_floating_point() else float("nan")
    return f"shape={tuple(t.shape)} dtype={t.dtype} finite={finite} range=({lo:.4g},{hi:.4g})"


@pytest.fixture(scope="session")
def assets_root():
    root = Path(ASSETS_ROOT)
    assert root.is_dir(), f"assets root not found: {root}"
    return root


@pytest.fixture(scope="session")
def skeleton_assets_root(assets_root):
    root = Path(SKELETONS_ROOT)
    assert root.is_dir(), f"skeleton assets not found: {root}"
    return root


@pytest.fixture(scope="session")
def demo_root(assets_root):
    root = Path(DEMO_EXAMPLES_ROOT)
    assert root.is_dir(), f"demo assets not found: {root}"
    return root


@pytest.fixture(scope="session")
def sk22():
    return build_skeleton(22)


@pytest.fixture(scope="session")
def sk30():
    return build_skeleton(30)


@pytest.fixture(scope="session")
def sk34():
    return build_skeleton(34)


@pytest.fixture(scope="session")
def sk77():
    return build_skeleton(77)


@pytest.fixture(scope="session")
def soma_demo():
    return load_demo_motion("kimodo-soma-rp/04_ee_constraint/motion.npz")


@pytest.fixture(scope="session")
def g1_demo():
    return load_demo_motion("kimodo-g1-rp/04_ee_constraint/motion.npz")


@pytest.fixture()
def stats_dir(tmp_path, sk30):
    return make_synthetic_stats(tmp_path / "stats", sk30)
