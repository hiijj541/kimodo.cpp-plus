#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the T9 cross-language parity harness.

Everything here is dependency-light on purpose: numpy + the standard library,
plus optional lazy imports of the vendored ``kimodo`` stack / torch.  The harness
compares

  A. the C++ ``kmd-constraint-dump`` CLI (the port),
  B. the *vendored upstream Python* implementation (repo/python/kimodo,
     byte-identical copies of nv-tlabs/kimodo modules -- source of truth), and
  C. ``docs/ref_conditioning.py``, an independent numpy oracle written from the
     upstream formulas (second opinion; disagreement between B and C is a bug
     signal even if no C++ code exists yet).

Layout of the generated artifacts (all under tests/parity/out/, which the
repository .gitignore excludes via ``/tests/parity/out/``):

    out/reference/            gen_reference.py output: constraints JSON, .f32
                              reference tensors, FK intermediates, manifest.json
    out/work/                 scratch dir for CLI runs during compare.py
    out/t5_verification.json  gen_reference.py --verify-t5 result
    out/pipeline_verification.json  verify_pipeline.py result
    out/results.json          compare.py machine-readable results
    REPORT.md                 compare.py human-readable report
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Repository layout (relative paths resolve from this file, never from $PWD).
# ---------------------------------------------------------------------------
PARITY_DIR = Path(__file__).resolve().parent
REPO_ROOT = PARITY_DIR.parents[1]
OUT_DIR = PARITY_DIR / "out"
REFERENCE_DIR = OUT_DIR / "reference"
WORK_DIR = OUT_DIR / "work"
T5_GOLDEN_DIR = REPO_ROOT / "tests" / "constraint" / "data" / "conditioning"
ORACLE_PATH = REPO_ROOT / "docs" / "ref_conditioning.py"
SKELETON_DATA_PATH = REPO_ROOT / "tools" / "skeleton_data.json"
DEMO_ROOT = REPO_ROOT / "assets" / "demo" / "examples"
ASSETS_ROOT = REPO_ROOT / "assets"
VENDORED_KIMODO_DIR = REPO_ROOT / "python" / "kimodo"
MOTION_CORRECTION_DIR = REPO_ROOT / "python" / "MotionCorrection" / "python"

# Session skeleton key -> joint count (kimodo_plus canonical keys).
SKELETON_JOINTS: dict[str, int] = {
    "smplx22": 22,
    "somaskel30": 30,
    "somaskel77": 77,
    "g1skel34": 34,
}
JOINTS_SKELETON = {v: k for k, v in SKELETON_JOINTS.items()}

# Model-facing aliases accepted by the C++ CLI (see skeleton_data.cpp).
SKELETON_ALIASES: dict[str, str] = {
    "soma30": "somaskel30",
    "soma77": "somaskel77",
    "g1": "g1skel34",
    "smplx": "smplx22",
}


def canonical_skeleton_key(key: str) -> str:
    """Resolve a CLI / manifest skeleton key (incl. model aliases)."""
    if key in SKELETON_JOINTS:
        return key
    if key in SKELETON_ALIASES:
        return SKELETON_ALIASES[key]
    raise KeyError(f"unknown skeleton key {key!r}")


def motion_dim(joints: int) -> int:
    """Upstream D = 9 + 12 * J."""
    return 9 + 12 * joints


def feature_layout(joints: int) -> dict[str, slice]:
    """Upstream FeatureLayout blocks (last_root_feature="global_root_heading")."""
    return {
        "smooth_root_pos": slice(0, 3),
        "global_root_heading": slice(3, 5),
        "local_joints_positions": slice(5, 5 + 3 * joints),
        "global_rot_data": slice(5 + 3 * joints, 5 + 9 * joints),
        "velocities": slice(5 + 9 * joints, 5 + 12 * joints),
        "foot_contacts": slice(5 + 12 * joints, 9 + 12 * joints),
    }


# ---------------------------------------------------------------------------
# Environment / imports.
# ---------------------------------------------------------------------------
def ensure_import_paths() -> None:
    """Make the vendored package importable and point it at the repo assets.

    The repository installs ``repo/python`` editable, but the harness must also
    work from a bare checkout / any $PWD, so both are guaranteed here.
    """
    for path in (str(REPO_ROOT / "python"), str(MOTION_CORRECTION_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.environ.setdefault("KIMODO_ASSETS_DIR", str(ASSETS_ROOT))


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch

        versions["torch"] = torch.__version__
    except Exception:  # pragma: no cover - torch is required by the reference
        versions["torch"] = "UNAVAILABLE"
    try:
        import scipy

        versions["scipy"] = scipy.__version__
    except Exception:  # pragma: no cover
        versions["scipy"] = "UNAVAILABLE"
    return versions


def package_info(name: str) -> str:
    try:
        module = __import__(name)
        return str(getattr(module, "__file__", "<unknown>"))
    except Exception:  # pragma: no cover - reporting helper only
        return "UNAVAILABLE"


# ---------------------------------------------------------------------------
# Normalization statistics (docs/CONSTRAINT_INPUT_SPEC.md sections 7.5 / 7.7).
# ---------------------------------------------------------------------------
CANONICAL_MEAN_FORMULA = "mean[d] = 0.02 * ((d % 7) - 3)"
CANONICAL_STD_FORMULA = "std[d] = 0.5 + 0.01 * (d % 11)"


def canonical_stats(dimension: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic synthetic statistics used by all parity fixtures (f32)."""
    mean = np.asarray([0.02 * ((d % 7) - 3) for d in range(dimension)], dtype=np.float32)
    std = np.asarray([0.5 + 0.01 * (d % 11) for d in range(dimension)], dtype=np.float32)
    return mean, std


def custom_stats(dimension: int) -> tuple[np.ndarray, np.ndarray]:
    """Second deterministic statistics recipe (non-uniform, exercises --stats)."""
    mean = np.asarray([0.05 * ((d % 13) - 6) - 0.02 for d in range(dimension)], dtype=np.float32)
    std = np.asarray([0.75 + 0.02 * (d % 5) + 0.001 * (d % 3) for d in range(dimension)], dtype=np.float32)
    return mean, std


STATS_RECIPES = {"canonical": canonical_stats, "custom": custom_stats}


def stats_json_for_skeleton(skeleton: str, recipe: str) -> dict[str, Any]:
    """The stats.json schema accepted by kmd-constraint-dump / upstream Stats split."""
    joints = SKELETON_JOINTS[canonical_skeleton_key(skeleton)]
    dimension = motion_dim(joints)
    mean, std = STATS_RECIPES[recipe](dimension)
    return {
        "global_root": {"mean": mean[:5].tolist(), "std": std[:5].tolist()},
        "body": {"mean": mean[5:].tolist(), "std": std[5:].tolist()},
        "local_root": {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0, 1.0]},
    }


# ---------------------------------------------------------------------------
# Binary buffer helpers (row-major little-endian f32, like the CLI contract).
# ---------------------------------------------------------------------------
def write_f32(path, values: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(np.asarray(values, dtype="<f4")).tofile(path)


def write_i32(path, values: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(np.asarray(values, dtype="<i4")).tofile(path)


def write_bool_f32(path, values: np.ndarray) -> None:
    """Masks are stored as 0/1 f32 by both the oracle and the C++ CLI."""
    write_f32(path, np.asarray(values, dtype=np.float32))


def read_f32(path) -> np.ndarray:
    """Read a raw little-endian f32 file (no shape; caller reshapes)."""
    return np.fromfile(str(path), dtype="<f4")


def read_buffer(path, dtype: str) -> np.ndarray:
    return np.fromfile(str(path), dtype=dtype)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(values: np.ndarray, dtype: str = "<f4") -> str:
    return sha256_bytes(np.ascontiguousarray(np.asarray(values, dtype=dtype)).tobytes())


def write_json(path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + chr(10), encoding="utf-8")


def read_json(path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_inventory(root) -> dict[str, str]:
    """Relative-path -> sha256 for every regular file below ``root``."""
    root = Path(root)
    inventory: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            inventory[path.relative_to(root).as_posix()] = sha256_file(path)
    return inventory


# ---------------------------------------------------------------------------
# Numeric comparison helpers.
# ---------------------------------------------------------------------------
def diff_stats(expected: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    """Elementwise comparison statistics between two equally-shaped arrays."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    result: dict[str, Any] = {
        "expected_count": int(expected.size),
        "actual_count": int(actual.size),
        "shape_mismatch": list(expected.shape) != list(actual.shape),
    }
    if result["shape_mismatch"]:
        result.update({"max_abs": None, "mean_abs": None, "mismatch_count": None})
        return result
    if expected.size == 0:
        # Two equally-shaped empty arrays (for example a zero-frame T5
        # fixture) are exactly equal; only a shape mismatch is "unknown".
        result.update(
            {
                "max_abs": 0.0,
                "mean_abs": 0.0,
                "mismatch_count": 0,
                "expected_non_finite": 0,
                "actual_non_finite": 0,
                "non_finite": 0,
            }
        )
        return result
    expected_non_finite = int(np.count_nonzero(~np.isfinite(expected)))
    actual_non_finite = int(np.count_nonzero(~np.isfinite(actual)))
    non_finite = int(np.count_nonzero(~np.isfinite(expected) | ~np.isfinite(actual)))
    delta = np.abs(expected - actual)
    # NaN comparisons are always false and would silently hide a NaN-vs-finite
    # regression; report an infinite maximum whenever either side is non-finite.
    max_abs = float(delta.max()) if delta.size else 0.0
    mean_abs = float(delta.mean()) if delta.size else 0.0
    if non_finite != 0:
        max_abs = float("inf")
        mean_abs = float("inf")
    result.update(
        {
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "mismatch_count": int(
                np.count_nonzero(~np.isfinite(expected) | ~np.isfinite(actual) | (expected != actual))
            ),
            "expected_non_finite": expected_non_finite,
            "actual_non_finite": actual_non_finite,
            "non_finite": non_finite,
        }
    )
    return result


def mask_compare(expected: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    """Exact comparison of 0/1 f32 masks (L-026).

    Masks are stored as exact f32 0.0/1.0 values.  Booleanizing would hide a
    corrupt value such as 0.5 or 2.0 that compares equal as "truthy"; require
    every element on both sides to be a finite 0/1 value and compare the raw
    values exactly.  ``mismatch_count`` is None only when the shapes differ.
    """
    expected_values = np.asarray(expected, dtype=np.float64)
    actual_values = np.asarray(actual, dtype=np.float64)
    result = diff_stats(expected_values, actual_values)
    if expected_values.shape != actual_values.shape:
        result["mismatch_count"] = None
        result["invalid_expected"] = None
        result["invalid_actual"] = None
        return result
    expected_invalid = (~np.isfinite(expected_values)) | (
        (expected_values != 0.0) & (expected_values != 1.0)
    )
    actual_invalid = (~np.isfinite(actual_values)) | (
        (actual_values != 0.0) & (actual_values != 1.0)
    )
    invalid_expected = int(np.count_nonzero(expected_invalid))
    invalid_actual = int(np.count_nonzero(actual_invalid))
    mismatch = (expected_values != actual_values) | expected_invalid | actual_invalid
    result["mismatch_count"] = int(np.count_nonzero(mismatch))
    result["invalid_expected"] = invalid_expected
    result["invalid_actual"] = invalid_actual
    return result


# ---------------------------------------------------------------------------
# Upstream (vendored) Python stack access.
# ---------------------------------------------------------------------------
_VENDORED_CACHE: dict[str, Any] = {}


def vendored_modules() -> dict[str, Any]:
    """Import and memoize the vendored upstream modules used by the harness."""
    if _VENDORED_CACHE:
        return _VENDORED_CACHE
    ensure_import_paths()
    import torch

    from kimodo.constraints import load_constraints_lst
    from kimodo.motion_rep.feature_utils import compute_heading_angle
    from kimodo.motion_rep.reps.kimodo_motionrep import KimodoMotionRep
    from kimodo.motion_rep.stats import Stats
    from kimodo.skeleton import build_skeleton

    _VENDORED_CACHE.update(
        {
            "torch": torch,
            "load_constraints_lst": load_constraints_lst,
            "compute_heading_angle": compute_heading_angle,
            "KimodoMotionRep": KimodoMotionRep,
            "Stats": Stats,
            "build_skeleton": build_skeleton,
        }
    )
    return _VENDORED_CACHE


def build_vendored_skeleton(skeleton: str):
    modules = vendored_modules()
    key = canonical_skeleton_key(skeleton)
    return modules["build_skeleton"](SKELETON_JOINTS[key])


def build_vendored_rep(
    skeleton: str,
    *,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
    stats_path=None,
):
    """Build a KimodoMotionRep with the requested normalization statistics.

    ``mean``/``std`` are installed as an in-memory upstream ``Stats`` object
    (exactly like docs/ref_conditioning.py --compare-upstream does); passing
    ``stats_path`` instead exercises the vendored split-stats loader.
    """
    modules = vendored_modules()
    torch = modules["torch"]
    skel = build_vendored_skeleton(skeleton)
    if stats_path is not None:
        return modules["KimodoMotionRep"](skel, fps=30.0, stats_path=str(stats_path))
    rep = modules["KimodoMotionRep"](skel, fps=30.0)
    if mean is not None and std is not None:
        stats = modules["Stats"]()
        stats.register_from_tensors(
            torch.from_numpy(np.array(mean, dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(std, dtype=np.float32, copy=True)),
        )
        rep.stats = stats
    return rep


def write_split_stats(stats_root, mean: np.ndarray, std: np.ndarray) -> Path:
    """Materialize upstream's split statistics layout (global_root/local_root/body)."""
    root = Path(stats_root)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("global_root", "local_root", "body"):
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        if name == "local_root":
            local_mean = np.zeros(4, dtype=np.float32)
            local_std = np.ones(4, dtype=np.float32)
        elif name == "global_root":
            local_mean = np.asarray(mean[0:5], dtype=np.float32)
            local_std = np.asarray(std[0:5], dtype=np.float32)
        else:
            local_mean = np.asarray(mean[5:], dtype=np.float32)
            local_std = np.asarray(std[5:], dtype=np.float32)
        np.save(directory / "mean.npy", local_mean)
        np.save(directory / "std.npy", local_std)
    return root


# ---------------------------------------------------------------------------
# Independent numpy oracle (docs/ref_conditioning.py).
# ---------------------------------------------------------------------------
_ORACLE_CACHE: dict[str, Any] = {}


def oracle_modules() -> dict[str, Any]:
    if _ORACLE_CACHE:
        return _ORACLE_CACHE
    spec = importlib.util.spec_from_file_location("kimodo_ref_conditioning", str(ORACLE_PATH))
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot import oracle from {ORACLE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    skeletons, soma = module.load_skeletons(SKELETON_DATA_PATH)
    _ORACLE_CACHE.update({"module": module, "skeletons": skeletons, "soma": soma})
    return _ORACLE_CACHE


@dataclass
class OracleOutput:
    observed_raw: np.ndarray
    observed_norm: np.ndarray
    mask: np.ndarray


def oracle_create_conditions(
    constraints: Sequence[Mapping[str, Any]],
    skeleton: str,
    frames: int,
    *,
    mean: np.ndarray,
    std: np.ndarray,
    batch_lengths: Sequence[int] | None = None,
) -> OracleOutput:
    """Evaluate the numpy oracle for one case (raw + normalized + mask)."""
    oracle = oracle_modules()
    module = oracle["module"]
    key = canonical_skeleton_key(skeleton)
    session = module.get_skeleton(oracle["skeletons"], key)
    rep = module.KimodoMotionRep(session, np.asarray(mean, np.float32), np.asarray(std, np.float32))
    csts = module.load_constraints_lst(
        list(constraints), session, oracle["skeletons"], oracle["soma"]
    )
    if batch_lengths is not None:
        lengths = [int(x) for x in batch_lengths]
        raw, mask = rep.create_conditions_from_constraints_batched(csts, lengths, False)
        norm, mask_norm = rep.create_conditions_from_constraints_batched(csts, lengths, True)
        frames_effective = max(lengths)
        batch = len(lengths)
        observed_raw = np.asarray(raw, np.float32).reshape(batch * frames_effective, -1)
        observed_norm = np.asarray(norm, np.float32).reshape(batch * frames_effective, -1)
        mask_out = np.asarray(mask, bool).reshape(batch * frames_effective, -1)
    else:
        raw, mask = rep.create_conditions_from_constraints(csts, frames, False)
        norm, mask_norm = rep.create_conditions_from_constraints(csts, frames, True)
        observed_raw = np.asarray(raw, np.float32)
        observed_norm = np.asarray(norm, np.float32)
        mask_out = np.asarray(mask, bool)
    assert np.array_equal(np.asarray(mask, bool), np.asarray(mask_norm, bool)), "oracle mask depends on normalize flag"
    return OracleOutput(observed_raw=observed_raw, observed_norm=observed_norm, mask=mask_out)


# ---------------------------------------------------------------------------
# Provenance helpers.
# ---------------------------------------------------------------------------
def run_command(
    command: Sequence[str],
    *,
    cwd=None,
    timeout: float = 600.0,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    if env:
        full_env.update({str(k): str(v) for k, v in env.items()})
    return subprocess.run(
        [str(part) for part in command],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=full_env,
    )


def git_state() -> dict[str, Any]:
    """Commit + working-tree state of the repository (evidence provenance)."""

    def git(*args: str) -> str:
        result = run_command(["git", "-C", str(REPO_ROOT), *args], timeout=60)
        return result.stdout.strip() if result.returncode == 0 else "<git failed>"

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "describe": git("describe", "--always", "--dirty"),
        "working_tree": "dirty" if status else "clean",
        "status_lines": status.splitlines() if status else [],
        "tracked_diff_sha256": sha256_bytes(git("diff", "HEAD").encode("utf-8")),
    }


def userland_description() -> str:
    """Human-readable Linux userland distribution, if available."""
    try:
        contents = Path("/etc/os-release").read_text(encoding="utf-8")
        for line in contents.splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return "unknown userland"


def environment_manifest() -> dict[str, Any]:
    ensure_import_paths()
    libc_name, libc_version = platform.libc_ver()
    return {
        "cwd": os.getcwd(),
        "repo_root": str(REPO_ROOT),
        "host": {
            "kernel": platform.release(),
            "userland": userland_description(),
            "libc": f"{libc_name} {libc_version}".strip(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "versions": package_versions(),
        "packages": {
            "kimodo": package_info("kimodo"),
            "kimodo_plus": package_info("kimodo_plus"),
            "motion_correction": package_info("motion_correction"),
        },
        "git": git_state(),
    }


def require_torch_stack() -> bool:
    """True when the vendored torch stack imports."""
    try:
        vendored_modules()
        return True
    except Exception:  # pragma: no cover - environment guard
        return False


# ---------------------------------------------------------------------------
# Vendored module hashes (provenance: T5 recorded upstream hashes; the
# vendored copies must be byte-identical for the cross-check to be meaningful).
# ---------------------------------------------------------------------------
VENDORED_MODULE_FILES = {
    "constraints_py": "constraints.py",
    "kinematics_py": "skeleton/kinematics.py",
    "transforms_py": "skeleton/transforms.py",
    "feature_utils_py": "motion_rep/feature_utils.py",
    "conditioning_py": "motion_rep/conditioning.py",
    "kimodo_motionrep_py": "motion_rep/reps/kimodo_motionrep.py",
    "base_py": "motion_rep/reps/base.py",
    "stats_py": "motion_rep/stats.py",
}


def vendored_module_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for key, relative in VENDORED_MODULE_FILES.items():
        path = VENDORED_KIMODO_DIR / relative
        hashes[key] = sha256_file(path) if path.is_file() else "MISSING"
    return hashes


def wait_for_file(path, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if Path(path).is_file():
            return True
        time.sleep(0.01)
    return Path(path).is_file()
