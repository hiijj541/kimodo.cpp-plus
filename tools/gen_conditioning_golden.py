#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate golden fixtures for the C++ constraint-conditioning port (T5).

The fixtures under tests/constraint/data/conditioning/ are produced by the
*unmodified upstream reference implementation* (kimodo constraints.py +
motion_rep/conditioning.py + KimodoMotionRep.create_conditions) running on
torch CPU, with skeleton assets taken from the repaired repo/assets tree (the
upstream snapshot has two corrupt asset files; tools/_kimodo_upstream.py
materializes a temporary asset tree with the checked-in fallbacks).

As a second, independent reference every case is also evaluated with
docs/ref_conditioning.py (the analyst numpy oracle). Upstream is the source of
truth: the generator asserts that oracle and upstream agree within tolerance
before writing the upstream result as the golden.

Usage
-----
    python3 tools/gen_conditioning_golden.py

    # optional overrides
    python3 tools/gen_conditioning_golden.py --out tests/constraint/data/conditioning \
        --upstream-root ../upstream-src --seed 20261205

What it writes
--------------
    <out>/manifest.json                 provenance + per-case summary + oracle errors
    <out>/cases/<case>/constraints.json  exact constraints JSON evaluated
    <out>/cases/<case>/meta.json         skeleton/dims/stats/mask count/sha256/fk inventory
    <out>/cases/<case>/observed_raw.f32  [T * D] f32 (to_normalize=False)
    <out>/cases/<case>/observed_norm.f32 [T * D] f32 (to_normalize=True, canonical stats)
    <out>/cases/<case>/mask.f32          [T * D] f32 0/1 (identical raw/normalized)
    <out>/cases/<case>/fk/<i:03d>/*      from_dict FK intermediates per constraint
    <out>/cases/<case>/fk/meta.json      per-constraint inventory

Coordinate/provenance facts (docs/CONSTRAINT_INPUT_SPEC.md):
- reference = nv-tlabs/kimodo main snapshot at ../upstream-src (constraints.py
  sha256 f438dd7114b04e000472eb319dc3ebb1c5b32a21515c43f7da6fc6325345100d);
- normalization stats = canonical deterministic recipe
  mean[d] = 0.02 * ((d % 7) - 3), std[d] = 0.5 + 0.01 * (d % 11), f32;
- the upstream 3-component smooth_root_2d quirk (columns [0,1] kept, i.e. x,y)
  is exercised by a dedicated case; the oracle prints its warning for it.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import os
import json
import pathlib
import sys
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
sys.path.insert(0, str(TOOLS_DIR))

import _kimodo_upstream as kup  # noqa: E402

import numpy as np  # noqa: E402

DEFAULT_UPSTREAM = kup.DEFAULT_UPSTREAM
DEFAULT_ASSETS = REPO_ROOT / "assets" / "skeletons"
DEFAULT_DEMO = REPO_ROOT / "assets" / "demo" / "examples"
DEFAULT_SKELETON_DATA = REPO_ROOT / "tools" / "skeleton_data.json"
DEFAULT_ORACLE = REPO_ROOT / "docs" / "ref_conditioning.py"
DEFAULT_OUT = REPO_ROOT / "tests" / "constraint" / "data" / "conditioning"

FORMAT_MANIFEST = "kimodo-constraint-conditioning-golden-v1"
FORMAT_CASE = "kimodo-constraint-conditioning-golden-case-v1"
FORMAT_FK = "kimodo-constraint-fk-dump-v1"

OBSERVED_TOLERANCE = 1e-5  # C++ target against these goldens
ORACLE_TOLERANCE = 2e-5    # oracle vs upstream (measured <= 4.7e-7)


# ---------------------------------------------------------------------------
# Small helpers.
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_f32(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array, dtype="<f4")
    return sha256_bytes(contiguous.tobytes())


def write_f32(path: pathlib.Path, values) -> None:
    array = np.ascontiguousarray(np.asarray(values), dtype="<f4")
    path.parent.mkdir(parents=True, exist_ok=True)
    array.tofile(path)


def write_i32(path: pathlib.Path, values) -> None:
    array = np.ascontiguousarray(np.asarray(values), dtype="<i4")
    path.parent.mkdir(parents=True, exist_ok=True)
    array.tofile(path)


def canonical_stats(motion_dim: int):
    """Deterministic synthetic stats (docs/ref_conditioning.py canonical_stats)."""
    mean = np.asarray([0.02 * ((d % 7) - 3) for d in range(motion_dim)], dtype=np.float32)
    std = np.asarray([0.5 + 0.01 * (d % 11) for d in range(motion_dim)], dtype=np.float32)
    return mean, std


def display_path(path) -> str:
    """Host-independent path string for the committed manifest.

    Paths inside the repository are repo-relative; external reference paths are
    expressed relative to the repository root (e.g. "../upstream-src") so no
    absolute host path is committed.
    """
    resolved = pathlib.Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return os.path.relpath(resolved, REPO_ROOT)


def non_finite_count(array: np.ndarray) -> int:
    return int(np.count_nonzero(~np.isfinite(np.asarray(array, dtype=np.float32))))


def max_abs_diff(actual: np.ndarray, expected: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    if actual.shape != expected.shape:
        raise SystemExit(f"shape mismatch: {actual.shape} vs {expected.shape}")
    if actual.size == 0:
        return 0.0
    if non_finite_count(actual) != 0 or non_finite_count(expected) != 0:
        return float("inf")
    return float(np.abs(actual - expected).max())


def deterministic_utc() -> str:
    """Stable provenance timestamp: SOURCE_DATE_EPOCH or the Unix epoch."""
    epoch_text = os.environ.get("SOURCE_DATE_EPOCH", "0").strip()
    try:
        epoch = int(epoch_text)
    except ValueError:
        epoch = 0
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Upstream torch reference (kimodo package imported without kimodo/__init__.py).
# ---------------------------------------------------------------------------
class UpstreamReference:
    def __init__(self, upstream_root: pathlib.Path, assets_root: pathlib.Path) -> None:
        kup.load_upstream_package(upstream_root)
        import torch  # noqa: PLC0415

        # torch 2.2 (the host interpreter) predates torch.compiler.is_compiling,
        # which upstream Stats._stats_for calls. Patch it to the eager default.
        if not hasattr(torch.compiler, "is_compiling"):
            torch.compiler.is_compiling = lambda: False
        self.torch = torch
        from kimodo.skeleton import definitions  # noqa: PLC0415

        self.tree, self.substitutions = kup.prepare_assets(assets_root)
        # Upstream constraints._convert_constraint_local_rots_to_skeleton
        # constructs a bare SOMASkeleton30() (default package asset folder) for
        # the 30->77 expansion. Point the package asset root at the repaired
        # tree so that lazy default-constructed skeletons load valid assets
        # (the raw upstream snapshot has two corrupt placeholder files).
        from kimodo import assets as kimodo_assets  # noqa: PLC0415

        kimodo_assets.SKELETONS_ROOT = self.tree
        self.skeletons = {}
        for class_name, folder, key, _aliases in kup.SKELETON_SPECS:
            skeleton_class = getattr(definitions, class_name)
            self.skeletons[key] = skeleton_class(folder=str(self.tree / folder))
        kup.inject_soma77(self.skeletons["somaskel30"], self.skeletons["somaskel77"])

        from kimodo.constraints import load_constraints_lst  # noqa: PLC0415
        from kimodo.motion_rep.reps.kimodo_motionrep import KimodoMotionRep  # noqa: PLC0415
        from kimodo.motion_rep.stats import Stats  # noqa: PLC0415

        self.load_constraints_lst = load_constraints_lst
        self.KimodoMotionRep = KimodoMotionRep
        self.Stats = Stats
        self.reps = {}

    def skeleton(self, key: str):
        return self.skeletons[key]

    def rep(self, key: str):
        if key not in self.reps:
            skeleton = self.skeletons[key]
            motion_dim = 9 + 12 * skeleton.nbjoints
            mean, std = canonical_stats(motion_dim)
            rep = self.KimodoMotionRep(skeleton, fps=30)
            stats = self.Stats()
            stats.register_from_tensors(self.torch.from_numpy(mean.copy()), self.torch.from_numpy(std.copy()))
            rep.stats = stats
            self.reps[key] = rep
        return self.reps[key]

    def load(self, skeleton_key: str, data):
        return self.load_constraints_lst(data, self.skeletons[skeleton_key])

    def conditions(self, skeleton_key: str, data, frames: int, normalize: bool):
        constraints = self.load(skeleton_key, data)
        rep = self.rep(skeleton_key)
        observed, mask = rep.create_conditions_from_constraints(constraints, frames, normalize, "cpu")
        return constraints, observed.detach().cpu().numpy(), mask.detach().cpu().numpy()

    def heading_angles(self, posed_joints) -> np.ndarray:
        from kimodo.motion_rep.feature_utils import compute_heading_angle  # noqa: PLC0415

        tensor = self.torch.from_numpy(np.ascontiguousarray(posed_joints, dtype=np.float32))
        return compute_heading_angle(tensor, self.skeletons["somaskel30"]).detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Independent numpy oracle (docs/ref_conditioning.py).
# ---------------------------------------------------------------------------
class OracleReference:
    def __init__(self, oracle_path: pathlib.Path, skeleton_data_path: pathlib.Path) -> None:
        spec = importlib.util.spec_from_file_location("ref_conditioning", oracle_path)
        if spec is None or spec.loader is None:
            raise SystemExit(f"cannot import oracle from {oracle_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["ref_conditioning"] = module
        spec.loader.exec_module(module)
        self.module = module
        self.skeletons, self.soma = module.load_skeletons(skeleton_data_path)
        self.reps = {}

    def skeleton(self, key: str):
        return self.module.get_skeleton(self.skeletons, key)

    def rep(self, key: str):
        if key not in self.reps:
            session = self.skeleton(key)
            motion_dim = 9 + 12 * session.joint_count
            mean, std = canonical_stats(motion_dim)
            self.reps[key] = self.module.KimodoMotionRep(session, mean, std)
        return self.reps[key]

    def conditions(self, skeleton_key: str, data, frames: int, normalize: bool):
        session = self.skeleton(skeleton_key)
        constraints = self.module.load_constraints_lst(data, session, self.skeletons, self.soma)
        return self.rep(skeleton_key).create_conditions_from_constraints(constraints, frames, normalize)


# ---------------------------------------------------------------------------
# Synthetic constraints JSON generation (deterministic).
# ---------------------------------------------------------------------------
def make_local_rotations(rng: np.random.Generator, frames: int, joints: int) -> np.ndarray:
    return rng.uniform(-0.4, 0.4, size=(frames, joints, 3))


def make_root_positions(rng: np.random.Generator, frames: int) -> np.ndarray:
    return np.stack(
        [
            rng.uniform(-1.0, 1.0, size=frames),
            rng.uniform(0.8, 1.2, size=frames),
            rng.uniform(-1.0, 1.0, size=frames),
        ],
        axis=-1,
    )


def make_smooth_root(rng: np.random.Generator, frames: int, width: int = 2) -> np.ndarray:
    return rng.uniform(-2.0, 2.0, size=(frames, width))


def make_heading(rng: np.random.Generator, frames: int) -> np.ndarray:
    angles = rng.uniform(-np.pi, np.pi, size=frames)
    return np.stack([np.cos(angles), np.sin(angles)], axis=-1)


def constraint_payload(
    kind: str,
    frame_indices,
    rng: np.random.Generator,
    joints: int,
    *,
    smooth_width: int = 2,
    joint_names=None,
    with_heading: bool = False,
) -> dict:
    frames = len(frame_indices)
    payload = {
        "type": kind,
        "frame_indices": [int(frame) for frame in frame_indices],
    }
    if kind == "root2d":
        payload["smooth_root_2d"] = make_smooth_root(rng, frames, smooth_width).tolist()
        if with_heading:
            payload["global_root_heading"] = make_heading(rng, frames).tolist()
        return payload
    payload["local_joints_rot"] = make_local_rotations(rng, frames, joints).tolist()
    payload["root_positions"] = make_root_positions(rng, frames).tolist()
    payload["smooth_root_2d"] = make_smooth_root(rng, frames, smooth_width).tolist()
    if joint_names is not None:
        payload["joint_names"] = list(joint_names)
    return payload


def make_all_types_constraints(joints: int, seed: int) -> list:
    """All 7 constraint types + deliberate duplicate-target overlap.

    Ordering matters: the trailing root2d/fullbody/end-effector entries target
    frames already constrained by an earlier entry, so the fixtures exercise
    the upstream last-occurrence-wins gather semantics for every write block.
    """
    rng = np.random.default_rng(seed)
    constraints = []
    # root2d with JSON-provided heading, frames 0 and 2.
    constraints.append(constraint_payload("root2d", [0, 2], rng, joints, with_heading=True))
    # fullbody at frames 1 and 2 (frame 2 overlaps the root2d above).
    constraints.append(constraint_payload("fullbody", [1, 2], rng, joints))
    # the four EE shorthand subclasses, one frame each; joints ignore JSON names.
    constraints.append(constraint_payload("left-hand", [3], rng, joints))
    constraints.append(constraint_payload("right-hand", [4], rng, joints))
    constraints.append(constraint_payload("left-foot", [5], rng, joints))
    constraints.append(constraint_payload("right-foot", [6], rng, joints))
    # base end-effector: joint_names REQUIRED, multi-group expansion.
    constraints.append(
        constraint_payload(
            "end-effector",
            [7, 8],
            rng,
            joints,
            joint_names=["LeftHand", "Hips", "RightFoot"],
        )
    )
    # Duplicate-target stress: same frames as earlier entries, later entries win.
    constraints.append(constraint_payload("root2d", [2, 9], rng, joints, with_heading=True))
    constraints.append(constraint_payload("fullbody", [9], rng, joints))
    constraints.append(
        constraint_payload("end-effector", [9], rng, joints, joint_names=["Hips", "LeftFoot"])
    )
    # A subclass that carries a bogus joint_names field: upstream ignores it.
    payload = constraint_payload("left-hand", [10], rng, joints)
    payload["joint_names"] = ["NotAnEndEffectorName"]
    constraints.append(payload)
    return constraints


def make_quirk_case_constraints(joints: int, seed: int) -> list:
    """3-component smooth_root_2d for all three classes (upstream quirk)."""
    rng = np.random.default_rng(seed)
    return [
        constraint_payload("root2d", [0, 1], rng, joints, smooth_width=3, with_heading=True),
        constraint_payload("fullbody", [2], rng, joints, smooth_width=3),
        constraint_payload("left-hand", [3], rng, joints, smooth_width=3),
    ]


def make_fallback_constraints(joints: int, seed: int) -> list:
    """Fullbody + end-effector without smooth_root_2d: FK root (x, z) fallback."""
    rng = np.random.default_rng(seed)
    fullbody = constraint_payload("fullbody", [1, 4], rng, joints)
    del fullbody["smooth_root_2d"]
    end_effector = constraint_payload(
        "end-effector", [2], rng, joints, joint_names=["LeftHand", "Hips"]
    )
    del end_effector["smooth_root_2d"]
    return [fullbody, end_effector]


def make_duplicate_frames_constraints(joints: int, seed: int) -> list:
    """Two fullbody constraints on the same frame: the second must win."""
    rng = np.random.default_rng(seed)
    first = constraint_payload("fullbody", [2], rng, joints)
    second = constraint_payload("fullbody", [2], rng, joints)
    # Make the winner trivially recognisable: smooth root x/z come straight
    # from the JSON, root y from root_positions[1].
    second["smooth_root_2d"] = [[-7.25, 3.5]]
    second["root_positions"] = [[0.0, 1.75, 0.0]]
    return [first, second]


# ---------------------------------------------------------------------------
# Case inventory.
# ---------------------------------------------------------------------------
def demo_cases() -> list:
    cases = []
    demo_models = (
        ("kimodo-soma-rp", "somaskel30"),
        ("kimodo-g1-rp", "g1skel34"),
    )
    for model, skeleton_key in demo_models:
        for path in sorted((DEFAULT_DEMO / model).glob("*/constraints.json")):
            name = "demo_" + model.replace("kimodo-", "") + "_" + path.parent.name
            cases.append(
                {
                    "name": name,
                    "skeleton": skeleton_key,
                    "source": str(path.relative_to(REPO_ROOT)),
                    "constraints_path": path,
                    "frames": None,  # computed from max frame index + 1
                    "seed": None,
                    "description": f"upstream demo constraint file {path.relative_to(REPO_ROOT)}",
                }
            )
    return cases


def synthetic_cases() -> list:
    cases = []
    seed_base = 20261205
    for index, skeleton_key in enumerate(("smplx22", "somaskel30", "somaskel77", "g1skel34")):
        cases.append(
            {
                "name": f"synthetic_all_types_{skeleton_key}",
                "skeleton": skeleton_key,
                "source": None,
                "constraints": ("all_types",),
                "json_joints": (22, 30, 77, 34)[index],
                "frames": 12,
                "seed": seed_base + index,
                "description": "synthetic all-7-types + duplicate-target overlap case",
            }
        )
    cases.append(
        {
            "name": "synthetic_3d_smooth_root_quirk_somaskel30",
            "skeleton": "somaskel30",
            "source": None,
            "constraints": ("quirk",),
            "frames": 5,
            "seed": seed_base + 100,
            "description": "3-component smooth_root_2d quirk (columns [0,1] = x,y) for root2d/fullbody/left-hand",
        }
    )
    cases.append(
        {
            "name": "synthetic_duplicate_frames_last_wins_somaskel30",
            "skeleton": "somaskel30",
            "source": None,
            "constraints": ("duplicate_frames",),
            "frames": 4,
            "seed": seed_base + 101,
            "description": "two fullbody constraints on the same frame; the second one wins",
        }
    )
    cases.append(
        {
            "name": "synthetic_cross_soma30_json_on_soma77_session",
            "skeleton": "somaskel77",
            "source": None,
            "constraints": ("all_types",),
            "json_joints": 30,
            "frames": 12,
            "seed": seed_base + 102,
            "description": "30-joint constraints JSON resolved against a 77-joint SOMA session (30->77 relaxed-hands expansion)",
        }
    )
    cases.append(
        {
            "name": "synthetic_cross_soma77_json_on_soma30_session",
            "skeleton": "somaskel30",
            "source": None,
            "constraints": ("all_types",),
            "json_joints": 77,
            "frames": 12,
            "seed": seed_base + 103,
            "description": "77-joint constraints JSON resolved against a 30-joint SOMA session (77->30 slice)",
        }
    )
    cases.append(
        {
            "name": "synthetic_empty_constraints_somaskel30",
            "skeleton": "somaskel30",
            "source": None,
            "constraints": ("empty",),
            "frames": 6,
            "seed": None,
            "description": "empty constraints array: all-zero raw observed, normalize(0) when normalized, all-false mask",
        }
    )
    cases.append(
        {
            "name": "synthetic_zero_frame_condition_somaskel30",
            "skeleton": "somaskel30",
            "source": None,
            "constraints": ("empty",),
            "frames": 0,
            "seed": None,
            "description": "zero-frame condition (T=0) with no constraints: empty observed/mask files",
        }
    )
    cases.append(
        {
            "name": "synthetic_smooth_root_fallback_somaskel30",
            "skeleton": "somaskel30",
            "source": None,
            "constraints": ("fallback",),
            "frames": 6,
            "seed": seed_base + 104,
            "description": "fullbody/end-effector JSON without smooth_root_2d: FK root (x, z) fallback",
        }
    )
    return cases


def build_case_constraints(case: dict):
    """Returns (data, description). For demo cases data is loaded from disk."""
    if case.get("source"):
        data = json.loads(pathlib.Path(REPO_ROOT / case["source"]).read_text(encoding="utf-8"))
        frames = max((int(frame) for c in data for frame in c["frame_indices"]), default=-1) + 1
        case["frames"] = frames
        return data
    spec = case["constraints"]
    kind = spec[0]
    seed = case["seed"]
    if kind == "all_types":
        # Joint count of the JSON rotation block. It differs from the session
        # joint count for the SOMA 30<->77 cross cases.
        json_joints = int(case["json_joints"])
        return make_all_types_constraints(json_joints, seed)
    if kind == "quirk":
        return make_quirk_case_constraints(30, seed)
    if kind == "duplicate_frames":
        return make_duplicate_frames_constraints(30, seed)
    if kind == "empty":
        return []
    if kind == "fallback":
        return make_fallback_constraints(int(case.get("json_joints", 30)), seed)
    raise SystemExit(f"unknown synthetic case kind {kind!r}")


# ---------------------------------------------------------------------------
# FK intermediate dump.
# ---------------------------------------------------------------------------
def dump_constraint_fk(directory: pathlib.Path, index: int, constraint, session, oracle: OracleReference) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    frame_indices = np.asarray(constraint.frame_indices.numpy(), dtype=np.int32)
    write_i32(directory / "frame_indices.i32", frame_indices)
    files = ["frame_indices.i32"]
    entry = {
        "index": index,
        "dir": f"{index:03d}",
        "type": constraint.name,
        "frames": int(len(frame_indices)),
        "has_fk": hasattr(constraint, "global_joints_positions"),
        "files": files,
        "pos_indices": [],
        "rot_indices": [],
    }
    if hasattr(constraint, "pos_indices"):
        entry["pos_indices"] = [int(value) for value in constraint.pos_indices.detach().cpu().numpy().tolist()]
    if hasattr(constraint, "rot_indices"):
        entry["rot_indices"] = [int(value) for value in constraint.rot_indices.detach().cpu().numpy().tolist()]
    if entry["has_fk"]:
        positions = np.ascontiguousarray(constraint.global_joints_positions.detach().cpu().numpy(), dtype=np.float32)
        rotations = np.ascontiguousarray(constraint.global_joints_rots.detach().cpu().numpy(), dtype=np.float32)
        smooth_root = np.ascontiguousarray(constraint.smooth_root_2d.detach().cpu().numpy(), dtype=np.float32)
        root_y = np.ascontiguousarray(constraint.root_y_pos.detach().cpu().numpy(), dtype=np.float32)
        heading = np.ascontiguousarray(
            constraint.global_root_heading.detach().cpu().numpy(), dtype=np.float32
        )
        angles = np.ascontiguousarray(
            oracle.module.compute_heading_angle(positions, session.hip_indices), dtype=np.float32
        )
        write_f32(directory / "global_joints_positions.f32", positions.reshape(-1))
        write_f32(directory / "global_joints_rots.f32", rotations.reshape(-1))
        write_f32(directory / "smooth_root_2d.f32", smooth_root.reshape(-1))
        write_f32(directory / "root_y_pos.f32", root_y.reshape(-1))
        write_f32(directory / "global_root_heading.f32", heading.reshape(-1))
        write_f32(directory / "heading.f32", angles.reshape(-1))
        files.extend(
            [
                "global_joints_positions.f32",
                "global_joints_rots.f32",
                "smooth_root_2d.f32",
                "root_y_pos.f32",
                "global_root_heading.f32",
                "heading.f32",
            ]
        )
    else:
        smooth_root = np.ascontiguousarray(constraint.smooth_root_2d.detach().cpu().numpy(), dtype=np.float32)
        write_f32(directory / "smooth_root_2d.f32", smooth_root.reshape(-1))
        files.append("smooth_root_2d.f32")
        heading = getattr(constraint, "global_root_heading", None)
        if heading is not None:
            heading_np = np.ascontiguousarray(heading.detach().cpu().numpy(), dtype=np.float32)
            write_f32(directory / "global_root_heading.f32", heading_np.reshape(-1))
            files.append("global_root_heading.f32")
    entry["files"] = files
    return entry

# ---------------------------------------------------------------------------
# Expected values (cross-checks from docs/CONSTRAINT_INPUT_SPEC.md section 7.8)
# ---------------------------------------------------------------------------
EXPECTED_DEMO_MASK_TRUE = {
    "demo_soma-rp_03_full_body_keyframes": 190,
    "demo_soma-rp_04_ee_constraint": 106,
    "demo_soma-rp_05_root_path": 600,
    "demo_soma-rp_06_root_waypoints": 6,
    "demo_soma-rp_07_mixed_constraints": 397,
    "demo_g1-rp_02_multi_text_ee_constraint": 58,
    "demo_g1-rp_03_full_body_keyframes": 321,
    "demo_g1-rp_04_ee_constraint": 99,
    "demo_g1-rp_05_root_path": 362,
    "demo_g1-rp_06_root_waypoints": 8,
}


def main(argv=None) -> int:
    import shutil  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="Generate constraint-conditioning golden fixtures")
    parser.add_argument("--upstream-root", type=pathlib.Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--assets-root", type=pathlib.Path, default=DEFAULT_ASSETS)
    parser.add_argument("--demo-root", type=pathlib.Path, default=DEFAULT_DEMO)
    parser.add_argument("--skeleton-data", type=pathlib.Path, default=DEFAULT_SKELETON_DATA)
    parser.add_argument("--oracle", type=pathlib.Path, default=DEFAULT_ORACLE)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args(argv)

    print(f"upstream root : {display_path(args.upstream_root)}")
    print(f"assets root   : {display_path(args.assets_root)}")
    print(f"oracle        : {display_path(args.oracle)}")
    print(f"output root   : {display_path(args.out)}")
    if not (args.upstream_root / "kimodo" / "constraints.py").is_file():
        raise SystemExit(f"upstream kimodo package not found under {args.upstream_root}")
    if not args.skeleton_data.is_file():
        raise SystemExit(f"skeleton data not found: {args.skeleton_data}")
    if not args.oracle.is_file():
        raise SystemExit(f"oracle not found: {args.oracle}")

    upstream = UpstreamReference(args.upstream_root, args.assets_root)
    oracle = OracleReference(args.oracle, args.skeleton_data)

    out_root = args.out
    cases_root = out_root / "cases"
    if cases_root.exists():
        shutil.rmtree(cases_root)
    cases_root.mkdir(parents=True, exist_ok=True)

    cases = demo_cases() + synthetic_cases()
    # Apply the deterministic seed override for the default seed: case-local
    # seeds are already deterministic; --seed only shifts the synthetic cases.
    seed_shift = args.seed - 20261205
    if seed_shift != 0:
        for case in cases:
            if case.get("seed") is not None:
                case["seed"] += seed_shift

    manifest_cases = []
    failures = []
    print()
    print(f"{'case':<52} {'skel':<10} {'T':>4} {'mask':>6} {'oracle_raw':>11} {'oracle_norm':>11} {'mask_mm':>7}")
    print("-" * 108)
    for case in cases:
        name = case["name"]
        data = build_case_constraints(case)
        frames = int(case["frames"])
        skeleton_key = case["skeleton"]
        up_session = upstream.skeleton(skeleton_key)
        or_session = oracle.skeleton(skeleton_key)
        joints = int(up_session.nbjoints)
        motion_dim = 9 + 12 * joints
        mean, std = canonical_stats(motion_dim)

        constraints_up, obs_raw, mask = upstream.conditions(skeleton_key, data, frames, False)
        _, obs_norm, mask_norm = upstream.conditions(skeleton_key, data, frames, True)
        obs_raw = np.ascontiguousarray(obs_raw, dtype=np.float32)
        obs_norm = np.ascontiguousarray(obs_norm, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)
        mask_norm = np.asarray(mask_norm, dtype=bool)
        if obs_raw.shape != (frames, motion_dim) or obs_norm.shape != (frames, motion_dim):
            failures.append(f"{name}: unexpected observed shape {obs_raw.shape}")
            continue
        if not np.array_equal(mask, mask_norm):
            failures.append(f"{name}: upstream mask differs between raw and normalized builds")
        mask_f32 = mask.astype(np.float32)

        # ---- independent numpy oracle cross-check -------------------------
        or_raw, or_mask = oracle.conditions(skeleton_key, data, frames, False)
        or_norm, _ = oracle.conditions(skeleton_key, data, frames, True)
        or_raw = np.ascontiguousarray(or_raw, dtype=np.float32)
        or_norm = np.ascontiguousarray(or_norm, dtype=np.float32)
        or_mask = np.asarray(or_mask, dtype=bool)
        raw_err = max_abs_diff(or_raw, obs_raw)
        norm_err = max_abs_diff(or_norm, obs_norm)
        mask_mismatch = int((or_mask != mask).sum())
        non_finite = {
            "upstream_raw": non_finite_count(obs_raw),
            "upstream_norm": non_finite_count(obs_norm),
            "oracle_raw": non_finite_count(or_raw),
            "oracle_norm": non_finite_count(or_norm),
        }
        if any(non_finite.values()):
            failures.append(f"{name}: non-finite observed values {non_finite}")
        if mask_mismatch != 0:
            failures.append(f"{name}: oracle mask mismatch {mask_mismatch}")
        if raw_err > ORACLE_TOLERANCE or norm_err > ORACLE_TOLERANCE:
            failures.append(f"{name}: oracle observed error raw={raw_err:.3e} norm={norm_err:.3e}")

        # ---- expected demo mask counts (spec section 7.8) ----------------
        expected_mask = EXPECTED_DEMO_MASK_TRUE.get(name)
        if expected_mask is not None and int(mask.sum()) != expected_mask:
            failures.append(f"{name}: mask_true {int(mask.sum())} != expected {expected_mask}")

        # ---- structural cross-checks for the targeted synthetic cases ----
        if "duplicate_frames" in name:
            expected_smooth = [-7.25, 1.75, 3.5]
            got = [float(value) for value in obs_raw[2, 0:3]]
            if not np.allclose(got, expected_smooth, atol=1e-6):
                failures.append(f"{name}: last-wins smooth root {got} != {expected_smooth}")
        if "3d_smooth_root_quirk" in name:
            root2d = constraints_up[0]
            stored = root2d.smooth_root_2d.detach().cpu().numpy()
            input_values = np.asarray(data[0]["smooth_root_2d"], dtype=np.float32)
            expected = input_values[:, [0, 1]]
            if not np.allclose(stored, expected, atol=0.0):
                failures.append(f"{name}: 3-component smooth_root_2d quirk not applied")
        if "empty_constraints" in name:
            if not np.all(obs_raw == 0.0):
                failures.append(f"{name}: raw observed is not all zeros")
            if mask.any():
                failures.append(f"{name}: empty constraint mask is not all false")

        # ---- write the golden case ---------------------------------------
        case_dir = cases_root / name
        case_dir.mkdir(parents=True, exist_ok=True)
        constraints_text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        (case_dir / "constraints.json").write_text(constraints_text, encoding="utf-8")
        write_f32(case_dir / "observed_raw.f32", obs_raw.reshape(-1))
        write_f32(case_dir / "observed_norm.f32", obs_norm.reshape(-1))
        write_f32(case_dir / "mask.f32", mask_f32.reshape(-1))

        # ---- FK intermediates (per constraint, from_dict state) ----------
        fk_root = case_dir / "fk"
        fk_root.mkdir(parents=True, exist_ok=True)
        fk_entries = []
        for index, constraint in enumerate(constraints_up):
            fk_entries.append(
                dump_constraint_fk(fk_root / f"{index:03d}", index, constraint, or_session, oracle)
            )
        fk_meta = {
            "format": FORMAT_FK,
            "skeleton": skeleton_key,
            "joints": joints,
            "constraints": fk_entries,
        }
        (fk_root / "meta.json").write_text(json.dumps(fk_meta, indent=2) + "\n", encoding="utf-8")

        case_meta = {
            "format": FORMAT_CASE,
            "name": name,
            "description": case["description"],
            "source": case["source"],
            "skeleton": skeleton_key,
            "joints": joints,
            "motion_dim": motion_dim,
            "frames": frames,
            "seed": case["seed"],
            "stats": {
                "recipe": "canonical",
                "mean": [float(value) for value in mean],
                "std": [float(value) for value in std],
            },
            "mask_true": int(mask.sum()),
            "observed_raw_sha256": sha256_f32(obs_raw),
            "observed_norm_sha256": sha256_f32(obs_norm),
            "mask_sha256": sha256_f32(mask_f32),
            "constraints_sha256": sha256_bytes(constraints_text.encode("utf-8")),
            "oracle": {
                "observed_raw_max_abs": raw_err,
                "observed_norm_max_abs": norm_err,
                "mask_mismatch": mask_mismatch,
                "non_finite": non_finite,
            },
            "fk": fk_entries,
        }
        (case_dir / "meta.json").write_text(json.dumps(case_meta, indent=2) + "\n", encoding="utf-8")

        manifest_cases.append(
            {
                "name": name,
                "dir": f"cases/{name}",
                "description": case["description"],
                "source": case["source"],
                "skeleton": skeleton_key,
                "joints": joints,
                "motion_dim": motion_dim,
                "frames": frames,
                "seed": case["seed"],
                "mask_true": int(mask.sum()),
                "observed_raw_sha256": case_meta["observed_raw_sha256"],
                "observed_norm_sha256": case_meta["observed_norm_sha256"],
                "mask_sha256": case_meta["mask_sha256"],
                "constraints_sha256": case_meta["constraints_sha256"],
                "oracle_observed_raw_max_abs": raw_err,
                "oracle_observed_norm_max_abs": norm_err,
                "oracle_mask_mismatch": mask_mismatch,
                "fk_constraints": len(fk_entries),
            }
        )
        print(
            f"{name:<52} {skeleton_key:<10} {frames:>4} {int(mask.sum()):>6} "
            f"{raw_err:>11.3e} {norm_err:>11.3e} {mask_mismatch:>7}"
        )

    # ---- manifest --------------------------------------------------------
    substitutions = []
    for substitution in upstream.substitutions:
        cleaned = dict(substitution)
        for key in ("asset", "fallback"):
            if key in cleaned:
                cleaned[key] = display_path(cleaned[key])
        substitutions.append(cleaned)

    manifest = {
        "format": FORMAT_MANIFEST,
        "generated_by": "tools/gen_conditioning_golden.py",
        "generated_utc": deterministic_utc(),
        "generator_sha256": sha256_file(pathlib.Path(__file__).resolve()),
        "upstream": {
            "kind": "nv-tlabs/kimodo main snapshot (read-only reference)",
            "root": display_path(args.upstream_root),
            "constraints_py_sha256": sha256_file(args.upstream_root / "kimodo" / "constraints.py"),
            "kinematics_py_sha256": sha256_file(args.upstream_root / "kimodo" / "skeleton" / "kinematics.py"),
            "transforms_py_sha256": sha256_file(args.upstream_root / "kimodo" / "skeleton" / "transforms.py"),
            "feature_utils_py_sha256": sha256_file(
                args.upstream_root / "kimodo" / "motion_rep" / "feature_utils.py"
            ),
            "conditioning_py_sha256": sha256_file(
                args.upstream_root / "kimodo" / "motion_rep" / "conditioning.py"
            ),
            "kimodo_motionrep_py_sha256": sha256_file(
                args.upstream_root / "kimodo" / "motion_rep" / "reps" / "kimodo_motionrep.py"
            ),
            "base_py_sha256": sha256_file(args.upstream_root / "kimodo" / "motion_rep" / "reps" / "base.py"),
            "stats_py_sha256": sha256_file(args.upstream_root / "kimodo" / "motion_rep" / "stats.py"),
        },
        "assets": {
            "root": display_path(args.assets_root),
            "skeleton_data": {
                "path": display_path(args.skeleton_data),
                "sha256": sha256_file(args.skeleton_data),
            },
            "substitutions": substitutions,
        },
        "oracle": {
            "path": display_path(args.oracle),
            "sha256": sha256_file(args.oracle),
            "agreement": "upstream is the source of truth; oracle errors recorded per case",
        },
        "python": {
            "version": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": upstream.torch.__version__,
        },
        "stats_recipe": {
            "name": "canonical",
            "mean": "mean[d] = 0.02 * ((d % 7) - 3)",
            "std": "std[d] = 0.5 + 0.01 * (d % 11)",
            "dtype": "float32",
        },
        "features": {
            "smooth_root_pos": "[0, 3)",
            "global_root_heading": "[3, 5)",
            "local_joints_positions": "[5, 5 + 3J)",
            "global_rot_data": "[5 + 3J, 5 + 9J)",
            "velocities": "[5 + 9J, 5 + 12J)",
            "foot_contacts": "[5 + 12J, 9 + 12J)",
            "motion_dim": "9 + 12J",
        },
        "tolerances": {
            "cpp_observed_max_abs": OBSERVED_TOLERANCE,
            "oracle_vs_upstream_max_abs": ORACLE_TOLERANCE,
            "mask": "bit-identical (0/1 f32)",
        },
        "cases": manifest_cases,
    }
    oracle_sha256 = sha256_file(args.oracle)
    if manifest["oracle"]["sha256"] != oracle_sha256:
        failures.append("manifest oracle sha256 does not match the oracle file")
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    written_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if written_manifest["oracle"]["sha256"] != sha256_file(args.oracle):
        failures.append("written manifest oracle sha256 does not match the oracle file")

    total_bytes = 0
    for path in out_root.rglob("*"):
        if path.is_file():
            total_bytes += path.stat().st_size
    print()
    print(f"wrote {len(manifest_cases)} cases, {total_bytes / (1024 * 1024):.2f} MiB under {out_root}")
    print(f"manifest: {manifest_path}")
    if failures:
        print("FAILURES:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: all cases agree with the numpy oracle and the expected values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())