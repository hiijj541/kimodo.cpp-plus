#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""T9 parity reference generator: vendored upstream Python + independent oracle.

This script is the *reference side* of the C++ constraint-parity harness.  For a
fixed, reproducible case matrix it writes the exact tensors the upstream Python
implementation produces, so that compare.py can diff the C++ ``kmd-constraint-dump``
output against them elementwise.

Source of truth for the reference (two independent implementations, both required
to agree before a case is accepted):

1. **vendored upstream Python** -- repo/python/kimodo, byte-identical copies of the
   nv-tlabs/kimodo modules (source of truth).  Constraints are parsed with
   ``kimodo.constraints.load_constraints_lst`` and conditioned with
   ``KimodoMotionRep.create_conditions_from_constraints`` on CPU f32.
2. **numpy oracle** -- docs/ref_conditioning.py, an independent literal port of the
   same formulas (no torch, no vendored imports).  Disagreement between (1) and (2)
   is reported as an error even when no C++ code is involved.

What is written per case (under <out>/cases/<case>/):
    constraints.json          exact JSON evaluated
    stats.json                only for non-canonical statistics cases
    observed_raw.f32          [T * D] (or [B*T*D] for batch cases), upstream raw
    observed_norm.f32         [T * D], upstream normalized
    mask.f32                  [T * D] f32 0/1 (normalized and raw masks agree)
    oracle_raw.f32            numpy-oracle raw observed (second reference)
    oracle_norm.f32           numpy-oracle normalized observed
    oracle_mask.f32           numpy-oracle mask
    fk/<i:03d>/...            from_dict FK intermediates, same layout as the C++
                              CLI --fk-dump (frame_indices.i32, global_joints_rots,
                              global_joints_positions, root_y_pos,
                              global_root_heading, heading, smooth_root_2d)
    fk/meta.json              FK file inventory + EE pos/rot indices
    meta.json                 per-case provenance / summary

Plus <out>/manifest.json with the case list, environment, module hashes, sha256 of
every generated file, and the measured oracle-vs-upstream agreement.

Two modes:
    python3 tests/parity/gen_reference.py                 # generate references
    python3 tests/parity/gen_reference.py --verify-t5     # independently verify
                                                          # T5's committed golden
                                                          # fixtures (recompute
                                                          # with vendored python +
                                                          # oracle; do not trust
                                                          # T5's own test binaries)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import parity_common as pc

FORMAT_REFERENCE = "kimodo-parity-reference-v1"
FORMAT_T5_VERIFICATION = "kimodo-parity-t5-verification-v1"

# Exact committed T5 fixture inventory.  The guard makes coverage loss visible:
# an empty or truncated manifest, or one missing a fixture, fails verification
# instead of shrinking the report to a smaller green run (M-24).
EXPECTED_T5_CASE_NAMES = (
    "demo_soma-rp_03_full_body_keyframes",
    "demo_soma-rp_04_ee_constraint",
    "demo_soma-rp_05_root_path",
    "demo_soma-rp_06_root_waypoints",
    "demo_soma-rp_07_mixed_constraints",
    "demo_g1-rp_02_multi_text_ee_constraint",
    "demo_g1-rp_03_full_body_keyframes",
    "demo_g1-rp_04_ee_constraint",
    "demo_g1-rp_05_root_path",
    "demo_g1-rp_06_root_waypoints",
    "synthetic_all_types_smplx22",
    "synthetic_all_types_somaskel30",
    "synthetic_all_types_somaskel77",
    "synthetic_all_types_g1skel34",
    "synthetic_3d_smooth_root_quirk_somaskel30",
    "synthetic_duplicate_frames_last_wins_somaskel30",
    "synthetic_cross_soma30_json_on_soma77_session",
    "synthetic_cross_soma77_json_on_soma30_session",
    "synthetic_empty_constraints_somaskel30",
    "synthetic_zero_frame_condition_somaskel30",
    "synthetic_smooth_root_fallback_somaskel30",
)
UPSTREAM_STATS_FIXTURE = (
    pc.PARITY_DIR / "fixtures" / "upstream" / "kimodo" / "motion_rep" / "stats.py"
)
UPSTREAM_CONSTRAINTS_FIXTURE = (
    pc.PARITY_DIR / "fixtures" / "upstream" / "kimodo" / "constraints.py"
)
UPSTREAM_CONSTRAINTS_PATCH = (
    pc.PARITY_DIR / "fixtures" / "upstream" / "kimodo" / "constraints.py.adaptation.patch"
)

# Tolerances.  The C++ port is compared against the vendored upstream reference;
# docs/CONSTRAINT_INPUT_SPEC.md appendix D measured <= 4.7e-7 for the same
# upstream-vs-oracle matrix, so ~1e-5 leaves one order of magnitude of headroom
# for compiler/FMA differences while still catching genuine math bugs.
OBSERVED_TOLERANCE = 1e-5
FK_TOLERANCE = 1e-5
ORACLE_TOLERANCE = 2e-5


# ===========================================================================
# Deterministic synthetic value generators (no RNG: integer formulas only, so
# every run in every environment produces identical JSON input data).
# ===========================================================================
def _aa(frame: int, joint: int, component: int, amplitude: float = 0.05) -> float:
    """Deterministic small axis-angle component, roughly in [-0.5, 0.5] rad."""
    return float(amplitude * (((frame * 17 + joint * 31 + component * 7) % 21) - 10))


def _root_position(frame: int, offset: float = 0.0) -> list[float]:
    return [
        round(-0.35 + 0.11 * frame + offset, 6),
        round(0.90 + 0.02 * (frame % 5) + offset, 6),
        round(0.45 - 0.07 * frame + offset, 6),
    ]


def _smooth_root(frame: int, offset: float = 0.0) -> list[float]:
    return [round(-0.35 + 0.11 * frame + offset, 6), round(0.45 - 0.07 * frame + offset, 6)]


def _joint_rotations(frames: Sequence[int], joints: int, amplitude: float = 0.05) -> list:
    return [[[_aa(frame, joint, component, amplitude) for component in range(3)]
             for joint in range(joints)] for frame in frames]


def _heading_cos_sin(frame: int) -> list[float]:
    angle = 0.2 * frame - 0.7
    return [float(round(np.cos(angle), 6)), float(round(np.sin(angle), 6))]


def _root2d_constraint(frames: Sequence[int], *, heading: bool = True, angle_offset: float = 0.0,
                       smooth_root_3d: bool = False) -> dict[str, Any]:
    constraint: dict[str, Any] = {
        "type": "root2d",
        "frame_indices": list(frames),
        "smooth_root_2d": (
            [[round(-0.35 + 0.11 * frame + angle_offset, 6),
              round(0.45 - 0.07 * frame + angle_offset, 6),
              round(1.0 + 0.25 * frame, 6)] for frame in frames]
            if smooth_root_3d
            else [_smooth_root(frame, angle_offset) for frame in frames]
        ),
    }
    if heading:
        constraint["global_root_heading"] = [_heading_cos_sin(frame) for frame in frames]
    return constraint


def _fullbody_constraint(frames: Sequence[int], joints: int, *, smooth: bool,
                         smooth_root_3d: bool = False, joint_amp: float = 0.05,
                         root_offset: float = 0.0) -> dict[str, Any]:
    constraint: dict[str, Any] = {
        "type": "fullbody",
        "frame_indices": list(frames),
        "local_joints_rot": _joint_rotations(frames, joints, joint_amp),
        "root_positions": [_root_position(frame, root_offset) for frame in frames],
    }
    if smooth:
        constraint["smooth_root_2d"] = (
            [[round(-0.35 + 0.11 * frame + root_offset, 6),
              round(0.45 - 0.07 * frame + root_offset, 6),
              round(2.0 + 0.5 * frame, 6)] for frame in frames]
            if smooth_root_3d
            else [_smooth_root(frame, root_offset) for frame in frames]
        )
    return constraint


_EE_NAMES = ("left-hand", "right-hand", "left-foot", "right-foot")


def _ee_constraint(kind: str, frames: Sequence[int], joints: int, *,
                   smooth: bool = True, smooth_root_3d: bool = False,
                   joint_amp: float = 0.05, joint_names: Sequence[str] | None = None) -> dict[str, Any]:
    constraint: dict[str, Any] = {
        "type": kind,
        "frame_indices": list(frames),
        "local_joints_rot": _joint_rotations(frames, joints, joint_amp),
        "root_positions": [_root_position(frame) for frame in frames],
    }
    if smooth or smooth_root_3d:
        constraint["smooth_root_2d"] = (
            [[round(-0.35 + 0.11 * frame, 6),
              round(0.45 - 0.07 * frame, 6),
              round(3.0 + 0.75 * frame, 6)] for frame in frames]
            if smooth_root_3d
            else [_smooth_root(frame) for frame in frames]
        )
    if joint_names is not None:
        constraint["joint_names"] = list(joint_names)
    return constraint


# ===========================================================================
# Case matrix.
# ===========================================================================
DEMO_CASES = [
    ("kimodo-soma-rp/03_full_body_keyframes", "somaskel30"),
    ("kimodo-soma-rp/04_ee_constraint", "somaskel30"),
    ("kimodo-soma-rp/05_root_path", "somaskel30"),
    ("kimodo-soma-rp/06_root_waypoints", "somaskel30"),
    ("kimodo-soma-rp/07_mixed_constraints", "somaskel30"),
    ("kimodo-g1-rp/02_multi_text_ee_constraint", "g1skel34"),
    ("kimodo-g1-rp/03_full_body_keyframes", "g1skel34"),
    ("kimodo-g1-rp/04_ee_constraint", "g1skel34"),
    ("kimodo-g1-rp/05_root_path", "g1skel34"),
    ("kimodo-g1-rp/06_root_waypoints", "g1skel34"),
]


def _demo_name(source: str) -> str:
    return "demo_" + source.replace("/", "_")


def _max_frame(constraints: Sequence[Mapping[str, Any]]) -> int:
    frames = [int(frame) for constraint in constraints for frame in constraint.get("frame_indices", [])]
    if not frames:
        return 0
    return max(frames)


def build_cases() -> list[dict[str, Any]]:
    """The complete deterministic case matrix (order matters for manifest)."""
    cases: list[dict[str, Any]] = []

    # ---- 1. the ten upstream demo constraint files (session skeleton) ------
    for source, skeleton in DEMO_CASES:
        path = pc.DEMO_ROOT / source / "constraints.json"
        data = pc.read_json(path)
        cases.append(
            {
                "name": _demo_name(source),
                "description": f"upstream demo constraint file assets/demo/examples/{source}",
                "source": f"assets/demo/examples/{source}/constraints.json",
                "skeleton": skeleton,
                "frames": _max_frame(data) + 1,
                "constraints": data,
                "stats_recipe": "canonical",
            }
        )

    # ---- 2. SOMA 30 -> 77 conversion branch (demo 30-joint JSON on the
    #         77-joint session skeleton, exactly the branch
    #         constraints._convert_constraint_local_rots_to_skeleton handles).
    for source, _skeleton in DEMO_CASES[:5]:
        path = pc.DEMO_ROOT / source / "constraints.json"
        data = pc.read_json(path)
        cases.append(
            {
                "name": "cross30to77_" + _demo_name(source)[len("demo_"):],
                "description": (
                    f"30-joint demo JSON {source} loaded with a somaskel77 session "
                    "(upstream 30->77 relaxed-hands conversion path)"
                ),
                "source": f"assets/demo/examples/{source}/constraints.json",
                "skeleton": "somaskel77",
                "frames": _max_frame(data) + 1,
                "constraints": data,
                "stats_recipe": "canonical",
            }
        )

    # ---- 3. synthetic all-7-types fixture on all four skeletons ------------
    all_types_frames = 17
    for skeleton, joints in pc.SKELETON_JOINTS.items():
        constraints = [
            _root2d_constraint([0, 6], heading=True),
            _fullbody_constraint([2, 9], joints, smooth=True),
            _ee_constraint("left-hand", [1, 14], joints),
            _ee_constraint("right-hand", [4], joints),
            _ee_constraint("left-foot", [7], joints),
            _ee_constraint("right-foot", [11], joints),
            _ee_constraint("end-effector", [3, 15], joints,
                           joint_names=["LeftHand", "RightFoot", "Hips"]),
            # second root2d on an already-constrained frame: exercises the
            # last-occurrence-wins dedupe across constraints (frame 6).
            _root2d_constraint([6], heading=True, angle_offset=0.5),
        ]
        cases.append(
            {
                "name": f"synthetic_all7_{skeleton}",
                "description": (
                    "synthetic all 7 constraint types on a " + skeleton + " session, plus a "
                    "root2d heading and a duplicate-target overlap (last occurrence wins)"
                ),
                "source": None,
                "skeleton": skeleton,
                "frames": all_types_frames,
                "constraints": constraints,
                "stats_recipe": "canonical",
            }
        )

    # ---- 4. SOMA 77 -> 30 conversion branch (77-joint JSON on soma30) ------
    cases.append(
        {
            "name": "synthetic_cross77to30_somaskel30",
            "description": (
                "77-joint synthetic JSON evaluated with a somaskel30 session "
                "(upstream 77->30 subset conversion path)"
            ),
            "source": None,
            "skeleton": "somaskel30",
            "frames": 8,
            "constraints": [
                _fullbody_constraint([1, 5], 77, smooth=True),
                _ee_constraint("left-hand", [2], 77, joint_names=["LeftHand"]),
                _ee_constraint("right-foot", [6], 77),
            ],
            "stats_recipe": "canonical",
        }
    )

    # ---- 5. synthetic 30 -> 77 conversion branch (30-joint JSON on soma77) -
    cases.append(
        {
            "name": "synthetic_cross30to77_somaskel77",
            "description": (
                "30-joint synthetic JSON evaluated with a somaskel77 session "
                "(30->77 relaxed-hands conversion path, base end-effector type)"
            ),
            "source": None,
            "skeleton": "somaskel77",
            "frames": 7,
            "constraints": [
                _fullbody_constraint([1], 30, smooth=True),
                _ee_constraint("end-effector", [2, 4], 30,
                               joint_names=["LeftHand", "Hips"]),
                _root2d_constraint([3], heading=True),
            ],
            "stats_recipe": "canonical",
        }
    )

    # ---- 6. the upstream 3-component smooth_root_2d quirk ------------------
    cases.append(
        {
            "name": "synthetic_smooth_root_3comp_quirk_somaskel30",
            "description": (
                "3-component smooth_root_2d for root2d/fullbody/left-hand: upstream slices "
                "columns [0,1] (x,y) instead of the (x,z) fallback -- reproduce verbatim"
            ),
            "source": None,
            "skeleton": "somaskel30",
            "frames": 6,
            "constraints": [
                _root2d_constraint([1], heading=False, smooth_root_3d=True),
                _fullbody_constraint([2], 30, smooth=True, smooth_root_3d=True),
                _ee_constraint("left-hand", [3], 30, smooth_root_3d=True),
            ],
            "stats_recipe": "canonical",
        }
    )

    # ---- 7. duplicate-frame constraints (last occurrence wins) -------------
    cases.append(
        {
            "name": "synthetic_duplicate_frames_somaskel30",
            "description": (
                "two fullbody constraints on the same frame with different values; the second "
                "JSON entry must win (upstream scatter last-write-wins)"
            ),
            "source": None,
            "skeleton": "somaskel30",
            "frames": 8,
            "constraints": [
                _fullbody_constraint([2], 30, smooth=True, root_offset=0.0),
                _fullbody_constraint([2], 30, smooth=True, root_offset=0.4),
                _ee_constraint("right-hand", [5], 30),
                _ee_constraint("right-hand", [5], 30, joint_amp=0.2),
                _root2d_constraint([6]),
                _root2d_constraint([6], angle_offset=0.3),
            ],
            "stats_recipe": "canonical",
        }
    )

    # ---- 8. empty constraints (no-op case) on every skeleton ---------------
    for skeleton in pc.SKELETON_JOINTS:
        cases.append(
            {
                "name": f"synthetic_empty_constraints_{skeleton}",
                "description": "empty constraints JSON array: zero mask, observed is 0 / normalize(0)",
                "source": None,
                "skeleton": skeleton,
                "frames": 4,
                "constraints": [],
                "stats_recipe": "canonical",
            }
        )

    # ---- 9. shared-constraint batch (upstream batched wrapper) -------------
    cases.append(
        {
            "name": "synthetic_batch_shared_somaskel30",
            "description": (
                "create_conditions_from_constraints_batched with one shared constraint list and "
                "lengths [9, 5]: one condition of T=max(lengths)=9 repeated for each sample"
            ),
            "source": None,
            "skeleton": "somaskel30",
            "frames": 9,
            "batch_lengths": [9, 5],
            "constraints": [
                _root2d_constraint([0, 4]),
                _fullbody_constraint([3], 30, smooth=True),
                _ee_constraint("left-hand", [8], 30),
            ],
            "stats_recipe": "canonical",
        }
    )

    # ---- 10. non-canonical statistics supplied through --stats -------------
    cases.append(
        {
            "name": "synthetic_custom_stats_somaskel30",
            "description": (
                "deterministic non-canonical stats.json (mean[d] = 0.05*((d%13)-6)-0.02, "
                "std[d] = 0.75+0.02*(d%5)+0.001*(d%3)) to exercise the CLI --stats path"
            ),
            "source": None,
            "skeleton": "somaskel30",
            "frames": 6,
            "constraints": [
                _root2d_constraint([1], heading=True),
                _fullbody_constraint([4], 30, smooth=True),
                _ee_constraint("right-foot", [2], 30),
            ],
            "stats_recipe": "custom",
        }
    )

    # ---- 11. a second g1 case with custom stats (cross-skeleton stats) -----
    cases.append(
        {
            "name": "synthetic_custom_stats_g1skel34",
            "description": "non-canonical stats.json on the G1 skeleton (D=417)",
            "source": None,
            "skeleton": "g1skel34",
            "frames": 5,
            "constraints": [
                _root2d_constraint([0, 3], heading=True),
                _ee_constraint("left-hand", [2], 34),
            ],
            "stats_recipe": "custom",
        }
    )

    return cases


def case_stats(case: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    skeleton = case["skeleton"]
    joints = pc.SKELETON_JOINTS[pc.canonical_skeleton_key(skeleton)]
    recipe = case.get("stats_recipe", "canonical")
    return pc.STATS_RECIPES[recipe](pc.motion_dim(joints))


# ===========================================================================
# FK intermediate dump (mirrors kmd-constraint-dump --fk-dump exactly).
# ===========================================================================
def _type_name(constraint: Any) -> str:
    name = getattr(constraint, "name", None)
    if name is not None:
        return str(name)
    return type(constraint).__name__


def _flat_rotations(tensor: Any) -> np.ndarray:
    array = np.asarray(tensor.detach().cpu().numpy(), dtype=np.float32)
    return array.reshape(-1)


def _flat_positions(tensor: Any) -> np.ndarray:
    array = np.asarray(tensor.detach().cpu().numpy(), dtype=np.float32)
    return array.reshape(-1)


def dump_fk_constraints(
    constraints: Sequence[Any],
    json_entries: Sequence[Mapping[str, Any]],
    skeleton_key: str,
    fk_root: Path,
) -> dict[str, Any]:
    """Write the same per-constraint FK files the C++ CLI writes with --fk-dump."""
    modules = pc.vendored_modules()
    skel = pc.build_vendored_skeleton(skeleton_key)
    fk_root.mkdir(parents=True, exist_ok=True)
    inventory: list[dict[str, Any]] = []
    for index, (constraint, entry) in enumerate(zip(constraints, json_entries)):
        directory = fk_root / f"{index:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        constraint_type = _type_name(constraint)
        is_root2d = constraint_type == "root2d"
        files: list[str] = []

        frame_indices = np.asarray(constraint.frame_indices.detach().cpu().numpy(), dtype=np.int32)
        pc.write_i32(directory / "frame_indices.i32", frame_indices)
        files.append("frame_indices.i32")

        has_fk = not is_root2d
        if has_fk:
            global_rots = _flat_rotations(constraint.global_joints_rots)
            pc.write_f32(directory / "global_joints_rots.f32", global_rots)
            files.append("global_joints_rots.f32")
            global_positions = _flat_positions(constraint.global_joints_positions)
            pc.write_f32(directory / "global_joints_positions.f32", global_positions)
            files.append("global_joints_positions.f32")
            root_y = np.asarray(constraint.root_y_pos.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
            pc.write_f32(directory / "root_y_pos.f32", root_y)
            files.append("root_y_pos.f32")
            heading = np.asarray(
                constraint.global_root_heading.detach().cpu().numpy(), dtype=np.float32
            ).reshape(-1)
            pc.write_f32(directory / "global_root_heading.f32", heading)
            files.append("global_root_heading.f32")
            angles = modules["compute_heading_angle"](
                constraint.global_joints_positions, skel
            ).detach().cpu().numpy().reshape(-1).astype(np.float32)
            pc.write_f32(directory / "heading.f32", angles)
            files.append("heading.f32")

        # Every resolved constraint carries an effective smooth_root_2d (JSON
        # value when provided, otherwise the FK root (x, z) fallback), matching
        # the C++ --fk-dump contract which writes it unconditionally.
        smooth = np.asarray(
            constraint.smooth_root_2d.detach().cpu().numpy(), dtype=np.float32
        ).reshape(-1)
        pc.write_f32(directory / "smooth_root_2d.f32", smooth)
        files.append("smooth_root_2d.f32")
        if is_root2d and "global_root_heading" in entry:
            heading = np.asarray(
                constraint.global_root_heading.detach().cpu().numpy(), dtype=np.float32
            ).reshape(-1)
            pc.write_f32(directory / "global_root_heading.f32", heading)
            files.append("global_root_heading.f32")

        record: dict[str, Any] = {
            "index": index,
            "dir": f"{index:03d}",
            "type": constraint_type,
            "frames": int(frame_indices.size),
            "json_joints": int(len(entry["local_joints_rot"][0])) if entry.get("local_joints_rot") else 0,
            "smooth_root_2d_was_3d": bool(
                "smooth_root_2d" in entry and entry["smooth_root_2d"]
                and len(entry["smooth_root_2d"][0]) == 3
            ),
            "smooth_root_2d_provided": bool("smooth_root_2d" in entry),
            "has_fk": has_fk,
            "files": files,
            "pos_indices": [],
            "rot_indices": [],
        }
        if constraint_type in {"left-hand", "right-hand", "left-foot", "right-foot", "end-effector"}:
            record["pos_indices"] = [
                int(value) for value in constraint.pos_indices.detach().cpu().numpy().tolist()
            ]
            record["rot_indices"] = [
                int(value) for value in constraint.rot_indices.detach().cpu().numpy().tolist()
            ]
        inventory.append(record)

    meta = {
        "format": "kimodo-constraint-fk-dump-v1",
        "generator": "tests/parity/gen_reference.py",
        "skeleton": pc.canonical_skeleton_key(skeleton_key),
        "joints": pc.SKELETON_JOINTS[pc.canonical_skeleton_key(skeleton_key)],
        "constraints": inventory,
    }
    pc.write_json(fk_root / "meta.json", meta)
    return meta


# ===========================================================================
# One reference case.
# ===========================================================================
def generate_case(case: Mapping[str, Any], out_root: Path) -> dict[str, Any]:
    modules = pc.vendored_modules()
    torch = modules["torch"]
    skeleton_key = pc.canonical_skeleton_key(case["skeleton"])
    joints = pc.SKELETON_JOINTS[skeleton_key]
    dimension = pc.motion_dim(joints)
    frames = int(case["frames"])
    batch_lengths = case.get("batch_lengths")
    if batch_lengths is not None:
        frames = max(int(length) for length in batch_lengths)

    mean, std = case_stats(case)
    rep = pc.build_vendored_rep(skeleton_key, mean=mean, std=std)
    json_constraints = list(case["constraints"])
    constraints = modules["load_constraints_lst"](json_constraints, rep.skeleton)
    if len(constraints) != len(json_constraints):
        raise RuntimeError(f"case {case['name']}: constraint count mismatch")

    if batch_lengths is not None:
        lengths_tensor = torch.tensor([int(length) for length in batch_lengths], dtype=torch.long)
        raw, mask = rep.create_conditions_from_constraints_batched(
            constraints, lengths_tensor, False, "cpu"
        )
        norm, mask_norm = rep.create_conditions_from_constraints_batched(
            constraints, lengths_tensor, True, "cpu"
        )
        batch = len(batch_lengths)
        observed_raw = raw.numpy().reshape(batch * frames, dimension)
        observed_norm = norm.numpy().reshape(batch * frames, dimension)
        mask_array = mask.numpy().reshape(batch * frames, dimension)
        mask_array_norm = mask_norm.numpy().reshape(batch * frames, dimension)
    else:
        raw, mask = rep.create_conditions_from_constraints(constraints, frames, False, "cpu")
        norm, mask_norm = rep.create_conditions_from_constraints(constraints, frames, True, "cpu")
        observed_raw = raw.numpy().reshape(frames, dimension)
        observed_norm = norm.numpy().reshape(frames, dimension)
        mask_array = mask.numpy().reshape(frames, dimension)
        mask_array_norm = mask_norm.numpy().reshape(frames, dimension)
    if not np.array_equal(mask_array, mask_array_norm):
        raise RuntimeError(f"case {case['name']}: mask depends on the normalization flag")

    case_dir = out_root / "cases" / case["name"]
    case_dir.mkdir(parents=True, exist_ok=True)
    pc.write_json(case_dir / "constraints.json", json_constraints)
    stats_path = None
    if case.get("stats_recipe", "canonical") != "canonical":
        stats_payload = pc.stats_json_for_skeleton(skeleton_key, case["stats_recipe"])
        pc.write_json(case_dir / "stats.json", stats_payload)
        stats_path = case_dir / "stats.json"
    pc.write_f32(case_dir / "observed_raw.f32", observed_raw.reshape(-1))
    pc.write_f32(case_dir / "observed_norm.f32", observed_norm.reshape(-1))
    pc.write_bool_f32(case_dir / "mask.f32", mask_array.astype(np.float32))

    # ---- second, independent reference: numpy oracle ----------------------
    oracle = pc.oracle_create_conditions(
        json_constraints,
        skeleton_key,
        frames,
        mean=mean,
        std=std,
        batch_lengths=batch_lengths,
    )
    pc.write_f32(case_dir / "oracle_raw.f32", np.asarray(oracle.observed_raw, np.float32).reshape(-1))
    pc.write_f32(case_dir / "oracle_norm.f32", np.asarray(oracle.observed_norm, np.float32).reshape(-1))
    pc.write_bool_f32(case_dir / "oracle_mask.f32", np.asarray(oracle.mask, np.float32).astype(np.float32))
    oracle_raw_error = pc.diff_stats(observed_raw, np.asarray(oracle.observed_raw, np.float32))
    oracle_norm_error = pc.diff_stats(observed_norm, np.asarray(oracle.observed_norm, np.float32))
    oracle_mask = pc.mask_compare(mask_array.astype(np.float32), np.asarray(oracle.mask, np.float32).astype(np.float32))

    # ---- FK intermediates --------------------------------------------------
    fk_meta = dump_fk_constraints(constraints, json_constraints, skeleton_key, case_dir / "fk")

    meta: dict[str, Any] = {
        "format": FORMAT_REFERENCE,
        "name": case["name"],
        "description": case.get("description"),
        "source": case.get("source"),
        "skeleton": skeleton_key,
        "joints": joints,
        "motion_dim": dimension,
        "frames": frames,
        "normalized_available": True,
        "stats_recipe": case.get("stats_recipe", "canonical"),
        "stats": {
            "recipe": case.get("stats_recipe", "canonical"),
            "mean_sha256": pc.sha256_array(mean),
            "std_sha256": pc.sha256_array(std),
            "mean": np.asarray(mean, np.float32).tolist(),
            "std": np.asarray(std, np.float32).tolist(),
        },
        "batch_lengths": [int(length) for length in batch_lengths] if batch_lengths is not None else None,
        "constraints_count": len(json_constraints),
        "mask_true": int(mask_array.sum()),
        "observed_raw_sha256": pc.sha256_array(observed_raw),
        "observed_norm_sha256": pc.sha256_array(observed_norm),
        "mask_sha256": pc.sha256_array(mask_array.astype(np.float32)),
        "oracle": {
            "observed_raw_max_abs": oracle_raw_error["max_abs"],
            "observed_norm_max_abs": oracle_norm_error["max_abs"],
            "mask_mismatch": oracle_mask["mismatch_count"],
            "observed_raw_sha256": pc.sha256_array(np.asarray(oracle.observed_raw, np.float32)),
            "mask_sha256": pc.sha256_array(np.asarray(oracle.mask, np.float32)),
        },
        "fk": fk_meta["constraints"],
        "files": pc.file_inventory(case_dir),
    }
    pc.write_json(case_dir / "meta.json", meta)

    status = "PASS"
    problems: list[str] = []
    if oracle_raw_error["max_abs"] is None or oracle_raw_error["max_abs"] > ORACLE_TOLERANCE:
        status = "FAIL"
        problems.append(f"oracle raw max_abs {oracle_raw_error['max_abs']} > {ORACLE_TOLERANCE}")
    if oracle_norm_error["max_abs"] is None or oracle_norm_error["max_abs"] > ORACLE_TOLERANCE:
        status = "FAIL"
        problems.append(f"oracle norm max_abs {oracle_norm_error['max_abs']} > {ORACLE_TOLERANCE}")
    if oracle_mask["mismatch_count"] != 0:
        status = "FAIL"
        problems.append(f"oracle mask mismatches {oracle_mask['mismatch_count']}")
    return {
        "name": case["name"],
        "dir": f"cases/{case['name']}",
        "skeleton": skeleton_key,
        "joints": joints,
        "motion_dim": dimension,
        "frames": frames,
        "batch_lengths": [int(length) for length in batch_lengths] if batch_lengths is not None else None,
        "stats_recipe": case.get("stats_recipe", "canonical"),
        "stats_sha256": pc.sha256_array(np.asarray(mean, np.float32)) + ":" + pc.sha256_array(np.asarray(std, np.float32)),
        "constraints_sha256": pc.sha256_bytes((case_dir / "constraints.json").read_bytes()),
        "mask_true": int(mask_array.sum()),
        "observed_raw_sha256": meta["observed_raw_sha256"],
        "observed_norm_sha256": meta["observed_norm_sha256"],
        "mask_sha256": meta["mask_sha256"],
        "oracle_observed_raw_max_abs": oracle_raw_error["max_abs"],
        "oracle_observed_norm_max_abs": oracle_norm_error["max_abs"],
        "oracle_mask_mismatch": oracle_mask["mismatch_count"],
        "fk_constraints": len(fk_meta["constraints"]),
        "files": meta["files"],
        "status": status,
        "problems": problems,
    }


# ===========================================================================
# T5 golden-fixture independent verification.
# ===========================================================================
def _documented_constraints_adaptation_diff(upstream_path: Path, vendored_path: Path) -> dict[str, Any]:
    """Verify kimodo/constraints.py differs from upstream only by the pinned
    canonical-digest payload adaptation (docs/PARITY_VENDOR_LOG.md §3.12).

    The accepted diff adds raw-payload retention helpers and attaches/preserves
    `_kimodo_canonical_digest_payload` in the three from_dict/crop_move pairs;
    numeric parsing and FK are untouched.  The exact zero-context unified diff
    is pinned in constraints.py.adaptation.patch, so any extra or missing edit
    is rejected.
    """
    import difflib

    upstream = upstream_path.read_text(encoding="utf-8").splitlines(keepends=True)
    vendored = vendored_path.read_text(encoding="utf-8").splitlines(keepends=True)
    diff = "".join(
        difflib.unified_diff(
            upstream,
            vendored,
            fromfile="a/kimodo/constraints.py",
            tofile="b/kimodo/constraints.py",
            n=0,
        )
    )
    if not diff:
        return {
            "ok": True,
            "removed": [],
            "added": [],
            "hunks": [],
            "note": "identical to the pinned upstream fixture",
        }
    expected_path = UPSTREAM_CONSTRAINTS_PATCH
    if not expected_path.is_file():
        return {
            "ok": False,
            "removed": [],
            "added": [],
            "hunks": [],
            "reason": f"missing pinned adaptation patch {expected_path}",
        }
    expected = expected_path.read_text(encoding="utf-8")
    if diff != expected:
        return {
            "ok": False,
            "removed": [],
            "added": [],
            "hunks": [],
            "reason": (
                "constraints.py differs from the pinned canonical-digest payload adaptation patch "
                "(docs/PARITY_VENDOR_LOG.md §3.12); unexpected hunk beyond the documented edit"
            ),
        }
    removed: list[str] = []
    added: list[str] = []
    hunk_count = 0
    for line in diff.splitlines():
        if line.startswith("---") or line.startswith("+++") or line.startswith("@@"):
            if line.startswith("@@"):
                hunk_count += 1
            continue
        if line.startswith("-"):
            removed.append(line[1:])
        elif line.startswith("+"):
            added.append(line[1:])
    return {
        "ok": True,
        "removed": removed,
        "added": added,
        "hunks": [{"kind": "canonical_digest_payload_v2", "hunks": hunk_count}],
        "note": "documented canonical v2 payload digest adaptation (PARITY_VENDOR_LOG §3.12)",
    }


def _documented_adaptation_diff(upstream_path: Path, vendored_path: Path) -> dict[str, Any]:
    """Verify a vendored module differs from upstream only by documented edits.

    Two documented adaptations are accepted for motion_rep/stats.py:

      * the torch<2.3 compile-guard shim (docs/PARITY_VENDOR_LOG.md section
        3.3, L-090): one replace hunk swapping
        ``if torch.compiler.is_compiling():`` for a resolver that falls back to
        ``torch._dynamo.is_compiling`` (optionally with comment lines);
      * the security-only safe I/O hardening (docs/PARITY_VENDOR_LOG.md): an
        import of ``kimodo.safe_io.load_npy_array`` and replacement of the two
        ``np.load`` calls for ``mean``/``std`` with ``load_npy_array``.  The
        values, dtypes and shapes loaded are unchanged; this only forbids pickle
        deserialization of a caller-controlled numeric file.

    The two edits may appear together.  Any other change (including an extra
    comment or an unrelated hunk) is rejected.  The return value keeps the
    historical ``ok``/``removed``/``added``/``note`` keys and adds ``hunks``.
    """
    import difflib

    upstream = upstream_path.read_text(encoding="utf-8").splitlines(keepends=True)
    vendored = vendored_path.read_text(encoding="utf-8").splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(a=upstream, b=vendored, autojunk=False)
    opcodes = [opcode for opcode in matcher.get_opcodes() if opcode[0] != "equal"]

    safe_io_import = "from kimodo.safe_io import load_npy_array"
    expected_old_guard = "if torch.compiler.is_compiling():"
    legacy_shim = 'if getattr(torch.compiler, "is_compiling", lambda: False)():'
    allowed_resolver_lines = {
        'is_compiling = getattr(torch.compiler, "is_compiling", None)',
        "if is_compiling is None:",
        'is_compiling = getattr(getattr(torch, "_dynamo", None), "is_compiling", lambda: False)',
        "if is_compiling():",
    }
    expected_loads_removed = [
        "mean = torch.from_numpy(np.load(mean_path))",
        "std = torch.from_numpy(np.load(std_path))",
    ]
    expected_loads_added = [
        'mean = torch.from_numpy(load_npy_array(mean_path, description="stats mean"))',
        'std = torch.from_numpy(load_npy_array(std_path, description="stats std"))',
    ]

    if not opcodes:
        return {
            "ok": True,
            "removed": [],
            "added": [],
            "hunks": [],
            "note": "identical to the pinned upstream fixture",
        }

    hunks: list[dict[str, Any]] = []
    kinds: list[str] = []
    flattened_removed: list[str] = []
    flattened_added: list[str] = []
    for tag, i1, i2, j1, j2 in opcodes:
        removed = [line.rstrip() for line in upstream[i1:i2]]
        added = [line.rstrip() for line in vendored[j1:j2]]
        removed_stripped = [line.strip() for line in removed if line.strip()]
        added_stripped = [line.strip() for line in added if line.strip()]
        kind: str | None = None
        if (
            tag == "insert"
            and not removed_stripped
            and added_stripped == [safe_io_import]
            and len(added) <= 2
            and all(line == "" or line.strip() == safe_io_import for line in added)
        ):
            kind = "security_safe_io_import"
        elif (
            tag == "replace"
            and removed_stripped == expected_loads_removed
            and added_stripped == expected_loads_added
            and len(removed) == len(expected_loads_removed)
            and len(added) == len(expected_loads_added)
        ):
            kind = "security_safe_io_np_load"
        elif tag == "replace" and len(removed) == 1 and removed[0].strip() == expected_old_guard:
            is_legacy_shape = (
                len(added_stripped) >= 1
                and added_stripped[-1] == legacy_shim
                and all(line.startswith("#") for line in added_stripped[:-1] if line)
            )
            is_resolver_shape = (
                len(added_stripped) >= 4
                and added_stripped[-1] == "if is_compiling():"
                and all(
                    line.startswith("#") or line in allowed_resolver_lines
                    for line in added_stripped
                    if line
                )
                and added_stripped.count("if is_compiling():") == 1
            )
            if is_legacy_shape or is_resolver_shape:
                kind = "torch_compile_guard_shim"
        if kind is None:
            return {
                "ok": False,
                "reason": f"unexpected diff hunk {tag} at upstream lines {i1 + 1}..{i2}: "
                          f"removed={removed} added={added}",
                "removed": removed,
                "added": added,
                "hunks": hunks,
            }
        if kind in kinds:
            return {
                "ok": False,
                "reason": f"duplicate documented adaptation hunk: {kind}",
                "removed": removed,
                "added": added,
                "hunks": hunks,
            }
        kinds.append(kind)
        hunks.append({"kind": kind, "removed": removed, "added": added})
        flattened_removed.extend(removed)
        flattened_added.extend(added)

    security_kinds = {"security_safe_io_import", "security_safe_io_np_load"}
    present_security = security_kinds & set(kinds)
    if present_security and present_security != security_kinds:
        return {
            "ok": False,
            "reason": "safe_io import and np.load replacement hunks must appear together",
            "removed": flattened_removed,
            "added": flattened_added,
            "hunks": hunks,
        }
    notes = []
    if "torch_compile_guard_shim" in kinds:
        notes.append("documented torch<2.3 compile-guard shim (docs/PARITY_VENDOR_LOG.md 3.3)")
    if present_security:
        notes.append("documented security-only safe I/O loaders (docs/PARITY_VENDOR_LOG.md)")
    return {
        "ok": True,
        "removed": flattened_removed,
        "added": flattened_added,
        "hunks": hunks,
        "note": "; ".join(notes),
    }

def verify_t5_goldens(manifest_override: Path | None = None) -> dict[str, Any]:
    """Recompute every T5 golden case with the vendored stack + oracle.

    This deliberately does not use tools/gen_conditioning_golden.py or the T5 C++
    test binaries: the committed .f32 files are compared against a fresh
    computation from the vendored upstream package and the independent oracle.
    Provenance uses the committed upstream source fixture under
    tests/parity/fixtures/upstream/, so no sibling checkout is required (H-06).
    """
    manifest_path = Path(manifest_override) if manifest_override is not None else (pc.T5_GOLDEN_DIR / "manifest.json")
    result: dict[str, Any] = {
        "format": FORMAT_T5_VERIFICATION,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "fixture_root": str(pc.T5_GOLDEN_DIR),
        "manifest_path": str(manifest_path),
        "manifest_sha256": pc.sha256_file(manifest_path) if manifest_path.is_file() else None,
        "provenance": {},
        "coverage": {},
        "cases": [],
        "pass": True,
        "problems": [],
    }
    if not manifest_path.is_file():
        result["pass"] = False
        result["problems"].append(f"missing T5 manifest: {manifest_path}")
        return result
    manifest = pc.read_json(manifest_path)

    cases = manifest.get("cases", [])
    actual_names = [entry.get("name") for entry in cases if isinstance(entry, Mapping)]
    expected_names = list(EXPECTED_T5_CASE_NAMES)
    result["coverage"] = {
        "expected_case_count": len(expected_names),
        "actual_case_count": len(actual_names),
        "missing_cases": [name for name in expected_names if name not in actual_names],
        "unexpected_cases": [name for name in actual_names if name not in expected_names],
    }
    if len(actual_names) != len(expected_names) or actual_names != expected_names:
        result["pass"] = False
        result["problems"].append(
            "T5 manifest case inventory mismatch: expected "
            f"{len(expected_names)} cases {expected_names}, got {len(actual_names)} cases {actual_names}"
        )

    # ---- provenance: T5 recorded the upstream module hashes it ran.  The
    # vendored copies must match them (T6 vendoring), except documented
    # adaptations; for an adapted module verify against the committed pinned
    # upstream fixture that the difference is exactly the documented shim.
    recorded = manifest.get("upstream", {})
    current_hashes = pc.vendored_module_hashes()
    adaptations: dict[str, Any] = {}
    for key, recorded_hash in recorded.items():
        if not key.endswith("_sha256"):
            continue
        module = key[: -len("_sha256")]
        current = current_hashes.get(module)
        relative = pc.VENDORED_MODULE_FILES.get(module)
        entry: dict[str, Any] = {
            "recorded": recorded_hash,
            "vendored": current,
            "identical_to_recorded": current == recorded_hash,
        }
        fixture_file = None
        if module == "stats_py":
            fixture_file = UPSTREAM_STATS_FIXTURE
            entry["upstream_fixture"] = "tests/parity/fixtures/upstream/kimodo/motion_rep/stats.py"
        elif module == "constraints_py":
            fixture_file = UPSTREAM_CONSTRAINTS_FIXTURE
            entry["upstream_fixture"] = "tests/parity/fixtures/upstream/kimodo/constraints.py"
        if fixture_file is not None and fixture_file.is_file():
            fixture_hash = pc.sha256_file(fixture_file)
            entry["upstream_fixture_sha256"] = fixture_hash
            entry["upstream_fixture_matches_recorded"] = fixture_hash == recorded_hash
            if fixture_hash != recorded_hash:
                result["pass"] = False
                result["problems"].append(
                    f"committed upstream fixture for {relative} does not match the T5 recorded hash "
                    f"({fixture_hash} != {recorded_hash})"
                )
            if not entry["identical_to_recorded"]:
                if module == "constraints_py":
                    diff = _documented_constraints_adaptation_diff(
                        fixture_file, pc.VENDORED_KIMODO_DIR / relative
                    )
                else:
                    diff = _documented_adaptation_diff(fixture_file, pc.VENDORED_KIMODO_DIR / relative)
                entry["documented_adaptation"] = diff
                if not diff.get("ok"):
                    result["pass"] = False
                    result["problems"].append(
                        f"vendored {relative} differs from pinned upstream beyond a documented adaptation: {diff}"
                    )
        elif module in {"stats_py", "constraints_py"}:
            result["pass"] = False
            result["problems"].append(
                f"missing committed upstream fixture for the adapted {relative} module "
                f"({fixture_file}); provenance cannot be verified without it"
            )
        elif not entry["identical_to_recorded"]:
            result["pass"] = False
            result["problems"].append(f"vendored {relative} does not match the T5 recorded upstream hash")
        adaptations[module] = entry
    result["provenance"]["modules"] = adaptations

    # assets / skeleton_data.json hashes recorded by T5
    assets = manifest.get("assets", {})
    skeleton_data = assets.get("skeleton_data", {})
    if skeleton_data.get("sha256"):
        actual = pc.sha256_file(pc.SKELETON_DATA_PATH)
        result["provenance"]["skeleton_data_json"] = {
            "recorded": skeleton_data["sha256"],
            "actual": actual,
            "identical": actual == skeleton_data["sha256"],
        }
        if actual != skeleton_data["sha256"]:
            result["pass"] = False
            result["problems"].append("tools/skeleton_data.json differs from the T5 manifest hash")
    oracle_record = manifest.get("oracle", {})
    if oracle_record.get("sha256"):
        oracle_actual = pc.sha256_file(pc.ORACLE_PATH)
        result["provenance"]["oracle"] = {
            "recorded": oracle_record["sha256"],
            "actual": oracle_actual,
            "identical": oracle_actual == oracle_record["sha256"],
        }
        if oracle_actual != oracle_record["sha256"]:
            result["pass"] = False
            result["problems"].append("docs/ref_conditioning.py differs from the T5 manifest oracle hash")
    generator = manifest.get("generated_by")
    if generator:
        generator_path = pc.REPO_ROOT / generator
        actual = pc.sha256_file(generator_path) if generator_path.is_file() else "MISSING"
        result["provenance"]["generator"] = {
            "path": generator,
            "recorded": manifest.get("generator_sha256"),
            "actual": actual,
            "identical": actual == manifest.get("generator_sha256"),
        }
        if actual != manifest.get("generator_sha256"):
            result["problems"].append(
                "T5 generator script changed since the manifest was written (warning only)"
            )
    recorded_modules = manifest.get("upstream", {})
    current = pc.vendored_module_hashes()
    result["provenance"]["vendored_modules"] = current
    result["provenance"]["t5_recorded_upstream_modules"] = {
        key: value for key, value in recorded_modules.items() if key.endswith("_sha256")
    }

    # ---- per-case recomputation -------------------------------------------
    for case_entry in manifest.get("cases", []):
        case_name = case_entry.get("name")
        case_dir = pc.T5_GOLDEN_DIR / case_entry.get("dir", f"cases/{case_name}")
        row: dict[str, Any] = {"name": case_name, "dir": str(case_dir), "status": "PASS", "problems": []}
        try:
            case_meta = pc.read_json(case_dir / "meta.json")
            json_constraints = pc.read_json(case_dir / "constraints.json")
            skeleton = pc.canonical_skeleton_key(case_meta["skeleton"])
            joints = int(case_meta["joints"])
            frames = int(case_meta["frames"])
            dimension = pc.motion_dim(joints)
            mean = np.asarray(case_meta["stats"]["mean"], dtype=np.float32)
            std = np.asarray(case_meta["stats"]["std"], dtype=np.float32)
            row.update({"skeleton": skeleton, "joints": joints, "motion_dim": dimension, "frames": frames})

            rep = pc.build_vendored_rep(skeleton, mean=mean, std=std)
            constraints = pc.vendored_modules()["load_constraints_lst"](json_constraints, rep.skeleton)
            raw, mask = rep.create_conditions_from_constraints(constraints, frames, False, "cpu")
            norm, mask_norm = rep.create_conditions_from_constraints(constraints, frames, True, "cpu")
            observed_raw = raw.numpy().reshape(frames, dimension)
            observed_norm = norm.numpy().reshape(frames, dimension)
            mask_array = mask.numpy().reshape(frames, dimension)
            if not np.array_equal(mask_array, mask_norm.numpy().reshape(frames, dimension)):
                row["status"] = "FAIL"
                row["problems"].append("mask depends on normalize flag")

            committed_raw = pc.read_f32(case_dir / "observed_raw.f32").reshape(frames, dimension)
            committed_norm = pc.read_f32(case_dir / "observed_norm.f32").reshape(frames, dimension)
            committed_mask = pc.read_f32(case_dir / "mask.f32").reshape(frames, dimension)
            row["recomputed_vs_committed_raw"] = pc.diff_stats(committed_raw, observed_raw)
            row["recomputed_vs_committed_norm"] = pc.diff_stats(committed_norm, observed_norm)
            row["recomputed_vs_committed_mask"] = pc.mask_compare(committed_mask, mask_array.astype(np.float32))
            if commit_error := row["recomputed_vs_committed_raw"].get("max_abs"):
                if commit_error > OBSERVED_TOLERANCE:
                    row["status"] = "FAIL"
                    row["problems"].append(f"committed raw differs by {commit_error}")
            elif row["recomputed_vs_committed_raw"].get("max_abs") is None:
                row["status"] = "FAIL"
                row["problems"].append("committed raw shape mismatch")
            if (commit_error := row["recomputed_vs_committed_norm"].get("max_abs")) is not None:
                if commit_error > OBSERVED_TOLERANCE:
                    row["status"] = "FAIL"
                    row["problems"].append(f"committed norm differs by {commit_error}")
            else:
                row["status"] = "FAIL"
                row["problems"].append("committed norm shape mismatch")
            if row["recomputed_vs_committed_mask"]["mismatch_count"] != 0:
                row["status"] = "FAIL"
                row["problems"].append(
                    f"committed mask mismatches {row['recomputed_vs_committed_mask']['mismatch_count']}"
                )

            # oracle recomputation
            oracle = pc.oracle_create_conditions(json_constraints, skeleton, frames, mean=mean, std=std)
            row["oracle_vs_committed_raw"] = pc.diff_stats(committed_raw, np.asarray(oracle.observed_raw, np.float32))
            row["oracle_vs_committed_norm"] = pc.diff_stats(committed_norm, np.asarray(oracle.observed_norm, np.float32))
            row["oracle_vs_committed_mask"] = pc.mask_compare(
                committed_mask, np.asarray(oracle.mask, np.float32).astype(np.float32)
            )
            if (oracle_error := row["oracle_vs_committed_raw"]["max_abs"]) is None or (
                oracle_error > ORACLE_TOLERANCE
            ):
                row["status"] = "FAIL"
                row["problems"].append(f"oracle vs committed raw differs ({oracle_error})")
            if (oracle_error := row["oracle_vs_committed_norm"]["max_abs"]) is None or (
                oracle_error > ORACLE_TOLERANCE
            ):
                row["status"] = "FAIL"
                row["problems"].append(f"oracle vs committed norm differs ({oracle_error})")
            if row["oracle_vs_committed_mask"]["mismatch_count"] != 0:
                row["status"] = "FAIL"
                row["problems"].append(
                    f"oracle vs committed mask mismatches {row['oracle_vs_committed_mask']['mismatch_count']}"
                )

            # claimed sha256 in the case meta + manifest must describe the files
            row["claimed_sha256"] = {
                "observed_raw": pc.sha256_array(committed_raw),
                "observed_norm": pc.sha256_array(committed_norm),
                "mask": pc.sha256_array(committed_mask),
                "meta_observed_raw": case_meta.get("observed_raw_sha256"),
                "meta_observed_norm": case_meta.get("observed_norm_sha256"),
                "meta_mask": case_meta.get("mask_sha256"),
                "manifest_observed_raw": case_entry.get("observed_raw_sha256"),
                "manifest_observed_norm": case_entry.get("observed_norm_sha256"),
                "manifest_mask": case_entry.get("mask_sha256"),
            }
            for actual_key, meta_key, manifest_key in (
                ("observed_raw", "meta_observed_raw", "manifest_observed_raw"),
                ("observed_norm", "meta_observed_norm", "manifest_observed_norm"),
                ("mask", "meta_mask", "manifest_mask"),
            ):
                if row["claimed_sha256"][meta_key] != row["claimed_sha256"][actual_key]:
                    row["status"] = "FAIL"
                    row["problems"].append(f"case meta sha256 for {actual_key} does not match the file bytes")
                if row["claimed_sha256"][manifest_key] != row["claimed_sha256"][actual_key]:
                    row["status"] = "FAIL"
                    row["problems"].append(f"manifest sha256 for {actual_key} does not match the file bytes")

            # FK intermediates: recompute them from the JSON with the vendored
            # stack and compare against the committed --fk-dump files.
            import shutil
            import tempfile

            fk_root = case_dir / "fk"
            fk_meta_path = fk_root / "meta.json"
            if not fk_meta_path.is_file():
                row["status"] = "FAIL"
                row["problems"].append("missing committed fk/meta.json")
            else:
                temp_fk = Path(tempfile.mkdtemp(prefix="t5fk_"))
                try:
                    recomputed_meta = dump_fk_constraints(constraints, json_constraints, skeleton, temp_fk)
                    committed_meta = pc.read_json(fk_meta_path)
                    row["fk_recomputed"] = {"constraints": len(recomputed_meta["constraints"])}
                    for metadata_key in ("format", "skeleton", "joints"):
                        if committed_meta.get(metadata_key) != recomputed_meta.get(metadata_key):
                            row["status"] = "FAIL"
                            row["problems"].append(
                                f"committed fk/meta.json {metadata_key}={committed_meta.get(metadata_key)!r} "
                                f"!= recomputation {recomputed_meta.get(metadata_key)!r}"
                            )
                    committed_constraints = committed_meta.get("constraints", [])
                    if len(committed_constraints) != len(recomputed_meta["constraints"]):
                        row["status"] = "FAIL"
                        row["problems"].append(
                            "committed fk/meta.json constraint count differs from recomputation"
                        )
                    fk_rows = []
                    for committed_entry, recomputed_entry in zip(
                        committed_constraints, recomputed_meta["constraints"]
                    ):
                        index = int(committed_entry["index"])
                        committed_dir = fk_root / f"{index:03d}"
                        recomputed_dir = temp_fk / f"{index:03d}"
                        fk_row: dict[str, Any] = {
                            "index": index,
                            "type": committed_entry.get("type"),
                            "recomputed_type": recomputed_entry.get("type"),
                            "files": {},
                        }
                        required_inventory_keys = (
                            "index", "type", "frames", "has_fk", "files",
                            "pos_indices", "rot_indices",
                        )
                        compared_inventory_keys = set(required_inventory_keys)
                        compared_inventory_keys.update(
                            key for key in recomputed_entry if key in committed_entry
                        )
                        for inventory_key in sorted(compared_inventory_keys):
                            if inventory_key not in committed_entry:
                                row["status"] = "FAIL"
                                row["problems"].append(
                                    f"fk[{index}] committed meta is missing {inventory_key!r}"
                                )
                            elif committed_entry.get(inventory_key) != recomputed_entry.get(inventory_key):
                                row["status"] = "FAIL"
                                row["problems"].append(
                                    f"fk[{index}] {inventory_key} mismatch: "
                                    f"{committed_entry.get(inventory_key)!r} != "
                                    f"{recomputed_entry.get(inventory_key)!r}"
                                )
                        if committed_entry.get("type") != recomputed_entry.get("type"):
                            row["status"] = "FAIL"
                            row["problems"].append(
                                f"fk[{index}] type {committed_entry.get('type')} != {recomputed_entry.get('type')}"
                            )
                        committed_files = set(committed_entry.get("files", []))
                        recomputed_files = set(recomputed_entry.get("files", []))
                        if committed_files != recomputed_files:
                            row["status"] = "FAIL"
                            row["problems"].append(
                                f"fk[{index}] file set differs: committed-only="
                                f"{sorted(committed_files - recomputed_files)} recomputed-only="
                                f"{sorted(recomputed_files - committed_files)}"
                            )
                        for file_name in sorted(committed_files & recomputed_files):
                            committed_path = committed_dir / file_name
                            recomputed_path = recomputed_dir / file_name
                            if not committed_path.is_file():
                                fk_row["files"][file_name] = {"status": "MISSING"}
                                row["status"] = "FAIL"
                                row["problems"].append(f"fk[{index}] missing committed {file_name}")
                                continue
                            if file_name.endswith(".i32"):
                                committed_values = pc.read_buffer(committed_path, "<i4")
                                recomputed_values = pc.read_buffer(recomputed_path, "<i4")
                                stats = pc.diff_stats(committed_values, recomputed_values)
                            else:
                                committed_values = pc.read_f32(committed_path)
                                recomputed_values = pc.read_f32(recomputed_path)
                                stats = pc.diff_stats(committed_values, recomputed_values)
                            fk_row["files"][file_name] = stats
                            if stats.get("max_abs") is None or stats["max_abs"] > FK_TOLERANCE:
                                row["status"] = "FAIL"
                                row["problems"].append(
                                    f"fk[{index}]/{file_name} committed vs recomputed max_abs="
                                    f"{stats.get('max_abs')}"
                                )
                        fk_rows.append(fk_row)
                    row["fk_recomputed"]["constraints"] = fk_rows
                finally:
                    shutil.rmtree(temp_fk, ignore_errors=True)
        except Exception as error:  # noqa: BLE001 - report, do not abort the matrix
            row["status"] = "FAIL"
            row["problems"].append(f"{type(error).__name__}: {error}")
        if row["status"] != "PASS":
            result["pass"] = False
            for problem in row["problems"]:
                result["problems"].append(f"{case_name}: {problem}")
        result["cases"].append(row)
    return result


# ===========================================================================
# CLI / driver.
# ===========================================================================
def generate_references(out_dir: Path, only: Sequence[str] | None = None) -> dict[str, Any]:
    cases = build_cases()
    if only:
        selected = []
        for case in cases:
            for pattern in only:
                if pattern in case["name"]:
                    selected.append(case)
                    break
        cases = selected
        if not cases:
            raise SystemExit(f"no cases matched filters {only!r}")

    started = datetime.datetime.now(datetime.timezone.utc)
    out_dir = Path(out_dir)
    cases_root = out_dir / "cases"
    if cases_root.exists() and not only:
        import shutil

        shutil.rmtree(cases_root)
    cases_root.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "format": FORMAT_REFERENCE,
        "generated_utc": started.isoformat(),
        "generator": "tests/parity/gen_reference.py",
        "generator_sha256": pc.sha256_file(Path(__file__)),
        "reference_implementation": {
            "kind": "vendored upstream Python (repo/python/kimodo)",
            "note": (
                "torch CPU f32: load_constraints_lst + KimodoMotionRep.create_conditions"
                "_from_constraints[_batched], exactly the upstream post-processing stack"
            ),
            "vendored_modules": pc.vendored_module_hashes(),
        },
        "oracle": {
            "path": "docs/ref_conditioning.py",
            "sha256": pc.sha256_file(pc.ORACLE_PATH),
            "kind": "independent numpy re-implementation (docs/ref_conditioning.py)",
        },
        "environment": pc.environment_manifest(),
        "stats_recipes": {
            "canonical": {"mean": pc.CANONICAL_MEAN_FORMULA, "std": pc.CANONICAL_STD_FORMULA},
            "custom": {
                "mean": "mean[d] = 0.05 * ((d % 13) - 6) - 0.02",
                "std": "std[d] = 0.75 + 0.02 * (d % 5) + 0.001 * (d % 3)",
            },
        },
        "tolerances": {
            "cpp_observed_max_abs": OBSERVED_TOLERANCE,
            "cpp_fk_max_abs": FK_TOLERANCE,
            "oracle_vs_upstream_max_abs": ORACLE_TOLERANCE,
            "mask": "bit-identical 0/1",
        },
        "cases": [],
    }

    failures: list[str] = []
    for index, case in enumerate(cases, start=1):
        row = generate_case(case, out_dir)
        manifest["cases"].append(row)
        status = row["status"]
        oracle_error = row["oracle_observed_norm_max_abs"]
        oracle_text = "n/a" if oracle_error is None else f"{oracle_error:.3e}"
        print(
            f"[{index:02d}/{len(cases):02d}] {status:4s} {row['name']}: "
            f"J={row['joints']} D={row['motion_dim']} T={row['frames']} "
            f"mask_true={row['mask_true']} oracle_norm_max_abs={oracle_text}",
            flush=True,
        )
        if status != "PASS":
            failures.extend(f"{row['name']}: {problem}" for problem in row["problems"])

    manifest["summary"] = {
        "cases": len(manifest["cases"]),
        "passed": sum(1 for row in manifest["cases"] if row["status"] == "PASS"),
        "failed": sum(1 for row in manifest["cases"] if row["status"] != "PASS"),
        "total_mask_true": sum(int(row["mask_true"]) for row in manifest["cases"]),
        "types_covered": sorted(
            {
                constraint["type"]
                for case in cases
                for constraint in case["constraints"]
            }
        ),
        "skeletons_covered": sorted({case["skeleton"] for case in cases}),
    }
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    pc.write_json(out_dir / "manifest.json", manifest)
    if failures:
        print("REFERENCE GENERATION FAILED:", file=sys.stderr)
        for failure in failures:
            print("  - " + failure, file=sys.stderr)
        return {"ok": False, "manifest": manifest, "failures": failures}
    print(
        f"reference generation OK: {manifest['summary']['passed']} cases, "
        f"{manifest['summary']['total_mask_true']} masked cells, "
        f"types={manifest['summary']['types_covered']}, "
        f"skeletons={manifest['summary']['skeletons_covered']}"
    )
    return {"ok": True, "manifest": manifest, "failures": []}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the T9 C++ vs upstream-Python parity references")
    parser.add_argument("--out", type=Path, default=pc.REFERENCE_DIR, help="reference output directory")
    parser.add_argument("--case", action="append", default=None, help="substring filter (repeatable)")
    parser.add_argument("--verify-t5", action="store_true", help="recompute + verify the T5 golden fixtures")
    parser.add_argument(
        "--t5-manifest",
        type=Path,
        default=None,
        help="override the T5 manifest path for --verify-t5 (used by negative-path tests)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="write the run result JSON here")
    parser.add_argument("--list-cases", action="store_true", help="print the case names and exit")
    args = parser.parse_args(argv)

    if args.list_cases:
        for case in build_cases():
            print(case["name"])
        return 0

    if args.verify_t5:
        result = verify_t5_goldens(args.t5_manifest)
        json_path = args.json_out or (pc.OUT_DIR / "t5_verification.json")
        pc.write_json(json_path, result)
        for row in result["cases"]:
            raw_error = row.get("recomputed_vs_committed_raw", {}).get("max_abs")
            norm_error = row.get("recomputed_vs_committed_norm", {}).get("max_abs")
            mask_mismatch = row.get("recomputed_vs_committed_mask", {}).get("mismatch_count")
            print(
                f"{row['status']:4s} {row['name']}: recomputed raw max_abs={raw_error} "
                f"norm max_abs={norm_error} mask_mismatch={mask_mismatch}"
            )
            for problem in row["problems"]:
                print("  - " + problem, file=sys.stderr)
        if not result["pass"]:
            print("T5 GOLDEN VERIFICATION FAILED", file=sys.stderr)
            for problem in result["problems"]:
                print("  - " + problem, file=sys.stderr)
            return 1
        print(f"T5 golden verification OK: {len(result['cases'])} cases recomputed with the vendored stack + oracle")
        return 0

    outcome = generate_references(args.out, args.case)
    json_path = args.json_out or (pc.OUT_DIR / "reference_generation.json")
    pc.write_json(
        json_path,
        {
            "ok": outcome["ok"],
            "failures": outcome["failures"],
            "manifest_path": str(Path(args.out) / "manifest.json"),
            "summary": outcome["manifest"].get("summary"),
        },
    )
    return 0 if outcome["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())