#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent reference oracle for the Kimodo constraint-conditioning path.

This file is part of docs/ (analyst deliverable T2). It re-implements, in a
deliberately plain and literal way, the exact semantics of the upstream NVIDIA
Kimodo reference implementation that the C++ constraint module must reproduce:

    load_constraints_lst()              kimodo/constraints.py
    SkeletonBase.fk()                   kimodo/skeleton/{base,kinematics}.py
    build_condition_dicts()             kimodo/motion_rep/conditioning.py
    KimodoMotionRep.create_conditions() kimodo/motion_rep/reps/kimodo_motionrep.py
    MotionRepBase.create_conditions_from_constraints[_batched]()
                                        kimodo/motion_rep/reps/base.py
    Stats.normalize()                   kimodo/motion_rep/stats.py

It intentionally does NOT import the vendored kimodo package: it is a second
implementation used as a parity oracle (two independent implementations
disagreeing is a bug signal; the vendored code stays the source of truth). All
data it needs comes from two vendored, unmodified artifacts:

    tools/skeleton_data.json        generated skeleton tables (names, parents,
                                    neutral joints, hip/foot/hand indices,
                                    SOMA 30<->77 mapping, relaxed hands)
    assets/demo/examples/**         upstream demo constraints JSON files

Usage
-----
    # Golden self-test (no upstream python needed):
    python3 docs/ref_conditioning.py --selftest

    # Dump observed/mask fixtures for the C++ parity harness:
    python3 docs/ref_conditioning.py \
        --constraints assets/demo/examples/kimodo-soma-rp/03_full_body_keyframes/constraints.json \
        --skeleton somaskel30 --frames 135 --stats stats.json --normalize \
        --out-dir out/ref

    # --stats: {"global_root":{"mean":[5],"std":[5]},
    #           "body":{"mean":[D-5],"std":[D-5]}}
    # or --stats-recipe canonical (deterministic synthetic stats used by the
    # fixture manifest in docs/CONSTRAINT_INPUT_SPEC.md).

    # Optional cross-check against a vendored upstream checkout (needs torch):
    PYTHONPATH=/path/to/repo/python python3 docs/ref_conditioning.py \
        --constraints ... --skeleton somaskel30 --frames 135 --normalize \
        --compare-upstream

Exit codes: 0 success, 1 parity/self-test failure, 2 usage error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_SKELETON_DATA = REPO_ROOT / "tools" / "skeleton_data.json"
DEFAULT_DEMO_ROOT = REPO_ROOT / "assets" / "demo" / "examples"

EPS = 1e-5  # Stats.eps in kimodo/motion_rep/stats.py
AA_EPS = 1e-6  # geometry.axis_angle_to_matrix eps


# ---------------------------------------------------------------------------
# small math (numpy f32; the same formulas as kimodo/geometry.py)
# ---------------------------------------------------------------------------
def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle -> (..., 3, 3), exact kimodo.geometry formula."""
    a = np.asarray(axis_angle, dtype=np.float32)
    angle = np.linalg.norm(a, axis=-1, keepdims=True)  # (..., 1)
    axis = a / (angle + np.float32(AA_EPS))
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    # row-major K matrix exactly as torch.stack([...]).reshape(...,3,3)
    K = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(*axis.shape[:-1], 3, 3)
    eye = np.broadcast_to(np.eye(3, dtype=np.float32), K.shape)
    sin = np.sin(angle)[..., None]
    cos = np.cos(angle)[..., None]
    return (eye + sin * K + (1.0 - cos) * (K @ K)).astype(np.float32)


def matrix_to_cont6d(matrix: np.ndarray) -> np.ndarray:
    """(...,3,3) -> (...,6): first two COLUMNS: concat(m[...,0], m[...,1])."""
    m = np.asarray(matrix, dtype=np.float32)
    return np.concatenate([m[..., 0], m[..., 1]], axis=-1).astype(np.float32)


def compute_heading_angle(posed_joints: np.ndarray, hip_indices) -> np.ndarray:
    """(..., T, J, 3) -> (..., T): atan2(diff_z, -diff_x), diff = right - left."""
    r_hip, l_hip = int(hip_indices[0]), int(hip_indices[1])
    diff = posed_joints[..., r_hip, :] - posed_joints[..., l_hip, :]
    return np.arctan2(diff[..., 2], -diff[..., 0]).astype(np.float32)


# ---------------------------------------------------------------------------
# skeleton tables + exact upstream FK
# ---------------------------------------------------------------------------
class Skeleton:
    """Static upstream skeleton metadata (see tools/gen_skeleton_data.py)."""

    def __init__(self, tables: dict) -> None:
        self.key = tables.get("key", tables["class_name"])  # canonical key (tools/skeleton_data.json format_version 2)
        self.joint_count = int(tables["joint_count"])
        self.root_idx = int(tables["root_idx"])
        self.hip_indices = [int(v) for v in tables["hip_indices"]]
        self.names = list(tables["names"])
        self.parents = [int(v) for v in tables["parents"]]
        self.neutral_joints = np.asarray(tables["neutral_joints"], dtype=np.float32).reshape(-1, 3)
        # rest_pose_local_rots: loaded by upstream SkeletonBase for g1skel34 but
        # NEVER applied by kinematics.fk (it looks for "rest_local_rots", which
        # no skeleton class ever registers). Kept here only as documentation.
        self.rest_pose_local_rots_applied_by_fk = bool(tables["rest_pose_local_rots_applied_by_fk"])
        self.left_foot_pos_indices = [int(v) for v in tables["left_foot_pos_indices"]]
        self.left_foot_rot_indices = [int(v) for v in tables["left_foot_rot_indices"]]
        self.right_foot_pos_indices = [int(v) for v in tables["right_foot_pos_indices"]]
        self.right_foot_rot_indices = [int(v) for v in tables["right_foot_rot_indices"]]
        self.left_hand_pos_indices = [int(v) for v in tables["left_hand_pos_indices"]]
        self.left_hand_rot_indices = [int(v) for v in tables["left_hand_rot_indices"]]
        self.right_hand_pos_indices = [int(v) for v in tables["right_hand_pos_indices"]]
        self.right_hand_rot_indices = [int(v) for v in tables["right_hand_rot_indices"]]
        # canonical end-effector expansion order (SkeletonBase.expand_joint_names)
        self._ee_pos = [
            self.left_foot_pos_indices,
            self.right_foot_pos_indices,
            self.left_hand_pos_indices,
            self.right_hand_pos_indices,
            [self.root_idx],
        ]
        self._ee_rot = [
            self.left_foot_rot_indices,
            self.right_foot_rot_indices,
            self.left_hand_rot_indices,
            self.right_hand_rot_indices,
            [self.root_idx],
        ]
        self.ee_names = ["LeftFoot", "RightFoot", "LeftHand", "RightHand", "Hips"]
        self._check()
        self.levels = self._compute_levels()

    def _check(self) -> None:
        assert self.joint_count == len(self.names) == len(self.parents) == len(self.neutral_joints)
        assert sum(1 for p in self.parents if p < 0) == 1
        assert self.parents[self.root_idx] == -1
        for j, p in enumerate(self.parents):
            assert p < j

    def _compute_levels(self):
        children = [[] for _ in range(self.joint_count)]
        for j, p in enumerate(self.parents):
            if p >= 0:
                children[p].append(j)
        levels, frontier = [], [self.root_idx]
        while frontier:
            levels.append(frontier)
            nxt = []
            for j in frontier:
                nxt.extend(children[j])
            frontier = nxt
        assert sum(len(x) for x in levels) == self.joint_count
        return levels

    def expand_joint_names(self, joint_names):
        """SkeletonBase.expand_joint_names: (rot_joint_names, pos_joint_names)."""
        rot, pos = [], []
        for name in joint_names:
            try:
                idx = self.ee_names.index(name)
            except ValueError:
                raise ValueError(
                    f"unknown end-effector name {name!r}; expected exactly one of {self.ee_names}"
                )
            rot += self._ee_rot[idx]
            pos += self._ee_pos[idx]
        return rot, pos

    def fk(self, local_rot_mats: np.ndarray, root_positions: np.ndarray):
        """Exact port of kimodo.skeleton.kinematics.fk (root_positions_is_global=True)."""
        local = np.asarray(local_rot_mats, dtype=np.float32)
        root = np.asarray(root_positions, dtype=np.float32)
        K, J = local.shape[0], local.shape[1]
        assert local.shape == (K, J, 3, 3) and root.shape == (K, 3)
        neutral = self.neutral_joints - self.neutral_joints[self.root_idx]
        rel = neutral.copy()
        for j, p in enumerate(self.parents):
            if p >= 0:
                rel[j] = neutral[j] - neutral[p]
        global_rots = np.zeros((K, J, 3, 3), dtype=np.float32)
        posed = np.zeros((K, J, 3), dtype=np.float32)
        for level in self.levels:
            for j in level:
                p = self.parents[j]
                if p < 0:
                    global_rots[:, j] = local[:, j]
                    posed[:, j] = rel[j]
                else:
                    global_rots[:, j] = global_rots[:, p] @ local[:, j]
                    posed[:, j] = posed[:, p] + np.einsum("kij,j->ki", global_rots[:, p], rel[j])
        return global_rots, posed + root[:, None, :], posed

    def to_soma77(self, local30: np.ndarray, soma) -> np.ndarray:
        """SOMASkeleton30.to_SOMASkeleton77: relaxed hands then overwrite the 30."""
        assert self.key == soma.skeleton_30
        local = np.asarray(local30, dtype=np.float32)
        out = np.repeat(soma.relaxed_hands_rest_pose[None], local.shape[0], axis=0)
        out[:, soma.slice_30_in_77] = local
        return out

    def from_soma77(self, local77: np.ndarray, soma) -> np.ndarray:
        """SOMASkeleton30.from_SOMASkeleton77: select the 30-joint subset."""
        assert self.key == soma.skeleton_30
        return np.asarray(local77, dtype=np.float32)[:, soma.slice_30_in_77]


class SomaConversion:
    def __init__(self, tables: dict) -> None:
        self.skeleton_30 = tables["skeleton_30"]
        self.skeleton_77 = tables["skeleton_77"]
        self.slice_30_in_77 = [int(m["index_77"]) for m in tables["mapping"]]
        self.mapping = list(tables["mapping"])
        self.relaxed_hands_rest_pose = np.asarray(
            tables["relaxed_hands_rest_pose"], dtype=np.float32
        ).reshape(77, 3, 3)


def load_skeletons(path: pathlib.Path):
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if "skeletons" not in raw:
        raise SystemExit(f"unexpected skeleton data schema in {path}")
    skeletons = {key: Skeleton(tables) for key, tables in raw["skeletons"].items()}
    soma = SomaConversion(raw["soma_conversion"])
    return skeletons, soma


def convert_constraint_local_rots(local_rot_mats, session, skeletons, soma):
    """constraints._convert_constraint_local_rots_to_skeleton."""
    n_joints = local_rot_mats.shape[-3]
    if n_joints == session.joint_count:
        return local_rot_mats
    if n_joints == 77 and session.joint_count == 30 and session.key == "somaskel30":
        return session.from_soma77(local_rot_mats, soma)
    if n_joints == 30 and session.joint_count == 77 and session.key == "somaskel77":
        return skeletons["somaskel30"].to_soma77(local_rot_mats, soma)
    raise ValueError(
        f"Constraint joint count ({n_joints}) does not match skeleton joint count "
        f"({session.joint_count}). Only SOMA 30<->77 conversion is supported."
    )


# ---------------------------------------------------------------------------
# constraints.py port: the seven constraint-set types
# ---------------------------------------------------------------------------
def _create_pairs(a, b) -> np.ndarray:
    """constraints.create_pairs: all (a,b) pairs, A-major (len(A)*len(B), 2)."""
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    return np.stack([np.repeat(a, len(b)), np.tile(b, len(a))], axis=-1).astype(np.int64)


def _smooth_root_3d_quirk(smooth_root_2d, what: str):
    """Upstream quirk: a 3-component smooth root is sliced with columns [0, 1].

    This is what constraints.py:92-93 / 200-201 / 355-356 actually do. The
    fallback path (no smooth_root_2d given) uses the (x, z) columns instead, so
    the 3-component input path is inconsistent with it. Reproduced verbatim for
    parity; the C++ module should do the same and may additionally warn.
    """
    s = np.asarray(smooth_root_2d, dtype=np.float32)
    if s.ndim >= 1 and s.shape[-1] == 3:
        print(
            f"WARNING: {what}: 3-component smooth_root_2d input is sliced with "
            "columns [0,1] (x,y) to match upstream constraints.py; pass 2-component (x,z).",
            file=sys.stderr,
        )
        s = s[..., [0, 1]]
    elif s.ndim >= 1 and s.shape[-1] == 1:
        # A single-column value broadcasts across the two smooth-root columns.
        s = np.repeat(s, 2, axis=-1)
    return s


class Constraint:
    """Internal state of one upstream constraint set after from_dict()/__init__."""

    name = "base"

    def __init__(self, session) -> None:
        self.session = session


class Root2DConstraintSet(Constraint):
    name = "root2d"

    def __init__(self, session, frame_indices, smooth_root_2d, global_root_heading=None):
        super().__init__(session)
        self.frame_indices = np.asarray(frame_indices, dtype=np.int64)
        self.smooth_root_2d = _smooth_root_3d_quirk(smooth_root_2d, "root2d")
        if len(self.smooth_root_2d) != len(self.frame_indices):
            raise AssertionError("The number of smooth root 2d should be match the number of frames")
        if global_root_heading is not None:
            self.global_root_heading = np.asarray(global_root_heading, dtype=np.float32)
            if len(self.global_root_heading) != len(self.frame_indices):
                raise AssertionError(
                    "The number of global root heading should be match the number of frames"
                )
        else:
            self.global_root_heading = None

    @classmethod
    def from_dict(cls, session, dico, skeletons=None, soma=None):
        heading = dico["global_root_heading"] if "global_root_heading" in dico else None
        return cls(session, dico["frame_indices"], dico["smooth_root_2d"], heading)

    def update_constraints(self, data_dict, index_dict):
        data_dict.setdefault("smooth_root_2d", []).append(self.smooth_root_2d)
        index_dict.setdefault("smooth_root_2d", []).append(self.frame_indices)
        if self.global_root_heading is not None:
            data_dict.setdefault("global_root_heading", []).append(self.global_root_heading)
            index_dict.setdefault("global_root_heading", []).append(self.frame_indices)

    def crop_move(self, start, end):
        mask = (self.frame_indices >= start) & (self.frame_indices < end)
        heading = None if self.global_root_heading is None else self.global_root_heading[mask]
        return Root2DConstraintSet(
            self.session, self.frame_indices[mask] - start, self.smooth_root_2d[mask], heading
        )


class FullBodyConstraintSet(Constraint):
    name = "fullbody"

    def __init__(self, session, frame_indices, global_joints_positions, global_joints_rots,
                 smooth_root_2d=None):
        super().__init__(session)
        self.frame_indices = np.asarray(frame_indices, dtype=np.int64)
        self.global_joints_positions = np.asarray(global_joints_positions, dtype=np.float32)
        self.global_joints_rots = np.asarray(global_joints_rots, dtype=np.float32)
        if len(self.global_joints_positions) != len(self.frame_indices):
            raise AssertionError("The number of global positions should be match the number of frames")
        if len(self.global_joints_rots) != len(self.frame_indices):
            raise AssertionError(
                "The number of global joint rotations should be match the number of frames"
            )
        if smooth_root_2d is not None:
            smooth_root_2d = _smooth_root_3d_quirk(smooth_root_2d, "fullbody")
            if len(smooth_root_2d) != len(self.frame_indices):
                raise AssertionError(
                    "The number of smooth root 2d (if specified) should be match the number of frames"
                )
        if smooth_root_2d is None:
            smooth_root_2d = self.global_joints_positions[:, session.root_idx, [0, 2]]
        self.smooth_root_2d = np.asarray(smooth_root_2d, dtype=np.float32)
        self.root_y_pos = self.global_joints_positions[:, session.root_idx, 1]
        self.global_root_heading = _global_heading(self.global_joints_positions, session)

    @classmethod
    def from_dict(cls, session, dico, skeletons, soma):
        frame_indices = np.asarray(dico["frame_indices"], dtype=np.int64)
        local_rot = np.asarray(dico["local_joints_rot"], dtype=np.float32)
        local_rot_mats = axis_angle_to_matrix(local_rot)
        local_rot_mats = convert_constraint_local_rots(local_rot_mats, session, skeletons, soma)
        root_positions = np.asarray(dico["root_positions"], dtype=np.float32)
        global_joints_rots, global_joints_positions, _ = session.fk(local_rot_mats, root_positions)
        smooth_root_2d = None
        if "smooth_root_2d" in dico:
            smooth_root_2d = np.asarray(dico["smooth_root_2d"], dtype=np.float32)
        return cls(session, frame_indices, global_joints_positions, global_joints_rots, smooth_root_2d)

    def update_constraints(self, data_dict, index_dict):
        J = self.session.joint_count
        pairs = _create_pairs(self.frame_indices, np.arange(J))
        data_dict.setdefault("global_joints_positions", []).append(
            self.global_joints_positions.reshape(-1, 3)
        )
        index_dict.setdefault("global_joints_positions", []).append(pairs)
        data_dict.setdefault("smooth_root_2d", []).append(self.smooth_root_2d)
        index_dict.setdefault("smooth_root_2d", []).append(self.frame_indices)
        data_dict.setdefault("root_y_pos", []).append(self.root_y_pos)
        index_dict.setdefault("root_y_pos", []).append(self.frame_indices)
        data_dict.setdefault("global_root_heading", []).append(self.global_root_heading)
        index_dict.setdefault("global_root_heading", []).append(self.frame_indices)

    def crop_move(self, start, end):
        mask = (self.frame_indices >= start) & (self.frame_indices < end)
        return FullBodyConstraintSet(
            self.session, self.frame_indices[mask] - start,
            self.global_joints_positions[mask], self.global_joints_rots[mask],
            self.smooth_root_2d[mask],
        )


class EndEffectorConstraintSet(Constraint):
    name = "end-effector"
    joint_names = None  # subclasses override

    def __init__(self, session, frame_indices, global_joints_positions, global_joints_rots,
                 smooth_root_2d=None, joint_names=None):
        super().__init__(session)
        self.joint_names = list(joint_names if joint_names is not None else self.joint_names)
        rot_names, pos_names = session.expand_joint_names(self.joint_names)
        self.rot_indices = np.asarray(rot_names, dtype=np.int64)
        self.pos_indices = np.asarray(pos_names, dtype=np.int64)
        self.frame_indices = np.asarray(frame_indices, dtype=np.int64)
        self.global_joints_positions = np.asarray(global_joints_positions, dtype=np.float32)
        self.global_joints_rots = np.asarray(global_joints_rots, dtype=np.float32)
        if len(self.global_joints_positions) != len(self.frame_indices):
            raise AssertionError("The number of global positions should be match the number of frames")
        if len(self.global_joints_rots) != len(self.frame_indices):
            raise AssertionError(
                "The number of global joint rotations should be match the number of frames"
            )
        if smooth_root_2d is not None:
            smooth_root_2d = _smooth_root_3d_quirk(smooth_root_2d, "end-effector")
            if len(smooth_root_2d) != len(self.frame_indices):
                raise AssertionError(
                    "The number of smooth root 2d (if specified) should be match the number of frames"
                )
        if smooth_root_2d is None:
            smooth_root_2d = self.global_joints_positions[:, session.root_idx, [0, 2]]
        self.smooth_root_2d = np.asarray(smooth_root_2d, dtype=np.float32)
        self.root_y_pos = self.global_joints_positions[:, session.root_idx, 1]
        self.global_root_heading = _global_heading(self.global_joints_positions, session)

    @classmethod
    def from_dict(cls, session, dico, skeletons, soma, subclass_joint_names=None):
        frame_indices = np.asarray(dico["frame_indices"], dtype=np.int64)
        local_rot = np.asarray(dico["local_joints_rot"], dtype=np.float32)
        local_rot_mats = axis_angle_to_matrix(local_rot)
        local_rot_mats = convert_constraint_local_rots(local_rot_mats, session, skeletons, soma)
        root_positions = np.asarray(dico["root_positions"], dtype=np.float32)
        global_joints_rots, global_joints_positions, _ = session.fk(local_rot_mats, root_positions)
        smooth_root_2d = None
        if "smooth_root_2d" in dico:
            smooth_root_2d = np.asarray(dico["smooth_root_2d"], dtype=np.float32)
        if subclass_joint_names is None:
            joint_names = list(dico["joint_names"])
        else:
            joint_names = list(subclass_joint_names)
        return cls(session, frame_indices, global_joints_positions, global_joints_rots,
                   smooth_root_2d, joint_names=joint_names)

    def update_constraints(self, data_dict, index_dict):
        crop = np.arange(len(self.frame_indices))
        pos_pairs = _create_pairs(self.frame_indices, self.pos_indices)
        pos_crop = _create_pairs(crop, self.pos_indices)
        data_dict.setdefault("global_joints_positions", []).append(
            self.global_joints_positions[pos_crop[:, 0], pos_crop[:, 1]]
        )
        index_dict.setdefault("global_joints_positions", []).append(pos_pairs)
        rot_pairs = _create_pairs(self.frame_indices, self.rot_indices)
        rot_crop = _create_pairs(crop, self.rot_indices)
        data_dict.setdefault("global_joints_rots", []).append(
            self.global_joints_rots[rot_crop[:, 0], rot_crop[:, 1]]
        )
        index_dict.setdefault("global_joints_rots", []).append(rot_pairs)
        data_dict.setdefault("smooth_root_2d", []).append(self.smooth_root_2d)
        index_dict.setdefault("smooth_root_2d", []).append(self.frame_indices)
        data_dict.setdefault("root_y_pos", []).append(self.root_y_pos)
        index_dict.setdefault("root_y_pos", []).append(self.frame_indices)
        data_dict.setdefault("global_root_heading", []).append(self.global_root_heading)
        index_dict.setdefault("global_root_heading", []).append(self.frame_indices)

    def crop_move(self, start, end):
        mask = (self.frame_indices >= start) & (self.frame_indices < end)
        cls = type(self)
        kwargs = {} if cls.joint_names is not None else {"joint_names": self.joint_names}
        return cls(self.session, self.frame_indices[mask] - start,
                   self.global_joints_positions[mask], self.global_joints_rots[mask],
                   self.smooth_root_2d[mask], **kwargs)


class LeftHandConstraintSet(EndEffectorConstraintSet):
    name = "left-hand"
    joint_names = ["LeftHand"]


class RightHandConstraintSet(EndEffectorConstraintSet):
    name = "right-hand"
    joint_names = ["RightHand"]


class LeftFootConstraintSet(EndEffectorConstraintSet):
    name = "left-foot"
    joint_names = ["LeftFoot"]


class RightFootConstraintSet(EndEffectorConstraintSet):
    name = "right-foot"
    joint_names = ["RightFoot"]


TYPE_TO_CLASS = {
    "root2d": Root2DConstraintSet,
    "fullbody": FullBodyConstraintSet,
    "left-hand": LeftHandConstraintSet,
    "right-hand": RightHandConstraintSet,
    "left-foot": LeftFootConstraintSet,
    "right-foot": RightFootConstraintSet,
    "end-effector": EndEffectorConstraintSet,
}


def _global_heading(global_joints_positions: np.ndarray, session) -> np.ndarray:
    """constraints.compute_global_heading: (K,2) = [cos, sin](atan2(dz,-dx))."""
    angle = compute_heading_angle(global_joints_positions[None], session.hip_indices)[0]
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1).astype(np.float32)


def load_constraints_lst(path_or_data, session, skeletons, soma):
    """constraints.load_constraints_lst over a JSON path or parsed list."""
    saved = path_or_data
    if isinstance(path_or_data, (str, pathlib.Path)):
        saved = json.loads(pathlib.Path(path_or_data).read_text(encoding="utf-8"))
    constraints = []
    for el in saved:
        cls = TYPE_TO_CLASS[el["type"]]
        if cls is EndEffectorConstraintSet:
            constraint = cls.from_dict(session, el, skeletons, soma)
        elif issubclass(cls, EndEffectorConstraintSet):
            constraint = cls.from_dict(session, el, skeletons, soma,
                                       subclass_joint_names=cls.joint_names)
        else:
            constraint = cls.from_dict(session, el, skeletons, soma)
        constraints.append(constraint)
    return constraints


def build_condition_dicts(constraints):
    """conditioning.build_condition_dicts (defaultdict(list) semantics)."""
    data_dict, index_dict = {}, {}
    for constraint in constraints:
        constraint.update_constraints(data_dict, index_dict)
    return index_dict, data_dict


# ---------------------------------------------------------------------------
# conditioning.py port: get_unique_index_and_data + ConditionWriters
# ---------------------------------------------------------------------------
def get_unique_index_and_data(indices: np.ndarray, data: np.ndarray):
    """Exact port of kimodo.motion_rep.conditioning.get_unique_index_and_data.

    torch.unique(indices, dim=0) returns lexicographically sorted unique rows
    (for 1-D indices: ascending). first_idx.scatter_(0, inverse, arange(N))
    leaves the LAST occurrence for duplicated targets on CPU; measured
    behaviour of the reference implementation is used here.
    """
    indices = np.asarray(indices)
    one_d = indices.ndim == 1
    rows = ([[int(v)] for v in indices.tolist()] if one_d
            else [tuple(int(v) for v in r) for r in indices.tolist()])
    order = sorted(set(tuple(r) for r in rows))
    key_to_pos = {key: pos for pos, key in enumerate(order)}
    last = [0] * len(order)
    for i, row in enumerate(rows):
        last[key_to_pos[tuple(row)]] = i  # scatter: last write wins
    if not order:
        data_array = np.asarray(data)
        if one_d:
            return (np.asarray([], dtype=np.int64),
                    data_array[np.asarray([], dtype=np.int64)])
        width = indices.shape[1] if indices.ndim == 2 else 1
        return (np.zeros((0, width), dtype=np.int64),
                np.zeros((0,) + data_array.shape[1:], dtype=data_array.dtype))
    unique = np.asarray([k[0] if one_d else list(k) for k in order], dtype=np.int64)
    return unique, np.asarray(data)[np.asarray(last, dtype=np.int64)]


class ConditionWriters:
    def __init__(self, observed, mask, slice_dict, index_dict, data_dict, joints_per_block):
        self.observed = observed
        self.mask = mask
        self.slice_dict = slice_dict
        self.index_dict = index_dict
        self.data_dict = data_dict
        self.joints_per_block = joints_per_block

    def gather(self, fname):
        if fname not in self.index_dict or not self.index_dict[fname]:
            return None
        indices = np.concatenate([np.asarray(x) for x in self.index_dict[fname]])
        data = np.concatenate([np.asarray(x) for x in self.data_dict[fname]])
        return get_unique_index_and_data(indices, data)

    def write_frames(self, fname, frame_idx, values, components=None):
        s = self.slice_dict[fname]
        cols = list(components) if components is not None else list(range(s.stop - s.start))
        cols = np.asarray([s.start + c for c in cols], dtype=np.int64)
        frame_idx = np.asarray(frame_idx, dtype=np.int64)
        if len(frame_idx) == 0:
            return
        values = np.asarray(values, dtype=np.float32)
        if values.size == 0:
            values = np.zeros((len(frame_idx), len(cols)), dtype=np.float32)
        else:
            values = values.reshape(len(frame_idx), -1)
            if values.shape[1] == 1 and len(cols) > 1:
                values = np.broadcast_to(values, (len(frame_idx), len(cols)))
        self.observed[frame_idx[:, None], cols[None, :]] = values
        self.mask[frame_idx[:, None], cols[None, :]] = True

    def write_joints(self, fname, pair_indices, values):
        s = self.slice_dict[fname]
        stride = (s.stop - s.start) // self.joints_per_block(fname)
        pair_indices = np.asarray(pair_indices, dtype=np.int64)
        if pair_indices.size == 0:
            return
        rows = np.repeat(pair_indices[:, 0, None], stride, axis=1)
        cols = s.start + pair_indices[:, 1, None] * stride + np.arange(stride, dtype=np.int64)[None, :]
        values = np.asarray(values, dtype=np.float32).reshape(-1, stride)
        self.observed[rows, cols] = values
        self.mask[rows, cols] = True


# ---------------------------------------------------------------------------
# KimodoMotionRep.create_conditions + MotionRepBase batched wrapper
# ---------------------------------------------------------------------------
class KimodoMotionRep:
    def __init__(self, skeleton: Skeleton, mean: np.ndarray, std: np.ndarray) -> None:
        self.skeleton = skeleton
        self.nbjoints = skeleton.joint_count
        J = self.nbjoints
        sizes = [
            ("smooth_root_pos", 3),
            ("global_root_heading", 2),
            ("local_joints_positions", J * 3),
            ("global_rot_data", J * 6),
            ("velocities", J * 3),
            ("foot_contacts", 4),
        ]
        start = 0
        self.slice_dict = {}
        for name, width in sizes:
            self.slice_dict[name] = slice(start, start + width)
            start += width
        self.motion_rep_dim = start
        self.global_root_dim = self.slice_dict["global_root_heading"].stop  # 5
        self.body_dim = self.motion_rep_dim - self.global_root_dim
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        assert self.mean.shape == (self.motion_rep_dim,) and self.std.shape == (self.motion_rep_dim,)
        self.std_eps = np.sqrt(self.std * self.std + EPS)

    def normalize(self, data):
        return ((np.asarray(data, dtype=np.float32) - self.mean) / self.std_eps).astype(np.float32)

    def create_conditions(self, index_dict, data_dict, length, to_normalize):
        observed = np.zeros((length, self.motion_rep_dim), dtype=np.float32)
        mask = np.zeros((length, self.motion_rep_dim), dtype=bool)
        writers = ConditionWriters(
            observed, mask, self.slice_dict, index_dict, data_dict,
            joints_per_block=lambda fname: self.nbjoints,
        )
        gathered = writers.gather("smooth_root_2d")
        if gathered is not None:
            writers.write_frames("smooth_root_pos", gathered[0], gathered[1], components=[0, 2])
        gathered = writers.gather("root_y_pos")
        if gathered is not None:
            writers.write_frames("smooth_root_pos", gathered[0], gathered[1], components=[1])
        gathered = writers.gather("global_root_heading")
        if gathered is not None:
            writers.write_frames("global_root_heading", gathered[0], gathered[1])
        gathered = writers.gather("global_joints_rots")
        if gathered is not None:
            writers.write_joints("global_rot_data", gathered[0], matrix_to_cont6d(gathered[1]))
        gathered = writers.gather("global_joints_positions")
        if gathered is not None:
            pairs, global_positions = gathered
            t_indices = pairs[:, 0]
            root_slice = self.slice_dict["smooth_root_pos"]
            root_mask = mask[t_indices, root_slice]
            if not root_mask[:, [0, 2]].all():
                raise ValueError(
                    "For constraining global positions, the smooth root should also be constrained."
                )
            local_reference = observed[t_indices, root_slice].copy()
            local_reference[:, 1] = 0.0
            writers.write_joints("local_joints_positions", pairs, global_positions - local_reference)
        if to_normalize:
            observed = self.normalize(observed)
        return observed, mask

    def create_conditions_from_constraints(self, constraints, length, to_normalize):
        index_dict, data_dict = build_condition_dicts(constraints)
        return self.create_conditions(index_dict, data_dict, length, to_normalize)

    def create_conditions_from_constraints_batched(self, constraints_lst, lengths, to_normalize):
        """MotionRepBase.create_conditions_from_constraints_batched."""
        num_samples = len(lengths)
        if not constraints_lst or not isinstance(constraints_lst[0], list):
            observed, mask = self.create_conditions_from_constraints(
                constraints_lst, int(max(lengths)), to_normalize
            )
            return (np.repeat(observed[None], num_samples, axis=0),
                    np.repeat(mask[None], num_samples, axis=0))
        length = int(max(lengths))
        observed_lst, mask_lst = [], []
        for constraints in constraints_lst:
            observed, mask = self.create_conditions_from_constraints(constraints, length, to_normalize)
            observed_lst.append(observed)
            mask_lst.append(mask)
        return np.stack(observed_lst, axis=0), np.stack(mask_lst, axis=0)


# ---------------------------------------------------------------------------
# stats helpers / CLI
# ---------------------------------------------------------------------------
def canonical_stats(D: int):
    """Deterministic synthetic stats used by the fixture manifest in the spec."""
    mean = np.asarray([0.02 * ((d % 7) - 3) for d in range(D)], dtype=np.float32)
    std = np.asarray([0.5 + 0.01 * (d % 11) for d in range(D)], dtype=np.float32)
    return mean, std


def stats_from_json(path, motion_dim: int):
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    mean = np.concatenate([np.asarray(raw["global_root"]["mean"], dtype=np.float32),
                           np.asarray(raw["body"]["mean"], dtype=np.float32)])
    std = np.concatenate([np.asarray(raw["global_root"]["std"], dtype=np.float32),
                          np.asarray(raw["body"]["std"], dtype=np.float32)])
    if mean.shape != (motion_dim,) or std.shape != (motion_dim,):
        raise SystemExit(f"stats.json must provide [global_root(5) | body({motion_dim - 5})] mean/std")
    return mean, std


def get_skeleton(skeletons, key: str):
    for sk in skeletons.values():
        if sk.key == key:
            return sk
    for name, sk in skeletons.items():
        if name == key:
            return sk
    raise SystemExit(f"unknown skeleton {key!r}; choose from {[sk.key for sk in skeletons.values()]}")


def _sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


GOLDEN = {
    "skeleton": "somaskel30",
    "T": 4,
    "constraints": [
        {
            "type": "fullbody", "frame_indices": [1],
            "local_joints_rot": [[[0.0, 0.0, 0.0]] * 30],
            "root_positions": [[0.1, 0.9, 0.2]], "smooth_root_2d": [[0.1, 0.2]],
        },
        {
            "type": "end-effector", "frame_indices": [2],
            "local_joints_rot": [[[0.0, 0.0, 0.0]] * 30],
            "root_positions": [[0.1, 0.9, 0.2]], "smooth_root_2d": [[0.1, 0.2]],
            "joint_names": ["LeftHand", "Hips"],
        },
    ],
    "expected": {
        "frame1_mask_true": 95,
        "frame1_raw_smooth_root_pos": [0.10000000149011612, 0.8999999761581421, 0.20000000298023224],
        "frame1_raw_heading": [0.9999992251396179, 0.0012275902554392815],
        "frame1_raw_local_j0": [0.0, 0.8999999761581421, 0.0],
        "frame2_mask_true": 26,
        "frame2_raw_local_j13": [0.7236105799674988, 1.329162836074829, -0.012884140014648438],
        "frame2_raw_rot_j13": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "frame1_norm_smooth_root_pos": [0.3199935853481293, 1.843101978302002, 0.4230690896511078],
        "frame1_norm_heading": [1.8867573738098145, -0.03476312384009361],
        "frame1_norm_local_j0": [-0.0727260634303093, 1.4999760389328003, 0.10526152700185776],
        "frame2_norm_local_j13": [1.4871913194656372, 2.606151819229126, -0.06323755532503128],
    },
}


def selftest(skeleton_data) -> int:
    skeletons, soma = load_skeletons(skeleton_data)
    session = get_skeleton(skeletons, "somaskel30")
    D = 9 + 12 * session.joint_count
    mean, std = canonical_stats(D)
    rep = KimodoMotionRep(session, mean, std)
    constraints = load_constraints_lst(GOLDEN["constraints"], session, skeletons, soma)
    raw_obs, raw_mask = rep.create_conditions_from_constraints(constraints, GOLDEN["T"], False)
    obs, mask = rep.create_conditions_from_constraints(constraints, GOLDEN["T"], True)
    exp = GOLDEN["expected"]
    failures = []

    def check(name, got, want, atol=1e-6):
        got = np.asarray(got, dtype=np.float64).reshape(-1)
        want = np.asarray(want, dtype=np.float64).reshape(-1)
        if got.shape != want.shape or not np.allclose(got, want, atol=atol, rtol=0.0):
            failures.append(f"{name}: got {got.tolist()} want {want.tolist()}")

    check("frame1_mask_true", raw_mask[1].sum(), exp["frame1_mask_true"], 0)
    check("frame1_raw_smooth_root_pos", raw_obs[1, 0:3], exp["frame1_raw_smooth_root_pos"])
    check("frame1_raw_heading", raw_obs[1, 3:5], exp["frame1_raw_heading"])
    check("frame1_raw_local_j0", raw_obs[1, 5:8], exp["frame1_raw_local_j0"])
    check("frame2_mask_true", raw_mask[2].sum(), exp["frame2_mask_true"], 0)
    check("frame2_raw_local_j13", raw_obs[2, 5 + 13 * 3:5 + 13 * 3 + 3], exp["frame2_raw_local_j13"])
    check("frame2_raw_rot_j13", raw_obs[2, 5 + 3 * 30 + 13 * 6:5 + 3 * 30 + 13 * 6 + 6],
          exp["frame2_raw_rot_j13"])
    check("frame1_norm_smooth_root_pos", obs[1, 0:3], exp["frame1_norm_smooth_root_pos"])
    check("frame1_norm_heading", obs[1, 3:5], exp["frame1_norm_heading"])
    check("frame1_norm_local_j0", obs[1, 5:8], exp["frame1_norm_local_j0"])
    check("frame2_norm_local_j13", obs[2, 5 + 13 * 3:5 + 13 * 3 + 3], exp["frame2_norm_local_j13"])
    neutral = session.neutral_joints - session.neutral_joints[session.root_idx]
    check("analytic_local_j0", raw_obs[1, 5:8], [0.0, 0.9, 0.0])
    check("analytic_local_j1", raw_obs[1, 8:11],
          neutral[1] + np.asarray([0.1, 0.9, 0.2]) - np.asarray([0.1, 0.0, 0.2]))
    check("raw_heading_unit", np.linalg.norm(raw_obs[1, 3:5]), 1.0, 1e-5)
    if failures:
        print("SELFTEST FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("SELFTEST PASS: golden conditioning values reproduce within 1e-6")
    return 0


def compare_upstream(args, session, constraints, observed, mask) -> int:
    try:
        import torch
        from kimodo.skeleton import build_skeleton
        from kimodo.constraints import load_constraints_lst as upstream_load
        from kimodo.motion_rep.reps.kimodo_motionrep import KimodoMotionRep as UpstreamRep
        from kimodo.motion_rep.stats import Stats
    except Exception as error:
        print(f"--compare-upstream unavailable ({type(error).__name__}: {error}); skipping", file=sys.stderr)
        return 0
    if not hasattr(torch.compiler, "is_compiling"):
        torch.compiler.is_compiling = lambda: False
    n = session.joint_count
    upstream_session = build_skeleton(n)
    upstream_constraints = upstream_load(
        str(args.constraints) if args.constraints else GOLDEN["constraints"], upstream_session
    )
    D = 9 + 12 * n
    mean, std = (stats_from_json(args.stats, D) if args.stats else canonical_stats(D))
    stats = Stats()
    stats.register_from_tensors(torch.from_numpy(mean.copy()), torch.from_numpy(std.copy()))
    rep = UpstreamRep(upstream_session, fps=30)
    rep.stats = stats
    up_obs, up_mask = rep.create_conditions_from_constraints(
        upstream_constraints, observed.shape[0], bool(args.normalize), "cpu"
    )
    up_obs = up_obs.numpy()
    up_mask = up_mask.numpy()
    obs_err = float(np.abs(up_obs - observed).max())
    mask_mismatch = int((up_mask != mask).sum())
    print(f"upstream comparison: observed max_abs={obs_err:.3e}; mask mismatches={mask_mismatch}")
    ok = obs_err <= 2e-5 and mask_mismatch == 0
    print("UPSTREAM COMPARISON PASS" if ok else "UPSTREAM COMPARISON FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Reference oracle for Kimodo constraint conditioning")
    parser.add_argument("--constraints", type=pathlib.Path, help="constraints JSON file")
    parser.add_argument("--skeleton", default="somaskel30",
                        help="session skeleton key: smplx22 | somaskel30 | somaskel77 | g1skel34")
    parser.add_argument("--frames", type=int, help="T (number of frames) for the condition tensor")
    parser.add_argument("--stats", type=pathlib.Path,
                        help="stats.json with global_root(5)+body(D-5) mean/std")
    parser.add_argument("--stats-recipe", choices=("canonical",), default=None,
                        help="use deterministic synthetic stats instead of --stats")
    parser.add_argument("--normalize", action="store_true",
                        help="normalize observed (upstream create_conditions(to_normalize=True))")
    parser.add_argument("--out-dir", type=pathlib.Path, help="write observed.f32/mask.f32/meta.json")
    parser.add_argument("--selftest", action="store_true", help="run the golden self-test")
    parser.add_argument("--compare-upstream", action="store_true",
                        help="compare against a vendored upstream kimodo package on PYTHONPATH")
    parser.add_argument("--skeleton-data", type=pathlib.Path, default=DEFAULT_SKELETON_DATA,
                        help="tools/skeleton_data.json generated skeleton tables")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest(args.skeleton_data)

    skeletons, soma = load_skeletons(args.skeleton_data)
    session = get_skeleton(skeletons, args.skeleton)
    D = 9 + 12 * session.joint_count
    if args.stats and args.stats_recipe:
        parser.error("use either --stats or --stats-recipe, not both")
    mean, std = (stats_from_json(args.stats, D) if args.stats else canonical_stats(D))
    rep = KimodoMotionRep(session, mean, std)

    data = json.loads(args.constraints.read_text(encoding="utf-8")) if args.constraints else GOLDEN["constraints"]
    constraints = load_constraints_lst(data, session, skeletons, soma)
    frames = args.frames
    if frames is None:
        frames = int(max(int(c.frame_indices.max()) for c in constraints)) + 1
    observed, mask = rep.create_conditions_from_constraints(constraints, frames, bool(args.normalize))
    print(f"{session.key}: J={session.joint_count} D={D} T={frames} mask_true={int(mask.sum())} "
          f"observed_sha256={_sha(observed)} mask_sha256={_sha(mask.astype(np.float32))}")
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        observed.astype("<f4").tofile(args.out_dir / "observed.f32")
        mask.astype("<f4").tofile(args.out_dir / "mask.f32")
        meta = {
            "skeleton": session.key,
            "joints": session.joint_count,
            "motion_dim": D,
            "frames": frames,
            "normalized": bool(args.normalize),
            "stats": {"mean": mean.tolist(), "std": std.tolist()},
            "constraints_file": str(args.constraints) if args.constraints else "<golden>",
            "observed_sha256": _sha(observed),
            "mask_sha256": _sha(mask.astype(np.float32)),
        }
        (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"wrote {args.out_dir}/observed.f32, mask.f32, meta.json")
    if args.compare_upstream:
        return compare_upstream(args, session, constraints, observed, mask)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
