#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""T9 Phase-2 C++ feature-pipeline parity (real GGUF models, no text weights needed).

Validates the contract between the C++ sampler/constraint integration and the
vendored upstream Python post-processing stack, using the real released motion
GGUF files when available (SMPLX and/or SOMA f32).  The text encoder is NOT
required: the C++ CLI is driven through its precomputed-embedding route and
sampling is made deterministic with --noise-file.

Sections (each skipped when the binary/model it needs is absent):

  A. --condition-out parity (C++ model integration vs the reference stack)
     The C++ generation CLI writes the normalized observed/mask built with the
     REAL model statistics (GGUF).  Those bytes are compared with
       * kmd-constraint-dump --normalize --stats <stats taken from the model>,
       * the vendored upstream Python create_conditions with the same stats,
       * the independent numpy oracle with the same stats,
     and the condition meta.json contract is validated.  Also covers multi-sample
     (--num-frames) and the external --observed/--mask input path.

  B. features.f32/meta.json -> Python pipeline (the T8 <-> T7 contract)
     Deterministic generation (--embedding + --noise-file, --steps 2) for every
     available model skeleton; then:
       * determinism: two runs produce byte-identical features,
       * features meta.json contract (dims, fps, is_normalized=false, stats,
         constraints sha256),
       * vendored KimodoMotionRep.inverse(is_normalized=False) -> shapes/finite,
       * post_process_motion on the same constraints with before/after
         constraint errors,
       * exports for the model skeleton (Kimodo NPZ always; SOMA 30->77 + BVH;
         SMPLX AMASS NPZ; G1 CSV) with reload round-trips,
       * the kimodo_plus bridge decodes the same features to the same motion,
       * the C++ legacy --out decode agrees with the Python inverse of features,
       * multi-sample / variable-length batches (--num-frames 6,4).

  C. CFG flag handling (resolved cfg in the features meta matches the upstream
     generate.py rules; nocfg/separated samples actually differ) and the C++
     feature-pipeline error paths.

Output: tests/parity/out/cpp_pipeline_verification.json.
Exit code 0 when no check failed.  With no motion GGUF model available the
section reports SKIPPED (skip_kind=no_motion_models) and exits 0 unless
--require-models is requested (H-05).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import parity_common as pc
import independent_gguf

FORMAT = "kimodo-parity-cpp-pipeline-verification-v1"
RUN_DIR = pc.OUT_DIR / "cpp_pipeline"
REQUIRED_MODEL_SKELETONS = ("somaskel30", "smplx22", "g1skel34")
REQUIRED_MODEL_CHECKS = (
    "condition_out",
    "condition_out_meta",
    "condition_out_vs_dump",
    "condition_out_vs_upstream",
    "condition_out_vs_oracle",
    "condition_out_conflict_policy",
    "condition_out_batch",
    "condition_out_external_raw",
    "condition_out_external_normalized",
    "features_run",
    "features_meta",
    "features_determinism",
    "features_finite",
    "features_inverse",
    "features_postprocess",
    "features_export_kimodo_npz",
    "features_legacy_decode",
    "features_bridge",
    "features_bridge_save_outputs",
)
SKELETON_EXPORT_CHECKS = {
    "somaskel30": "features_export_soma_bvh",
    "smplx22": "features_export_amass_npz",
    "g1skel34": "features_export_g1_csv",
}

OBSERVED_TOLERANCE = 1e-5
ORACLE_TOLERANCE = 2e-5
POSTPROCESS_FK_TOL = 1e-4
ROTATION_ORTHO_TOL = 1e-4
EXPORT_TOL = 1e-4
LEGACY_ROOT_TOL = 2e-3
LEGACY_ROTATION_TOL = 2e-2
CONSTRAINT_SLACK = 1e-3
BRIDGE_TOL = 1e-6

SKELETON_FROM_NAME = (
    ("soma", "somaskel30"),
    ("smplx", "smplx22"),
    ("g1", "g1skel34"),
)


class Checker:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, name: str, status: str, detail: str = "", measured: Any = "", data: Any = None) -> None:
        entry: dict[str, Any] = {
            "name": name,
            "status": status,
            "detail": detail,
            "measured": measured if isinstance(measured, str) else str(measured),
        }
        if data is not None:
            entry["data"] = data
        self.checks.append(entry)
        print(f"[cpp] {status:4s} {name}: {entry['measured']}", flush=True)

    def ok(self, name: str, passed: bool, detail: str = "", measured: Any = "", data: Any = None) -> bool:
        self.add(name, "PASS" if passed else "FAIL", detail, measured, data)
        return bool(passed)

    def skip(self, name: str, reason: str) -> None:
        self.add(name, "SKIPPED", reason, "n/a")

    def fail(self, name: str, reason: str) -> None:
        self.add(name, "FAIL", reason, "n/a")

    def summary(self) -> dict[str, Any]:
        return {
            "passed": sum(1 for check in self.checks if check["status"] == "PASS"),
            "failed": sum(1 for check in self.checks if check["status"] == "FAIL"),
            "skipped": sum(1 for check in self.checks if check["status"] == "SKIPPED"),
            "total": len(self.checks),
        }

    def status(self) -> str:
        if any(check["status"] == "FAIL" for check in self.checks):
            return "FAIL"
        if all(check["status"] == "SKIPPED" for check in self.checks):
            return "SKIPPED"
        return "PASS"


def max_abs_diff(a: Any, b: Any) -> float:
    def to_numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float64)

    left = to_numpy(a)
    right = to_numpy(b)
    if left.shape != right.shape:
        return float("inf")
    if left.size == 0:
        return 0.0
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        return float("inf")
    return float(np.abs(left - right).max())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_f32(path: Path, values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(np.asarray(values, np.float32)).tofile(path)


def read_f32(path: Path) -> np.ndarray:
    return np.fromfile(str(path), dtype="<f4")


# ===========================================================================
# Discovery.
# ===========================================================================
def discover_generate_binary() -> Path | None:
    candidates: list[Path] = []
    env = os.environ.get("KMD_GENERATE")
    if env:
        candidates.append(Path(env))
    candidates.append(pc.OUT_DIR / "build" / "kmd-generate")
    candidates.append(pc.OUT_DIR / "ggml-build" / "kmd-generate")
    for build_dir in sorted(pc.REPO_ROOT.glob("build*")):
        candidates.append(build_dir / "kmd-generate")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def discover_constraint_dump() -> Path | None:
    candidates: list[Path] = []
    env = os.environ.get("KMD_CONSTRAINT_DUMP")
    if env:
        candidates.append(Path(env))
    candidates.append(pc.OUT_DIR / "build" / "src" / "constraint" / "kmd-constraint-dump")
    for build_dir in sorted(pc.REPO_ROOT.glob("build*")):
        candidates.append(build_dir / "src" / "constraint" / "kmd-constraint-dump")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def discover_models() -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    env = os.environ.get("PARITY_MOTION_GGUF")
    candidates: list[Path] = []
    if env:
        candidates.extend(Path(part) for part in env.split(":") if part)
    # Model locations are host-agnostic: explicit env override first, then
    # repo-relative and workspace-relative data directories.
    model_dirs: list[Path] = []
    env_dir = os.environ.get("PARITY_MOTION_MODEL_DIR")
    if env_dir:
        model_dirs.extend(Path(part) for part in env_dir.split(":") if part)
    model_dirs.append(pc.REPO_ROOT / "models")
    model_dirs.append(pc.REPO_ROOT.parents[1] / "kimodo-data" / "models")
    model_dirs.append(pc.REPO_ROOT.parents[1] / "models")
    for directory in model_dirs:
        if directory.is_dir():
            candidates.extend(sorted(directory.glob("*.gguf")))
    seen: set[str] = set()
    for candidate in candidates:
        candidate = Path(candidate)
        if not candidate.is_file():
            continue
        name = candidate.name.lower()
        skeleton = None
        for token, key in SKELETON_FROM_NAME:
            if token in name:
                skeleton = key
                break
        if skeleton is None or name in seen:
            continue
        seen.add(name)
        models.append({"path": candidate, "skeleton_guess": skeleton, "name": candidate.name})
    order = {"somaskel30": 0, "smplx22": 1, "g1skel34": 2}
    models.sort(key=lambda entry: order.get(entry["skeleton_guess"], 9))
    return models


def run_generate(cli: Path, model: Path, args: Sequence[str], *, timeout: float = 1800.0) -> dict[str, Any]:
    command = [str(cli), str(model), "-", *[str(arg) for arg in args]]
    started = datetime.datetime.now()
    result = pc.run_command(command, timeout=timeout)
    return {
        "command": command,
        "command_line": " ".join(command),
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "elapsed_seconds": (datetime.datetime.now() - started).total_seconds(),
    }


# ===========================================================================
# Deterministic fixtures.
# ===========================================================================
def _axis_angle(frame: int, joint: int, component: int) -> float:
    return float(0.04 * (((frame * 13 + joint * 7 + component * 3) % 21) - 10))


def _root_position(frame: int) -> list[float]:
    return [
        round(-0.2 + 0.05 * frame, 6),
        round(0.9 + 0.01 * (frame % 3), 6),
        round(0.3 - 0.04 * frame, 6),
    ]


def joint_rotations(frames: Sequence[int], joints: int) -> list:
    return [
        [[_axis_angle(frame, joint, component) for component in range(3)] for joint in range(joints)]
        for frame in frames
    ]


def make_constraints(joints: int, frames: int) -> list[dict[str, Any]]:
    mid = max(1, frames // 2)
    last = frames - 1
    return [
        {
            "type": "root2d",
            "frame_indices": [0, last],
            "smooth_root_2d": [
                [_root_position(0)[0], _root_position(0)[2]],
                [_root_position(last)[0], _root_position(last)[2]],
            ],
        },
        {
            "type": "fullbody",
            "frame_indices": [mid],
            "local_joints_rot": joint_rotations([mid], joints),
            "root_positions": [_root_position(mid)],
            "smooth_root_2d": [[_root_position(mid)[0], _root_position(mid)[2]]],
        },
        {
            "type": "end-effector",
            "frame_indices": [1],
            "local_joints_rot": joint_rotations([1], joints),
            "root_positions": [_root_position(1)],
            "smooth_root_2d": [[_root_position(1)[0], _root_position(1)[2]]],
            "joint_names": ["LeftHand", "Hips"],
        },
    ]


def write_embedding(path: Path) -> np.ndarray:
    values = np.asarray([0.02 * np.sin(0.01 * i) for i in range(4096)], dtype=np.float32)
    write_f32(path, values)
    return values


def write_noise(path: Path, samples: int, max_frames: int, dimension: int) -> np.ndarray:
    values = np.asarray(
        [0.01 * (((i * 37) % 17) - 8) for i in range(samples * max_frames * dimension)], dtype=np.float32
    )
    write_f32(path, values)
    return values


def stats_arrays(stats_payload: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(
        np.concatenate([stats_payload["global_root"]["mean"], stats_payload["body"]["mean"]]),
        dtype=np.float32,
    )
    std = np.asarray(
        np.concatenate([stats_payload["global_root"]["std"], stats_payload["body"]["std"]]),
        dtype=np.float32,
    )
    return mean, std


def write_stats_json(path: Path, stats_payload: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    pc.write_json(
        path,
        {
            "global_root": {
                "mean": stats_payload["global_root"]["mean"],
                "std": stats_payload["global_root"]["std"],
            },
            "body": {"mean": stats_payload["body"]["mean"], "std": stats_payload["body"]["std"]},
            "local_root": {
                "mean": stats_payload["local_root"]["mean"],
                "std": stats_payload["local_root"]["std"],
            },
        },
    )
    return stats_arrays(stats_payload)


# ===========================================================================
# Section A: --condition-out parity.
# ===========================================================================
def detect_skeleton(checker: Checker, cli: Path, model: Mapping[str, Any], work: Path) -> str | None:
    """Read the model skeleton from a root2d-only condition dump (no joint count needed)."""
    detection_dir = work / "detect"
    if detection_dir.exists():
        shutil.rmtree(detection_dir)
    constraints_path = work / "detect_constraints.json"
    pc.write_json(
        constraints_path,
        [{"type": "root2d", "frame_indices": [0], "smooth_root_2d": [[0.1, -0.2]]}],
    )
    result = run_generate(
        cli,
        model["path"],
        ["--constraints", str(constraints_path), "--frames", "2", "--condition-out", str(detection_dir)],
    )
    if result["returncode"] != 0 or not (detection_dir / "meta.json").is_file():
        checker.fail(
            f"model_load[{model['name']}]",
            f"condition-out probe failed: exit={result['returncode']} {result['stderr'].strip()[:400]}",
        )
        return None
    meta = pc.read_json(detection_dir / "meta.json")
    return pc.canonical_skeleton_key(meta["skeleton"])


def section_condition_out(
    checker: Checker,
    cli: Path,
    dump: Path | None,
    model: Mapping[str, Any],
    work: Path,
    skeleton: str,
) -> bool:
    label = model["name"]
    frames = 12
    joints = pc.SKELETON_JOINTS[skeleton]
    dimension = pc.motion_dim(joints)
    constraints = make_constraints(joints, frames)
    constraints_path = work / "constraints.json"
    pc.write_json(constraints_path, constraints)
    output_dir = work / "condition"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    result = run_generate(
        cli,
        model["path"],
        ["--constraints", str(constraints_path), "--frames", str(frames), "--condition-out", str(output_dir)],
    )
    success = result["returncode"] == 0 and (output_dir / "observed.f32").is_file()
    checker.ok(
        f"condition_out[{label}]",
        success,
        "C++ generate --condition-out runs on the real model GGUF (constraint integration)",
        f"skeleton={skeleton} exit={result['returncode']} elapsed={result['elapsed_seconds']:.1f}s",
        data={"stderr_tail": result["stderr"][-1500:]},
    )
    if not success:
        return False
    meta = pc.read_json(output_dir / "meta.json")
    observed = read_f32(output_dir / "observed.f32")
    mask = read_f32(output_dir / "mask.f32")
    # M-27: read the model statistics independently from the GGUF container
    # and use those values (not the C++ binary's meta.json) as the reference
    # for the dump/upstream/oracle comparisons.
    try:
        independent_records = independent_gguf.read_model_statistics(model["path"])
        stats_problems = independent_gguf.compare_with_meta(independent_records, meta)
        stats_payload = independent_gguf.statistics_as_meta(independent_records)
        checker.ok(
            f"condition_out_stats_from_gguf[{label}]",
            not stats_problems,
            "independent Python GGUF parser cross-validates CLI meta.json stats bit-for-bit (M-27)",
            f"tensors=6 mismatches={len(stats_problems)}"
            + (f" first={stats_problems[0][:120]}" if stats_problems else ""),
        )
        mean, std = write_stats_json(work / "stats.json", stats_payload)
    except Exception as error:  # noqa: BLE001
        checker.fail(
            f"condition_out_stats_from_gguf[{label}]",
            f"{type(error).__name__}: {error}",
        )
        stats_payload = meta.get("stats")
        mean, std = write_stats_json(work / "stats.json", stats_payload)
    checker.ok(
        f"condition_out_meta[{label}]",
        meta.get("format") == "kimodo-constraint-condition-v1"
        and meta.get("skeleton") == skeleton
        and int(meta.get("joints", -1)) == joints
        and int(meta.get("motion_dim", -1)) == dimension
        and int(meta.get("frames", -1)) == frames
        and meta.get("normalized") is True
        and int(meta.get("mask_true", -1)) == int(np.count_nonzero(mask))
        and meta.get("observed_sha256") == sha256_bytes(observed.astype(np.float32).tobytes())
        and meta.get("mask_sha256") == sha256_bytes(mask.astype(np.float32).tobytes())
        and meta.get("constraints", {}).get("sha256") == sha256_bytes(constraints_path.read_bytes()),
        "condition-out meta.json contract (dims/normalized/mask count/sha256/stats)",
        f"J={joints} D={dimension} mask_true={meta.get('mask_true')}",
    )
    if dump is not None:
        reference_dir = work / "constraint_dump"
        dump_result = pc.run_command(
            [
                str(dump), "--skeleton", skeleton, "--constraints", str(constraints_path),
                "--frames", str(frames), "--normalize", "--stats", str(work / "stats.json"),
                "--out", str(reference_dir),
            ],
            timeout=600.0,
        )
        if dump_result.returncode != 0:
            checker.fail(f"condition_out_vs_dump[{label}]", dump_result.stderr.strip()[:400])
        else:
            dump_observed = read_f32(reference_dir / "observed.f32")
            dump_mask = read_f32(reference_dir / "mask.f32")
            observed_error = max_abs_diff(observed, dump_observed)
            dump_mask_stats = pc.mask_compare(dump_mask, mask)
            mask_mismatch = dump_mask_stats["mismatch_count"]
            checker.ok(
                f"condition_out_vs_dump[{label}]",
                observed_error <= OBSERVED_TOLERANCE
                and mask_mismatch == 0
                and dump_mask_stats.get("invalid_actual") == 0
                and dump_mask_stats.get("invalid_expected") == 0,
                "C++ model condition integration vs kmd-constraint-dump with the same model stats",
                f"observed_max_abs={observed_error:.3e} mask_mismatch={mask_mismatch} "
                f"invalid_mask={dump_mask_stats.get('invalid_actual')}/{dump_mask_stats.get('invalid_expected')}",
            )
    try:
        modules = pc.vendored_modules()
        rep = pc.build_vendored_rep(skeleton, mean=mean, std=std)
        constraints_objects = modules["load_constraints_lst"](constraints, rep.skeleton)
        upstream_observed, upstream_mask = rep.create_conditions_from_constraints(
            constraints_objects, frames, True, "cpu"
        )
        upstream_error = max_abs_diff(observed.reshape(frames, dimension), upstream_observed.numpy())
        upstream_mask_stats = pc.mask_compare(
            np.asarray(upstream_mask.numpy(), dtype=np.float32).reshape(frames, dimension),
            mask.reshape(frames, dimension),
        )
        upstream_mask_mismatch = upstream_mask_stats["mismatch_count"]
        checker.ok(
            f"condition_out_vs_upstream[{label}]",
            upstream_error <= OBSERVED_TOLERANCE and upstream_mask_mismatch == 0,
            "C++ condition integration vs vendored upstream create_conditions (real GGUF stats)",
            f"observed_max_abs={upstream_error:.3e} mask_mismatch={upstream_mask_mismatch} "
            f"invalid_mask={upstream_mask_stats.get('invalid_actual')}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail(f"condition_out_vs_upstream[{label}]", f"{type(error).__name__}: {error}")
    try:
        oracle = pc.oracle_create_conditions(constraints, skeleton, frames, mean=mean, std=std)
        oracle_error = max_abs_diff(
            observed.reshape(frames, dimension), np.asarray(oracle.observed_norm, np.float32)
        )
        oracle_mask_stats = pc.mask_compare(
            np.asarray(oracle.mask, dtype=np.float32).reshape(frames, dimension),
            mask.reshape(frames, dimension),
        )
        oracle_mask_mismatch = oracle_mask_stats["mismatch_count"]
        checker.ok(
            f"condition_out_vs_oracle[{label}]",
            oracle_error <= ORACLE_TOLERANCE and oracle_mask_mismatch == 0,
            "C++ condition integration vs the independent numpy oracle (real GGUF stats)",
            f"observed_max_abs={oracle_error:.3e} mask_mismatch={oracle_mask_mismatch} "
            f"invalid_mask={oracle_mask_stats.get('invalid_actual')}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail(f"condition_out_vs_oracle[{label}]", f"{type(error).__name__}: {error}")

    # Conflict policy propagation on the real model stats: upstream last-wins
    # vs deterministic priority (same mask, different winning smooth root,
    # structured warnings via meta.json, and bit-exact agreement with the
    # kmd-constraint-dump CLI using the same model statistics).
    try:
        local_zeros = [[[0.0, 0.0, 0.0] for _ in range(joints)]]
        conflict_constraints = [
            {
                "type": "fullbody",
                "frame_indices": [0],
                "local_joints_rot": local_zeros,
                "root_positions": [[0.1, 0.9, 0.2]],
                "smooth_root_2d": [[0.1, 0.2]],
            },
            {
                "type": "root2d",
                "frame_indices": [0],
                "smooth_root_2d": [[0.6, 0.7]],
            },
        ]
        conflict_path = work / "constraints_conflict.json"
        pc.write_json(conflict_path, conflict_constraints)
        conflict_frames = 4
        conflict_priority_dir = work / "condition_conflict_priority"
        conflict_upstream_dir = work / "condition_conflict_upstream"
        for directory in (conflict_priority_dir, conflict_upstream_dir):
            if directory.exists():
                shutil.rmtree(directory)
        priority_result = run_generate(
            cli,
            model["path"],
            [
                "--constraints", str(conflict_path), "--frames", str(conflict_frames),
                "--constraint-conflict-policy", "priority",
                "--condition-out", str(conflict_priority_dir),
            ],
        )
        upstream_result = run_generate(
            cli,
            model["path"],
            [
                "--constraints", str(conflict_path), "--frames", str(conflict_frames),
                "--constraint-conflict-policy", "upstream",
                "--condition-out", str(conflict_upstream_dir),
            ],
        )
        conflict_problems: list[str] = []
        if priority_result["returncode"] != 0 or not (conflict_priority_dir / "meta.json").is_file():
            conflict_problems.append(f"priority run failed: {priority_result['stderr'].strip()[:200]}")
        if upstream_result["returncode"] != 0 or not (conflict_upstream_dir / "meta.json").is_file():
            conflict_problems.append(f"upstream run failed: {upstream_result['stderr'].strip()[:200]}")
        conflict_meta_detail = ""
        if not conflict_problems:
            pr_meta = pc.read_json(conflict_priority_dir / "meta.json")
            up_meta = pc.read_json(conflict_upstream_dir / "meta.json")
            pr_observed = read_f32(conflict_priority_dir / "observed.f32").reshape(conflict_frames, dimension)
            up_observed = read_f32(conflict_upstream_dir / "observed.f32").reshape(conflict_frames, dimension)
            pr_mask = read_f32(conflict_priority_dir / "mask.f32")
            up_mask = read_f32(conflict_upstream_dir / "mask.f32")
            if pr_meta.get("conflict_policy") != "deterministic_priority":
                conflict_problems.append(f"priority meta policy={pr_meta.get('conflict_policy')!r}")
            if up_meta.get("conflict_policy") != "upstream_last_wins":
                conflict_problems.append(f"upstream meta policy={up_meta.get('conflict_policy')!r}")
            if pr_meta.get("constraint_warnings"):
                conflict_problems.append("priority mode unexpectedly warned for a cleanly resolved conflict")
            upstream_warnings = up_meta.get("constraint_warnings", [])
            if not upstream_warnings or not all(
                w.get("code") == "overlapping_constraint_targets"
                and "last JSON entry" in str(w.get("message", ""))
                and "--constraint-conflict-policy priority" in str(w.get("message", ""))
                for w in upstream_warnings
            ):
                conflict_problems.append("upstream warnings missing winner/Python-rule/enable-flag")
            if not np.array_equal(pr_mask, up_mask):
                conflict_problems.append("priority/upstream masks differ")
            if np.array_equal(pr_observed, up_observed):
                conflict_problems.append("priority/upstream observed unexpectedly identical")
            # Frame 0 smooth root: fullbody (0.1, 0.2) in priority, root2d
            # (0.6, 0.7) as last JSON entry upstream; root y (0.9) fullbody in both.
            def normalized(column: int, raw_value: float) -> float:
                mean_value = np.float32(mean[column])
                std_value = np.float32(std[column])
                scale = np.sqrt(np.float32(std_value * std_value + np.float32(1e-5)))
                return float((np.float32(raw_value) - mean_value) / scale)

            checks = [
                (pr_observed[0, 0], normalized(0, 0.1)),
                (pr_observed[0, 2], normalized(2, 0.2)),
                (up_observed[0, 0], normalized(0, 0.6)),
                (up_observed[0, 2], normalized(2, 0.7)),
                (pr_observed[0, 1], normalized(1, 0.9)),
                (up_observed[0, 1], normalized(1, 0.9)),
            ]
            for actual, expected in checks:
                if abs(float(actual) - expected) > 1e-5:
                    conflict_problems.append(
                        f"normalized smooth root {float(actual):.7g} != expected {expected:.7g}"
                    )
            conflict_meta_detail = (
                f"priority_warnings={len(pr_meta.get('constraint_warnings', []))} "
                f"upstream_warnings={len(upstream_warnings)}"
            )
            if dump is not None:
                reference_conflict_dir = work / "constraint_dump_conflict"
                if reference_conflict_dir.exists():
                    shutil.rmtree(reference_conflict_dir)
                dump_conflict = pc.run_command(
                    [
                        str(dump), "--skeleton", skeleton, "--constraints", str(conflict_path),
                        "--frames", str(conflict_frames), "--normalize",
                        "--stats", str(work / "stats.json"),
                        "--constraint-conflict-policy", "priority",
                        "--out", str(reference_conflict_dir),
                    ],
                    timeout=600.0,
                )
                if dump_conflict.returncode != 0:
                    conflict_problems.append(
                        f"dump conflict run failed: {dump_conflict.stderr.strip()[:200]}"
                    )
                else:
                    dump_observed = read_f32(reference_conflict_dir / "observed.f32").reshape(
                        conflict_frames, dimension
                    )
                    dump_mask = read_f32(reference_conflict_dir / "mask.f32")
                    error = max_abs_diff(pr_observed, dump_observed)
                    mask_stats = pc.mask_compare(dump_mask, pr_mask)
                    if error > OBSERVED_TOLERANCE or mask_stats["mismatch_count"] != 0:
                        conflict_problems.append(
                            f"model priority vs kmd-constraint-dump: error={error:.3e} "
                            f"mask_mismatch={mask_stats['mismatch_count']}"
                        )
        checker.ok(
            f"condition_out_conflict_policy[{label}]",
            not conflict_problems,
            "real-model --condition-out --constraint-conflict-policy priority/upstream: "
            "meta policy/warnings, masked root targets from model stats, dump parity",
            (f"problems={conflict_problems[:3]}" if conflict_problems else conflict_meta_detail),
        )
    except Exception as error:  # noqa: BLE001
        checker.fail(
            f"condition_out_conflict_policy[{label}]",
            f"{type(error).__name__}: {error}",
        )

    # Multi-sample condition (shared constraints require equal per-sample frame counts).
    batch_frames = [8, 8]
    batch_constraints_path = work / "constraints_batch.json"
    pc.write_json(batch_constraints_path, make_constraints(joints, max(batch_frames)))
    batch_dir = work / "condition_batch"
    if batch_dir.exists():
        shutil.rmtree(batch_dir)
    batch_result = run_generate(
        cli,
        model["path"],
        [
            "--constraints", str(batch_constraints_path),
            "--num-frames", ",".join(str(value) for value in batch_frames),
            "--num-samples", str(len(batch_frames)),
            "--condition-out", str(batch_dir),
        ],
    )
    if batch_result["returncode"] == 0 and (batch_dir / "observed.f32").is_file() and dump is not None:
        batch_meta = pc.read_json(batch_dir / "meta.json")
        batch_observed = read_f32(batch_dir / "observed.f32")
        batch_mask = read_f32(batch_dir / "mask.f32")
        reference_dir = work / "constraint_dump_batch"
        lengths_path = work / "lengths.txt"
        lengths_path.write_text(chr(10).join(str(value) for value in batch_frames) + chr(10), encoding="utf-8")
        dump_result = pc.run_command(
            [
                str(dump), "--skeleton", skeleton, "--constraints", str(batch_constraints_path),
                "--frames", str(max(batch_frames)), "--batch", str(lengths_path),
                "--normalize", "--stats", str(work / "stats.json"), "--out", str(reference_dir),
            ],
            timeout=600.0,
        )
        if dump_result.returncode != 0:
            checker.fail(f"condition_out_batch[{label}]", dump_result.stderr.strip()[:400])
        else:
            batch_observed_error = max_abs_diff(batch_observed, read_f32(reference_dir / "observed.f32"))
            batch_mask_mismatch = int(np.count_nonzero(batch_mask != read_f32(reference_dir / "mask.f32")))
            checker.ok(
                f"condition_out_batch[{label}]",
                batch_meta.get("batch") == len(batch_frames)
                and batch_meta.get("frames") == max(batch_frames)
                and batch_observed_error <= OBSERVED_TOLERANCE
                and batch_mask_mismatch == 0,
                "multi-sample condition-out (--num-frames a,b) vs batched kmd reference",
                f"batch={batch_meta.get('batch')} frames={batch_meta.get('frames')} "
                f"observed_max_abs={batch_observed_error:.3e} mask_mismatch={batch_mask_mismatch}",
            )
    else:
        checker.skip(
            f"condition_out_batch[{label}]",
            f"batch condition-out unavailable (exit {batch_result['returncode']})",
        )

    # External --observed/--mask input path.
    if dump is not None:
        raw_dir = work / "constraint_dump_raw"
        pc.run_command(
            [
                str(dump), "--skeleton", skeleton, "--constraints", str(constraints_path),
                "--frames", str(frames), "--out", str(raw_dir),
            ],
            timeout=600.0,
        )
        external_dir = work / "condition_external"
        if external_dir.exists():
            shutil.rmtree(external_dir)
        external_result = run_generate(
            cli,
            model["path"],
            [
                "--observed", str(raw_dir / "observed.f32"), "--mask", str(raw_dir / "mask.f32"),
                "--observed-raw", "--frames", str(frames), "--condition-out", str(external_dir),
            ],
        )
        if external_result["returncode"] == 0 and (external_dir / "observed.f32").is_file():
            external_error = max_abs_diff(read_f32(external_dir / "observed.f32"), observed)
            checker.ok(
                f"condition_out_external_raw[{label}]",
                external_error <= OBSERVED_TOLERANCE,
                "external --observed-raw/--mask input normalized with the model stats",
                f"observed_max_abs={external_error:.3e}",
            )
        else:
            checker.fail(
                f"condition_out_external_raw[{label}]",
                f"exit={external_result['returncode']} {external_result['stderr'].strip()[:300]}",
            )
        normalized_dir = work / "condition_external_normalized"
        if normalized_dir.exists():
            shutil.rmtree(normalized_dir)
        normalized_result = run_generate(
            cli,
            model["path"],
            [
                "--observed", str(output_dir / "observed.f32"), "--mask", str(output_dir / "mask.f32"),
                "--observed-normalized", "--frames", str(frames), "--condition-out", str(normalized_dir),
            ],
        )
        checker.ok(
            f"condition_out_external_normalized[{label}]",
            normalized_result["returncode"] == 0
            and np.array_equal(read_f32(normalized_dir / "observed.f32"), observed.astype(np.float32)),
            "external --observed-normalized input passes through unchanged",
            f"exit={normalized_result['returncode']}",
        )
    return True


# ===========================================================================
# Section B: features.f32/meta.json -> Python pipeline.
# ===========================================================================
def manual_pipeline(
    features: np.ndarray,
    meta: Mapping[str, Any],
    skeleton_object: Any,
    constraints: Sequence[Any],
    *,
    postprocess: bool,
) -> dict[str, Any]:
    modules = pc.vendored_modules()
    torch = modules["torch"]
    rep = modules["KimodoMotionRep"](skeleton_object, fps=float(meta.get("fps", 30.0)))
    output = rep.inverse(torch.from_numpy(np.asarray(features, np.float32)), is_normalized=False)
    if postprocess:
        from kimodo.postprocess import post_process_motion

        corrected = post_process_motion(
            output["local_rot_mats"][None],
            output["root_positions"][None],
            output["foot_contacts"].float()[None],
            skeleton_object,
            list(constraints),
        )
        for key in ("local_rot_mats", "root_positions", "posed_joints", "global_rot_mats"):
            output[key] = corrected[key][0]
    return output


def constraint_errors(posed_joints: Any, root_positions: Any, constraints: Sequence[Any]) -> dict[str, dict[str, float]]:
    torch = pc.vendored_modules()["torch"]
    errors: dict[str, dict[str, float]] = {}
    frames_total = int(posed_joints.shape[0])
    for index, constraint in enumerate(constraints):
        frames = constraint.frame_indices
        if not hasattr(frames, "numel"):
            frames = torch.tensor(list(frames), dtype=torch.long)
        valid = frames < frames_total
        if int(valid.sum()) == 0:
            continue
        frames = frames[valid]
        label = f"{constraint.name}[{index}]"
        if constraint.name == "root2d":
            target = constraint.smooth_root_2d[valid]
            diff = root_positions[frames][:, [0, 2]] - target
            errors[label] = {"error": float(torch.linalg.vector_norm(diff, dim=-1).mean())}
        elif hasattr(constraint, "pos_indices"):
            indices = constraint.pos_indices
            target = constraint.global_joints_positions[valid][:, indices]
            diff = posed_joints[frames][:, indices] - target
            errors[label] = {"error": float(torch.linalg.vector_norm(diff, dim=-1).mean())}
    return errors


def section_features_e2e(
    checker: Checker,
    cli: Path,
    model: Mapping[str, Any],
    work: Path,
    skeleton: str,
) -> dict[str, Any] | None:
    label = model["name"]
    joints = pc.SKELETON_JOINTS[skeleton]
    dimension = pc.motion_dim(joints)
    frames = 8
    constraints_path = work / "constraints_features.json"
    pc.write_json(constraints_path, make_constraints(joints, frames))
    embedding_path = work / "embedding.f32"
    write_embedding(embedding_path)
    noise_path = work / "noise.f32"
    write_noise(noise_path, 1, frames, dimension)
    features_dir = work / "features"
    second_dir = work / "features_second"
    legacy_dir = work / "legacy"
    for directory in (features_dir, second_dir, legacy_dir):
        if directory.exists():
            shutil.rmtree(directory)
    base_arguments = [
        "--embedding", str(embedding_path),
        "--constraints", str(constraints_path),
        "--frames", str(frames),
        "--steps", "2",
        "--seed", "20261205",
        "--noise-file", str(noise_path),
        "--stats-out", str(work / "model_stats.json"),
    ]
    first = run_generate(
        cli,
        model["path"],
        [*base_arguments, "--features-out", str(features_dir), "--out", str(legacy_dir)],
    )
    checker.ok(
        f"features_run[{label}]",
        first["returncode"] == 0
        and (features_dir / "features.f32").is_file()
        and (features_dir / "meta.json").is_file(),
        "deterministic C++ generation (embedding + noise file) emits features.f32/meta.json",
        f"exit={first['returncode']} elapsed={first['elapsed_seconds']:.1f}s "
        f"stdout={first['stdout'].strip()[:200]}",
        data={"stderr_tail": first["stderr"][-1500:]},
    )
    if first["returncode"] != 0 or not (features_dir / "features.f32").is_file():
        return None
    meta = pc.read_json(features_dir / "meta.json")
    features = read_f32(features_dir / "features.f32")
    checker.ok(
        f"features_meta[{label}]",
        meta.get("format") == "kimodo-motion-features-v1"
        and int(meta.get("frames", -1)) == frames
        and int(meta.get("motion_dim", -1)) == dimension
        and int(meta.get("joints", -1)) == joints
        and meta.get("skeleton") == skeleton
        and abs(float(meta.get("fps", 0.0)) - 30.0) < 1e-9
        and meta.get("is_normalized") is False
        and meta.get("seed") == 20261205
        and meta.get("diffusion_steps") == 2
        and isinstance(meta.get("stats"), dict)
        and meta.get("constraints", {}).get("sha256") == sha256_bytes(constraints_path.read_bytes()),
        "features meta.json contract (T8 <-> T7 interface)",
        f"frames={meta.get('frames')} motion_dim={meta.get('motion_dim')} "
        f"skeleton={meta.get('skeleton')} is_normalized={meta.get('is_normalized')}",
    )
    try:
        feature_records = independent_gguf.read_model_statistics(model["path"])
        feature_stats_problems = independent_gguf.compare_with_meta(feature_records, meta)
        checker.ok(
            f"features_stats_from_gguf[{label}]",
            not feature_stats_problems,
            "features meta.json stats match the independently parsed GGUF tensors (M-27)",
            f"tensors=6 mismatches={len(feature_stats_problems)}"
            + (f" first={feature_stats_problems[0][:120]}" if feature_stats_problems else ""),
        )
    except Exception as error:  # noqa: BLE001
        checker.fail(f"features_stats_from_gguf[{label}]", f"{type(error).__name__}: {error}")
    second = run_generate(
        cli,
        model["path"],
        [*base_arguments, "--features-out", str(second_dir)],
    )
    deterministic = (
        second["returncode"] == 0
        and (second_dir / "features.f32").is_file()
        and np.array_equal(read_f32(second_dir / "features.f32"), features)
    )
    checker.ok(
        f"features_determinism[{label}]",
        deterministic,
        "two runs with --noise-file produce byte-identical features (deterministic sampling)",
        f"features_sha256={sha256_bytes(features.astype(np.float32).tobytes())[:16]} exit={second['returncode']}",
    )
    checker.ok(
        f"features_finite[{label}]",
        bool(np.isfinite(features).all()) and features.size == frames * dimension,
        "emitted features are finite and exactly [frames*motion_dim] F32",
        f"count={features.size} expected={frames * dimension}",
    )

    modules = pc.vendored_modules()
    torch = modules["torch"]
    skeleton_object = pc.build_vendored_skeleton(skeleton)
    constraints = modules["load_constraints_lst"](str(constraints_path), skeleton_object)
    features_2d = features.reshape(frames, dimension)
    decoded = manual_pipeline(features_2d, meta, skeleton_object, constraints, postprocess=False)
    checker.ok(
        f"features_inverse[{label}]",
        bool(torch.isfinite(decoded["local_rot_mats"]).all())
        and tuple(decoded["local_rot_mats"].shape) == (frames, joints, 3, 3)
        and tuple(decoded["posed_joints"].shape) == (frames, joints, 3)
        and tuple(decoded["foot_contacts"].shape) == (frames, 4),
        "vendored KimodoMotionRep.inverse(is_normalized=False) on the C++ features",
        f"local={tuple(decoded['local_rot_mats'].shape)} posed={tuple(decoded['posed_joints'].shape)}",
    )
    corrected = manual_pipeline(features_2d, meta, skeleton_object, constraints, postprocess=True)
    rot = corrected["local_rot_mats"].reshape(-1, 3, 3)
    eye = torch.eye(3, dtype=rot.dtype).expand(rot.shape[0], 3, 3)
    ortho_error = max_abs_diff(rot.transpose(-1, -2) @ rot, eye)
    _, fk_posed, _ = skeleton_object.fk(corrected["local_rot_mats"], corrected["root_positions"])
    fk_error = max_abs_diff(fk_posed, corrected["posed_joints"])
    before = constraint_errors(decoded["posed_joints"], decoded["root_positions"], constraints)
    after = constraint_errors(corrected["posed_joints"], corrected["root_positions"], constraints)
    constraint_rows: dict[str, Any] = {}
    failures: list[str] = []
    for constraint_label, before_value in before.items():
        after_value = after.get(constraint_label, {}).get("error")
        constraint_rows[constraint_label] = {"before": before_value["error"], "after": after_value}
        if after_value is None:
            continue
        name = constraint_label.split("[")[0]
        if name in {"left-hand", "right-hand", "left-foot", "right-foot", "end-effector"}:
            if after_value > before_value["error"] + CONSTRAINT_SLACK:
                failures.append(f"{constraint_label} regressed {before_value['error']:.3e}->{after_value:.3e}")
        elif name == "root2d":
            if after_value > before_value["error"] + 1e-6:
                failures.append(f"{constraint_label} regressed {before_value['error']:.3e}->{after_value:.3e}")
    checker.ok(
        f"features_postprocess[{label}]",
        ortho_error <= ROTATION_ORTHO_TOL and fk_error <= POSTPROCESS_FK_TOL and not failures,
        "post_process_motion on the C++ features: finite/orthonormal/FK + constraint error before/after",
        f"ortho={ortho_error:.3e} fk={fk_error:.3e} "
        + ("; ".join(failures) if failures else "constraints_ok"),
        data={"constraint_errors": constraint_rows},
    )

    # ---- exports ---------------------------------------------------------
    from kimodo.exports.bvh import bvh_to_kimodo_motion, save_motion_bvh
    from kimodo.exports.motion_io import complete_motion_dict, load_amass_npz, load_g1_csv, load_motion_file, save_kimodo_npz

    export_root = work / "exports"
    export_root.mkdir(parents=True, exist_ok=True)
    try:
        motion_dict = complete_motion_dict(
            corrected["local_rot_mats"], corrected["root_positions"], skeleton_object, 30.0
        )
        npz_path = export_root / "kimodo.npz"
        save_kimodo_npz(str(npz_path), motion_dict)
        reloaded, reloaded_joints = load_motion_file(str(npz_path))
        local_error = max_abs_diff(reloaded["local_rot_mats"], corrected["local_rot_mats"])
        root_error = max_abs_diff(reloaded["root_positions"], corrected["root_positions"])
        checker.ok(
            f"features_export_kimodo_npz[{label}]",
            reloaded_joints == joints and local_error <= EXPORT_TOL and root_error <= EXPORT_TOL,
            "complete_motion_dict -> save_kimodo_npz -> load_motion_file",
            f"J={reloaded_joints} local={local_error:.3e} root={root_error:.3e}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail(f"features_export_kimodo_npz[{label}]", f"{type(error).__name__}: {error}")

    if skeleton == "somaskel30":
        try:
            expanded = skeleton_object.output_to_SOMASkeleton77(corrected)
            skeleton77 = skeleton_object.somaskel77
            bvh_path = export_root / "motion.bvh"
            save_motion_bvh(
                str(bvh_path),
                expanded["local_rot_mats"],
                expanded["root_positions"],
                skeleton=skeleton77,
                fps=30.0,
                standard_tpose=True,
            )
            reloaded_bvh, bvh_fps = bvh_to_kimodo_motion(
                str(bvh_path), skeleton=skeleton77, standard_tpose=True
            )
            local_error = max_abs_diff(reloaded_bvh["local_rot_mats"], expanded["local_rot_mats"])
            root_error = max_abs_diff(reloaded_bvh["root_positions"], expanded["root_positions"])
            checker.ok(
                f"features_export_soma_bvh[{label}]",
                abs(bvh_fps - 30.0) < 1e-6 and local_error <= EXPORT_TOL * 2 and root_error <= EXPORT_TOL,
                "SOMA 30->77 expansion + save_motion_bvh + bvh_to_kimodo_motion",
                f"fps={bvh_fps:.4f} J={int(reloaded_bvh['local_rot_mats'].shape[1])} "
                f"local={local_error:.3e} root={root_error:.3e}",
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"features_export_soma_bvh[{label}]", f"{type(error).__name__}: {error}")
    elif skeleton == "smplx22":
        try:
            from kimodo.exports.smplx import AMASSConverter

            amass_path = export_root / "motion.amass.npz"
            AMASSConverter(fps=30.0, skeleton=skeleton_object).convert_save_npz(
                {
                    "local_rot_mats": corrected["local_rot_mats"],
                    "root_positions": corrected["root_positions"],
                },
                str(amass_path),
            )
            amass_motion = load_amass_npz(str(amass_path), source_fps=30.0)
            local_error = max_abs_diff(amass_motion["local_rot_mats"], corrected["local_rot_mats"])
            root_error = max_abs_diff(amass_motion["root_positions"], corrected["root_positions"])
            checker.ok(
                f"features_export_amass_npz[{label}]",
                local_error <= EXPORT_TOL and root_error <= EXPORT_TOL,
                "SMPL-X 22-joint AMASS NPZ export + reload",
                f"local={local_error:.3e} root={root_error:.3e}",
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"features_export_amass_npz[{label}]", f"{type(error).__name__}: {error}")
    elif skeleton == "g1skel34":
        try:
            from kimodo.exports.mujoco import MujocoQposConverter

            converter = MujocoQposConverter(skeleton_object)
            qpos = converter.dict_to_qpos(
                {
                    "local_rot_mats": corrected["local_rot_mats"],
                    "root_positions": corrected["root_positions"],
                },
                numpy=True,
            )
            csv_path = export_root / "motion.csv"
            converter.save_csv(qpos, str(csv_path))
            reloaded_csv = load_g1_csv(str(csv_path))
            root_error = max_abs_diff(reloaded_csv["root_positions"], corrected["root_positions"])
            checker.ok(
                f"features_export_g1_csv[{label}]",
                bool(np.isfinite(np.asarray(qpos)).all()) and root_error <= EXPORT_TOL,
                "G1 34-joint MuJoCo qpos CSV export + reload",
                f"qpos_shape={tuple(np.asarray(qpos).shape)} root={root_error:.3e}",
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"features_export_g1_csv[{label}]", f"{type(error).__name__}: {error}")

    # ---- legacy C++ decode path -----------------------------------------
    try:
        root_path = legacy_dir / "root_positions.f32"
        rotations_path = legacy_dir / "local_rotations_xyzw.f32"
        if root_path.is_file() and rotations_path.is_file():
            legacy_root = read_f32(root_path).reshape(frames, 3)
            legacy_rot = read_f32(rotations_path).reshape(frames, joints, 4)
            root_error = max_abs_diff(legacy_root, decoded["root_positions"])
            quat = torch.from_numpy(legacy_rot.astype(np.float32))
            wxyz = quat[..., [3, 0, 1, 2]]
            from kimodo.geometry import quaternion_to_matrix

            legacy_matrices = quaternion_to_matrix(wxyz)
            rotation_error = max_abs_diff(legacy_matrices, decoded["local_rot_mats"])
            checker.ok(
                f"features_legacy_decode[{label}]",
                root_error <= LEGACY_ROOT_TOL and rotation_error <= LEGACY_ROTATION_TOL,
                "C++ legacy --out decode vs Python inverse of the emitted features",
                f"root={root_error:.3e} local_rotation={rotation_error:.3e}",
            )
        else:
            checker.skip(f"features_legacy_decode[{label}]", "legacy --out files missing")
    except Exception as error:  # noqa: BLE001
        checker.fail(f"features_legacy_decode[{label}]", f"{type(error).__name__}: {error}")

    # ---- kimodo_plus bridge contract ------------------------------------
    try:
        from kimodo_plus import motion as plus_motion

        bridge_sample = plus_motion.process_sample(
            features_2d,
            meta,
            session_skeleton=skeleton,
            constraints_path=str(constraints_path),
            postprocess=True,
        )
        reference_output = corrected
        compare_skeleton = skeleton_object
        if skeleton == "somaskel30":
            reference_output = skeleton_object.output_to_SOMASkeleton77(corrected)
            compare_skeleton = skeleton_object.somaskel77
        bridge_errors = {
            key: max_abs_diff(bridge_sample.output[key], reference_output[key])
            for key in ("local_rot_mats", "global_rot_mats", "posed_joints", "root_positions")
        }
        checker.ok(
            f"features_bridge[{label}]",
            all(value <= BRIDGE_TOL for value in bridge_errors.values())
            and int(bridge_sample.output["local_rot_mats"].shape[1]) == compare_skeleton.nbjoints,
            "kimodo_plus.motion.process_sample(features, meta) vs manual inverse + postprocess + expansion",
            " ".join(f"{key}={value:.3e}" for key, value in bridge_errors.items()),
        )
        formats = ["kimodo"]
        if skeleton == "somaskel30":
            formats.append("bvh")
        elif skeleton == "g1skel34":
            formats.append("g1-csv")
        stem = work / "bridge_out"
        save_result = plus_motion.save_outputs(
            [bridge_sample], str(stem), formats=formats, bvh_standard_tpose=True, verbose=False
        )
        written = save_result.all_paths()
        existence_ok = all(Path(path).is_file() for path in written) and len(written) >= len(formats)
        reload_errors: dict[str, float] = {}
        reload_ok = existence_ok
        for written_path in written:
            written_path = Path(written_path)
            suffix = written_path.suffix.lower()
            if suffix == ".npz":
                reloaded_bridge, _joints = load_motion_file(str(written_path))
                reload_errors["npz_local"] = max_abs_diff(
                    reloaded_bridge["local_rot_mats"], bridge_sample.output["local_rot_mats"]
                )
                reload_ok = reload_ok and reload_errors["npz_local"] <= EXPORT_TOL
            elif suffix == ".bvh":
                reloaded_bvh, _fps = bvh_to_kimodo_motion(
                    str(written_path), skeleton=bridge_sample.skeleton, standard_tpose=True
                )
                reload_errors["bvh_local"] = max_abs_diff(
                    reloaded_bvh["local_rot_mats"], bridge_sample.output["local_rot_mats"]
                )
                reload_ok = reload_ok and reload_errors["bvh_local"] <= EXPORT_TOL * 2
        checker.ok(
            f"features_bridge_save_outputs[{label}]",
            reload_ok,
            f"kimodo_plus save_outputs formats={formats} + reload",
            f"files={[Path(path).name for path in written]} "
            + " ".join(f"{key}={value:.3e}" for key, value in reload_errors.items()),
        )
    except Exception as error:  # noqa: BLE001
        checker.fail(f"features_bridge[{label}]", f"{type(error).__name__}: {error}")
    return {
        "features": features,
        "meta": meta,
        "constraints": constraints_path,
        "work": work,
        "skeleton": skeleton,
    }


# ===========================================================================
# Section C: CFG flag handling + variable-length batches + error paths.
# ===========================================================================
_UPSTREAM_RESOLVE_CACHE: dict[str, Any] = {}


def _load_real_upstream_resolve_cfg():
    """Load the real upstream resolve_cfg_kwargs when ../upstream-src exists.

    Executing upstream generate.py directly imports the full training stack
    (transformers/peft), which may be unavailable on a runtime-only host, so
    the one pure function is compiled from its AST in an isolated namespace.
    Clean checkouts without ../upstream-src use the exact transcription below.
    """
    if "loaded" in _UPSTREAM_RESOLVE_CACHE:
        return _UPSTREAM_RESOLVE_CACHE["value"]
    value = None
    sibling = pc.REPO_ROOT.parent / "upstream-src"
    path = sibling / "kimodo" / "scripts" / "generate.py"
    if path.is_file():
        try:
            import argparse
            import ast
            from typing import Any, Dict, Optional

            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            function = next(
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "resolve_cfg_kwargs"
            )
            module = ast.Module(body=[function], type_ignores=[])
            ast.fix_missing_locations(module)
            namespace: dict[str, Any] = {
                "argparse": argparse,
                "Any": Any,
                "Dict": Dict,
                "Optional": Optional,
            }
            exec(compile(module, str(path), "exec"), namespace)
            value = namespace["resolve_cfg_kwargs"]
        except Exception:  # noqa: BLE001 - optional external reference
            value = None
    _UPSTREAM_RESOLVE_CACHE["loaded"] = True
    _UPSTREAM_RESOLVE_CACHE["value"] = value
    return value

def upstream_resolve_cfg(
    cfg_type: str | None, cfg_weight: Sequence[float] | None
) -> dict[str, Any]:
    """resolve_cfg_kwargs for the explicit CLI surface (kimodo/scripts/generate.py:177-236)."""
    real = _load_real_upstream_resolve_cfg()
    if real is not None:
        import types

        namespace = types.SimpleNamespace()
        if cfg_type is not None:
            namespace.cfg_type = cfg_type
        if cfg_weight is not None:
            namespace.cfg_weight = list(cfg_weight)
        return real(namespace, None)

    has_type = cfg_type is not None
    has_wflag = cfg_weight is not None
    cli_type = cfg_type
    cli_w = list(cfg_weight) if cfg_weight is not None else None
    if has_type and cli_type not in ("nocfg", "regular", "separated"):
        raise ValueError(f"invalid cfg_type: {cli_type!r}")
    if has_wflag and (cli_w is None or len(cli_w) == 0):
        raise ValueError("--cfg_weight requires one float (regular) or two floats (separated).")
    if has_type and cli_type == "nocfg":
        if has_wflag:
            raise ValueError("--cfg_weight is not used with --cfg_type nocfg.")
        return {"cfg_type": "nocfg"}
    if has_type or has_wflag:
        if has_type:
            eff_type = cli_type
            if has_wflag:
                if eff_type == "regular" and len(cli_w) != 1:
                    raise ValueError("--cfg_type regular requires exactly one --cfg_weight value.")
                if eff_type == "separated" and len(cli_w) != 2:
                    raise ValueError("--cfg_type separated requires exactly two --cfg_weight values.")
            else:
                if eff_type == "regular":
                    raise ValueError("--cfg_type regular requires --cfg_weight with one float.")
                if eff_type == "separated":
                    raise ValueError("--cfg_type separated requires --cfg_weight with two floats.")
        else:
            if len(cli_w) == 1:
                eff_type = "regular"
            elif len(cli_w) == 2:
                eff_type = "separated"
            else:
                raise ValueError("--cfg_weight expects 1 float (regular) or 2 floats (separated).")
        if eff_type == "regular":
            return {"cfg_type": "regular", "cfg_weight": float(cli_w[0])}
        return {
            "cfg_type": "separated",
            "cfg_weight": [float(cli_w[0]), float(cli_w[1])],
        }
    return {}

def section_cfg_and_var_length(
    checker: Checker,
    cli: Path,
    model: Mapping[str, Any],
    work: Path,
    skeleton: str,
) -> None:
    label = model["name"]
    joints = pc.SKELETON_JOINTS[skeleton]
    dimension = pc.motion_dim(joints)
    frames = 4
    embedding_path = work / "embedding.f32"
    write_embedding(embedding_path)
    noise_path = work / "noise_cfg.f32"
    write_noise(noise_path, 1, frames, dimension)
    constraints_path = work / "constraints_cfg.json"
    pc.write_json(constraints_path, make_constraints(joints, frames))
    cases = [
        ("default", [], None, None),
        ("regular", ["--cfg-type", "regular", "--cfg-weight", "3.5"], "regular", [3.5]),
        ("separated", ["--cfg-weight", "1.5,4.0"], None, [1.5, 4.0]),
        ("nocfg", ["--cfg-type", "nocfg"], "nocfg", None),
    ]
    shas: dict[str, str] = {}
    for case_name, extra, cfg_type, cfg_weight in cases:
        output_dir = work / f"cfg_{case_name}"
        if output_dir.exists():
            shutil.rmtree(output_dir)
        result = run_generate(
            cli,
            model["path"],
            [
                "--embedding", str(embedding_path),
                "--constraints", str(constraints_path),
                "--frames", str(frames),
                "--steps", "1",
                "--seed", "7",
                "--noise-file", str(noise_path),
                "--features-out", str(output_dir),
                *extra,
            ],
        )
        if result["returncode"] != 0 or not (output_dir / "features.f32").is_file():
            checker.fail(
                f"cfg_resolution[{label}][{case_name}]",
                f"exit={result['returncode']} {result['stderr'].strip()[:400]}",
            )
            continue
        meta = pc.read_json(output_dir / "meta.json")
        cfg_meta = meta.get("cfg", {})
        try:
            expected = upstream_resolve_cfg(cfg_type, cfg_weight)
        except ValueError as error:
            checker.fail(f"cfg_resolution[{label}][{case_name}]", f"bad expectation: {error}")
            continue
        # Upstream returns {} when neither explicit flag is present; the C++
        # CLI defaults to separated CFG with both weights 2.0.
        if not expected:
            expected_type = "separated"
            expected_text = 2.0
            expected_constraint = 2.0
        else:
            expected_type = expected["cfg_type"]
            raw_weight = expected.get("cfg_weight")
            if expected_type == "regular":
                expected_text = expected_constraint = float(raw_weight)
            elif expected_type == "separated":
                expected_text, expected_constraint = float(raw_weight[0]), float(raw_weight[1])
            else:
                expected_text = expected_constraint = None
        matches = cfg_meta.get("type") == expected_type
        if expected_type != "nocfg":
            matches = (
                matches
                and abs(float(cfg_meta.get("text_weight", -999.0)) - expected_text) <= 1e-6
                and abs(float(cfg_meta.get("constraint_weight", -999.0)) - expected_constraint) <= 1e-6
            )
        shas[case_name] = sha256_bytes((output_dir / "features.f32").read_bytes())
        checker.ok(
            f"cfg_resolution[{label}][{case_name}]",
            matches,
            "C++ resolved CFG flags vs upstream generate.py resolve_cfg_kwargs rules",
            f"meta_cfg={cfg_meta} expected={expected}",
        )
    if "default" in shas and "nocfg" in shas:
        checker.ok(
            f"cfg_effect[{label}]",
            shas["default"] != shas["nocfg"],
            "separated CFG and nocfg produce different samples from the same deterministic noise",
            f"separated_sha={shas['default'][:16]} nocfg_sha={shas['nocfg'][:16]}",
        )

    # M-13/M-26: invalid CFG flag combinations must be rejected by the C++ CLI
    # and by the upstream reference resolver.
    cfg_error_cases = [
        ("empty_weight", ["--cfg-weight", ""], None, []),
        ("three_weights", ["--cfg-weight", "1,2,3"], None, [1.0, 2.0, 3.0]),
        ("regular_no_weight", ["--cfg-type", "regular"], "regular", None),
        ("separated_no_weight", ["--cfg-type", "separated"], "separated", None),
        ("regular_two_weights", ["--cfg-type", "regular", "--cfg-weight", "1,2"], "regular", [1.0, 2.0]),
    ]
    for case_name, extra, cfg_type, cfg_weight in cfg_error_cases:
        upstream_rejected = False
        try:
            upstream_resolve_cfg(cfg_type, cfg_weight)
        except ValueError:
            upstream_rejected = True
        result = run_generate(
            cli,
            model["path"],
            [
                "--embedding", str(embedding_path),
                "--constraints", str(constraints_path),
                "--frames", str(frames),
                "--steps", "1",
                "--seed", "7",
                "--noise-file", str(noise_path),
                "--features-out", str(work / f"cfg_error_{case_name}"),
                *extra,
            ],
        )
        checker.ok(
            f"cfg_error[{label}][{case_name}]",
            upstream_rejected and result["returncode"] != 0,
            "invalid CFG flag combination rejected before generation (upstream + C++)",
            f"upstream_rejected={upstream_rejected} exit={result['returncode']} "
            f"message={result['stderr'].strip().splitlines()[-1][:200] if result['stderr'].strip() else ''}",
        )

    # Variable-length multi-sample features (no constraints allowed with differing lengths).
    var_frames = [6, 4]
    noise_var = work / "noise_var.f32"
    write_noise(noise_var, len(var_frames), max(var_frames), dimension)
    var_dir = work / "var_length"
    if var_dir.exists():
        shutil.rmtree(var_dir)
    var_result = run_generate(
        cli,
        model["path"],
        [
            "--embedding", str(embedding_path),
            "--num-frames", ",".join(str(value) for value in var_frames),
            "--num-samples", str(len(var_frames)),
            "--steps", "1",
            "--seed", "11",
            "--noise-file", str(noise_var),
            "--features-out", str(var_dir),
        ],
    )
    try:
        metas = []
        shapes = []
        finite = True
        for index, expected_frames in enumerate(var_frames):
            meta_path = var_dir / f"meta_{index:02d}.json"
            features_path = var_dir / f"features_{index:02d}.f32"
            if not meta_path.is_file() or not features_path.is_file():
                raise FileNotFoundError(f"missing sample {index} outputs")
            meta = pc.read_json(meta_path)
            values = read_f32(features_path)
            metas.append(meta)
            shapes.append((int(meta.get("frames", -1)), values.size))
            finite = finite and bool(np.isfinite(values).all())
            skeleton_object = pc.build_vendored_skeleton(skeleton)
            rep = pc.vendored_modules()["KimodoMotionRep"](skeleton_object, fps=30.0)
            output = rep.inverse(
                pc.vendored_modules()["torch"].from_numpy(values.reshape(int(meta["frames"]), dimension)),
                is_normalized=False,
            )
            finite = finite and bool(pc.vendored_modules()["torch"].isfinite(output["posed_joints"]).all())
        checker.ok(
            f"var_length_batch[{label}]",
            var_result["returncode"] == 0
            and shapes == [(var_frames[index], var_frames[index] * dimension) for index in range(len(var_frames))]
            and finite
            and all(int(meta.get("num_samples", 0)) == 1 for meta in metas),
            "multi-sample variable-length batch (--num-frames 6,4) features + Python decode",
            f"shapes={shapes} exit={var_result['returncode']} finite={finite}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail(
            f"var_length_batch[{label}]",
            f"{type(error).__name__}: {error} exit={var_result['returncode']} "
            f"stderr={var_result['stderr'].strip()[:300]}",
        )


def section_cli_errors(checker: Checker, cli: Path, model: Mapping[str, Any], work: Path, skeleton: str) -> None:
    label = model["name"]
    joints = pc.SKELETON_JOINTS[skeleton]
    dimension = pc.motion_dim(joints)
    frames = 4
    embedding_path = work / "embedding.f32"
    write_embedding(embedding_path)
    noise_path = work / "noise_ok.f32"
    write_noise(noise_path, 1, frames, dimension)
    bad_noise = work / "noise_bad.f32"
    write_noise(bad_noise, 1, frames, dimension)
    with open(bad_noise, "ab") as stream:
        stream.write(np.zeros(7, np.float32).tobytes())
    constraints_path = work / "constraints_cfg.json"
    pc.write_json(constraints_path, make_constraints(joints, frames))
    out_of_range_path = work / "constraints_out_of_range.json"
    pc.write_json(
        out_of_range_path,
        [
            {
                "type": "root2d",
                "frame_indices": [frames + 5],
                "smooth_root_2d": [[0.1, 0.2]],
            }
        ],
    )
    cases = [
        (
            "missing_prompt",
            ["--frames", str(frames), "--features-out", str(work / "err_missing_prompt")],
            ("prompt", "embedding", "text"),
        ),
        (
            "bad_noise_size",
            [
                "--embedding", str(embedding_path),
                "--frames", str(frames),
                "--noise-file", str(bad_noise),
                "--features-out", str(work / "err_bad_noise"),
            ],
            ("noise",),
        ),
        (
            "frame_out_of_range",
            [
                "--embedding", str(embedding_path),
                "--constraints", str(out_of_range_path),
                "--frames", str(frames),
                "--features-out", str(work / "err_out_of_range"),
            ],
            ("out of range",),
        ),
        (
            "nocfg_with_weight",
            [
                "--embedding", str(embedding_path),
                "--frames", str(frames),
                "--cfg-type", "nocfg",
                "--cfg-weight", "1.0",
                "--features-out", str(work / "err_nocfg"),
            ],
            ("nocfg",),
        ),
        (
            "separated_single_weight",
            [
                "--embedding", str(embedding_path),
                "--frames", str(frames),
                "--cfg-type", "separated",
                "--cfg-weight", "2.0",
                "--features-out", str(work / "err_separated"),
            ],
            ("separated",),
        ),
        (
            "cfg_weight_with_text_cfg",
            [
                "--embedding", str(embedding_path),
                "--frames", str(frames),
                "--cfg-weight", "3.0",
                "--text-cfg", "1.0",
                "--features-out", str(work / "err_mixed_cfg"),
            ],
            ("cfg-weight", "text-cfg"),
        ),
    ]
    for case_name, extra, expected_tokens in cases:
        result = run_generate(cli, model["path"], extra)
        combined = (result["stdout"] + result["stderr"]).lower()
        checker.ok(
            f"cli_error[{label}][{case_name}]",
            result["returncode"] != 0
            and any(token.lower() in combined for token in expected_tokens),
            f"C++ feature-pipeline error path: {case_name}",
            f"exit={result['returncode']} "
            f"message={result['stderr'].strip().splitlines()[-1][:200] if result['stderr'].strip() else ''}",
        )


# ===========================================================================
# Driver.
# ===========================================================================
def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T9 Phase-2 C++ feature-pipeline parity")
    parser.add_argument("--json-out", type=Path, default=pc.OUT_DIR / "cpp_pipeline_verification.json")
    parser.add_argument(
        "--allow-skips",
        action="store_true",
        help="return success even when checks were skipped (default: skips exit non-zero)",
    )
    parser.add_argument(
        "--require-models",
        action="store_true",
        help="fail instead of reporting SKIPPED when no motion GGUF models are available",
    )
    args = parser.parse_args(argv)

    started = datetime.datetime.now(datetime.timezone.utc)
    pc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    checker = Checker()
    cli = discover_generate_binary()
    if cli is None:
        checker.skip("kmd_generate_binary", "no built kmd-generate binary discoverable (Phase 2 C++ CLI)")
    else:
        checker.ok(
            "kmd_generate_binary",
            True,
            "located the C++ generation CLI",
            f"{cli} sha256={pc.sha256_file(cli)[:16]}",
        )
    dump = discover_constraint_dump()
    if dump is None:
        checker.skip("kmd_constraint_dump", "no kmd-constraint-dump binary discoverable")
    else:
        checker.ok("kmd_constraint_dump", True, "located the constraint parity CLI", str(dump))
    models = discover_models()
    skip_kind = None
    skip_reason = None
    if models:
        checker.ok(
            "motion_gguf_models",
            True,
            "discovered released motion GGUF models for end-to-end parity",
            f"{[entry['name'] for entry in models]}",
        )
        present_skeletons = {entry["skeleton_guess"] for entry in models}
        missing_skeletons = [
            skeleton for skeleton in REQUIRED_MODEL_SKELETONS if skeleton not in present_skeletons
        ]
        checker.ok(
            "motion_gguf_coverage",
            not missing_skeletons,
            "released motion GGUF coverage requires SOMA (somaskel30), SMPLX (smplx22) and G1 (g1skel34)",
            f"present={sorted(present_skeletons)} missing={missing_skeletons}",
        )
    elif args.require_models:
        checker.fail(
            "motion_gguf_models",
            "no released motion GGUF models discovered while --require-models was requested",
        )
    else:
        skip_reason = (
            "no released motion GGUF models discovered (set PARITY_MOTION_MODEL_DIR or "
            "PARITY_MOTION_GGUF, or place the three GGUFs in models/)"
        )
        checker.skip("motion_gguf_models", skip_reason)
        checker.skip("cpp_pipeline_e2e", skip_reason)
        skip_kind = "no_motion_models"
    if cli is not None and models:
        for index, model in enumerate(models):
            work = RUN_DIR / model["name"].replace(".gguf", "")
            work.mkdir(parents=True, exist_ok=True)
            # The GGUF filename determines the skeleton; only fall back to a
            # condition-out probe when the guessed skeleton does not fit.
            skeleton = model["skeleton_guess"]
            try:
                condition_ok = section_condition_out(checker, cli, dump, model, work, skeleton)
            except Exception as error:  # noqa: BLE001
                checker.fail(f"section_condition_out[{model['name']}]", f"{type(error).__name__}: {error}")
                condition_ok = False
            if not condition_ok:
                detected = detect_skeleton(checker, cli, model, work)
                if detected is not None and detected != skeleton:
                    checker.add(
                        f"model_skeleton[{model['name']}]",
                        "PASS",
                        "detected skeleton from the model GGUF",
                        f"{skeleton} -> {detected}",
                    )
                    skeleton = detected
                    try:
                        condition_ok = section_condition_out(checker, cli, dump, model, work, skeleton)
                    except Exception as error:  # noqa: BLE001
                        checker.fail(
                            f"section_condition_out[{model['name']}]",
                            f"{type(error).__name__}: {error}",
                        )
                        condition_ok = False
            if not condition_ok:
                continue
            try:
                section_features_e2e(checker, cli, model, work, skeleton)
            except Exception as error:  # noqa: BLE001
                checker.fail(f"section_features_e2e[{model['name']}]", f"{type(error).__name__}: {error}")
            if index == 0:
                try:
                    section_cfg_and_var_length(checker, cli, model, work, skeleton)
                except Exception as error:  # noqa: BLE001
                    checker.fail(f"section_cfg[{model['name']}]", f"{type(error).__name__}: {error}")
                try:
                    section_cli_errors(checker, cli, model, work, skeleton)
                except Exception as error:  # noqa: BLE001
                    checker.fail(f"section_cli_errors[{model['name']}]", f"{type(error).__name__}: {error}")
    elif models and cli is None:
        checker.fail(
            "cpp_pipeline_e2e",
            "motion GGUF models are present but no kmd-generate binary is available "
            "(build kmd-generate or set KMD_GENERATE)",
        )
    elif cli is not None:
        checker.skip("cpp_pipeline_e2e", "no motion GGUF model available (waiting on downloads)")

    if models and cli is not None:
        # M-24 guard: a model's core checks must all be present, not silently
        # disappear when an exception aborts a section early.
        present_names = {check["name"] for check in checker.checks}
        missing_checks: list[str] = []
        for model_entry in models:
            model_name = model_entry["name"]
            skeleton_key = model_entry["skeleton_guess"]
            required_for_model = list(REQUIRED_MODEL_CHECKS)
            export_check = SKELETON_EXPORT_CHECKS.get(skeleton_key)
            if export_check:
                required_for_model.append(export_check)
            for base_name in required_for_model:
                check_name = f"{base_name}[{model_name}]"
                if base_name == "features_legacy_decode":
                    check_name = f"features_legacy_decode[{model_name}]"
                if check_name not in present_names:
                    missing_checks.append(check_name)
        checker.ok(
            "required_checks_present",
            not missing_checks,
            "every discovered model produced the complete required Phase-2 check set (M-24)",
            f"missing={missing_checks[:8]}" + (" ..." if len(missing_checks) > 8 else ""),
        )

    status = checker.status()
    if status == "PASS" and skip_kind == "no_motion_models":
        status = "SKIPPED"
    result = {
        "format": FORMAT,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds(),
        "environment": pc.environment_manifest(),
        "binary": str(cli) if cli is not None else None,
        "binary_sha256": pc.sha256_file(cli) if cli is not None else None,
        "models": [entry["name"] for entry in models],
        "model_artifacts": [
            {
                "name": entry["name"],
                "path": str(entry["path"]),
                "sha256": pc.sha256_file(entry["path"]),
                "skeleton_guess": entry["skeleton_guess"],
            }
            for entry in models
        ],
        "status": status,
        "skip_kind": skip_kind,
        "reason": skip_reason,
        "summary": checker.summary(),
        "checks": checker.checks,
    }
    result["allow_skips"] = bool(args.allow_skips)
    pc.write_json(args.json_out, result)
    summary = result["summary"]
    print(
        f"[cpp] {result['status']}: {summary['passed']} passed, {summary['failed']} failed, "
        f"{summary['skipped']} skipped -> {args.json_out}",
        flush=True,
    )
    if result["status"] == "FAIL":
        return 1
    if summary["skipped"] and not args.allow_skips:
        if result.get("skip_kind") == "no_motion_models":
            print(
                "[cpp] SKIPPED: no motion GGUF models available; the external-weight section "
                "is reported as SKIPPED (use --require-models to make this an error)",
                file=sys.stderr,
            )
            return 0
        print(
            f"[cpp] {summary['skipped']} check(s) skipped; exiting non-zero "
            "(pass --allow-skips to accept partial coverage)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
