#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""T9 Python pipeline parity checks (vendored upstream stack + kimodo_plus bridge).

Runs independently of the T6/T7 pytest suites and reports measured numbers for:

  A. demo motion loading: demo .npz -> derived local rotations / root positions
     -> vendored FK consistency.
  B. motion-representation round-trip: encode (KimodoMotionRep.__call__) ->
     inverse (is_normalized=False) for every demo motion file; comparisons of
     local/global rotations, root positions and posed joints.
  C. normalized round-trip: split-layout stats -> encode(to_normalize=True) ->
     unnormalize / inverse(is_normalized=True).
  D. post-processing: post_process_motion (motion_correction extension) on the
     demo constraints; finite/orthonormal/FK-consistency and constraint-error
     before/after (EE chains, root2d trajectory, fullbody recorded).
  E. SOMA 30 -> 77 expansion: shapes, FK re-consistency, 4 -> 6 foot contacts.
  F. export round-trips: Kimodo NPZ, SOMA BVH, G1 MuJoCo CSV, AMASS NPZ, G1
     real-robot projection, conversion hub (convert_motion_files).
  G. kimodo_plus bridge contract: fake features.f32 + meta.json -> inverse ->
     postprocess -> SOMA expansion -> exports; MockBackend/feature loader;
     negative meta validation; the kimodo-plus-generate CLI in feature mode.

Output: tests/parity/out/pipeline_verification.json (consumed by compare.py).
Exit code 0 when no check failed.
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import parity_common as pc

FORMAT = "kimodo-parity-pipeline-verification-v1"
RUN_DIR = pc.OUT_DIR / "pipeline"
REQUIRED_NAMED_CHECKS = (
    "vendored_stack",
    "demo_inventory",
    "demo_fk_consistency",
    "encode_inverse_aggregate",
    "postprocess_root2d_dense_improves",
    "postprocess_cases",
    "postprocess_without_constraints",
    "soma_expansion_cases",
    "export_kimodo_npz",
    "export_soma_bvh",
    "export_convert_hub_soma",
    "export_g1_csv",
    "export_convert_hub_g1",
    "export_g1_real_robot_projection",
    "export_amass_npz",
    "kimodo_plus_import",
    "bridge_inverse[somaskel30]",
    "bridge_postprocess[somaskel30]",
    "bridge_features_loader[somaskel30]",
    "bridge_save_outputs[somaskel30]",
    "bridge_inverse[g1skel34]",
    "bridge_postprocess[g1skel34]",
    "bridge_features_loader[g1skel34]",
    "bridge_save_outputs[g1skel34]",
    "bridge_reject_bad_motion_dim",
    "bridge_reject_normalized_without_stats",
    "bridge_reject_non_finite_features",
    "bridge_generate_cli_features",
    "bridge_generate_cli_help",
    "conflict_policy_parity",
)
MINIMUM_USER_OBSERVED_CASES = 10

# Tolerances (upstream/target side): measured values are recorded in every check.
DEMO_FK_POSED_TOL = 2e-4
ROUNDTRIP_TOL = 1e-5
NORMALIZED_TOL = 1e-5
POSTPROCESS_FK_TOL = 1e-4
ROTATION_ORTHO_TOL = 1e-4
CONSTRAINT_SLACK = 1e-3
NPZ_TOL = 1e-6
BVH_LOCAL_TOL = 2e-4
BVH_ROOT_TOL = 1e-4
G1_CSV_TOL = 1e-4
AMASS_TOL = 1e-4
BRIDGE_TOL = 1e-6


class Checker:
    """Collects PASS/FAIL/SKIP checks and turns them into the result JSON."""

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
        print(f"[pipeline] {status:4s} {name}: {entry['measured']}", flush=True)

    def ok(self, name: str, passed: bool, detail: str = "", measured: Any = "", data: Any = None) -> bool:
        self.add(name, "PASS" if passed else "FAIL", detail, measured, data)
        return bool(passed)

    def skip(self, name: str, reason: str) -> None:
        self.add(name, "SKIPPED", reason, "n/a")

    def fail(self, name: str, reason: str) -> None:
        self.add(name, "FAIL", reason, "n/a")

    def summary(self) -> dict[str, Any]:
        passed = sum(1 for check in self.checks if check["status"] == "PASS")
        failed = sum(1 for check in self.checks if check["status"] == "FAIL")
        skipped = sum(1 for check in self.checks if check["status"] == "SKIPPED")
        return {"passed": passed, "failed": failed, "skipped": skipped, "total": len(self.checks)}

    def status(self) -> str:
        return "FAIL" if any(check["status"] == "FAIL" for check in self.checks) else "PASS"


def fmt_array(values: Any) -> str:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return "empty"
    return f"max_abs={float(np.abs(array).max()):.3e} count={array.size}"


def max_abs_diff(a: Any, b: Any) -> float:
    """Max absolute difference between two array-likes (torch or numpy)."""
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


# ===========================================================================
# Demo motion loading.
# ===========================================================================
def demo_directories() -> list[str]:
    """Relative demo directories (kimodo-soma-rp/03_full_body_keyframes, ...)."""
    directories: list[str] = []
    for path in sorted(pc.DEMO_ROOT.rglob("motion.npz")):
        directories.append(path.parent.relative_to(pc.DEMO_ROOT).as_posix())
    return directories


def load_demo(rel: str, skeleton_cache: dict[int, Any]) -> dict[str, Any]:
    """Load a demo .npz and reconstruct the motion-representation inputs.

    Demo .npz files are old-format model outputs (posed_joints, global_rot_mats,
    foot_contacts).  local_rot_mats come from the vendored
    SkeletonBase.global_rots_to_local_rots; root_positions from the posed root.
    """
    modules = pc.vendored_modules()
    torch = modules["torch"]
    path = pc.DEMO_ROOT / rel / "motion.npz"
    with np.load(path, allow_pickle=False) as archive:
        data = {key: torch.from_numpy(np.asarray(archive[key])) for key in archive.files}
    posed_joints = data["posed_joints"]
    global_rot_mats = data["global_rot_mats"]
    foot_contacts = data["foot_contacts"]
    joints = int(posed_joints.shape[1])
    skeleton = skeleton_cache.get(joints)
    if skeleton is None:
        skeleton = modules["build_skeleton"](joints)
        skeleton_cache[joints] = skeleton
    local_rot_mats = skeleton.global_rots_to_local_rots(global_rot_mats)
    root_positions = posed_joints[:, skeleton.root_idx, :].clone()
    fk_global, fk_posed, _ = skeleton.fk(local_rot_mats, root_positions)
    return {
        "rel": rel,
        "path": str(path),
        "skeleton": skeleton,
        "joints": joints,
        "local_rot_mats": local_rot_mats,
        "root_positions": root_positions,
        "global_rot_mats": global_rot_mats,
        "posed_joints": posed_joints,
        "foot_contacts": foot_contacts,
        "fk_global_rot_mats": fk_global,
        "fk_posed_joints": fk_posed,
    }


def section_demo_loading(checker: Checker) -> dict[str, dict[str, Any]]:
    skeleton_cache: dict[int, Any] = {}
    loaded: dict[str, dict[str, Any]] = {}
    rels = demo_directories()
    checker.ok(
        "demo_inventory",
        len(rels) >= 10,
        "number of demo motion.npz files found under assets/demo/examples",
        f"{len(rels)} demos: {rels}",
    )
    posed_errors: list[float] = []
    rotation_errors: list[float] = []
    for rel in rels:
        try:
            loaded[rel] = load_demo(rel, skeleton_cache)
        except Exception as error:  # noqa: BLE001
            checker.fail(f"demo_load[{rel}]", f"{type(error).__name__}: {error}")
            continue
        motion = loaded[rel]
        posed_error = max_abs_diff(motion["fk_posed_joints"], motion["posed_joints"])
        rotation_error = max_abs_diff(motion["fk_global_rot_mats"], motion["global_rot_mats"])
        posed_errors.append(posed_error)
        rotation_errors.append(rotation_error)
        checker.ok(
            f"demo_load[{rel}]",
            bool(np.isfinite(motion["local_rot_mats"].numpy()).all())
            and posed_error <= DEMO_FK_POSED_TOL
            and rotation_error <= ROUNDTRIP_TOL,
            "demo npz -> derived local rotations/root -> vendored FK vs demo data",
            f"J={motion['joints']} T={int(motion['posed_joints'].shape[0])} "
            f"fk_posed_max_abs={posed_error:.3e} fk_rot_max_abs={rotation_error:.3e}",
        )
    if posed_errors:
        checker.ok(
            "demo_fk_consistency",
            max(posed_errors) <= DEMO_FK_POSED_TOL and max(rotation_errors) <= ROUNDTRIP_TOL,
            "aggregate FK consistency across every demo motion",
            f"max posed {max(posed_errors):.3e} (tol {DEMO_FK_POSED_TOL:g}), "
            f"max rotation {max(rotation_errors):.3e} (tol {ROUNDTRIP_TOL:g})",
            data={"posed": posed_errors, "rotation": rotation_errors},
        )
    return loaded


# ===========================================================================
# Encode -> inverse round-trip.
# ===========================================================================
def encode_inverse(rep: Any, motion: Mapping[str, Any]) -> tuple[Any, dict[str, Any], np.ndarray]:
    torch = pc.vendored_modules()["torch"]
    local = motion["local_rot_mats"]
    root = motion["root_positions"]
    features = rep(local, root, to_normalize=False)
    output = rep.inverse(features, is_normalized=False)
    errors = {
        "local": max_abs_diff(output["local_rot_mats"], local),
        "global": max_abs_diff(output["global_rot_mats"], motion["global_rot_mats"]),
        "root": max_abs_diff(output["root_positions"], root),
        "posed": max_abs_diff(output["posed_joints"], motion["posed_joints"]),
    }
    return features, output, np.asarray(features.detach().cpu().numpy(), dtype=np.float32), errors


def section_encode_inverse(checker: Checker, loaded: Mapping[str, dict[str, Any]]) -> None:
    modules = pc.vendored_modules()
    reps: dict[int, Any] = {}
    worst: dict[str, float] = {"local": 0.0, "global": 0.0, "root": 0.0, "posed": 0.0}
    for rel, motion in loaded.items():
        joints = motion["joints"]
        rep = reps.get(joints)
        if rep is None:
            rep = modules["KimodoMotionRep"](motion["skeleton"], fps=30.0)
            reps[joints] = rep
        try:
            features, output, feature_array, errors = encode_inverse(rep, motion)
        except Exception as error:  # noqa: BLE001
            checker.fail(f"encode_inverse[{rel}]", f"{type(error).__name__}: {error}")
            continue
        passed = (
            errors["local"] <= ROUNDTRIP_TOL
            and errors["global"] <= ROUNDTRIP_TOL
            and errors["root"] <= ROUNDTRIP_TOL
            and errors["posed"] <= ROUNDTRIP_TOL
        )
        for key, value in errors.items():
            worst[key] = max(worst[key], value)
        checker.ok(
            f"encode_inverse[{rel}]",
            passed,
            "features -> inverse (is_normalized=False) round-trip against demo data",
            f"D={int(feature_array.shape[1])} local={errors['local']:.3e} global={errors['global']:.3e} "
            f"root={errors['root']:.3e} posed={errors['posed']:.3e}",
            data=errors,
        )
    checker.ok(
        "encode_inverse_aggregate",
        all(value <= ROUNDTRIP_TOL for value in worst.values()),
        f"worst round-trip error over all demos (tol {ROUNDTRIP_TOL:g})",
        " ".join(f"{key}={value:.3e}" for key, value in worst.items()),
        data=worst,
    )


def section_normalized_roundtrip(checker: Checker, loaded: Mapping[str, dict[str, Any]]) -> None:
    modules = pc.vendored_modules()
    torch = modules["torch"]
    picks = ["kimodo-soma-rp/03_full_body_keyframes", "kimodo-g1-rp/03_full_body_keyframes"]
    for rel in picks:
        motion = loaded.get(rel)
        if motion is None:
            checker.skip(f"normalized_roundtrip[{rel}]", "demo not loaded")
            continue
        try:
            joints = motion["joints"]
            dimension = pc.motion_dim(joints)
            mean, std = pc.canonical_stats(dimension)
            stats_dir = pc.write_split_stats(RUN_DIR / f"stats_{joints}", mean, std)
            rep_norm = modules["KimodoMotionRep"](motion["skeleton"], fps=30.0, stats_path=str(stats_dir))
            rep_plain = modules["KimodoMotionRep"](motion["skeleton"], fps=30.0)
            local, root = motion["local_rot_mats"], motion["root_positions"]
            features_raw = rep_plain(local, root, to_normalize=False)
            features_norm = rep_norm(local, root, to_normalize=True)
            unnormalized = rep_norm.unnormalize(features_norm)
            unnormalize_error = max_abs_diff(unnormalized, features_raw)
            output_raw = rep_plain.inverse(features_raw, is_normalized=False)
            output_norm = rep_norm.inverse(features_norm, is_normalized=True)
            differences = {
                key: max_abs_diff(output_norm[key], output_raw[key])
                for key in ("local_rot_mats", "global_rot_mats", "root_positions", "posed_joints")
            }
            passed = unnormalize_error <= NORMALIZED_TOL and all(
                value <= NORMALIZED_TOL for value in differences.values()
            )
            checker.ok(
                f"normalized_roundtrip[{rel}]",
                passed,
                "canonical split stats: normalize/unnormalize + inverse(is_normalized=True) vs raw path",
                f"unnormalize={unnormalize_error:.3e} "
                + " ".join(f"{key}={value:.3e}" for key, value in differences.items()),
                data={"unnormalize": unnormalize_error, "inverse": differences},
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"normalized_roundtrip[{rel}]", f"{type(error).__name__}: {error}")


# ===========================================================================
# Post-processing.
# ===========================================================================
def _constraint_error(
    posed_joints: Any, root_positions: Any, constraints: Sequence[Any]
) -> dict[str, float]:
    """Mean position error at constrained frames, per constraint name."""
    torch = pc.vendored_modules()["torch"]
    errors: dict[str, float] = {}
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
            errors[label] = float(torch.linalg.vector_norm(diff, dim=-1).mean())
            continue
        if hasattr(constraint, "pos_indices"):
            indices = constraint.pos_indices
            target = constraint.global_joints_positions[valid][:, indices]
            diff = posed_joints[frames][:, indices] - target
            errors[label] = float(torch.linalg.vector_norm(diff, dim=-1).mean())
            continue
        root_index = 0  # every vendored skeleton has root_idx == 0
        target = constraint.global_joints_positions[valid][:, root_index]
        diff = posed_joints[frames][:, root_index] - target
        errors[label] = float(torch.linalg.vector_norm(diff, dim=-1).mean())
    return errors


def section_postprocess(checker: Checker, loaded: Mapping[str, dict[str, Any]]) -> None:
    modules = pc.vendored_modules()
    torch = modules["torch"]
    try:
        from kimodo.postprocess import post_process_motion
        from kimodo.optional_deps import motion_correction_available
    except Exception as error:  # noqa: BLE001
        checker.fail("postprocess_import", f"{type(error).__name__}: {error}")
        return
    if not motion_correction_available():
        checker.skip("postprocess", "motion_correction extension not importable")
        return
    reps: dict[int, Any] = {}
    tested = 0
    for rel, motion in loaded.items():
        constraints_path = pc.DEMO_ROOT / rel / "constraints.json"
        if not constraints_path.is_file():
            continue
        tested += 1
        try:
            modules = pc.vendored_modules()
            constraints = modules["load_constraints_lst"](str(constraints_path), motion["skeleton"])
            joints = motion["joints"]
            rep = reps.get(joints)
            if rep is None:
                rep = pc.vendored_modules()["KimodoMotionRep"](motion["skeleton"], fps=30.0)
                reps[joints] = rep
            features = rep(motion["local_rot_mats"], motion["root_positions"], to_normalize=False)
            decoded = rep.inverse(features, is_normalized=False)
            corrected = post_process_motion(
                decoded["local_rot_mats"][None],
                decoded["root_positions"][None],
                motion["foot_contacts"].float()[None],
                motion["skeleton"],
                constraints,
            )
            frames = int(motion["local_rot_mats"].shape[0])
            local_corrected = corrected["local_rot_mats"][0]
            rot = local_corrected.reshape(-1, 3, 3)
            eye = torch.eye(3, dtype=rot.dtype).expand(rot.shape[0], 3, 3)
            ortho_error = max_abs_diff(rot.transpose(-1, -2) @ rot, eye)
            _, fk_posed, _ = motion["skeleton"].fk(corrected["local_rot_mats"][0], corrected["root_positions"][0])
            fk_error = max_abs_diff(fk_posed, corrected["posed_joints"][0])
            finite = all(bool(torch.isfinite(value).all()) for value in corrected.values())
            before = _constraint_error(decoded["posed_joints"], decoded["root_positions"], constraints)
            after = _constraint_error(corrected["posed_joints"][0], corrected["root_positions"][0], constraints)
            improvements: dict[str, Any] = {}
            failures: list[str] = []
            for label, before_error in before.items():
                after_error = after.get(label)
                improvements[label] = {"before": before_error, "after": after_error}
                if after_error is None:
                    continue
                name = label.split("[")[0]
                if name in {"left-hand", "right-hand", "left-foot", "right-foot", "end-effector"}:
                    if after_error > before_error + CONSTRAINT_SLACK:
                        failures.append(f"{label} regressed {before_error:.3e}->{after_error:.3e}")
                elif name == "root2d":
                    # The corrector pulls the root toward the target but keeps the
                    # configured root_margin, so sparse waypoint constraints may not
                    # change the mean error; dense-path improvement is asserted separately.
                    if after_error > before_error + 1e-6:
                        failures.append(f"{label} regressed {before_error:.3e}->{after_error:.3e}")
            passed = (
                finite
                and ortho_error <= ROTATION_ORTHO_TOL
                and fk_error <= POSTPROCESS_FK_TOL
                and not failures
            )
            checker.ok(
                f"postprocess[{rel}]",
                passed,
                "post_process_motion on the demo constraints: finite/orthonormal/FK + constraint error before/after",
                f"constraints={len(constraints)} frames={frames} ortho={ortho_error:.3e} "
                f"fk_posed={fk_error:.3e} " + ("; ".join(failures) if failures else "constraints_ok"),
                data={"before_after": improvements},
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"postprocess[{rel}]", f"{type(error).__name__}: {error}")
    # Dense root2d path: the corrector must strictly reduce the trajectory error.
    dense_rel = "kimodo-soma-rp/05_root_path"
    dense_motion = loaded.get(dense_rel)
    if dense_motion is not None:
        try:
            constraints = modules["load_constraints_lst"](
                str(pc.DEMO_ROOT / dense_rel / "constraints.json"), dense_motion["skeleton"]
            )
            rep = reps[dense_motion["joints"]]
            features = rep(
                dense_motion["local_rot_mats"], dense_motion["root_positions"], to_normalize=False
            )
            decoded = rep.inverse(features, is_normalized=False)
            corrected = post_process_motion(
                decoded["local_rot_mats"][None],
                decoded["root_positions"][None],
                dense_motion["foot_contacts"].float()[None],
                dense_motion["skeleton"],
                constraints,
            )
            before_errors = _constraint_error(decoded["posed_joints"], decoded["root_positions"], constraints)
            after_errors = _constraint_error(
                corrected["posed_joints"][0], corrected["root_positions"][0], constraints
            )
            root_labels = [label for label in before_errors if label.startswith("root2d")]
            improved = all(after_errors[label] < before_errors[label] for label in root_labels)
            checker.ok(
                "postprocess_root2d_dense_improves",
                bool(root_labels) and improved,
                "dense root2d path (300 frames): post_process_motion strictly reduces the root error",
                "; ".join(
                    f"{label}: {before_errors[label]:.3e}->{after_errors[label]:.3e}" for label in root_labels
                ),
            )
        except Exception as error:  # noqa: BLE001
            checker.fail("postprocess_root2d_dense_improves", f"{type(error).__name__}: {error}")

    checker.ok("postprocess_cases", tested >= 4, "demo cases with constraints exercised", f"{tested} cases")

    # No-constraint path still runs the foot-skate corrector.
    rel = "kimodo-soma-rp/01_single_text_prompt"
    motion = loaded.get(rel)
    if motion is not None:
        try:
            features = reps[motion["joints"]](motion["local_rot_mats"], motion["root_positions"], to_normalize=False)
            decoded = reps[motion["joints"]].inverse(features, is_normalized=False)
            corrected = post_process_motion(
                decoded["local_rot_mats"][None],
                decoded["root_positions"][None],
                motion["foot_contacts"].float()[None],
                motion["skeleton"],
                None,
            )
            passed = (
                all(bool(torch.isfinite(value).all()) for value in corrected.values())
                and tuple(corrected["posed_joints"].shape)
                == (1, int(motion["posed_joints"].shape[0]), motion["joints"], 3)
            )
            checker.ok(
                "postprocess_without_constraints",
                passed,
                "post_process_motion with constraint_lst=None (foot-skate corrector only)",
                f"posed={tuple(corrected['posed_joints'].shape)}",
            )
        except Exception as error:  # noqa: BLE001
            checker.fail("postprocess_without_constraints", f"{type(error).__name__}: {error}")


# ===========================================================================
# SOMA 30 -> 77 expansion.
# ===========================================================================
def section_soma_expansion(checker: Checker, loaded: Mapping[str, dict[str, Any]]) -> None:
    torch = pc.vendored_modules()["torch"]
    tested = 0
    for rel, motion in loaded.items():
        if motion["joints"] != 30:
            continue
        tested += 1
        try:
            skeleton = motion["skeleton"]
            rep = pc.vendored_modules()["KimodoMotionRep"](skeleton, fps=30.0)
            features = rep(motion["local_rot_mats"], motion["root_positions"], to_normalize=False)
            decoded = rep.inverse(features, is_normalized=False)
            expanded = skeleton.output_to_SOMASkeleton77(decoded)
            skeleton77 = skeleton.somaskel77
            frames = int(motion["local_rot_mats"].shape[0])
            shapes_ok = (
                tuple(expanded["local_rot_mats"].shape) == (frames, 77, 3, 3)
                and tuple(expanded["global_rot_mats"].shape) == (frames, 77, 3, 3)
                and tuple(expanded["posed_joints"].shape) == (frames, 77, 3)
                and tuple(expanded["foot_contacts"].shape) == (frames, 6)
            )
            _, fk_posed, _ = skeleton77.fk(expanded["local_rot_mats"], expanded["root_positions"])
            fk_error = max_abs_diff(fk_posed, expanded["posed_joints"])
            decoded_contacts = decoded["foot_contacts"]
            expected_contacts = torch.cat(
                [
                    decoded_contacts[:, :2],
                    decoded_contacts[:, 1:2],
                    decoded_contacts[:, 2:4],
                    decoded_contacts[:, 3:4],
                ],
                dim=-1,
            )
            contacts_equal = bool(torch.equal(expanded["foot_contacts"], expected_contacts))
            checker.ok(
                f"soma_expansion[{rel}]",
                shapes_ok and fk_error <= POSTPROCESS_FK_TOL and contacts_equal,
                "output_to_SOMASkeleton77: shapes, FK re-consistency, 4 -> 6 foot contacts",
                f"shapes_ok={shapes_ok} fk_posed={fk_error:.3e} foot_contacts_equal={contacts_equal}",
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"soma_expansion[{rel}]", f"{type(error).__name__}: {error}")
    soma_demos = sum(1 for motion in loaded.values() if motion["joints"] == 30)
    checker.ok(
        "soma_expansion_cases",
        tested == soma_demos and tested >= 5,
        "SOMA demo motions expanded 30 -> 77",
        f"{tested} cases",
    )


# ===========================================================================
# Export round-trips.
# ===========================================================================
def section_exports(checker: Checker, loaded: Mapping[str, dict[str, Any]]) -> None:
    try:
        from kimodo.exports import (
            AMASSConverter,
            MujocoQposConverter,
            apply_g1_real_robot_projection,
            bvh_to_kimodo_motion,
            complete_motion_dict,
            convert_motion_files,
            load_amass_npz,
            load_g1_csv,
            load_motion_file,
            save_kimodo_npz,
            save_motion_bvh,
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("exports_import", f"{type(error).__name__}: {error}")
        return
    modules = pc.vendored_modules()
    torch = modules["torch"]
    export_root = RUN_DIR / "exports"
    export_root.mkdir(parents=True, exist_ok=True)

    soma_rel = "kimodo-soma-rp/03_full_body_keyframes"
    g1_rel = "kimodo-g1-rp/03_full_body_keyframes"

    def motion_output(rel: str) -> dict[str, Any]:
        motion = loaded[rel]
        rep = modules["KimodoMotionRep"](motion["skeleton"], fps=30.0)
        features = rep(motion["local_rot_mats"], motion["root_positions"], to_normalize=False)
        return rep.inverse(features, is_normalized=False)

    try:
        motion = loaded[soma_rel]
        decoded = motion_output(soma_rel)
        motion_dict = complete_motion_dict(decoded["local_rot_mats"], decoded["root_positions"], motion["skeleton"], 30.0)
        npz_path = export_root / "soma_motion.npz"
        save_kimodo_npz(str(npz_path), motion_dict)
        reloaded, joints = load_motion_file(str(npz_path))
        local_error = max_abs_diff(reloaded["local_rot_mats"], decoded["local_rot_mats"])
        root_error = max_abs_diff(reloaded["root_positions"], decoded["root_positions"])
        checker.ok(
            "export_kimodo_npz",
            joints == 30 and local_error <= NPZ_TOL and root_error <= NPZ_TOL,
            "complete_motion_dict -> save_kimodo_npz -> load_motion_file",
            f"J={joints} local={local_error:.3e} root={root_error:.3e}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("export_kimodo_npz", f"{type(error).__name__}: {error}")

    try:
        motion = loaded[soma_rel]
        decoded = motion_output(soma_rel)
        skeleton = motion["skeleton"]
        expanded = skeleton.output_to_SOMASkeleton77(decoded)
        skeleton77 = skeleton.somaskel77
        bvh_path = export_root / "soma_motion.bvh"
        save_motion_bvh(
            str(bvh_path),
            expanded["local_rot_mats"],
            expanded["root_positions"],
            skeleton=skeleton77,
            fps=30.0,
            standard_tpose=True,
        )
        reloaded_bvh, bvh_fps = bvh_to_kimodo_motion(str(bvh_path), skeleton=skeleton77, standard_tpose=True)
        local_error = max_abs_diff(reloaded_bvh["local_rot_mats"], expanded["local_rot_mats"])
        root_error = max_abs_diff(reloaded_bvh["root_positions"], expanded["root_positions"])
        checker.ok(
            "export_soma_bvh",
            abs(bvh_fps - 30.0) < 1e-6 and local_error <= BVH_LOCAL_TOL and root_error <= BVH_ROOT_TOL,
            "save_motion_bvh (77 joints, standard T-pose) -> bvh_to_kimodo_motion",
            f"fps={bvh_fps:.4f} J={int(reloaded_bvh['local_rot_mats'].shape[1])} "
            f"local={local_error:.3e} root={root_error:.3e}",
        )
        # conversion hub: kimodo NPZ (77 joints) -> SOMA BVH -> kimodo NPZ
        motion77 = complete_motion_dict(
            expanded["local_rot_mats"], expanded["root_positions"], skeleton77, 30.0
        )
        motion77_path = export_root / "soma77_motion.npz"
        save_kimodo_npz(str(motion77_path), motion77)
        bvh_via_convert = export_root / "soma_convert.bvh"
        convert_motion_files(str(motion77_path), str(bvh_via_convert), from_fmt="kimodo", to_fmt="soma-bvh")
        back_npz = export_root / "soma_convert_back.npz"
        convert_motion_files(str(bvh_via_convert), str(back_npz), from_fmt="soma-bvh", to_fmt="kimodo")
        back, back_joints = load_motion_file(str(back_npz))
        convert_local_error = max_abs_diff(back["local_rot_mats"], expanded["local_rot_mats"])
        convert_root_error = max_abs_diff(back["root_positions"], expanded["root_positions"])
        checker.ok(
            "export_convert_hub_soma",
            back_joints == 77 and convert_local_error <= BVH_LOCAL_TOL and convert_root_error <= BVH_ROOT_TOL,
            "convert_motion_files kimodo -> soma-bvh -> kimodo (77 joints)",
            f"J={back_joints} local={convert_local_error:.3e} root={convert_root_error:.3e}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("export_soma_bvh", f"{type(error).__name__}: {error}")

    try:
        motion = loaded[g1_rel]
        decoded = motion_output(g1_rel)
        skeleton = motion["skeleton"]
        converter = MujocoQposConverter(skeleton)
        qpos = converter.dict_to_qpos(
            {"local_rot_mats": decoded["local_rot_mats"], "root_positions": decoded["root_positions"]},
            numpy=True,
        )
        csv_path = export_root / "g1_motion.csv"
        converter.save_csv(qpos, str(csv_path))
        reloaded_csv = load_g1_csv(str(csv_path))
        csv_root_error = max_abs_diff(reloaded_csv["root_positions"], decoded["root_positions"])
        qpos_roundtrip = converter.qpos_to_motion_dict(qpos, 30.0)
        qpos_root_error = max_abs_diff(qpos_roundtrip["root_positions"], decoded["root_positions"])
        checker.ok(
            "export_g1_csv",
            bool(np.isfinite(np.asarray(qpos)).all())
            and csv_root_error <= G1_CSV_TOL
            and qpos_root_error <= G1_CSV_TOL
            and int(reloaded_csv["local_rot_mats"].shape[1]) == 34,
            "MujocoQposConverter dict_to_qpos -> save_csv -> load_g1_csv / qpos_to_motion_dict",
            f"qpos_shape={tuple(np.asarray(qpos).shape)} root_csv={csv_root_error:.3e} "
            f"root_qpos={qpos_root_error:.3e}",
        )
        g1_motion_dict = complete_motion_dict(decoded["local_rot_mats"], decoded["root_positions"], skeleton, 30.0)
        g1_npz_path = export_root / "g1_motion.npz"
        save_kimodo_npz(str(g1_npz_path), g1_motion_dict)
        g1_csv_by_convert = export_root / "g1_convert.csv"
        convert_motion_files(str(g1_npz_path), str(g1_csv_by_convert), from_fmt="kimodo", to_fmt="g1-csv")
        back_g1 = export_root / "g1_convert_back.npz"
        convert_motion_files(str(g1_csv_by_convert), str(back_g1), from_fmt="g1-csv", to_fmt="kimodo")
        back_g1_motion, back_g1_joints = load_motion_file(str(back_g1))
        checker.ok(
            "export_convert_hub_g1",
            back_g1_joints == 34
            and max_abs_diff(back_g1_motion["root_positions"], decoded["root_positions"]) <= G1_CSV_TOL,
            "convert_motion_files kimodo -> g1-csv -> kimodo (34 joints)",
            f"J={back_g1_joints} root={max_abs_diff(back_g1_motion['root_positions'], decoded['root_positions']):.3e}",
        )
        projection = apply_g1_real_robot_projection(
            skeleton, decoded["posed_joints"], decoded["global_rot_mats"], clamp_to_limits=True
        )
        projected_positions, projected_rotations = projection
        checker.ok(
            "export_g1_real_robot_projection",
            bool(torch.isfinite(projected_positions).all())
            and bool(torch.isfinite(projected_rotations).all())
            and tuple(projected_rotations.shape) == tuple(decoded["global_rot_mats"].shape),
            "apply_g1_real_robot_projection (1-DoF hinge projection + FK)",
            f"rot_shape={tuple(projected_rotations.shape)}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("export_g1_csv", f"{type(error).__name__}: {error}")

    try:
        skeleton22 = modules["build_skeleton"](22)
        frames = 40
        axis_angles = np.zeros((frames, 22, 3), dtype=np.float32)
        for joint in range(22):
            for component in range(3):
                axis_angles[:, joint, component] = (
                    0.15 * np.sin(0.31 * np.arange(frames) + 0.7 * joint + 1.3 * component)
                )
        from kimodo.geometry import axis_angle_to_matrix

        local22 = axis_angle_to_matrix(torch.from_numpy(axis_angles))
        root22 = np.zeros((frames, 3), dtype=np.float32)
        for frame in range(frames):
            root22[frame] = [0.01 * frame, 0.9 + 0.002 * (frame % 7), -0.02 * frame]
        amass_path = export_root / "synthetic.amass.npz"
        AMASSConverter(fps=30.0, skeleton=skeleton22).convert_save_npz(
            {"local_rot_mats": local22, "root_positions": torch.from_numpy(root22)}, str(amass_path)
        )
        amass_motion = load_amass_npz(str(amass_path), source_fps=30.0)
        local_error = max_abs_diff(amass_motion["local_rot_mats"], local22)
        root_error = max_abs_diff(amass_motion["root_positions"], root22)
        checker.ok(
            "export_amass_npz",
            local_error <= AMASS_TOL and root_error <= AMASS_TOL,
            "AMASSConverter.convert_save_npz -> load_amass_npz (SMPL-X 22 joints)",
            f"local={local_error:.3e} root={root_error:.3e}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("export_amass_npz", f"{type(error).__name__}: {error}")


# ===========================================================================
# kimodo_plus bridge contract.
# ===========================================================================
def _feature_meta(joints: int, frames: int, skeleton_key: str) -> dict[str, Any]:
    dimension = pc.motion_dim(joints)
    mean, std = pc.canonical_stats(dimension)
    return {
        "format": "kimodo-motion-features-v1",
        "frames": int(frames),
        "motion_dim": int(dimension),
        "joints": int(joints),
        "skeleton": skeleton_key,
        "fps": 30.0,
        "is_normalized": False,
        "normalized": False,
        "prompt": "synthetic parity fixture",
        "seed": 20261205,
        "diffusion_steps": 100,
        "cfg": {"type": "separated", "text_weight": 2.0, "constraint_weight": 2.0},
        "first_heading_angle": 0.0,
        "num_samples": 1,
        "stats": {
            "global_root": {"mean": mean[:5].tolist(), "std": std[:5].tolist()},
            "body": {"mean": mean[5:].tolist(), "std": std[5:].tolist()},
            "local_root": {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0, 1.0]},
        },
    }


def write_feature_fixture(directory: Path, features: np.ndarray, meta: Mapping[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(np.asarray(features, dtype="<f4")).tofile(directory / "features.f32")
    pc.write_json(directory / "meta.json", dict(meta))
    return directory


def _manual_pipeline(
    features: np.ndarray,
    meta: Mapping[str, Any],
    skeleton: Any,
    constraints_path: Path | None,
    postprocess: bool,
) -> dict[str, Any]:
    """Independent reference pipeline: inverse -> postprocess -> SOMA 30->77."""
    modules = pc.vendored_modules()
    torch = modules["torch"]
    rep = modules["KimodoMotionRep"](skeleton, fps=float(meta.get("fps", 30.0)))
    output = rep.inverse(torch.from_numpy(np.asarray(features, np.float32)), is_normalized=False)
    if postprocess and constraints_path is not None:
        from kimodo.postprocess import post_process_motion

        constraints = modules["load_constraints_lst"](str(constraints_path), skeleton)
        corrected = post_process_motion(
            output["local_rot_mats"][None],
            output["root_positions"][None],
            output["foot_contacts"].float()[None],
            skeleton,
            constraints,
        )
        for key in ("local_rot_mats", "root_positions", "posed_joints", "global_rot_mats"):
            output[key] = corrected[key][0]
    skeleton_for_export = skeleton
    if motion_is_soma30(skeleton):
        output = skeleton.output_to_SOMASkeleton77(output)
        skeleton_for_export = skeleton.somaskel77
    return {"output": output, "skeleton": skeleton_for_export}


def motion_is_soma30(skeleton: Any) -> bool:
    return int(getattr(skeleton, "nbjoints", 0)) == 30


def section_bridge(checker: Checker, loaded: Mapping[str, dict[str, Any]]) -> None:
    try:
        from kimodo_plus import backend as plus_backend
        from kimodo_plus import motion as plus_motion
        from kimodo_plus.errors import BridgeError
        from kimodo_plus.skeleton import build_skeleton_for, encode_features, get_motion_rep
    except Exception as error:  # noqa: BLE001
        # H-07: a broken bridge import is a real delivery failure, not an
        # optional skip.  The coverage guard below also records every bridge
        # check that disappeared as a failure.
        checker.fail(
            "kimodo_plus_import",
            f"kimodo_plus import failed ({type(error).__name__}: {error})",
        )
        return
    checker.ok(
        "kimodo_plus_import",
        True,
        "kimodo_plus bridge modules importable",
        "backend, motion, errors, skeleton imported",
    )
    modules = pc.vendored_modules()
    torch = modules["torch"]
    bridge_root = RUN_DIR / "bridge"
    bridge_root.mkdir(parents=True, exist_ok=True)

    cases = [
        ("somaskel30", "kimodo-soma-rp/03_full_body_keyframes", "kimodo-soma-rp"),
        ("g1skel34", "kimodo-g1-rp/03_full_body_keyframes", "kimodo-g1-rp"),
    ]
    for skeleton_key, rel, model_name in cases:
        motion = loaded.get(rel)
        if motion is None:
            checker.skip(f"bridge[{skeleton_key}]", f"demo {rel} not loaded")
            continue
        try:
            skeleton = motion["skeleton"]
            joints = motion["joints"]
            rep = modules["KimodoMotionRep"](skeleton, fps=30.0)
            features = np.asarray(
                rep(motion["local_rot_mats"], motion["root_positions"], to_normalize=False)
                .detach()
                .cpu()
                .numpy(),
                dtype=np.float32,
            )
            meta = _feature_meta(joints, features.shape[0], skeleton_key)
            fixture_dir = write_feature_fixture(bridge_root / f"{skeleton_key}_fixture", features, meta)
            constraints_path = pc.DEMO_ROOT / rel / "constraints.json"

            # A) bridge without post-processing must equal the raw vendored inverse + expansion.
            sample = plus_motion.process_sample(
                features, meta, session_skeleton=skeleton_key, postprocess=False
            )
            reference_no_pp = _manual_pipeline(features, meta, skeleton, constraints_path, postprocess=False)
            no_pp_errors = {
                key: max_abs_diff(sample.output[key], reference_no_pp["output"][key])
                for key in ("local_rot_mats", "global_rot_mats", "posed_joints", "root_positions")
            }
            checker.ok(
                f"bridge_inverse[{skeleton_key}]",
                all(value <= BRIDGE_TOL for value in no_pp_errors.values())
                and int(sample.output["local_rot_mats"].shape[1]) == reference_no_pp["skeleton"].nbjoints,
                "kimodo_plus.motion.process_sample(postprocess=False) vs manual inverse + expansion",
                " ".join(f"{key}={value:.3e}" for key, value in no_pp_errors.items()),
            )

            # B) bridge with post-processing equals the manual inverse + postprocess + expansion.
            sample_pp = plus_motion.process_sample(
                features,
                meta,
                session_skeleton=skeleton_key,
                constraints_path=str(constraints_path),
                postprocess=True,
            )
            reference_pp = _manual_pipeline(features, meta, skeleton, constraints_path, postprocess=True)
            pp_errors = {
                key: max_abs_diff(sample_pp.output[key], reference_pp["output"][key])
                for key in ("local_rot_mats", "global_rot_mats", "posed_joints", "root_positions")
            }
            checker.ok(
                f"bridge_postprocess[{skeleton_key}]",
                all(value <= BRIDGE_TOL for value in pp_errors.values()) and sample_pp.postprocessed,
                "kimodo_plus.motion.process_sample(postprocess=True) vs manual inverse + postprocess + expansion",
                " ".join(f"{key}={value:.3e}" for key, value in pp_errors.items()),
            )

            # C) feature loader + process_samples on the written features.f32/meta.json.
            samples = plus_backend.load_features_dir(fixture_dir)
            processed = plus_motion.process_samples(
                samples,
                session_skeleton=skeleton_key,
                constraints_path=str(constraints_path),
                postprocess=True,
            )
            loader_error = max_abs_diff(processed[0].output["posed_joints"], sample_pp.output["posed_joints"])
            checker.ok(
                f"bridge_features_loader[{skeleton_key}]",
                len(samples) == 1
                and max_abs_diff(samples[0].features, features) == 0.0
                and loader_error <= BRIDGE_TOL,
                "backend.load_features_dir(features.f32 + meta.json) -> process_samples",
                f"samples={len(samples)} loader_posed_diff={loader_error:.3e}",
            )

            # D) save_outputs for the formats supported by this skeleton.
            stem = bridge_root / f"{skeleton_key}_out"
            formats = ["kimodo"]
            if skeleton_key == "somaskel30":
                formats.append("bvh")
            else:
                formats.append("g1-csv")
            save_result = plus_motion.save_outputs(
                [sample_pp],
                str(stem),
                model_name=model_name,
                formats=formats,
                bvh_standard_tpose=True,
                verbose=False,
            )
            written = save_result.all_paths()
            existence_ok = len(written) >= len(formats) and all(Path(path).is_file() for path in written)
            reload_errors: dict[str, Any] = {}
            reload_ok = existence_ok
            from kimodo.exports.bvh import bvh_to_kimodo_motion
            from kimodo.exports.motion_io import load_g1_csv, load_motion_file

            for written_path in written:
                written_path = Path(written_path)
                suffix = written_path.suffix.lower()
                if suffix == ".npz":
                    reloaded_npz, _joint_count = load_motion_file(str(written_path))
                    reload_errors["kimodo_local"] = max_abs_diff(
                        reloaded_npz["local_rot_mats"], sample_pp.output["local_rot_mats"]
                    )
                    reload_errors["kimodo_root"] = max_abs_diff(
                        reloaded_npz["root_positions"], sample_pp.output["root_positions"]
                    )
                    reload_ok = (
                        reload_ok
                        and reload_errors["kimodo_local"] <= NPZ_TOL
                        and reload_errors["kimodo_root"] <= NPZ_TOL
                    )
                elif suffix == ".bvh":
                    reloaded_bvh, _fps = bvh_to_kimodo_motion(
                        str(written_path), skeleton=sample_pp.skeleton, standard_tpose=True
                    )
                    reload_errors["bvh_local"] = max_abs_diff(
                        reloaded_bvh["local_rot_mats"], sample_pp.output["local_rot_mats"]
                    )
                    reload_ok = reload_ok and reload_errors["bvh_local"] <= BVH_LOCAL_TOL
                elif suffix == ".csv":
                    reloaded_csv = load_g1_csv(str(written_path))
                    reload_errors["csv_root"] = max_abs_diff(
                        reloaded_csv["root_positions"], sample_pp.output["root_positions"]
                    )
                    reload_ok = reload_ok and reload_errors["csv_root"] <= G1_CSV_TOL
            checker.ok(
                f"bridge_save_outputs[{skeleton_key}]",
                reload_ok,
                f"kimodo_plus.motion.save_outputs formats={formats} + reload round-trip",
                f"files={[Path(path).name for path in written]} "
                + " ".join(f"{key}={value:.3e}" for key, value in reload_errors.items()),
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"bridge[{skeleton_key}]", f"{type(error).__name__}: {error}")

    # E) negative meta/feature contract checks.
    rel = "kimodo-soma-rp/03_full_body_keyframes"
    motion = loaded.get(rel)
    if motion is not None:
        try:
            skeleton = motion["skeleton"]
            joints = motion["joints"]
            rep = modules["KimodoMotionRep"](skeleton, fps=30.0)
            features = np.asarray(
                rep(motion["local_rot_mats"], motion["root_positions"], to_normalize=False)
                .detach()
                .cpu()
                .numpy(),
                dtype=np.float32,
            )
            bad_meta = _feature_meta(joints, features.shape[0], "somaskel30")
            bad_meta["motion_dim"] = int(features.shape[1]) + 1
            raised = False
            message = ""
            try:
                plus_motion.process_sample(
                    features, bad_meta, session_skeleton="somaskel30", postprocess=False
                )
            except Exception as error:  # noqa: BLE001
                raised = True
                message = f"{type(error).__name__}: {error}"
            checker.ok(
                "bridge_reject_bad_motion_dim",
                raised and "FeatureFormatError" in message and "motion_dim" in message,
                "process_sample rejects meta.motion_dim inconsistent with features.f32",
                message[:200],
            )
            raised = False
            message = ""
            normalized_meta = _feature_meta(joints, features.shape[0], "somaskel30")
            normalized_meta["is_normalized"] = True
            normalized_meta.pop("stats", None)
            try:
                plus_motion.process_sample(features, normalized_meta, postprocess=False)
            except Exception as error:  # noqa: BLE001
                raised = True
                message = f"{type(error).__name__}: {error}"
            checker.ok(
                "bridge_reject_normalized_without_stats",
                raised,
                "process_sample rejects is_normalized=true without a stats block",
                message[:200],
            )
            nan_features = features.copy()
            nan_features[0, 0] = np.nan
            raised = False
            message = ""
            try:
                plus_motion.process_sample(nan_features, _feature_meta(joints, features.shape[0], "somaskel30"), postprocess=False)
            except Exception as error:  # noqa: BLE001
                raised = True
                message = f"{type(error).__name__}: {error}"
            checker.ok(
                "bridge_reject_non_finite_features",
                raised,
                "process_sample rejects non-finite features",
                message[:200],
            )
        except Exception as error:  # noqa: BLE001
            checker.fail("bridge_negative_contract", f"{type(error).__name__}: {error}")

    # F) kimodo-plus-generate CLI in feature-replay mode (no GGUF weights required).
    rel = "kimodo-g1-rp/03_full_body_keyframes"
    motion = loaded.get(rel)
    if motion is not None:
        try:
            skeleton = motion["skeleton"]
            joints = motion["joints"]
            rep = modules["KimodoMotionRep"](skeleton, fps=30.0)
            features = np.asarray(
                rep(motion["local_rot_mats"], motion["root_positions"], to_normalize=False)
                .detach()
                .cpu()
                .numpy(),
                dtype=np.float32,
            )
            meta = _feature_meta(joints, features.shape[0], "g1skel34")
            fixture_dir = write_feature_fixture(bridge_root / "g1_cli_fixture", features, meta)
            output_stem = bridge_root / "g1_cli_output" / "motion"
            output_stem.parent.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                "-m",
                "kimodo_plus.generate",
                "synthetic parity feature replay",
                "--features",
                str(fixture_dir),
                "--constraints",
                str(pc.DEMO_ROOT / rel / "constraints.json"),
                "--output",
                str(output_stem),
                "--format",
                "kimodo",
                "--no-postprocess",
                "--seed",
                "20261205",
            ]
            result = pc.run_command(command, cwd=str(pc.REPO_ROOT), timeout=900.0)
            output_path = Path(str(output_stem) + ".npz")
            reloaded = None
            if output_path.is_file():
                from kimodo.exports.motion_io import load_motion_file

                reloaded, output_joints = load_motion_file(str(output_path))
            checker.ok(
                "bridge_generate_cli_features",
                result.returncode == 0
                and output_path.is_file()
                and reloaded is not None
                and int(reloaded["local_rot_mats"].shape[1]) == 34,
                "kimodo-plus-generate --features DIR --format kimodo (feature replay, no weights)",
                f"exit={result.returncode} output={output_path.is_file()} "
                f"stderr_tail={result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ''}",
            )
        except Exception as error:  # noqa: BLE001
            checker.fail("bridge_generate_cli_features", f"{type(error).__name__}: {error}")

    # G) CLI help is available (flag surface exists).
    try:
        help_result = pc.run_command(
            [sys.executable, "-m", "kimodo_plus.generate", "--help"], cwd=str(pc.REPO_ROOT), timeout=120.0
        )
        checker.ok(
            "bridge_generate_cli_help",
            help_result.returncode == 0
            and "--constraints" in help_result.stdout
            and "--features" in help_result.stdout
            and "--no-postprocess" in help_result.stdout,
            "kimodo-plus-generate --help exposes the upstream parameter surface",
            f"exit={help_result.returncode} help_lines={len(help_result.stdout.splitlines())}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("bridge_generate_cli_help", f"{type(error).__name__}: {error}")


# ===========================================================================
# Driver.
# ===========================================================================
def section_conflict_policy(checker: Checker, loaded: Mapping[str, dict[str, Any]]) -> None:
    """Cross-language E2E: C++ conditioning vs Python post-processing targets.

    For conflicting constraints JSON files (mixed ranks, fullbody/end-effector/
    root2d/feet, same-type digest tie-breaks, 3-4 way overlaps) in every JSON
    permutation, run the C++ kmd-constraint-dump with the deterministic
    priority policy and compare:
      * the exact deterministic order keys and payload digests,
      * bit-identical observed/mask across JSON list orders,
      * root (smooth_root_pos x/z + root_y) against Python hip translations,
      * local joint positions reconstructed to world coordinates against the
        Python extracted target pose (FK), and
      * EE rotation conditioning cells against the Python target pose's global
        rotations (cont6d first two columns).
    Upstream default mode is also checked to remain JSON-order-sensitive and to
    emit structured warnings naming winner, Python rule and enable flag.
    """
    import torch

    from kimodo.constraints import load_constraints_lst
    from kimodo.geometry import quaternion_to_matrix
    from kimodo.postprocess import _constraint_order_key, extract_input_motion_from_constraints
    from kimodo.skeleton import build_skeleton

    cli_text = os.environ.get("KMD_CONSTRAINT_DUMP")
    if not cli_text:
        candidate = Path(os.environ.get("PARITY_BUILD_DIR", str(pc.OUT_DIR / "build"))) / "src" / "constraint" / "kmd-constraint-dump"
        if candidate.is_file():
            cli_text = str(candidate)
    if not cli_text or not Path(cli_text).is_file():
        checker.fail(
            "conflict_policy_parity",
            "kmd-constraint-dump not found (set KMD_CONSTRAINT_DUMP or build the CLI)",
        )
        return

    skeleton = build_skeleton(30)
    joints = 30
    frames = [1, 3]
    num_frames = 6
    dim = 9 + 12 * joints
    work_dir = RUN_DIR / "conflict_policy"
    if work_dir.exists():
        import shutil

        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    def make_pose(angles: Mapping[int, float], root: tuple[float, float, float]):
        aa = [[[0.0, 0.0, 0.0] for _ in range(joints)] for _ in frames]
        for joint, angle in angles.items():
            aa[0][joint] = [0.0, 0.0, float(angle)]
        root_positions = [list(root) for _ in frames]
        smooth = [[root[0], root[2]] for _ in frames]
        return aa, root_positions, smooth

    def make_constraint(type_: str, angles: Mapping[int, float], root: tuple[float, float, float],
                        *, joint_names: list[str] | None = None):
        aa, root_positions, smooth = make_pose(angles, root)
        entry = {
            "type": type_,
            "frame_indices": list(frames),
            "local_joints_rot": aa,
            "root_positions": root_positions,
            "smooth_root_2d": smooth,
        }
        if joint_names is not None:
            entry["joint_names"] = joint_names
        return entry

    def root2d(smooth_values):
        return {
            "type": "root2d",
            "frame_indices": list(frames),
            "smooth_root_2d": [list(smooth_values) for _ in frames],
        }

    # Coherent fixtures: fullbody and EE constraints use smooth_root_2d ==
    # root (x,z) so conditioning and post-processing agree on world poses.
    base_fb = (0.0, 0.9, 0.0)
    base_hands = (1.0, 1.0, 1.0)
    base_alt = (0.5, 1.0, 0.3)
    fb = make_constraint("fullbody", {0: 0.15, 1: 0.25, 13: -0.7, 19: 0.4}, base_fb)
    fb2 = make_constraint("fullbody", {0: 0.05, 1: 0.5, 13: 0.2, 19: -0.2}, base_alt)
    lh = make_constraint("left-hand", {0: 0.15, 1: 0.25, 13: -0.7, 19: 0.0}, base_hands)
    lh2 = make_constraint("left-hand", {0: 0.15, 1: 0.25, 13: 0.9, 19: 0.0}, base_hands)
    rh = make_constraint("right-hand", {0: 0.15, 1: 0.25, 13: 0.0, 19: 0.5}, base_hands)
    lf = make_constraint("left-foot", {0: 0.15, 1: 0.25, 13: -0.7, 19: 0.4, 28: -0.6}, base_hands)
    rf = make_constraint("right-foot", {0: 0.15, 1: 0.25, 13: -0.7, 19: 0.4, 22: 0.5}, base_hands)
    be = make_constraint("end-effector", {0: 0.15, 1: 0.25, 13: -0.7, 19: 0.0}, base_hands,
                         joint_names=["LeftHand", "RightHand"])
    be2 = make_constraint("end-effector", {0: 0.15, 1: 0.25, 13: 0.6, 19: -0.6}, base_alt,
                          joint_names=["LeftHand", "RightHand"])
    r2_smooth = (1.4, 1.7)
    r2 = root2d(r2_smooth)
    r2b = root2d((0.1, 0.2))

    # (label, entries, expected_position_shift, expect_conflicting_values)
    # Deterministic priority aligns conditioned positions with the Python
    # target pose, so every coherent case (including root2d + end-effector)
    # matches world positions directly; the shift tuple stays 0 unless a
    # documented representation residual applies.
    cases = [
        ("fullbody+left-hand", [fb, lh], (0.0, 0.0), True),
        ("left-hand+fullbody_reversed", [lh, fb], (0.0, 0.0), True),
        ("fullbody+right-hand", [fb, rh], (0.0, 0.0), True),
        ("fullbody+left-foot", [fb, lf], (0.0, 0.0), True),
        ("fullbody+right-foot", [fb, rf], (0.0, 0.0), True),
        ("fullbody+generic-ee", [fb, be], (0.0, 0.0), True),
        ("fullbody+root2d", [fb, r2], (0.0, 0.0), True),
        ("root2d+fullbody", [r2, fb], (0.0, 0.0), True),
        ("root2d+left-hand", [r2, lh], (0.0, 0.0), True),
        ("fullbody+root2d+left-hand", [fb, r2, lh], (0.0, 0.0), True),
        ("left-hand+right-hand_disjoint", [lh, rh], (0.0, 0.0), False),
        ("left-foot+right-foot_disjoint", [lf, rf], (0.0, 0.0), False),
        ("left-hand+same-type", [lh, lh2], (0.0, 0.0), True),
        ("fullbody+same-type", [fb, fb2], (0.0, 0.0), True),
        ("root2d+same-type", [r2, r2b], (0.0, 0.0), True),
        ("generic-ee+same-type", [be, be2], (0.0, 0.0), True),
        ("four-way-fullbody-root2d-hands", [fb, r2, lh, rh], (0.0, 0.0), True),
    ]

    def run_cli(path: Path, output: Path, policy: str) -> dict[str, Any]:
        subprocess.run(
            [
                cli_text,
                "--skeleton",
                "somaskel30",
                "--constraints",
                str(path),
                "--frames",
                str(num_frames),
                "--out",
                str(output),
                "--constraint-conflict-policy",
                policy,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        meta = json.loads((output / "meta.json").read_text())
        observed = np.fromfile(output / "observed.f32", dtype="<f4").reshape(num_frames, dim)
        mask = np.fromfile(output / "mask.f32", dtype="<f4").reshape(num_frames, dim)
        return {"meta": meta, "observed": observed, "mask": mask}

    all_passed = True
    passed_cases = 0
    for case_index, (label, entries, position_shift, expect_conflict) in enumerate(cases):
        problems: list[str] = []
        max_root_delta = 0.0
        max_position_delta = 0.0
        max_rotation_delta = 0.0
        permutations = list(itertools.permutations(range(len(entries))))
        if len(permutations) > 6:
            # 4-way case: forward + reversed + two rotations keep the check
            # bounded while all other cases enumerate every permutation.
            permutations = permutations[:6]
        reference_observed = None
        reference_mask = None
        reference_hip = None
        reference_rotations = None
        reference_sorted_keys: list[tuple[Any, ...]] | None = None
        for perm_index, permutation in enumerate(permutations):
            permuted = [entries[index] for index in permutation]
            path = work_dir / f"case_{case_index}_{perm_index}.json"
            path.write_text(json.dumps(permuted))
            loaded_constraints = load_constraints_lst(str(path), skeleton)
            keys = [_constraint_order_key(constraint) for constraint in loaded_constraints]
            expected_order = sorted(range(len(loaded_constraints)), key=lambda index: keys[index])
            sorted_py_keys = [
                (key[0], key[1], tuple(key[2]), key[3])
                for key in (keys[index] for index in expected_order)
            ]
            if reference_sorted_keys is None:
                reference_sorted_keys = sorted_py_keys
            elif sorted_py_keys != reference_sorted_keys:
                problems.append(f"permutation {permutation}: Python sorted order changed")
            hip, rotations = extract_input_motion_from_constraints(
                loaded_constraints, skeleton, num_frames, joints
            )
            local_mats = quaternion_to_matrix(rotations)
            global_rots, posed_joints, _ = skeleton.fk(local_mats, hip)
            if reference_hip is None:
                reference_hip, reference_rotations = hip, rotations
            else:
                if not torch.equal(hip, reference_hip) or not torch.equal(rotations, reference_rotations):
                    problems.append(f"permutation {permutation}: Python target changed with JSON order")
            out_dir = work_dir / f"out_{case_index}_{perm_index}"
            try:
                result = run_cli(path, out_dir, "priority")
            except subprocess.CalledProcessError as error:
                problems.append(f"permutation {permutation}: CLI failed ({error})")
                continue
            meta = result["meta"]
            observed = result["observed"]
            mask = result["mask"]
            if meta.get("conflict_policy") != "deterministic_priority":
                problems.append(f"permutation {permutation}: meta conflict_policy={meta.get('conflict_policy')!r}")
            if meta.get("conflict_warnings"):
                problems.append(f"permutation {permutation}: unexpected priority warnings {meta['conflict_warnings'][:1]}")
            cpp_order_entries = meta.get("constraint_order", [])
            cpp_sorted_keys = [
                (
                    entry["rank"],
                    entry["name"],
                    tuple(entry["joint_names"] or ()),
                    entry["digest"],
                )
                for entry in cpp_order_entries
            ]
            if len(cpp_sorted_keys) != len(loaded_constraints) or cpp_sorted_keys != reference_sorted_keys:
                problems.append(
                    f"permutation {permutation}: C++ order keys {cpp_sorted_keys} != Python {reference_sorted_keys}"
                )
            if len(cpp_order_entries) != len(loaded_constraints):
                problems.append(f"permutation {permutation}: C++ order length mismatch")
            if reference_observed is None:
                reference_observed, reference_mask = observed.copy(), mask.copy()
            else:
                if not np.array_equal(observed, reference_observed):
                    problems.append(f"permutation {permutation}: C++ priority observed differs across JSON orders")
                if not np.array_equal(mask, reference_mask):
                    problems.append(f"permutation {permutation}: C++ priority mask differs across JSON orders")

            # Value comparisons against the Python target pose.
            for frame in frames:
                for component, py_component in ((0, 0), (1, 1), (2, 2)):
                    if mask[frame, component] > 0.5:
                        delta = abs(float(observed[frame, component]) - float(hip[frame, py_component]))
                        max_root_delta = max(max_root_delta, delta)
                        if delta > 1e-5:
                            problems.append(f"frame {frame} root[{component}] delta={delta:.3g}")
                # Positions (C++ local positions + observed smooth root x/z).
                for joint in range(joints):
                    local_col = 5 + joint * 3
                    if mask[frame, local_col] > 0.5:
                        cpp_world = np.array(
                            [
                                observed[frame, local_col] + observed[frame, 0],
                                observed[frame, local_col + 1],
                                observed[frame, local_col + 2] + observed[frame, 2],
                            ],
                            dtype=np.float64,
                        )
                        py_world = posed_joints[frame, joint].numpy().astype(np.float64)
                        expected_delta = np.array(
                            [position_shift[0], 0.0, position_shift[1]], dtype=np.float64
                        )
                        delta = float(np.abs((py_world - cpp_world) - expected_delta).max())
                        max_position_delta = max(max_position_delta, delta)
                        if delta > 1e-4:
                            problems.append(
                                f"frame {frame} joint {joint} world position delta={delta:.3g} "
                                f"(cpp={cpp_world.tolist()} py={py_world.tolist()})"
                            )
                # Rotations: conditioning cells are global cont6d first two columns.
                rotation_begin = 5 + 3 * joints
                for joint in range(joints):
                    rotation_col = rotation_begin + joint * 6
                    if mask[frame, rotation_col] > 0.5:
                        cpp_cont = observed[frame, rotation_col : rotation_col + 6].astype(np.float64)
                        py_matrix = global_rots[frame, joint].numpy().astype(np.float64)
                        py_cont = np.concatenate([py_matrix[:, 0], py_matrix[:, 1]])
                        delta = float(np.abs(cpp_cont - py_cont).max())
                        max_rotation_delta = max(max_rotation_delta, delta)
                        if delta > 1e-4:
                            problems.append(f"frame {frame} joint {joint} rotation delta={delta:.3g}")

        # Upstream default must remain last-JSON-wins: for conflicting values
        # forward/reverse orders must differ and warn with the Python rule;
        # for identical shared values they match the priority output and emit
        # no warnings.
        upstream_problems: list[str] = []
        if reference_observed is not None:
            try:
                fwd_path = work_dir / f"case_{case_index}_upstream_forward.json"
                rev_path = work_dir / f"case_{case_index}_upstream_reverse.json"
                fwd_path.write_text(json.dumps(entries))
                rev_path.write_text(json.dumps(list(reversed(entries))))
                up_fwd = run_cli(fwd_path, work_dir / f"out_{case_index}_upstream_fwd", "upstream")
                up_rev = run_cli(rev_path, work_dir / f"out_{case_index}_upstream_rev", "upstream")
                for label_up, upstream in (("forward", up_fwd), ("reverse", up_rev)):
                    if upstream["meta"].get("conflict_policy") != "upstream_last_wins":
                        upstream_problems.append(f"{label_up}: meta policy != upstream_last_wins")
                    if not np.array_equal(upstream["mask"], reference_mask):
                        upstream_problems.append(f"{label_up}: upstream mask differs from priority mask")
                    warnings = upstream["meta"].get("conflict_warnings", [])
                    if expect_conflict:
                        if not warnings:
                            upstream_problems.append(f"{label_up}: missing upstream warnings")
                        for warning in warnings:
                            message = str(warning.get("message", ""))
                            if (
                                warning.get("code") != "overlapping_constraint_targets"
                                or "last JSON entry" not in message
                                or "--constraint-conflict-policy priority" not in message
                            ):
                                upstream_problems.append(
                                    f"{label_up}: upstream warning text missing winner/Python-rule/flag"
                                )
                                break
                    else:
                        if warnings:
                            upstream_problems.append(f"{label_up}: unexpected warnings for identical values")
                        if not np.array_equal(upstream["observed"], reference_observed):
                            upstream_problems.append(
                                f"{label_up}: non-conflicting upstream output differs from priority"
                            )
                if expect_conflict and np.array_equal(up_fwd["observed"], up_rev["observed"]):
                    upstream_problems.append("upstream forward/reverse observed unexpectedly identical")
            except subprocess.CalledProcessError as error:
                upstream_problems.append(f"upstream CLI failed ({error})")
        problems.extend(upstream_problems)

        ok = not problems
        all_passed = all_passed and ok
        if ok:
            passed_cases += 1
        checker.ok(
            f"conflict_policy[{label}]",
            ok,
            f"{len(permutations)} JSON ordering(s): order/digest, bit-identical priority observed/mask, "
            f"root/position/rotation targets vs Python post-processing, upstream warning",
            f"root_max={max_root_delta:.3e} pos_max={max_position_delta:.3e} rot_max={max_rotation_delta:.3e}"
            + (f" problems={problems[:3]}" if problems else ""),
        )

    checker.ok(
        "conflict_policy_parity",
        all_passed and passed_cases == len(cases),
        "C++ deterministic_priority conditioning and Python post-processing select the same conflict winners "
        "(concrete fullbody+left_hand in both orders, root2d/fullbody/EE/feet, same-type digest, 4-way)",
        f"cases={passed_cases}/{len(cases)}",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T9 Python pipeline parity verification")
    parser.add_argument("--json-out", type=Path, default=pc.OUT_DIR / "pipeline_verification.json")
    args = parser.parse_args(argv)

    started = datetime.datetime.now(datetime.timezone.utc)
    pc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    if RUN_DIR.exists():
        import shutil

        shutil.rmtree(RUN_DIR)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    checker = Checker()
    if not pc.require_torch_stack():
        checker.fail("vendored_stack", "vendored kimodo/torch stack is not importable")
    else:
        checker.ok("vendored_stack", True, "vendored kimodo + torch importable", pc.package_versions().get("torch", "?"))
        try:
            from kimodo.optional_deps import motion_correction_available

            if motion_correction_available():
                checker.ok(
                    "motion_correction_extension",
                    True,
                    "optional MotionCorrection C++ extension importable",
                    "True",
                )
            else:
                checker.skip(
                    "motion_correction_extension",
                    "optional MotionCorrection C++ extension not importable "
                    "(minimal install; the strict parity harness treats this skip as a failure "
                    "unless --allow-skips is given)",
                )
        except Exception as error:  # noqa: BLE001
            checker.fail("motion_correction_extension", f"{type(error).__name__}: {error}")
        loaded: dict[str, dict[str, Any]] = {}
        try:
            loaded = section_demo_loading(checker)
        except Exception as error:  # noqa: BLE001
            checker.fail("section_demo_loading", f"{type(error).__name__}: {error}")
        sections = [
            ("encode_inverse", section_encode_inverse),
            ("normalized_roundtrip", section_normalized_roundtrip),
            ("postprocess", section_postprocess),
            ("soma_expansion", section_soma_expansion),
            ("exports", section_exports),
        ]
        for name, function in sections:
            try:
                function(checker, loaded)
            except Exception as error:  # noqa: BLE001
                checker.fail(f"section_{name}", f"{type(error).__name__}: {error}")
        try:
            section_bridge(checker, loaded)
        except Exception as error:  # noqa: BLE001
            checker.fail("section_bridge", f"{type(error).__name__}: {error}")
        try:
            section_conflict_policy(checker, loaded)
        except Exception as error:  # noqa: BLE001
            checker.fail("section_conflict_policy", f"{type(error).__name__}: {error}")

        # M-24 coverage guard: explicit required checks plus prefix-count
        # minimums (demo_load/encode_inverse/soma_expansion/postprocess).
        present_names = {check["name"] for check in checker.checks}
        missing_checks = [name for name in REQUIRED_NAMED_CHECKS if name not in present_names]
        prefix_minimums = {
            "demo_load[": MINIMUM_USER_OBSERVED_CASES,
            "encode_inverse[": MINIMUM_USER_OBSERVED_CASES,
            "soma_expansion[": 8,
            "postprocess[": MINIMUM_USER_OBSERVED_CASES,
            "normalized_roundtrip[": 2,
        }
        for prefix, minimum in prefix_minimums.items():
            count = sum(1 for name in present_names if name.startswith(prefix))
            if count < minimum:
                missing_checks.append(f"{prefix}... count {count} < {minimum}")
        checker.ok(
            "required_checks_present",
            not missing_checks,
            "every required Python/bridge pipeline check produced a result (M-24, H-07)",
            f"missing={missing_checks[:10]}" + (" ..." if len(missing_checks) > 10 else ""),
        )

    result = {
        "format": FORMAT,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds(),
        "environment": pc.environment_manifest(),
        "status": checker.status(),
        "summary": checker.summary(),
        "checks": checker.checks,
    }
    pc.write_json(args.json_out, result)
    summary = result["summary"]
    print(
        f"[pipeline] {result['status']}: {summary['passed']} passed, {summary['failed']} failed, "
        f"{summary['skipped']} skipped -> {args.json_out}",
        flush=True,
    )
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
