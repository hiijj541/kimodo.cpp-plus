#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""Generate golden reference data for the C++ constraint module tests.

Everything here is produced by the upstream reference implementation
semantics (the tracked vendored copy under python/kimodo, which carries only
documented security-only I/O hardening and is numerically identical to the
unmodified upstream snapshot) running on CPU with f32 tensors, exactly like
the real inference pipeline:

  * deterministic local axis-angle rotations + root positions per skeleton;
  * upstream FK outputs (global rotations, posed joints, root-relative joints);
  * upstream heading angles and (cos, sin) headings;
  * upstream global -> local rotation inversion;
  * upstream SOMA 30 -> 77 / 77 -> 30 local-rotation conversion;
  * upstream rotation-math goldens (axis-angle, 6D, quaternion, Y rotation);
  * a pinned copy of the upstream skeleton metadata so the generated C++
    tables in src/constraint/skeleton_data_gen.inc are checked against the
    upstream values that produced them.

Outputs are raw little-endian binaries under tests/constraint/data/ plus a
manifest.json recording shapes, seeds, provenance and SHA-256 of every file.
The C++ tests read the binaries and compare element-wise (see
tests/constraint/).

Usage:
    python3 tools/gen_fk_golden.py
    python3 tools/gen_fk_golden.py --out-dir tests/constraint/data --frames 8
    python3 tools/gen_fk_golden.py --check        # CI: fail if stale
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _kimodo_upstream as upstream  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "tests" / "constraint" / "data"
GENERATOR_ID = "tools/gen_fk_golden.py"

# Deterministic seeds. One per skeleton so a change to one skeleton cannot shift
# another skeleton's rotations.
FK_FRAMES = 8
FK_SEED_BASE = 0x4B494D4F  # "KIMO"
MATH_SAMPLES = 32
MATH_SEED = 0x4D415448  # "MATH"
ROTATION_COMPONENT_SCALE = 1.5
ROOT_TRANSLATION_RANGE = 1.5

PACKAGE_FILES_FOR_PROVENANCE = (
    "kimodo/skeleton/definitions.py",
    "kimodo/skeleton/base.py",
    "kimodo/skeleton/kinematics.py",
    "kimodo/skeleton/transforms.py",
    "kimodo/geometry.py",
    "kimodo/motion_rep/feature_utils.py",
)


def f32_bytes(values) -> bytes:
    import numpy as np
    import torch

    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().to(torch.float32).numpy()
    else:
        array = np.asarray(values, dtype=np.float32)
    return np.ascontiguousarray(array.reshape(-1), dtype="<f4").tobytes()


def i32_bytes(values) -> bytes:
    import numpy as np

    array = np.asarray(values, dtype=np.int32)
    return np.ascontiguousarray(array.reshape(-1), dtype="<i4").tobytes()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return upstream.sha256_file(path)


class GoldenWriter:
    def __init__(self, out_dir: pathlib.Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.files: dict[str, dict] = {}

    def write(self, name: str, data: bytes, shape, dtype: str, description: str) -> None:
        path = self.out_dir / name
        path.write_bytes(data)
        self.files[name] = {
            "bytes": len(data),
            "dtype": dtype,
            "shape": list(shape),
            "sha256": sha256_bytes(data),
            "description": description,
        }

    def write_f32(self, name: str, values, shape, description: str) -> None:
        self.write(name, f32_bytes(values), shape, "f32-le", description)

    def write_i32(self, name: str, values, shape, description: str) -> None:
        self.write(name, i32_bytes(values), shape, "i32-le", description)


def make_generator(seed: int):
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def deterministic_rotations(frames: int, joints: int, seed: int):
    """Random axis-angle vectors and their upstream rotation matrices (f32)."""
    import torch

    from kimodo.geometry import axis_angle_to_matrix

    generator = make_generator(seed)
    axis_angle = torch.randn(frames, joints, 3, generator=generator, dtype=torch.float32) * ROTATION_COMPONENT_SCALE
    rotation_mats = axis_angle_to_matrix(axis_angle)
    return axis_angle.contiguous(), rotation_mats.contiguous()


def deterministic_roots(frames: int, seed: int):
    import torch

    generator = make_generator(seed ^ 0x5F5F5F5F)
    unit = torch.rand(frames, 3, generator=generator, dtype=torch.float32)
    return ((unit * 2.0 - 1.0) * ROOT_TRANSLATION_RANGE).contiguous()


def emit_skeleton_meta(writer: GoldenWriter, key: str, skeleton) -> None:
    import torch

    names = list(skeleton.bone_order_names)
    parents = [int(x) for x in skeleton.joint_parents.tolist()]
    neutral = skeleton.neutral_joints.to(torch.float32)
    writer.write_i32("skeleton_" + key + "_parents.i32", parents, (len(parents),), "parent joint index per joint (-1 root)")
    writer.write_f32("skeleton_" + key + "_neutral.f32", neutral, (len(names), 3), "upstream neutral_joints cast to f32")
    writer.write_i32("skeleton_" + key + "_hip_indices.i32", [int(x) for x in skeleton.hip_joint_idx], (2,), "hip indices [right, left]")
    writer.write_i32("skeleton_" + key + "_root_idx.i32", [int(skeleton.root_idx)], (1,), "root joint index")
    for side in ("left", "right"):
        for part in ("foot", "hand"):
            group_names = list(getattr(skeleton, side + "_" + part + "_joint_names"))
            indices = [names.index(name) for name in group_names]
            writer.write_i32(
                "skeleton_" + key + "_" + side + "_" + part + "_pos.i32",
                indices,
                (len(indices),),
                "position constraint chain indices for " + side + " " + part + " (" + ", ".join(group_names) + ")",
            )
    if hasattr(skeleton, "rest_pose_local_rot"):
        rest = skeleton.rest_pose_local_rot.to(torch.float32)
        writer.write_f32(
            "skeleton_" + key + "_rest_pose_local.f32",
            rest,
            (len(names), 9),
            "g1 baked rest-pose local rotations (NOT applied by upstream FK)",
        )
    if key == "somaskel77":
        relaxed = skeleton.relaxed_hands_rest_pose.to(torch.float32)
        writer.write_f32(
            "skeleton_" + key + "_relaxed_hands_rest_pose.f32",
            relaxed,
            (len(names), 9),
            "SOMA-77 relaxed-hands rest pose used by 30 -> 77 expansion",
        )


def emit_soma_conversion(writer: GoldenWriter, skeletons: dict, frames: int) -> None:
    soma30 = skeletons["somaskel30"]
    soma77 = skeletons["somaskel77"]
    upstream.inject_soma77(soma30, soma77)

    slice_30_in_77 = [int(x) for x in soma30.get_skel_slice(soma77)]
    writer.write_i32(
        "soma30_to_soma77_slice.i32",
        slice_30_in_77,
        (len(slice_30_in_77),),
        "upstream SOMASkeleton30.get_skel_slice(somaskel77): index in 77 for each 30 joint",
    )

    axis_angle30, rot30 = deterministic_rotations(frames, soma30.nbjoints, FK_SEED_BASE + 1)
    axis_angle77, rot77 = deterministic_rotations(frames, soma77.nbjoints, FK_SEED_BASE + 2)

    expanded = soma30.to_SOMASkeleton77(rot30)
    reduced = soma30.from_SOMASkeleton77(rot77)
    writer.write_f32(
        "conv_30to77_local_rots.f32",
        expanded,
        (frames, soma77.nbjoints, 9),
        "upstream SOMASkeleton30.to_SOMASkeleton77 applied to fk_somaskel30_local_rots.f32",
    )
    writer.write_f32(
        "conv_77to30_local_rots.f32",
        reduced,
        (frames, soma30.nbjoints, 9),
        "upstream SOMASkeleton30.from_SOMASkeleton77 applied to fk_somaskel77_local_rots.f32",
    )


def emit_fk(writer: GoldenWriter, key: str, skeleton, frames: int, seed: int) -> None:
    import torch

    from kimodo.motion_rep.feature_utils import compute_heading_angle

    axis_angle, local_rots = deterministic_rotations(frames, skeleton.nbjoints, seed)
    root_positions = deterministic_roots(frames, seed)

    global_rots, posed_joints, posed_joints_norootpos = skeleton.fk(local_rots, root_positions)
    local_rots_back = skeleton.global_rots_to_local_rots(global_rots)

    # Upstream compute_heading_angle is decorated with ensure_batched(posed_joints=4);
    # feed it a [1, K, J, 3] batch and drop the batch dimension.
    headings = compute_heading_angle(posed_joints.unsqueeze(0), skeleton).squeeze(0)
    heading_cos_sin = torch.stack([torch.cos(headings), torch.sin(headings)], dim=-1)

    writer.write_f32("fk_" + key + "_axis_angle.f32", axis_angle, (frames, skeleton.nbjoints, 3), "deterministic local axis-angle input")
    writer.write_f32("fk_" + key + "_local_rots.f32", local_rots, (frames, skeleton.nbjoints, 9), "upstream axis_angle_to_matrix(local axis-angle)")
    writer.write_f32("fk_" + key + "_root_positions.f32", root_positions, (frames, 3), "deterministic root translations")
    writer.write_f32("fk_" + key + "_global_rots.f32", global_rots, (frames, skeleton.nbjoints, 9), "upstream fk() global joint rotations")
    writer.write_f32("fk_" + key + "_posed.f32", posed_joints, (frames, skeleton.nbjoints, 3), "upstream fk() posed joints (world)")
    writer.write_f32(
        "fk_" + key + "_posed_noroot.f32",
        posed_joints_norootpos,
        (frames, skeleton.nbjoints, 3),
        "upstream fk() posed joints without root translation",
    )
    writer.write_f32("fk_" + key + "_heading.f32", headings, (frames,), "upstream compute_heading_angle(posed joints)")
    writer.write_f32("fk_" + key + "_heading_cos_sin.f32", heading_cos_sin, (frames, 2), "cos/sin of upstream heading")
    writer.write_f32(
        "fk_" + key + "_local_rots_back.f32",
        local_rots_back,
        (frames, skeleton.nbjoints, 9),
        "upstream global_rots_to_local_rots(fk_global_rots)",
    )


def emit_math(writer: GoldenWriter, samples: int, seed: int) -> None:
    import torch

    from kimodo.geometry import (
        angle_to_Y_rotation_matrix,
        axis_angle_to_matrix,
        cont6d_to_matrix,
        matrix_to_axis_angle,
        matrix_to_cont6d,
        matrix_to_quaternion,
        quaternion_to_matrix,
    )

    generator = make_generator(seed)
    axis_angle = torch.randn(samples, 3, generator=generator, dtype=torch.float32) * ROTATION_COMPONENT_SCALE
    angles = (torch.rand(samples, generator=generator, dtype=torch.float32) * 2.0 - 1.0) * 3.141592653589793

    rotation = axis_angle_to_matrix(axis_angle)
    axis_angle_back = matrix_to_axis_angle(rotation)
    cont6d = matrix_to_cont6d(rotation)
    mat_from_cont6d = cont6d_to_matrix(cont6d)
    quaternion = matrix_to_quaternion(rotation)
    mat_from_quat = quaternion_to_matrix(quaternion)
    y_rotation = angle_to_Y_rotation_matrix(angles)

    writer.write_f32("math_axis_angle.f32", axis_angle, (samples, 3), "random axis-angle input")
    writer.write_f32("math_rot_from_aa.f32", rotation, (samples, 9), "upstream axis_angle_to_matrix")
    writer.write_f32("math_axis_angle_back.f32", axis_angle_back, (samples, 3), "upstream matrix_to_axis_angle(rot_from_aa)")
    writer.write_f32("math_cont6d.f32", cont6d, (samples, 6), "upstream matrix_to_cont6d(rot_from_aa)")
    writer.write_f32("math_rot_from_cont6d.f32", mat_from_cont6d, (samples, 9), "upstream cont6d_to_matrix(cont6d)")
    writer.write_f32("math_quat.f32", quaternion, (samples, 4), "upstream matrix_to_quaternion(rot_from_aa)")
    writer.write_f32("math_rot_from_quat.f32", mat_from_quat, (samples, 9), "upstream quaternion_to_matrix(quat)")
    writer.write_f32("math_yrot_angle.f32", angles, (samples,), "random Y-rotation angles")
    writer.write_f32("math_yrot_mat.f32", y_rotation, (samples, 9), "upstream angle_to_Y_rotation_matrix")


def main(argv=None) -> int:
    import shutil
    import tempfile
    import torch

    parser = argparse.ArgumentParser(description="Generate FK/skeleton golden data for the C++ constraint tests.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--assets", type=pathlib.Path, default=upstream.DEFAULT_ASSETS)
    parser.add_argument("--upstream", type=pathlib.Path, default=upstream.DEFAULT_UPSTREAM)
    parser.add_argument("--frames", type=int, default=FK_FRAMES)
    parser.add_argument("--math-samples", type=int, default=MATH_SAMPLES)
    parser.add_argument("--check", action="store_true", help="do not write; exit nonzero if generated files are stale")
    args = parser.parse_args(argv)

    assets_root = args.assets.resolve()
    upstream_root = args.upstream.resolve()
    skeletons, build_info = upstream.build_skeletons(assets_root=assets_root, upstream_root=upstream_root)
    upstream.inject_soma77(skeletons["somaskel30"], skeletons["somaskel77"])

    actual_out_dir = args.out_dir.resolve()
    scratch_directory = None
    if args.check:
        scratch_directory = pathlib.Path(tempfile.mkdtemp(prefix="kimodo-fk-golden-check-"))
        output_dir = scratch_directory
    else:
        output_dir = actual_out_dir

    try:
        writer = GoldenWriter(output_dir)

        for index, (class_name, folder, key, aliases) in enumerate(upstream.SKELETON_SPECS):
            skeleton = skeletons[key]
            emit_skeleton_meta(writer, key, skeleton)
            emit_fk(writer, key, skeleton, args.frames, FK_SEED_BASE + index)

        emit_soma_conversion(writer, skeletons, args.frames)
        emit_math(writer, args.math_samples, MATH_SEED)

        provenance = {
            "upstream_version": upstream.read_upstream_version(upstream_root),
            "upstream_files": {},
            "assets_substitutions": build_info["substitutions"],
            "torch_version": torch.__version__,
            "reference": "vendored upstream kimodo python (CPU f32, security-only I/O hardening; numerically identical to the unmodified upstream snapshot), see python/kimodo",
        }
        for relative in PACKAGE_FILES_FOR_PROVENANCE:
            path = upstream_root / relative
            if path.is_file():
                provenance["upstream_files"][relative] = sha256_file(path)
        manifest = {
            "generator": GENERATOR_ID,
            "format_version": 1,
            "f32_byte_order": "little-endian",
            "frames": args.frames,
            "math_samples": args.math_samples,
            "seeds": {
                "fk_seed_base": FK_SEED_BASE,
                "math_seed": MATH_SEED,
                "rotation_component_scale": ROTATION_COMPONENT_SCALE,
                "root_translation_range": ROOT_TRANSLATION_RANGE,
            },
            "provenance": provenance,
            "files": writer.files,
        }
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=1) + chr(10))

        if args.check:
            stale = []
            generated_files = {
                path.relative_to(output_dir).as_posix(): path
                for path in sorted(output_dir.rglob("*"))
                if path.is_file()
            }
            existing_files = {}
            if actual_out_dir.is_dir():
                for path in sorted(output_dir.rglob("*")):
                    if not path.is_file():
                        continue
                    relative = path.relative_to(output_dir)
                    candidate = actual_out_dir / relative
                    if candidate.is_file():
                        existing_files[relative.as_posix()] = candidate
            for name in sorted(generated_files):
                if name not in existing_files:
                    stale.append(name + ": missing from " + str(actual_out_dir))
                elif generated_files[name].read_bytes() != existing_files[name].read_bytes():
                    stale.append(name + ": stale (regenerate with tools/gen_fk_golden.py)")
            if stale:
                for message in stale:
                    print(message, file=sys.stderr)
                return 1
            print("FK golden data is up to date in " + str(actual_out_dir))
            return 0

        total_bytes = sum(entry["bytes"] for entry in writer.files.values())
        print("wrote " + str(len(writer.files)) + " golden files to " + str(output_dir) + " (" + str(total_bytes) + " bytes)")
        print("wrote " + str(manifest_path))
        for key in ("smplx22", "somaskel30", "somaskel77", "g1skel34"):
            print("  skeleton " + key + ": joints=" + str(skeletons[key].nbjoints) + ", frames=" + str(args.frames))
        if build_info["substitutions"]:
            print("warning: asset fallback substitutions were used: " + json.dumps(build_info["substitutions"]))
        return 0
    finally:
        if scratch_directory is not None:
            shutil.rmtree(scratch_directory, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
