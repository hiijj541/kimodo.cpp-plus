#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the compiled-in skeleton tables for the C++ constraint module.

The C++ constraint module (src/constraint/) is asset-free: everything it needs
about the four upstream skeletons is generated mechanically from the vendored
upstream Python definitions and the vendored upstream assets, then compiled
into a static library. This script is the mechanical generator.

What it emits
-------------
src/constraint/skeleton_data_gen.inc
    C++23 tables (namespace kimodo::detail::gen): joint names in canonical
    order, parent indices, neutral joints (f32), root/hip/foot/hand indices,
    the g1 baked rest-pose local rotations (reference only - upstream FK never
    applies them, see below), the SOMA bone-order slice used by the upstream
    30 <-> 77 conversion, and the SOMA-77 relaxed-hands rest pose.

tools/skeleton_data.json
    The same data in human-reviewable JSON, plus provenance (asset SHA-256,
    upstream version) and the 30 <-> 77 name mapping.

Source of truth
---------------
* Joint semantics (names, hierarchy, foot/hand/hip groups, conversion code)
  come from the read-only upstream reference upstream-src/kimodo -
  skeleton/definitions.py and skeleton/base.py - imported unmodified.
* Numeric assets come from assets/skeletons/* (the vendored upstream assets;
  see assets/README.md for provenance).
* Nothing is hand-typed: this script is the only way the data should change.

Usage
-----
    python3 tools/gen_skeleton_data.py                # regenerate in place
    python3 tools/gen_skeleton_data.py --check        # CI: fail if stale
    python3 tools/gen_skeleton_data.py --assets DIR --upstream DIR --out-inc F --out-json F
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _kimodo_upstream as upstream  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_ASSETS = REPO_ROOT / "assets" / "skeletons"
DEFAULT_INC = REPO_ROOT / "src" / "constraint" / "skeleton_data_gen.inc"
DEFAULT_JSON = REPO_ROOT / "tools" / "skeleton_data.json"
GENERATOR_ID = "tools/gen_skeleton_data.py"
NEWLINE = chr(10)

SOMA30_KEY = "somaskel30"
SOMA77_KEY = "somaskel77"


class GeneratorError(RuntimeError):
    """Invalid upstream data or asset state."""


def torch_f32():
    import torch

    return torch.float32


def f32_array(values, expected_len: int, what: str) -> list:
    array = values.detach().cpu().to(torch_f32()).numpy().reshape(-1)
    out = [float(x) for x in array]
    if len(out) != expected_len:
        raise GeneratorError(what + ": expected " + str(expected_len) + " f32 values, got " + str(len(out)))
    for index, value in enumerate(out):
        if not math.isfinite(value):
            raise GeneratorError(what + ": non-finite value at flat index " + str(index))
    return out


def matrix3_f32(tensor, joints: int, what: str) -> list:
    array = tensor.detach().cpu().to(torch_f32()).numpy()
    shape = tuple(array.shape)
    if shape != (joints, 3, 3):
        raise GeneratorError(what + ": expected shape " + str((joints, 3, 3)) + ", got " + str(shape))
    return [[[float(array[i, r, c]) for c in range(3)] for r in range(3)] for i in range(joints)]


def flatten_matrix3(rows) -> list:
    return [value for matrix in rows for row in matrix for value in row]


def validate_skeleton(key: str, names, parents, neutral, root_idx, hips) -> None:
    joints = len(names)
    if joints == 0 or len(parents) != joints:
        raise GeneratorError(key + ": names/parents length mismatch")
    if len(set(names)) != joints:
        raise GeneratorError(key + ": duplicate joint names")
    roots = [i for i, parent in enumerate(parents) if parent == -1]
    if roots != [root_idx]:
        raise GeneratorError(key + ": expected exactly one root at " + str(root_idx) + ", got " + str(roots))
    if root_idx != 0:
        raise GeneratorError(key + ": upstream FK assumes root joint index 0 (got " + str(root_idx) + ")")
    for joint, parent in enumerate(parents):
        if joint == root_idx:
            continue
        if not (0 <= parent < joints):
            raise GeneratorError(key + ": parent " + str(parent) + " of joint " + str(joint) + " out of range")
        if parent >= joint:
            raise GeneratorError(key + ": hierarchy not topologically ordered (" + str(joint) + " <- " + str(parent) + ")")
    if len(neutral) != joints * 3:
        raise GeneratorError(key + ": neutral joints length mismatch")
    for index, value in enumerate(neutral):
        if not math.isfinite(value):
            raise GeneratorError(key + ": non-finite neutral value at flat index " + str(index))
    if len(hips) != 2 or hips[0] == hips[1] or not all(0 <= x < joints for x in hips):
        raise GeneratorError(key + ": invalid hip indices " + str(hips))


def extract_skeleton(key: str, skeleton, class_name: str, aliases) -> dict:
    names = list(skeleton.bone_order_names)
    parents = [int(x) for x in skeleton.joint_parents.tolist()]
    root_idx = int(skeleton.root_idx)
    joints = len(names)
    neutral = f32_array(skeleton.neutral_joints, joints * 3, key + " neutral_joints")
    hips = [int(x) for x in skeleton.hip_joint_idx]
    validate_skeleton(key, names, parents, neutral, root_idx, hips)

    foot_hand = {}
    for side in ("left", "right"):
        for part in ("foot", "hand"):
            attr = side + "_" + part + "_joint_names"
            group_names = list(getattr(skeleton, attr))
            if not group_names:
                raise GeneratorError(key + ": empty " + attr)
            indices = [names.index(name) for name in group_names]
            if indices[0] != min(indices):
                raise GeneratorError(key + ": " + attr + " is not ordered proximal -> distal: " + str(group_names))
            foot_hand[side + "_" + part + "_names"] = group_names
            foot_hand[side + "_" + part + "_pos_indices"] = indices
            foot_hand[side + "_" + part + "_rot_indices"] = indices[:1]

    root_name = names[root_idx]
    if root_name not in ("Hips", "pelvis", "pelvis_skel"):
        raise GeneratorError(key + ": unexpected root joint name " + repr(root_name))

    rest_pose = None
    if hasattr(skeleton, "rest_pose_local_rot"):
        rest_pose = flatten_matrix3(matrix3_f32(skeleton.rest_pose_local_rot, joints, key + " rest_pose_local_rot"))

    relaxed_hands = None
    if key == SOMA77_KEY:
        relaxed_tensor = skeleton.relaxed_hands_rest_pose
        shape = tuple(relaxed_tensor.shape)
        if shape != (joints, 3, 3):
            raise GeneratorError(key + ": relaxed_hands_rest_pose expected " + str((joints, 3, 3)) + ", got " + str(shape))
        relaxed_hands = flatten_matrix3(matrix3_f32(relaxed_tensor, joints, key + " relaxed_hands_rest_pose"))

    return {
        "key": key,
        "class_name": class_name,
        "aliases": list(aliases),
        "joint_count": joints,
        "root_idx": root_idx,
        "root_name": root_name,
        "names": names,
        "parents": parents,
        "neutral_joints": neutral,
        "hip_names": list(skeleton.hip_joint_names),
        "hip_indices": hips,
        "rest_pose_local_rots": rest_pose,
        "relaxed_hands_rest_pose": relaxed_hands,
        **foot_hand,
    }


def extract_soma_conversion(skeletons: dict) -> dict:
    soma30 = skeletons[SOMA30_KEY]
    soma77 = skeletons[SOMA77_KEY]
    slice_30_in_77 = [int(i) for i in soma30.get_skel_slice(soma77)]
    if len(slice_30_in_77) != soma30.nbjoints:
        raise GeneratorError("SOMA slice length mismatch")
    if len(set(slice_30_in_77)) != len(slice_30_in_77):
        raise GeneratorError("SOMA slice is not injective")
    if not all(0 <= i < soma77.nbjoints for i in slice_30_in_77):
        raise GeneratorError("SOMA slice index out of range")
    mapping = []
    for index_30, index_77 in enumerate(slice_30_in_77):
        name_30 = soma30.bone_order_names[index_30]
        name_77 = soma77.bone_order_names[index_77]
        if name_30 != name_77:
            raise GeneratorError("SOMA slice name mismatch: " + name_30 + " != " + name_77)
        mapping.append({"index_30": index_30, "index_77": index_77, "name": name_30})
    relaxed = flatten_matrix3(
        matrix3_f32(soma77.relaxed_hands_rest_pose, soma77.nbjoints, "soma77 relaxed_hands_rest_pose")
    )
    return {
        "skeleton_30": SOMA30_KEY,
        "skeleton_77": SOMA77_KEY,
        "slice_30_in_77": slice_30_in_77,
        "mapping": mapping,
        "relaxed_hands_rest_pose": relaxed,
    }


# ---------------------------------------------------------------------------
# C++ emission
# ---------------------------------------------------------------------------


def cpp_float(value: float) -> str:
    if value == 0.0:
        return "-0.0F" if math.copysign(1.0, value) < 0 else "0.0F"
    return repr(float(value)) + "F"


def emit_int_array(lines: list, cpp_type: str, cpp_name: str, values: list, per_line: int = 10) -> None:
    lines.append("inline constexpr " + cpp_type + " " + cpp_name + "{")
    for start in range(0, len(values), per_line):
        lines.append("    " + ", ".join(str(v) for v in values[start : start + per_line]) + ",")
    lines.append("};")
    lines.append("")


def emit_float_array(lines: list, cpp_type: str, cpp_name: str, values: list, per_line: int) -> None:
    lines.append("inline constexpr " + cpp_type + " " + cpp_name + "{")
    for start in range(0, len(values), per_line):
        lines.append("    " + ", ".join(cpp_float(v) for v in values[start : start + per_line]) + ",")
    lines.append("};")
    lines.append("")


def emit_names(lines: list, cpp_type: str, cpp_name: str, names: list, per_line: int = 4) -> None:
    lines.append("inline constexpr " + cpp_type + " " + cpp_name + "{")
    for start in range(0, len(names), per_line):
        chunk = ", ".join('std::string_view{"' + name + '"}' for name in names[start : start + per_line])
        lines.append("    " + chunk + ",")
    lines.append("};")
    lines.append("")


def generate_cpp(skeletons: list, soma_conversion: dict, provenance: dict) -> str:
    lines: list = []
    add = lines.append
    add("// Generated by tools/gen_skeleton_data.py - DO NOT EDIT BY HAND.")
    add("//")
    add("// Static skeleton tables for the kimodo constraint module, mechanically derived")
    add("// from the read-only upstream reference implementation (nv-tlabs/kimodo,")
    add("// Apache-2.0) and the vendored skeleton assets under assets/skeletons/.")
    add("//")
    add("// Upstream package version: " + provenance["upstream_version"])
    add("// Generated by: " + GENERATOR_ID)
    add("//")
    add("// FK semantics implemented by src/constraint/fk.cpp (upstream kimodo/skeleton/kinematics.py):")
    add("//   neutral = neutral_joints - neutral_joints[root_idx]")
    add("//   rel[j]  = neutral[j] - neutral[parents[j]]   (root: rel = neutral[root] = 0)")
    add("//   T[j]    = T[parent] * [R_local[j] | rel[j]];  T[root] = [R_local[root] | rel[root]]")
    add("//")
    add("// NOTE: upstream kinematics.fk() optionally applies skeleton.rest_local_rots, but")
    add("// SkeletonBase registers the g1 asset as rest_pose_local_rot and never sets")
    add("// rest_local_rots, so the branch is dead in the reference implementation. The g1")
    add("// rest-pose table below is kept for reference only and is NOT applied by the FK port.")
    add("")
    add("#ifndef KIMODO_CONSTRAINT_SKELETON_DATA_GEN_INC")
    add("#define KIMODO_CONSTRAINT_SKELETON_DATA_GEN_INC")
    add("")
    add("#include <array>")
    add("#include <string_view>")
    add("")
    add("namespace kimodo::detail::gen {")
    add("")
    for skeleton in skeletons:
        key = skeleton["key"]
        joints = skeleton["joint_count"]
        add("// ---------------------------------------------------------------------------")
        add("// " + key + " (" + skeleton["class_name"] + ", " + str(joints) + " joints)")
        add("// ---------------------------------------------------------------------------")
        add("inline constexpr int " + key + "_joint_count = " + str(joints) + ";")
        add("inline constexpr int " + key + "_root_idx = " + str(skeleton["root_idx"]) + ";")
        add("")
        emit_names(lines, "std::array<std::string_view, " + str(joints) + ">", key + "_names", skeleton["names"])
        emit_int_array(lines, "std::array<int, " + str(joints) + ">", key + "_parents", skeleton["parents"])
        emit_float_array(lines, "std::array<float, " + str(joints * 3) + ">", key + "_neutral_joints", skeleton["neutral_joints"], 3)
        emit_int_array(lines, "std::array<int, 2>", key + "_hip_indices", skeleton["hip_indices"], 2)
        for side in ("left", "right"):
            for part in ("foot", "hand"):
                pos = skeleton[side + "_" + part + "_pos_indices"]
                rot = skeleton[side + "_" + part + "_rot_indices"]
                emit_int_array(lines, "std::array<int, " + str(len(pos)) + ">", key + "_" + side + "_" + part + "_pos_indices", pos)
                emit_int_array(lines, "std::array<int, " + str(len(rot)) + ">", key + "_" + side + "_" + part + "_rot_indices", rot)
        emit_int_array(lines, "std::array<int, 1>", key + "_hips_pos_indices", [skeleton["root_idx"]])
        emit_int_array(lines, "std::array<int, 1>", key + "_hips_rot_indices", [skeleton["root_idx"]])
        rest = skeleton["rest_pose_local_rots"]
        if rest is None:
            add("inline constexpr std::array<float, 0> " + key + "_rest_pose_local_rots{};")
            add("")
        else:
            emit_float_array(lines, "std::array<float, " + str(len(rest)) + ">", key + "_rest_pose_local_rots", rest, 9)
        relaxed = skeleton["relaxed_hands_rest_pose"]
        if relaxed is not None:
            emit_float_array(
                lines,
                "std::array<float, " + str(len(relaxed)) + ">",
                key + "_relaxed_hands_rest_pose_rots",
                relaxed,
                9,
            )

    add("// ---------------------------------------------------------------------------")
    add("// SOMA 30 <-> 77 conversion data (upstream definitions.py SOMASkeleton30).")
    add("//   slice[k]      = index in somaskel77 of somaskel30 joint k")
    add("//   from_soma77() = local_rots_77[:, slice]")
    add("//   to_soma77()   = relaxed_hands_rest_pose, then overwrite [:, slice] with local_rots_30")
    add("// ---------------------------------------------------------------------------")
    slice_30_in_77 = soma_conversion["slice_30_in_77"]
    relaxed = soma_conversion["relaxed_hands_rest_pose"]
    add("inline constexpr int soma30_joint_count = " + str(len(slice_30_in_77)) + ";")
    add("inline constexpr int soma77_joint_count = " + str(len(relaxed) // 9) + ";")
    add("")
    emit_int_array(lines, "std::array<int, " + str(len(slice_30_in_77)) + ">", "soma30_to_soma77_joint_slice", slice_30_in_77)
    emit_float_array(lines, "std::array<float, " + str(len(relaxed)) + ">", "soma77_relaxed_hands_rest_pose_rots", relaxed, 9)
    add("} // namespace kimodo::detail::gen")
    add("")
    add("#endif // KIMODO_CONSTRAINT_SKELETON_DATA_GEN_INC")
    add("")
    return NEWLINE.join(lines)


# ---------------------------------------------------------------------------
# JSON emission
# ---------------------------------------------------------------------------


def build_json(skeletons: list, soma_conversion: dict, provenance: dict) -> dict:
    skeleton_json = {}
    for skeleton in skeletons:
        entry = {
            "key": skeleton["key"],
            "class_name": skeleton["class_name"],
            "aliases": skeleton["aliases"],
            "joint_count": skeleton["joint_count"],
            "root_idx": skeleton["root_idx"],
            "root_name": skeleton["root_name"],
            "hip_names": skeleton["hip_names"],
            "hip_indices": skeleton["hip_indices"],
            "names": skeleton["names"],
            "parents": skeleton["parents"],
            "neutral_joints": skeleton["neutral_joints"],
            "rest_pose_local_rots": skeleton["rest_pose_local_rots"],
            "rest_pose_local_rots_applied_by_fk": False,
        }
        for side in ("left", "right"):
            for part in ("foot", "hand"):
                entry[side + "_" + part + "_names"] = skeleton[side + "_" + part + "_names"]
                entry[side + "_" + part + "_pos_indices"] = skeleton[side + "_" + part + "_pos_indices"]
                entry[side + "_" + part + "_rot_indices"] = skeleton[side + "_" + part + "_rot_indices"]
        if skeleton["relaxed_hands_rest_pose"] is not None:
            entry["relaxed_hands_rest_pose_rots"] = skeleton["relaxed_hands_rest_pose"]
        skeleton_json[skeleton["key"]] = entry
    return {
        "generator": GENERATOR_ID,
        "format_version": 1,
        "provenance": provenance,
        "notes": [
            "neutral_joints are f32 (upstream stores f64; FK casts to the rotation dtype f32).",
            "The g1 rest_pose_local_rots are loaded by upstream SkeletonBase but never applied:",
            "kinematics.fk looks for rest_local_rots, which is never set.",
            "Bone order names define the canonical joint order (get_skel_slice / 77->30).",
            "Hips is the constraints-JSON alias for each skeleton's root joint.",
            "relaxed_hands_rest_pose_rots layout: 77 joints x 9 (row-major 3x3).",
            "soma30_to_soma77 joint slice layout: for joint k of somaskel30, the index in",
            "somaskel77 is slice[k].",
            "Not compiled into C++ (not needed by the constraint path): standard T-pose global",
            "rot offsets (BVH export only), bvh_neutral_joints, skinning data.",
        ],
        "skeletons": skeleton_json,
        "soma_conversion": soma_conversion,
    }


def read_upstream_version(upstream_root: pathlib.Path) -> str:
    pyproject = upstream_root / "pyproject.toml"
    if pyproject.is_file():
        try:
            import tomllib

            with open(pyproject, "rb") as handle:
                data = tomllib.load(handle)
            version = data.get("project", {}).get("version")
            if version:
                return str(version)
        except Exception:
            pass
    return "unknown"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate compiled-in skeleton tables for src/constraint.")
    parser.add_argument("--assets", type=pathlib.Path, default=DEFAULT_ASSETS, help="skeleton asset root")
    parser.add_argument("--upstream", type=pathlib.Path, default=upstream.DEFAULT_UPSTREAM, help="upstream-src root")
    parser.add_argument("--out-inc", type=pathlib.Path, default=DEFAULT_INC, help="generated .inc path")
    parser.add_argument("--out-json", type=pathlib.Path, default=DEFAULT_JSON, help="review JSON path")
    parser.add_argument("--check", action="store_true", help="do not write; exit nonzero if generated files are stale")
    args = parser.parse_args(argv)

    assets_root = args.assets.resolve()
    upstream_root = args.upstream.resolve()
    skeletons, build_info = upstream.build_skeletons(assets_root=assets_root, upstream_root=upstream_root)
    upstream.inject_soma77(skeletons[SOMA30_KEY], skeletons[SOMA77_KEY])

    skeleton_entries = []
    for class_name, folder, key, aliases in upstream.SKELETON_SPECS:
        skeleton_entries.append(extract_skeleton(key, skeletons[key], class_name, aliases))
    soma_conversion = extract_soma_conversion(skeletons)

    asset_files = {}
    for folder in sorted({spec[1] for spec in upstream.SKELETON_SPECS}):
        for path in sorted((assets_root / folder).rglob("*")):
            if path.is_file():
                asset_files[str(path.relative_to(assets_root))] = {
                    "bytes": path.stat().st_size,
                    "sha256": upstream.sha256_file(path),
                }
    substitutions = []
    for substitution in build_info["substitutions"]:
        asset_path = pathlib.Path(substitution["asset"])
        fallback_path = pathlib.Path(substitution["fallback"])
        try:
            asset_rel = str(asset_path.relative_to(assets_root))
        except ValueError:
            asset_rel = asset_path.name
        substitutions.append(
            {
                "asset": asset_rel,
                "fallback": "tools/asset_fallbacks/" + fallback_path.name,
                "fallback_sha256": substitution["fallback_sha256"],
            }
        )

    provenance = {
        "upstream_version": read_upstream_version(upstream_root),
        "assets_root": "assets/skeletons",
        "asset_files": asset_files,
        "fallback_substitutions": substitutions,
        "fk_source": "upstream kimodo/skeleton/{definitions,base,kinematics}.py (unmodified, imported)",
        "conversion_source": "upstream kimodo/skeleton/definitions.py SOMASkeleton30.to/from_SOMASkeleton77",
    }

    cpp_text = generate_cpp(skeleton_entries, soma_conversion, provenance)
    json_text = json.dumps(build_json(skeleton_entries, soma_conversion, provenance), indent=1) + NEWLINE

    if args.check:
        stale = []
        for path, text in ((args.out_inc, cpp_text), (args.out_json, json_text)):
            try:
                existing = path.read_text()
            except FileNotFoundError:
                stale.append(str(path) + ": missing")
                continue
            if existing != text:
                stale.append(str(path) + ": stale (regenerate with tools/gen_skeleton_data.py)")
        if stale:
            for message in stale:
                print(message, file=sys.stderr)
            return 1
        print("skeleton data is up to date")
        return 0

    args.out_inc.parent.mkdir(parents=True, exist_ok=True)
    args.out_inc.write_text(cpp_text)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json_text)
    total_joints = sum(entry["joint_count"] for entry in skeleton_entries)
    print("wrote " + str(args.out_inc) + " (" + str(args.out_inc.stat().st_size) + " bytes)")
    print("wrote " + str(args.out_json) + " (" + str(args.out_json.stat().st_size) + " bytes)")
    print("skeletons: " + ", ".join(entry["key"] for entry in skeleton_entries) + " (total " + str(total_joints) + " joints)")
    if substitutions:
        print("warning: used " + str(len(substitutions)) + " asset fallback(s): " + json.dumps(substitutions))
    else:
        print("assets: all skeleton files loaded from repo/assets directly (no fallbacks)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except GeneratorError as error:
        print("error: " + str(error), file=sys.stderr)
        sys.exit(2)
