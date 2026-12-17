# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Feature -> motion -> post-process -> SOMA-77 -> export orchestration.

This is the "C++ sampler -> upstream-equivalent motion" pipeline.  Every numeric
step delegates to the vendored upstream modules, exactly like
`kimodo/model/kimodo_model.py::Kimodo.__call__`:

1. `KimodoMotionRep.inverse(features, is_normalized=False)` -> output dict
   (`local_rot_mats`, `global_rot_mats`, `posed_joints`, `root_positions`,
   `smooth_root_pos`, `foot_contacts`, `global_root_heading`);
2. optional `post_process_motion(...)` (MotionCorrection C++ extension) which
   updates `local_rot_mats`, `root_positions`, `posed_joints`, `global_rot_mats`;
3. for SOMA models `SOMASkeleton30.output_to_SOMASkeleton77(...)` (77-joint local
   rotations + re-FK + foot contacts 4 -> 6);
4. exports via the vendored exporters (Kimodo NPZ / AMASS NPZ / SOMA BVH / G1 CSV).

Output file naming mirrors upstream `kimodo/scripts/generate.py` (single sample ->
one file per format; multiple samples -> a folder with `<stem>_00`, `_01`, ...).
"""

from __future__ import annotations

import inspect
import os
import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from kimodo.constraints import load_constraints_lst
from kimodo.exports.bvh import save_motion_bvh
from kimodo.exports.motion_io import save_kimodo_npz as _save_kimodo_npz
from kimodo.exports.mujoco import MujocoQposConverter
from kimodo.exports.smplx import AMASSConverter
from kimodo.optional_deps import motion_correction_available
from kimodo.postprocess import post_process_motion
from kimodo.skeleton import G1Skeleton34, SkeletonBase, SMPLXSkeleton22, SOMASkeleton30
from kimodo.skeleton.transforms import global_rots_to_local_rots
from kimodo.tools import save_json

from .errors import BridgeError, FeatureFormatError
from . import skeleton as skel
from .skeleton import (
    build_skeleton_for,
    fps_from_meta,
    get_motion_rep,
    is_g1_skeleton,
    is_smplx_skeleton,
    is_soma30_skeleton,
    is_soma_skeleton,
    motion_dim,
    skeleton_from_meta,
    stats_from_spec,
)

# Canonical output dict keys of upstream `Kimodo.__call__` (see
# kimodo/model/kimodo_model.py:534-560).  Upstream saves the raw inverse dict, so
# a Kimodo NPZ contains all eight keys, including posed_joints_norootpos.  The
# key intentionally keeps the SESSION joint count after SOMA 30->77 expansion
# (upstream's output_to_SOMASkeleton77 copies the dict and only replaces the
# 77-joint entries), which is why the bridge preserves it unchanged instead of
# recomputing it from the expanded rotations.
OUTPUT_KEYS: tuple[str, ...] = (
    "local_rot_mats",
    "global_rot_mats",
    "posed_joints",
    "posed_joints_norootpos",
    "root_positions",
    "smooth_root_pos",
    "foot_contacts",
    "global_root_heading",
)

SUPPORTED_FORMATS: tuple[str, ...] = ("kimodo", "amass", "bvh", "g1-csv")

_FORMAT_ALIASES = {
    "kimodo": "kimodo",
    "kimodo-npz": "kimodo",
    "kimodo_npz": "kimodo",
    "npz": "kimodo",
    "amass": "amass",
    "amass-npz": "amass",
    "amass_npz": "amass",
    "smplx": "amass",
    "bvh": "bvh",
    "soma-bvh": "bvh",
    "soma_bvh": "bvh",
    "g1-csv": "g1-csv",
    "g1_csv": "g1-csv",
    "g1": "g1-csv",
    "csv": "g1-csv",
    "mujoco": "g1-csv",
    "mujoco-qpos": "g1-csv",
    "mujoco_qpos": "g1-csv",
    "qpos": "g1-csv",
}


# --------------------------------------------------------------------------------------
# Features validation / decode
# --------------------------------------------------------------------------------------


def validate_features(
    features: np.ndarray | torch.Tensor | Sequence[Any],
    *,
    skeleton: SkeletonBase | str | int | None = None,
    frames: int | None = None,
    motion_dim_expected: int | None = None,
    allow_nonfinite: bool = False,
    context: str = "features",
) -> np.ndarray:
    """Validate/coerce a `[T, D]` unnormalized feature block to contiguous float32.

    Raises :class:`FeatureFormatError` with a precise message for wrong rank,
    shape mismatches (frames / motion dimension / skeleton) or non-finite values.
    """
    array = np.asarray(features)
    if array.ndim == 1 and array.size == 0:
        raise FeatureFormatError(f"{context}: empty features array")
    if array.ndim != 2:
        raise FeatureFormatError(
            f"{context}: expected a 2-D [frames, motion_dim] array, got shape {array.shape}"
        )
    if int(array.shape[0]) == 0:
        raise FeatureFormatError(
            f"{context}: expected at least one frame, got shape {array.shape}"
        )
    if int(array.shape[1]) == 0:
        raise FeatureFormatError(
            f"{context}: expected a non-empty feature dimension, got shape {array.shape}"
        )
    if not np.issubdtype(array.dtype, np.number):
        raise FeatureFormatError(f"{context}: expected a numeric array, got dtype {array.dtype}")
    array = np.ascontiguousarray(array.astype(np.float32, copy=False))

    if skeleton is not None and not isinstance(skeleton, SkeletonBase):
        skeleton = build_skeleton_for(skeleton)

    if frames is not None and int(frames) != int(array.shape[0]):
        raise FeatureFormatError(
            f"{context}: meta says frames={frames} but the feature array has {array.shape[0]} rows"
        )
    if motion_dim_expected is not None and int(motion_dim_expected) != int(array.shape[1]):
        raise FeatureFormatError(
            f"{context}: meta says motion_dim={motion_dim_expected} but the feature array has "
            f"{array.shape[1]} columns"
        )
    if skeleton is not None:
        expected = motion_dim(skeleton)
        if expected != int(array.shape[1]):
            raise FeatureFormatError(
                f"{context}: motion dimension {array.shape[1]} does not match D = 9 + 12*J = "
                f"{expected} for {skeleton.nbjoints} joints"
            )
    if not allow_nonfinite and not np.isfinite(array).all():
        bad = int(np.size(array) - np.count_nonzero(np.isfinite(array)))
        raise FeatureFormatError(f"{context}: contains {bad} non-finite value(s)")
    return array


def decode_features(
    features: np.ndarray | torch.Tensor | Sequence[Any],
    skeleton: SkeletonBase,
    fps: float = skel.SUPPORTED_FPS,
    *,
    is_normalized: bool = False,
    rep: Any | None = None,
    stats: Any | None = None,
    keep_extra: bool = False,
    context: str = "features",
) -> dict[str, torch.Tensor]:
    """Inverse the motion representation: features `[T,D]` -> upstream output dict.

    Delegates to the vendored `KimodoMotionRep.inverse`; no math is reimplemented.
    The input is unbatched (the C++ contract emits one `[T,D]` block per sample),
    so the returned tensors are unbatched too.
    """
    array = validate_features(features, skeleton=skeleton, context=context)
    if rep is None:
        rep = get_motion_rep(skeleton, fps, stats=stats if is_normalized else None)
    if is_normalized and getattr(rep, "stats", None) is None:
        raise FeatureFormatError(
            f"{context}: normalized features require normalization statistics; pass stats=... "
            "or set meta['stats'] / is_normalized=false"
        )
    tensor = torch.from_numpy(array).clone()
    inverse_kwargs: dict[str, Any] = {"is_normalized": bool(is_normalized)}
    if keep_extra:
        try:
            can_return_all = "return_all" in inspect.signature(rep.inverse).parameters
        except (TypeError, ValueError):  # pragma: no cover - defensive
            can_return_all = False
        if can_return_all:
            inverse_kwargs["return_all"] = True
    output = rep.inverse(tensor, **inverse_kwargs)
    if not isinstance(output, Mapping):  # pragma: no cover - defensive
        raise BridgeError(f"{context}: KimodoMotionRep.inverse returned an unexpected type")
    result = dict(output)
    if not keep_extra:
        result = {key: value for key, value in result.items() if key in OUTPUT_KEYS}
    _validate_output_shapes(result, skeleton, num_frames=array.shape[0], context=context)
    return result


def _validate_output_shapes(
    output: Mapping[str, Any],
    skeleton: SkeletonBase,
    *,
    num_frames: int,
    context: str = "output",
) -> None:
    expected: dict[str, tuple[int, ...]] = {
        "local_rot_mats": (num_frames, skeleton.nbjoints, 3, 3),
        "global_rot_mats": (num_frames, skeleton.nbjoints, 3, 3),
        "posed_joints": (num_frames, skeleton.nbjoints, 3),
        "posed_joints_norootpos": (num_frames, skeleton.nbjoints, 3),
        "root_positions": (num_frames, 3),
        "smooth_root_pos": (num_frames, 3),
        "foot_contacts": (num_frames, 4),
        "global_root_heading": (num_frames, 2),
    }
    for key, shape in expected.items():
        if key not in output:
            raise BridgeError(f"{context}: missing output key {key!r}")
        got = tuple(int(dim) for dim in output[key].shape)
        if got != shape:
            raise BridgeError(f"{context}: output key {key!r} has shape {got}, expected {shape}")
        if not torch.isfinite(output[key]).all():
            raise BridgeError(f"{context}: output key {key!r} contains non-finite values")


def load_constraints(
    constraints: str | os.PathLike[str] | Sequence[Mapping[str, Any]] | None,
    skeleton: SkeletonBase,
) -> list[Any]:
    """Load a constraints.json (or an already-parsed list) with the vendored loader.

    `skeleton` must be the SESSION skeleton (30 for SOMA, 34 for G1, 22 for SMPL-X),
    exactly like the model path; the vendored loader handles SOMA 30<->77 joint-count
    conversion for the constraint rotations internally.
    """
    if constraints is None:
        return []
    try:
        return list(load_constraints_lst(str(constraints) if isinstance(constraints, (str, os.PathLike)) else constraints, skeleton))
    except FileNotFoundError:
        raise
    except Exception as error:  # noqa: BLE001 - re-raise with context
        where = f" from {constraints}" if isinstance(constraints, (str, os.PathLike)) else ""
        raise BridgeError(f"failed to load constraints{where}: {error}") from error


def postprocess_available() -> bool:
    """True when the optional `motion_correction` C++ extension is importable."""
    return motion_correction_available()


def postprocess_output(
    output: Mapping[str, torch.Tensor],
    skeleton: SkeletonBase,
    constraint_lst: Sequence[Any] | None = None,
    *,
    contact_threshold: float = 0.5,
    root_margin: float = 0.04,
) -> dict[str, torch.Tensor]:
    """Apply upstream `post_process_motion` to one unbatched output dict.

    Delegates wholly to the vendored post-processing entry point (which itself
    calls the MotionCorrection C++ extension).  Returns a new dict with the keys
    upstream corrects: `local_rot_mats`, `root_positions`, `posed_joints`,
    `global_rot_mats` (foot contacts / smooth root / heading are unchanged).
    """
    if not postprocess_available():
        raise BridgeError(
            "motion post-processing requested but the optional 'motion_correction' extension "
            "is not importable. Install it with 'pip install -e python/MotionCorrection', "
            "or disable post-processing (--no-postprocess)."
        )
    missing = [key for key in ("local_rot_mats", "root_positions", "foot_contacts") if key not in output]
    if missing:
        raise BridgeError(f"post-processing needs output key(s) {missing}")
    local = output["local_rot_mats"]
    if local.dim() != 4:  # [T, J, 3, 3]
        raise BridgeError(f"post-processing expects unbatched output; got local_rot_mats {tuple(local.shape)}")
    if int(local.shape[0]) < 2:
        raise BridgeError(
            f"post-processing requires at least 2 frames; got {int(local.shape[0])} frame(s). "
            "Disable post-processing (--no-postprocess) or generate at least 2 frames."
        )
    corrected = post_process_motion(
        local.unsqueeze(0),
        output["root_positions"].unsqueeze(0),
        output["foot_contacts"].unsqueeze(0),
        skeleton,
        list(constraint_lst) if constraint_lst else constraint_lst,
        contact_threshold=contact_threshold,
        root_margin=root_margin,
    )
    result = dict(output)
    for key in ("local_rot_mats", "root_positions", "posed_joints", "global_rot_mats"):
        result[key] = corrected[key][0]
    return result


def expand_output(
    output: Mapping[str, torch.Tensor],
    session_skeleton: SkeletonBase,
    *,
    keep_extra: bool = False,
) -> tuple[dict[str, torch.Tensor], SkeletonBase]:
    """Expand SOMA-30 output to the 77-joint public form (upstream `output_to_SOMASkeleton77`).

    Returns `(output, export_skeleton)`; for non-SOMA30 skeletons the output is
    returned unchanged.  With `keep_extra=False` only the canonical output keys
    survive; `keep_extra=True` preserves any additional representation keys
    (for example `all_positions`).
    """
    selected = (
        dict(output)
        if keep_extra
        else {key: value for key, value in output.items() if key in OUTPUT_KEYS}
    )
    if is_soma30_skeleton(session_skeleton):
        expanded = session_skeleton.output_to_SOMASkeleton77(selected)
        return dict(expanded), session_skeleton.somaskel77
    return selected, session_skeleton


# --------------------------------------------------------------------------------------
# Per-sample processing
# --------------------------------------------------------------------------------------


@dataclass
class MotionOutput:
    """One decoded/corrected/expanded motion sample."""

    output: dict[str, torch.Tensor]
    session_skeleton: SkeletonBase
    skeleton: SkeletonBase
    fps: float
    postprocessed: bool = False
    features: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.output["local_rot_mats"].shape[0])

    @property
    def num_joints(self) -> int:
        return int(self.output["local_rot_mats"].shape[1])

    def to_numpy(self) -> dict[str, np.ndarray]:
        """Upstream-format numpy output dict (8 canonical keys)."""
        return {key: np.asarray(value.detach().cpu().numpy()) for key, value in self.output.items()}

    def batched(self) -> dict[str, torch.Tensor]:
        """Add a leading batch dimension (upstream converters expect `[B,...]`)."""
        return {
            key: (value.unsqueeze(0) if isinstance(value, torch.Tensor) else value)
            for key, value in self.output.items()
            if key in OUTPUT_KEYS
        }


def process_sample(
    features: np.ndarray | torch.Tensor | Sequence[Any],
    meta: Mapping[str, Any] | None = None,
    *,
    session_skeleton: SkeletonBase | str | int | None = None,
    constraints_path: str | os.PathLike[str] | None = None,
    constraint_lst: Sequence[Any] | None = None,
    postprocess: bool = True,
    contact_threshold: float = 0.5,
    root_margin: float = 0.04,
    fps: float | None = None,
    keep_extra: bool = False,
    context: str = "features",
) -> MotionOutput:
    """Full per-sample pipeline: features -> inverse -> postprocess -> SOMA-77 expansion.

    Args:
        features: unnormalized `[T, D]` features emitted by the C++ sampler.
        meta: the C++ `meta.json` dict (skeleton/joints/frames/motion_dim/fps/stats).
        session_skeleton: optional explicit session skeleton (default: from `meta`).
        constraints_path: constraints.json used both for post-processing targets
            and (in the C++ call) for conditioning.
        constraint_lst: pre-loaded constraint objects (wins over `constraints_path`).
        postprocess: run `post_process_motion` (foot-skate + constraint correction).
            For multi-prompt stitched sequences this is applied once to the whole
            sequence, whereas upstream post-processes each transition+segment
            separately (the limitation is also reported as a runtime warning).
        contact_threshold / root_margin: upstream post-processing parameters.
        fps: feature frame rate override (default: `meta['fps']` or 30).
    """
    meta = dict(meta or {})
    if session_skeleton is None:
        session_skeleton = skeleton_from_meta(meta)
    elif not isinstance(session_skeleton, SkeletonBase):
        session_skeleton = build_skeleton_for(session_skeleton)

    expected_dim = motion_dim(session_skeleton)
    array = validate_features(
        features,
        skeleton=session_skeleton,
        frames=meta.get("frames"),
        motion_dim_expected=meta.get("motion_dim"),
        context=context,
    )
    if "motion_dim" in meta and int(meta["motion_dim"]) != expected_dim:  # pragma: no cover - validate_features covers
        raise FeatureFormatError(f"meta motion_dim {meta['motion_dim']} != expected {expected_dim}")
    resolved_fps = float(fps) if fps is not None else fps_from_meta(meta)

    is_normalized = bool(meta.get("is_normalized", meta.get("normalized", False)))
    stats = None
    if is_normalized:
        stats = stats_from_spec(meta.get("stats"))
        if stats is None:
            raise FeatureFormatError(
                "meta says features are normalized (is_normalized=true) but contains no usable "
                "'stats' block; the C++ features contract requires unnormalized features "
                "(is_normalized=false) or self-describing stats"
            )

    output = decode_features(
        array,
        session_skeleton,
        resolved_fps,
        is_normalized=is_normalized,
        stats=stats,
        keep_extra=keep_extra,
        context=context,
    )

    processed = False
    if postprocess:
        segment_frames = meta.get("segment_frames")
        has_multiple_segments = (
            bool(meta.get("multi_prompt"))
            or (isinstance(segment_frames, (list, tuple)) and len(segment_frames) > 1)
        )
        if has_multiple_segments:
            warnings.warn(
                "multi-prompt post-processing is applied once to the full stitched sequence; "
                "upstream applies post_process_motion per transition+segment, so boundary "
                "frames can differ (documented bridge limitation).",
                UserWarning,
                stacklevel=2,
            )
        constraints = constraint_lst
        if constraints is None:
            constraints = load_constraints(constraints_path, session_skeleton)
        output = postprocess_output(
            output,
            session_skeleton,
            constraints,
            contact_threshold=contact_threshold,
            root_margin=root_margin,
        )
        processed = True

    output, export_skeleton = expand_output(output, session_skeleton, keep_extra=keep_extra)
    return MotionOutput(
        output=output,
        session_skeleton=session_skeleton,
        skeleton=export_skeleton,
        fps=resolved_fps,
        postprocessed=processed,
        features=array.copy(),
        meta=meta,
    )


def process_samples(
    samples: Sequence[Any],
    *,
    session_skeleton: SkeletonBase | str | int | None = None,
    constraints_path: str | os.PathLike[str] | None = None,
    constraint_lst: Sequence[Any] | None = None,
    postprocess: bool = True,
    contact_threshold: float = 0.5,
    root_margin: float = 0.04,
    fps: float | None = None,
) -> list[MotionOutput]:
    """Run :func:`process_sample` over a sequence of `(features, meta)` pairs.

    `samples` items may be `(features, meta)` tuples or objects with
    `.features`/`.meta` attributes (e.g. `kimodo_plus.backend.SampleFeatures`).
    Constraints are loaded once (skeleton-aware) and shared by all samples.
    """
    if not samples:
        raise BridgeError("no samples to process")
    records: list[tuple[Any, Mapping[str, Any] | None]] = []
    for sample in samples:
        if isinstance(sample, tuple) and len(sample) == 2:
            records.append((sample[0], sample[1]))
        else:
            records.append((sample.features, getattr(sample, "meta", None)))
    if session_skeleton is None:
        session_skeleton = skeleton_from_meta(records[0][1] or {})
    elif not isinstance(session_skeleton, SkeletonBase):
        session_skeleton = build_skeleton_for(session_skeleton)
    expected_skeleton_key = skel.canonical_skeleton_key(session_skeleton.name)
    expected_meta_fps: float | None = None
    for index, (_features, meta) in enumerate(records):
        if not isinstance(meta, Mapping):
            continue
        if meta.get("skeleton") is not None or meta.get("joints") is not None:
            try:
                meta_skeleton_key = skel.skeleton_key_from_meta(meta)
            except FeatureFormatError as error:
                raise FeatureFormatError(f"sample[{index}]: {error}") from error
            if meta_skeleton_key != expected_skeleton_key:
                raise FeatureFormatError(
                    f"sample[{index}] meta skeleton {meta_skeleton_key!r} does not match "
                    f"the session skeleton {expected_skeleton_key!r}"
                )
        if any(meta.get(key) is not None for key in ("fps", "frame_rate", "source_fps")):
            sample_fps = skel.fps_from_meta(meta)
            if expected_meta_fps is None:
                expected_meta_fps = sample_fps
            elif abs(sample_fps - expected_meta_fps) > 1e-9:
                raise FeatureFormatError(
                    f"sample[{index}] meta fps {sample_fps} does not match {expected_meta_fps}"
                )
    constraints = constraint_lst
    if constraints is None and constraints_path is not None:
        constraints = load_constraints(constraints_path, session_skeleton)

    outputs: list[MotionOutput] = []
    for index, (features, meta) in enumerate(records):
        outputs.append(
            process_sample(
                features,
                meta,
                session_skeleton=session_skeleton,
                constraint_lst=constraints,
                postprocess=postprocess,
                contact_threshold=contact_threshold,
                root_margin=root_margin,
                fps=fps,
                context=f"sample[{index}]",
            )
        )
    return outputs


def postprocess_default(resolved_model: str | None, no_postprocess: bool = False) -> bool:
    """Upstream generate.py post-processing default rule (generate.py:326).

    Post-processing defaults to ON for every non-G1 model; for G1 it is always OFF
    (upstream: "does not work well for this model"), and `--no-postprocess`
    disables it for the other models.
    """
    if resolved_model is not None and "g1" in str(resolved_model).lower():
        return False
    return not bool(no_postprocess)


# --------------------------------------------------------------------------------------
# Output naming / formats / saving (mirrors kimodo/scripts/generate.py)
# --------------------------------------------------------------------------------------


def _single_file_path(path: str, ext: str) -> str:
    """Upstream helper: path for a single output file (adds ext, creates parent dirs)."""
    if not path.endswith(ext):
        path = path.rstrip(os.sep) + ext
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


def _output_dir_and_path(path: str, default_base: str, ext: str) -> tuple[str, str, str]:
    """Upstream helper: output folder + default file path + base name for `_00` suffixes."""
    folder = os.path.splitext(path)[0] if os.path.splitext(path)[1] else path
    os.makedirs(folder, exist_ok=True)
    base_name = os.path.basename(folder.rstrip(os.sep))
    return folder, os.path.join(folder, default_base + ext), base_name


def normalize_formats(formats: Sequence[str] | None) -> list[str]:
    """Normalize a sequence of format names/aliases to canonical names (order preserved)."""
    if not formats:
        return []
    normalized: list[str] = []
    for item in formats:
        key = str(item).strip().lower()
        if key not in _FORMAT_ALIASES:
            raise ValueError(
                f"Unknown output format {item!r}; supported: {', '.join(SUPPORTED_FORMATS)} "
                f"and aliases {', '.join(sorted(_FORMAT_ALIASES))}"
            )
        canonical = _FORMAT_ALIASES[key]
        if canonical not in normalized:
            normalized.append(canonical)
    return normalized


def resolve_formats(
    model_name: str | None,
    export_skeleton: SkeletonBase,
    *,
    requested: Sequence[str] | None = None,
    bvh: bool = False,
) -> list[str]:
    """Resolve the output formats to write.

    Default behaviour mirrors upstream `kimodo/scripts/generate.py`:
    always Kimodo NPZ, plus AMASS NPZ only for `kimodo-smplx-rp` and G1 CSV only
    for `kimodo-g1-rp`; BVH only when `--bvh` is passed for SOMA skeletons.
    Explicit `requested` formats override the automatic set (but are still
    validated against the model skeleton).
    """
    if requested:
        formats = normalize_formats(requested)
        for fmt in formats:
            _check_format_supported(fmt, export_skeleton)
        if bvh and is_soma_skeleton(export_skeleton) and "bvh" not in formats:
            formats.append("bvh")
        return formats

    formats = ["kimodo"]
    if model_name is not None:
        if str(model_name) == "kimodo-smplx-rp":
            formats.append("amass")
        if str(model_name) == "kimodo-g1-rp":
            formats.append("g1-csv")
    else:
        if is_smplx_skeleton(export_skeleton):
            formats.append("amass")
        if is_g1_skeleton(export_skeleton):
            formats.append("g1-csv")
    if bvh and is_soma_skeleton(export_skeleton):
        formats.append("bvh")
    return formats


def _check_format_supported(fmt: str, export_skeleton: SkeletonBase) -> None:
    if fmt == "amass" and not is_smplx_skeleton(export_skeleton):
        raise ValueError(
            f"AMASS NPZ export requires a 22-joint SMPL-X output; the current output has "
            f"{export_skeleton.nbjoints} joints. Use --model kimodo-smplx-rp."
        )
    if fmt == "g1-csv" and not is_g1_skeleton(export_skeleton):
        raise ValueError(
            f"G1 CSV/qpos export requires a 34-joint G1 output; the current output has "
            f"{export_skeleton.nbjoints} joints. Use --model kimodo-g1-rp."
        )
    if fmt == "bvh" and not is_soma_skeleton(export_skeleton):
        raise ValueError(
            f"SOMA BVH export requires a SOMA skeleton; the current output has "
            f"{export_skeleton.nbjoints} joints."
        )


@dataclass
class SaveResult:
    """Paths written by :func:`save_outputs`."""

    formats: list[str] = field(default_factory=list)
    kimodo_npz: list[Path] = field(default_factory=list)
    amass_npz: list[Path] = field(default_factory=list)
    g1_csv: list[Path] = field(default_factory=list)
    bvh: list[Path] = field(default_factory=list)
    example_dirs: list[Path] = field(default_factory=list)

    def all_paths(self) -> list[Path]:
        return [
            *self.kimodo_npz,
            *self.amass_npz,
            *self.g1_csv,
            *self.bvh,
            *self.example_dirs,
        ]


def save_kimodo_npz(path: str | os.PathLike[str], motion: MotionOutput | Mapping[str, Any]) -> Path:
    """Save a Kimodo NPZ (the 8 upstream canonical keys) via the vendored writer.

    Like `numpy.savez`, a path without the `.npz` suffix gets one appended; the
    returned Path is the file actually written.
    """
    out_path = Path(path)
    if not str(out_path).endswith(".npz"):
        out_path = Path(str(out_path) + ".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = motion.to_numpy() if isinstance(motion, MotionOutput) else dict(motion)
    payload = {key: value for key, value in payload.items() if key in OUTPUT_KEYS and value is not None}
    _save_kimodo_npz(str(out_path), payload)
    return out_path


def save_amass_npz(
    path: str | os.PathLike[str],
    motion: MotionOutput,
) -> Path:
    """Save an AMASS/SMPL-X NPZ via the vendored `AMASSConverter` (22-joint output only)."""
    skeleton = motion.skeleton
    if not is_smplx_skeleton(skeleton):
        raise ValueError(f"AMASS export requires a 22-joint SMPL-X skeleton, got {skeleton.nbjoints} joints")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    converter = AMASSConverter(fps=motion.fps, skeleton=skeleton)
    converter.convert_save_npz(motion.batched(), str(out_path))
    return out_path


def save_g1_csv(path: str | os.PathLike[str], motion: MotionOutput) -> Path:
    """Save a G1 MuJoCo qpos CSV via the vendored `MujocoQposConverter`."""
    skeleton = motion.skeleton
    if not is_g1_skeleton(skeleton):
        raise ValueError(f"G1 CSV export requires a 34-joint G1 skeleton, got {skeleton.nbjoints} joints")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    converter = MujocoQposConverter(skeleton)
    qpos = converter.dict_to_qpos(motion.batched(), device=str(skeleton.neutral_joints.device))
    converter.save_csv(qpos, str(out_path))
    return out_path


def save_bvh(
    path: str | os.PathLike[str],
    motion: MotionOutput,
    *,
    standard_tpose: bool = False,
) -> Path:
    """Save a SOMA BVH via the vendored writer (global rotations -> local, 77 joints)."""
    skeleton = motion.skeleton
    if not is_soma_skeleton(skeleton):
        raise ValueError(f"BVH export requires a SOMA skeleton, got {skeleton.nbjoints} joints")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joints_pos = motion.output["posed_joints"]
    joints_rot = motion.output["global_rot_mats"]
    local_rot_mats = global_rots_to_local_rots(joints_rot, skeleton)
    root_positions = joints_pos[:, skeleton.root_idx, :]
    try:
        save_motion_bvh(
            str(out_path),
            local_rot_mats,
            root_positions,
            skeleton=skeleton,
            fps=motion.fps,
            standard_tpose=standard_tpose,
        )
    except ImportError as error:  # bvhio missing
        raise BridgeError(
            "BVH export requires the optional 'bvhio' package "
            "(pip install bvhio); render with --format kimodo/amass/g1-csv instead."
        ) from error
    return out_path


def save_outputs(
    outputs: Sequence[MotionOutput],
    output_stem: str,
    *,
    model_name: str | None = None,
    formats: Sequence[str] | None = None,
    bvh: bool = False,
    bvh_standard_tpose: bool = False,
    save_example_dir: bool = False,
    constraints_path: str | os.PathLike[str] | None = None,
    example_meta: Mapping[str, Any] | None = None,
    verbose: bool = False,
) -> SaveResult:
    """Save all samples in the upstream generate.py naming scheme.

    Args:
        outputs: processed samples (same skeleton/fps).
        output_stem: upstream `--output` value.
        model_name: resolved model short key (controls the automatic format set).
        formats: optional explicit format subset/override (canonical or alias names).
        bvh: upstream `--bvh` flag (SOMA only).
        bvh_standard_tpose: upstream `--bvh_standard_tpose`.
        save_example_dir: upstream `--save_example_dir`.
        constraints_path: copied into demo-style example dirs.
        example_meta: meta.json payload for example dirs.
    """
    if not outputs:
        raise ValueError("save_outputs requires at least one MotionOutput")
    export_skeleton = outputs[0].skeleton
    fps = outputs[0].fps
    reference_layout = {
        key: (tuple(value.shape)[1:], value.dtype)
        for key, value in outputs[0].output.items()
        if key in OUTPUT_KEYS
    }
    for index, item in enumerate(outputs[1:], start=1):
        if type(item.skeleton) is not type(export_skeleton):
            raise ValueError(
                f"save_outputs: sample {index} uses skeleton type {type(item.skeleton).__name__}, "
                f"expected {type(export_skeleton).__name__}"
            )
        if item.skeleton.nbjoints != export_skeleton.nbjoints:
            raise ValueError(f"save_outputs: sample {index} has {item.skeleton.nbjoints} joints, expected {export_skeleton.nbjoints}")
        if abs(item.fps - fps) > 1e-9:
            raise ValueError(f"save_outputs: sample {index} has fps {item.fps}, expected {fps}")
        sample_layout = {
            key: (tuple(value.shape)[1:], value.dtype)
            for key, value in item.output.items()
            if key in OUTPUT_KEYS
        }
        if set(sample_layout) != set(reference_layout):
            raise ValueError(
                f"save_outputs: sample {index} has output keys {sorted(sample_layout)}, "
                f"expected {sorted(reference_layout)}"
            )
        for key, (expected_tail_shape, expected_dtype) in reference_layout.items():
            tail_shape, dtype = sample_layout[key]
            if tail_shape != expected_tail_shape or dtype != expected_dtype:
                raise ValueError(
                    f"save_outputs: sample {index} output {key!r} has trailing shape "
                    f"{tail_shape} / dtype {dtype}, expected {expected_tail_shape} / {expected_dtype}"
                )

    formats = resolve_formats(model_name, export_skeleton, requested=formats, bvh=bvh)
    n_samples = len(outputs)
    stem = str(output_stem)
    result = SaveResult(formats=list(formats))

    if "kimodo" in formats:
        if n_samples == 1:
            path = _single_file_path(stem, ".npz")
            result.kimodo_npz.append(save_kimodo_npz(path, outputs[0]))
        else:
            folder, _, base_name = _output_dir_and_path(stem, "motion", ".npz")
            for index, motion in enumerate(outputs):
                path = os.path.join(folder, f"{base_name}_{index:02d}.npz")
                result.kimodo_npz.append(save_kimodo_npz(path, motion))

    if "amass" in formats:
        if n_samples == 1:
            path = _single_file_path(stem + "_amass", ".npz")
            result.amass_npz.append(save_amass_npz(path, outputs[0]))
        else:
            folder, _, _ = _output_dir_and_path(stem, "amass", ".npz")
            for index, motion in enumerate(outputs):
                path = os.path.join(folder, f"amass_{index:02d}.npz")
                result.amass_npz.append(save_amass_npz(path, motion))

    if "g1-csv" in formats:
        if n_samples == 1:
            path = _single_file_path(stem, ".csv")
            result.g1_csv.append(save_g1_csv(path, outputs[0]))
        else:
            folder, _, base_name = _output_dir_and_path(stem, "qpos", ".csv")
            for index, motion in enumerate(outputs):
                path = os.path.join(folder, f"{base_name}_{index:02d}.csv")
                result.g1_csv.append(save_g1_csv(path, motion))

    if "bvh" in formats:
        if n_samples == 1:
            path = _single_file_path(stem, ".bvh")
            result.bvh.append(save_bvh(path, outputs[0], standard_tpose=bvh_standard_tpose))
        else:
            folder, _, base_name = _output_dir_and_path(stem, "motion", ".bvh")
            for index, motion in enumerate(outputs):
                path = os.path.join(folder, f"{base_name}_{index:02d}.bvh")
                result.bvh.append(save_bvh(path, motion, standard_tpose=bvh_standard_tpose))

    if save_example_dir:
        result.example_dirs.extend(
            _save_example_dirs(
                outputs,
                stem,
                constraints_path=constraints_path,
                example_meta=example_meta or {},
            )
        )
    if verbose:
        for path in result.all_paths():
            print(f"  wrote {path}")
    return result


def _save_example_dirs(
    outputs: Sequence[MotionOutput],
    output_stem: str,
    *,
    constraints_path: str | os.PathLike[str] | None,
    example_meta: Mapping[str, Any],
) -> list[Path]:
    """Upstream `--save_example_dir` layout: motion.npz + constraints.json + meta.json."""
    output_stem_no_ext = os.path.splitext(str(output_stem))[0].rstrip(os.sep)
    base_name = os.path.basename(output_stem_no_ext)
    n_samples = len(outputs)
    if n_samples == 1:
        example_dirs = [output_stem_no_ext + "_example"]
    else:
        parent_dir = output_stem_no_ext + "_examples"
        if os.path.exists(parent_dir):
            raise FileExistsError(f"Example directory already exists: {parent_dir}")
        os.makedirs(parent_dir)
        example_dirs = [
            os.path.join(parent_dir, f"{base_name}_example_{index:02d}") for index in range(n_samples)
        ]
    written: list[Path] = []
    for index, (example_dir, motion) in enumerate(zip(example_dirs, outputs)):
        if os.path.exists(example_dir):
            raise FileExistsError(f"Example directory already exists: {example_dir}")
        os.makedirs(example_dir)
        save_kimodo_npz(os.path.join(example_dir, "motion.npz"), motion)
        if constraints_path is not None and os.path.exists(os.fspath(constraints_path)):
            shutil.copy2(os.fspath(constraints_path), os.path.join(example_dir, "constraints.json"))
        save_json(os.path.join(example_dir, "meta.json"), dict(example_meta))
        written.append(Path(example_dir))
    return written


# Backwards/forwards-compatible re-exports used by tests and custom callers.
__all__ = [
    "OUTPUT_KEYS",
    "SUPPORTED_FORMATS",
    "MotionOutput",
    "SaveResult",
    "validate_features",
    "decode_features",
    "load_constraints",
    "postprocess_available",
    "postprocess_output",
    "postprocess_default",
    "expand_output",
    "process_sample",
    "process_samples",
    "normalize_formats",
    "resolve_formats",
    "save_kimodo_npz",
    "save_amass_npz",
    "save_g1_csv",
    "save_bvh",
    "save_outputs",
    "G1Skeleton34",
    "SMPLXSkeleton22",
    "SOMASkeleton30",
]
