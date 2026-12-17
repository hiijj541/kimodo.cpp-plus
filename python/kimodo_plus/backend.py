# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""C++ generation backend adapter: discover the CLI, call it, load `features.f32` + `meta.json`.

Contract (documented in `python/README_BRIDGE.md`, coordinated with T8/T11):

The C++ generation CLI must be able to emit the **unnormalized** motion-representation
features `[T, D]` produced by the sampler, row-major little-endian float32, plus a
`meta.json` describing them.  Two CLI shapes are supported, auto-detected from
`--help`:

* **flag style** -- the CLI advertises `--features-out` (or alias) plus prompt/frames
  flags.  Preferred.
* **positional style** -- the legacy kimodo.cpp CLI
  `kmd-generate MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR`
  (optionally with `--sequence ...`) extended with `--features-out DIR`.
  Adapter appends the feature/meta/constraints flags after the positional arguments.

A user-provided `command_template` (string or argv sequence) can bind any other CLI
without code changes; placeholders are listed on :data:`TEMPLATE_PLACEHOLDERS`.

After the subprocess exits successfully, the adapter locates the feature files
(`features.f32` or `features_XX.f32` for `num_samples > 1`) and their metas, validates
them against the expected skeleton/dimension, and returns
:class:`SampleFeatures` objects.  A `meta.json` is mandatory per the contract; as a
documented degradation, the adapter can reconstruct it when the requested model
skeleton and frame count are known.

:class:`MockBackend` replays precomputed feature fixtures and is used by the CLI
(`--features DIR`) and the test-suite so the whole Python pipeline is testable
without GGUF weights or a built C++ binary.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import string
import shutil
import subprocess
import tempfile
import time
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .errors import (
    BackendContractError,
    BackendDiscoveryError,
    BackendExecutionError,
    FeatureFormatError,
)
from .skeleton import SUPPORTED_FPS, canonical_skeleton_key, skeleton_nbjoints

FEATURES_FORMAT = "kimodo-motion-features-v1"
DEFAULT_BINARY_NAMES: tuple[str, ...] = ("kmd-generate", "kimodo-generate", "kmd_generate", "kimodo")
DEFAULT_TIMEOUT_SECONDS = 3600.0
_HELP_OPTION_RE = re.compile(r"(?<![\w-])(--[A-Za-z][A-Za-z0-9_-]*)")
_MAX_STDERR_TAIL = 4000

# Logical option -> accepted CLI spellings (order = preference).
OPTION_ALIASES: dict[str, tuple[str, ...]] = {
    "model": ("--model",),
    "gguf": ("--gguf", "--motion-gguf", "--model-path", "--motion"),
    "text_bundle": ("--text-bundle", "--text_bundle", "--text-encoder", "--llm", "--llm-bundle"),
    # T8's CLI uses "--text STRING" (inline) and "--prompt FILE" (file); keep them distinct so
    # the bridge never passes a text string where a filename is expected.
    "prompt": ("--text", "--texts", "--prompt-text"),
    "prompt_file": ("--prompt", "--prompt-file", "--prompt_file", "--text-file", "--text_file"),
    "frames": ("--frames", "--num-frames", "--num_frames", "--n-frames"),
    # per-segment / per-sample frame-count list (T8b multi-prompt: one count per segment)
    "frames_list": ("--num-frames", "--num_frames"),
    "multi_prompt": ("--multi-prompt", "--multi_prompt"),
    "steps": ("--steps", "--diffusion-steps", "--diffusion_steps", "--num-diffusion-steps"),
    "seed": ("--seed",),
    "cfg_type": ("--cfg-type", "--cfg_type"),
    "cfg_weight": ("--cfg-weight", "--cfg_weight", "--cfg"),
    "text_cfg": ("--text-cfg", "--text-cfg-weight", "--text_cfg", "--text-weight"),
    "constraint_cfg": ("--constraint-cfg", "--constraint-cfg-weight", "--constraint_cfg", "--constraint-weight"),
    "constraints": ("--constraints", "--constraint-file", "--constraints-file", "--constraint"),
    "first_heading": ("--first-heading-angle", "--first_heading_angle", "--first-heading"),
    "num_samples": ("--num-samples", "--num_samples"),
    "transition": ("--num-transition-frames", "--num_transition_frames"),
    "embedding": ("--embedding", "--embedding-file"),
    "features_out": ("--features-out", "--features_out", "--features-dir", "--features-output", "--features_out_dir"),
    "meta_out": ("--meta-out", "--meta_out", "--features-meta"),
    "output": ("--output", "--output-dir", "--out", "--output_dir"),
    "sequence": ("--sequence",),
}

TEMPLATE_PLACEHOLDERS: tuple[str, ...] = (
    "binary",
    "model",
    "model_path",
    "gguf",
    "text_bundle",
    "prompt",
    "texts_joined",
    "prompt_file",
    "frames",
    "frames_csv",
    "steps",
    "seed",
    "effective_seed",
    "constraints",
    "cfg_type",
    "cfg_weight",
    "text_cfg",
    "constraint_cfg",
    "first_heading_angle",
    "num_samples",
    "num_transition_frames",
    "embedding",
    "features_out",
    "meta_out",
    "output_dir",
)


class _TemplateDict(dict):
    """format_map helper that turns missing placeholders into a clear contract error."""

    def __missing__(self, key: str):  # type: ignore[override]
        raise BackendContractError(
            f"command template references unknown placeholder {{{key}}}; available: "
            + ", ".join("{" + name + "}" for name in TEMPLATE_PLACEHOLDERS)
        )


# --------------------------------------------------------------------------------------
# features / meta IO
# --------------------------------------------------------------------------------------


@dataclass
class SampleFeatures:
    """One sample of unnormalized motion features plus its C++ meta dict."""

    features: np.ndarray  # [T, D] float32, unnormalized
    meta: dict[str, Any] = field(default_factory=dict)
    index: int = 0
    features_path: Path | None = None
    meta_path: Path | None = None

    @property
    def frames(self) -> int:
        return int(self.features.shape[0])

    @property
    def motion_dim(self) -> int:
        return int(self.features.shape[1])

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"SampleFeatures(index={self.index}, shape={tuple(self.features.shape)}, "
            f"skeleton={self.meta.get('skeleton')!r})"
        )


def _describe_dir(directory: Path, max_entries: int = 12) -> str:
    try:
        entries = sorted(entry.name for entry in directory.iterdir())
    except OSError:
        return "<unreadable>"
    if not entries:
        return "<empty>"
    shown = entries[:max_entries]
    suffix = "" if len(entries) <= max_entries else f", ... ({len(entries)} entries)"
    return ", ".join(shown) + suffix


def find_features_files(
    root: str | os.PathLike[str],
    *,
    num_samples: int | None = None,
) -> list[Path]:
    """Find feature files in a directory (or return a single feature file path).

    Recognized layouts (per the documented C++ contract):
      - `DIR/features.f32` (single sample),
      - `DIR/features_00.f32`, `DIR/features_01.f32`, ... (one per sample),
      - any `*.f32` whose name contains "feature" (single sample fallback),
      - the same patterns recursively if the CLI wrote into a subdirectory.

    When `num_samples` is greater than one the numbered per-sample layout wins
    over a leftover single-sample `features.f32`; a residual single file next
    to numbered files is reported with a warning instead of being mistaken for
    the output of the run.
    """
    path = Path(root)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FeatureFormatError(f"feature output path does not exist: {path}")
    single = path / "features.f32"
    numbered = [
        item
        for item in path.glob("features_*.f32")
        if re.fullmatch(r"features_\d+\.f32", item.name) and item.is_file()
    ]
    if numbered:
        numbered.sort(key=lambda item: int(re.search(r"_(\d+)\.f32$", item.name).group(1)))  # type: ignore[union-attr]
    is_multi_sample = num_samples is not None and int(num_samples) > 1
    if is_multi_sample:
        if numbered:
            if single.is_file():
                warnings.warn(
                    f"ignoring residual single-sample feature file {single} in {path}: "
                    f"{len(numbered)} numbered per-sample files were found for "
                    f"num_samples={num_samples}",
                    UserWarning,
                    stacklevel=2,
                )
            return numbered
        if single.is_file():
            return [single]
    elif single.is_file():
        return [single]
    elif numbered:
        return numbered
    loose = sorted(item for item in path.glob("*.f32") if item.is_file() and "feature" in item.name.lower())
    if loose:
        return loose
    nested = sorted(
        item for item in path.rglob("*.f32") if item.is_file() and "feature" in item.name.lower()
    )
    if nested:
        return nested
    return []


_STALE_FEATURE_OUTPUT_RE = re.compile(
    r"^(?:features\.f32|features_\d+\.f32|meta\.json|meta_\d+\.json|meta\d+\.json|features_\d+\.json)$"
)


def _remove_stale_feature_outputs(features_dir: Path) -> list[Path]:
    """Remove contract-named feature/meta files left in a reused output directory.

    Only files that belong to the documented feature-output naming contract are
    removed; unrelated user files in the directory are left untouched.
    """
    removed: list[Path] = []
    try:
        entries = list(features_dir.iterdir())
    except OSError:
        return removed
    for entry in entries:
        if entry.is_file() and _STALE_FEATURE_OUTPUT_RE.fullmatch(entry.name):
            try:
                entry.unlink()
                removed.append(entry)
            except OSError:
                continue
    return removed


def _meta_candidates(features_path: Path) -> list[Path]:
    parent = features_path.parent
    stem = features_path.stem  # features | features_00
    candidates: list[Path] = []
    suffix_match = re.search(r"_(\d+)$", stem)
    if suffix_match:
        number = suffix_match.group(1)
        candidates += [
            parent / f"meta_{number}.json",
            parent / f"meta{number}.json",
            parent / f"{stem}.json",
        ]
    candidates.append(parent / "meta.json")
    return candidates


def read_meta_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a `meta.json` and ensure it is a JSON object."""
    meta_path = Path(path)
    try:
        with open(meta_path, encoding="utf-8") as handle:
            meta = json.load(handle)
    except json.JSONDecodeError as error:
        raise FeatureFormatError(f"invalid JSON in meta file {meta_path}: {error}") from error
    if not isinstance(meta, dict):
        raise FeatureFormatError(f"meta file {meta_path} must contain a JSON object")
    return meta


def read_feature_file(
    path: str | os.PathLike[str],
    *,
    frames: int | None = None,
    motion_dim_value: int | None = None,
    context: str | None = None,
) -> np.ndarray:
    """Read a raw little-endian float32 feature file and reshape it to `[T, D]`."""
    features_path = Path(path)
    if not features_path.is_file():
        raise FeatureFormatError(f"feature file does not exist: {features_path}")
    array = np.fromfile(features_path, dtype="<f4")
    if array.size == 0:
        raise FeatureFormatError(f"feature file is empty: {features_path}")
    if frames is not None and motion_dim_value is not None:
        expected = int(frames) * int(motion_dim_value)
        if array.size != expected:
            raise FeatureFormatError(
                f"{context or features_path}: file has {array.size} float32 values but meta implies "
                f"{frames} frames x {motion_dim_value} dim = {expected}"
            )
        return array.reshape(int(frames), int(motion_dim_value))
    if motion_dim_value is not None:
        dim = int(motion_dim_value)
        if array.size % dim != 0:
            raise FeatureFormatError(
                f"{context or features_path}: {array.size} values are not divisible by motion_dim={dim}"
            )
        return array.reshape(array.size // dim, dim)
    if frames is not None:
        count = int(frames)
        if count <= 0 or array.size % count != 0:
            raise FeatureFormatError(
                f"{context or features_path}: {array.size} values cannot be split into {count} frames"
            )
        return array.reshape(count, array.size // count)
    raise FeatureFormatError(
        f"{context or features_path}: cannot reshape features without meta 'frames'/'motion_dim'"
    )


def _infer_frames_and_dim(
    file_path: Path,
    meta: Mapping[str, Any],
    *,
    expected_joints: int | None,
) -> tuple[int, int]:
    """Infer frames/motion_dim from meta, filling gaps from the file size."""
    num_values = file_path.stat().st_size // 4
    frames = meta.get("frames")
    dim = meta.get("motion_dim")
    if dim is None and meta.get("joints") is not None:
        dim = 9 + 12 * int(meta["joints"])
    if dim is None and expected_joints is not None:
        dim = 9 + 12 * int(expected_joints)
    frames = int(frames) if frames is not None else None
    dim = int(dim) if dim is not None else None
    if dim is None and frames is not None:
        if frames <= 0 or num_values % frames != 0:
            raise FeatureFormatError(
                f"{file_path}: {num_values} float32 values cannot be split into {frames} frames"
            )
        dim = num_values // frames
    if frames is None and dim is not None:
        if dim <= 0 or num_values % dim != 0:
            raise FeatureFormatError(
                f"{file_path}: {num_values} float32 values are not divisible by motion_dim={dim}"
            )
        frames = num_values // dim
    if frames is None or dim is None:
        raise FeatureFormatError(
            f"{file_path}: cannot determine frames/motion_dim (meta has neither frames nor "
            "motion_dim/joints and no expected skeleton was provided)"
        )
    return frames, dim


def _synthesize_meta(
    *,
    frames: int,
    motion_dim_value: int,
    skeleton_key: str | None,
    joints: int | None,
    fps: float = SUPPORTED_FPS,
    source: str = "synthesized",
) -> dict[str, Any]:
    if joints is None:
        if skeleton_key is not None:
            joints = skeleton_nbjoints(skeleton_key)
        else:
            joints = (motion_dim_value - 9) // 12
    if skeleton_key is None:
        skeleton_key = canonical_skeleton_key(joints)
    return {
        "format": FEATURES_FORMAT,
        "frames": int(frames),
        "motion_dim": int(motion_dim_value),
        "joints": int(joints),
        "skeleton": skeleton_key,
        "fps": float(fps),
        "is_normalized": False,
        "_meta_source": source,
    }


def load_features_dir(
    root: str | os.PathLike[str],
    *,
    num_samples: int | None = None,
    expected_skeleton: str | int | None = None,
    fallback_fps: float | None = None,
    allow_missing_meta: bool = True,
) -> list[SampleFeatures]:
    """Load every feature/meta sample from a C++ output directory (or a single feature file).

    Args:
        root: directory written by the C++ CLI, or a `features*.f32` file path.
        num_samples: expected number of samples (validated when given).
        expected_skeleton: fallback skeleton used to reconstruct a missing meta.
        fallback_fps: fps used for reconstructed metas.
        allow_missing_meta: when True (default) a missing meta is reconstructed from
            `expected_skeleton` + file size (documented degradation); otherwise a
            :class:`FeatureFormatError` is raised.
    """
    root_path = Path(root)
    files = find_features_files(root_path, num_samples=num_samples)
    if not files:
        where = _describe_dir(root_path) if root_path.is_dir() else "<not a directory>"
        raise FeatureFormatError(
            f"no features file found under {root_path} (contents: {where}); expected "
            "features.f32 or features_XX.f32 written by the C++ CLI's --features-out flag"
        )

    expected_joints: int | None = None
    if expected_skeleton is not None:
        expected_joints = skeleton_nbjoints(expected_skeleton)

    samples: list[SampleFeatures] = []
    for index, features_path in enumerate(files):
        meta_path: Path | None = None
        meta: dict[str, Any] | None = None
        for candidate in _meta_candidates(features_path):
            if candidate.is_file():
                meta_path = candidate
                meta = read_meta_file(candidate)
                break
        if meta is None:
            if not allow_missing_meta:
                raise FeatureFormatError(
                    f"missing meta.json for {features_path} (looked for "
                    + ", ".join(str(candidate) for candidate in _meta_candidates(features_path))
                    + "); the C++ --features-out contract requires meta.json"
                )
            if expected_joints is None:
                raise FeatureFormatError(
                    f"missing meta.json for {features_path} and no expected skeleton was provided "
                    "to reconstruct it"
                )
            frames, dim = _infer_frames_and_dim(
                features_path, {"joints": expected_joints}, expected_joints=expected_joints
            )
            meta = _synthesize_meta(
                frames=frames,
                motion_dim_value=dim,
                skeleton_key=None,
                joints=expected_joints,
                fps=fallback_fps or SUPPORTED_FPS,
            )
            warnings.warn(
                f"features meta.json missing for {features_path}; reconstructed "
                f"frames={frames}, motion_dim={dim}, joints={expected_joints}. "
                "For T11: make the C++ CLI always write meta.json next to features.f32.",
                UserWarning,
                stacklevel=2,
            )
        else:
            if "motion_dim" not in meta and meta.get("joints") is None and expected_joints is not None:
                meta = dict(meta)
                meta["motion_dim"] = 9 + 12 * expected_joints

        frames, dim = _infer_frames_and_dim(
            features_path,
            meta,
            expected_joints=expected_joints if meta.get("joints") is None else None,
        )
        joints_for_dimension = meta.get("joints")
        if joints_for_dimension is None and expected_joints is not None:
            joints_for_dimension = expected_joints
        if joints_for_dimension is not None:
            expected_dim = 9 + 12 * int(joints_for_dimension)
            if int(dim) != expected_dim:
                raise FeatureFormatError(
                    f"{features_path}: motion_dim={dim} does not match "
                    f"9 + 12 * joints={expected_dim} (joints={joints_for_dimension})"
                )
        if "frames" not in meta:
            meta["frames"] = frames
        if "motion_dim" not in meta:
            meta["motion_dim"] = dim
        if expected_joints is not None and "joints" not in meta:
            meta["joints"] = expected_joints
        if expected_joints is not None and int(meta["joints"]) != expected_joints:
            raise FeatureFormatError(
                f"{features_path}: meta joints={meta['joints']} does not match expected "
                f"{expected_joints} for the selected model"
            )
        if expected_skeleton is not None and "skeleton" not in meta:
            meta["skeleton"] = canonical_skeleton_key(expected_skeleton)
        elif expected_skeleton is not None and meta.get("skeleton") is not None:
            try:
                meta_key = canonical_skeleton_key(str(meta["skeleton"]))
            except ValueError:
                meta_key = None
            if meta_key is not None and meta_key != canonical_skeleton_key(expected_skeleton):
                raise FeatureFormatError(
                    f"{features_path}: meta skeleton {meta['skeleton']!r} ({meta_key}) does not match "
                    f"the selected model skeleton {canonical_skeleton_key(expected_skeleton)}"
                )
        if meta.get("fps") is None:
            meta["fps"] = float(fallback_fps or SUPPORTED_FPS)
        meta.setdefault("is_normalized", meta.get("normalized", False))

        features = read_feature_file(features_path, frames=frames, motion_dim_value=dim)
        if not np.isfinite(features).all():
            raise FeatureFormatError(f"{features_path}: features contain non-finite values")
        samples.append(
            SampleFeatures(
                features=features,
                meta=meta,
                index=index,
                features_path=features_path,
                meta_path=meta_path,
            )
        )

    if num_samples is not None and len(samples) != int(num_samples):
        raise FeatureFormatError(
            f"expected {num_samples} sample feature file(s) for num_samples={num_samples}, "
            f"found {len(samples)} under {root_path} ({[path.name for path in files]}). "
            "A reused --cpp-output-dir can contain residual feature files from an earlier run; "
            "use a fresh directory or remove leftover features.f32/features_XX.f32 files."
        )
    return samples


def save_features_fixture(
    directory: str | os.PathLike[str],
    samples: Sequence[SampleFeatures | tuple[np.ndarray, Mapping[str, Any]]],
    *,
    write_numbered: bool | None = None,
) -> list[Path]:
    """Write feature/meta fixtures in the C++ contract layout (used by tests and `--features`).

    With one sample the canonical `features.f32` + `meta.json` names are used; with
    more, `features_XX.f32` + `meta_XX.json` are written.
    """
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[np.ndarray, dict[str, Any]]] = []
    for sample in samples:
        if isinstance(sample, tuple):
            features, meta = sample
        else:
            features, meta = sample.features, sample.meta
        entries.append((np.asarray(features, dtype=np.float32), dict(meta)))
    if write_numbered is None:
        write_numbered = len(entries) > 1
    written: list[Path] = []
    for index, (features, meta) in enumerate(entries):
        suffix = f"_{index:02d}" if write_numbered else ""
        feature_path = out_dir / f"features{suffix}.f32"
        meta_path = out_dir / f"meta{suffix}.json"
        features.astype("<f4").tofile(feature_path)
        meta = dict(meta)
        meta.setdefault("frames", int(features.shape[0]))
        meta.setdefault("motion_dim", int(features.shape[1]))
        meta.setdefault("format", FEATURES_FORMAT)
        meta.setdefault("is_normalized", False)
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        written.extend([feature_path, meta_path])
    return written


# --------------------------------------------------------------------------------------
# Generation request / result
# --------------------------------------------------------------------------------------


@dataclass
class GenerationRequest:
    """Everything the different backends need in order to produce `[T,D]` features."""

    segments: tuple[tuple[str, int], ...] = ()
    # Frame count for embedding-only requests (no prompt segment); ignored otherwise.
    frames: int | None = None
    steps: int = 100
    seed: int | None = None
    model: str | None = None
    model_path: str | None = None
    text_bundle: str | None = None
    embedding: str | None = None
    constraints_path: str | None = None
    cfg_type: str | None = None
    cfg_weights: tuple[float, ...] | None = None
    first_heading_angle: float = 0.0
    num_samples: int = 1
    num_transition_frames: int = 5
    output_dir: str | None = None
    expected_skeleton: str | None = None
    expected_joints: int | None = None
    fps: float | None = None
    extra_args: tuple[str, ...] = ()
    timeout: float | None = None
    env: dict[str, str] = field(default_factory=dict)
    keep_output: bool = False
    workdir: str | None = None

    @property
    def texts(self) -> list[str]:
        return [text for text, _ in self.segments]

    @property
    def num_frames(self) -> list[int]:
        if self.segments:
            return [int(frames) for _, frames in self.segments]
        if self.frames is not None:
            return [int(self.frames)]
        return []

    @property
    def is_multi_prompt(self) -> bool:
        return len(self.segments) > 1

    def validate(self) -> "GenerationRequest":
        if not self.segments and not self.embedding:
            raise BackendContractError("generation request needs at least one prompt segment or an embedding")
        if not self.segments and self.frames is None:
            raise BackendContractError(
                "an embedding-only request needs a frame count: set GenerationRequest.frames "
                "(a prompt segment provides it otherwise)"
            )
        if self.frames is not None and not (1 <= int(self.frames) <= 10000):
            raise BackendContractError(f"frames must be in 1..10000; got {self.frames}")
        if self.embedding is not None:
            embedding_path = Path(self.embedding)
            if not embedding_path.is_file():
                raise BackendContractError(f"embedding file does not exist: {self.embedding}")
            embedding_bytes = embedding_path.stat().st_size
            if embedding_bytes != 4096 * 4:
                raise BackendContractError(
                    f"embedding file {embedding_path} must contain exactly 4096 float32 values "
                    f"(16384 bytes); got {embedding_bytes} bytes"
                )
            embedding_values = np.fromfile(embedding_path, dtype="<f4")
            if embedding_values.size != 4096 or not np.isfinite(embedding_values).all():
                raise BackendContractError(
                    f"embedding file {embedding_path} must contain 4096 finite float32 values"
                )
        for text, frames in self.segments:
            if not isinstance(text, str):
                raise BackendContractError(f"prompt segments must be (str, int) pairs; got {text!r}")
            if not (1 <= int(frames) <= 10000):
                raise BackendContractError(
                    f"prompt segment {text!r} has non-positive or out-of-range frame count {frames} "
                    "(must be in 1..10000)"
                )
        if not (1 <= int(self.steps) <= 1000):
            raise BackendContractError(f"steps must be in 1..1000; got {self.steps}")
        if not (1 <= int(self.num_samples) <= 256):
            raise BackendContractError(f"num_samples must be in 1..256; got {self.num_samples}")
        transition_frames = int(self.num_transition_frames)
        if not (0 <= transition_frames <= 60):
            raise BackendContractError(
                f"num_transition_frames must be in 0..60; got {self.num_transition_frames}"
            )
        if len(self.segments) > 1:
            if transition_frames < 1:
                raise BackendContractError(
                    f"num_transition_frames must be in 1..60 for multi-prompt runs; "
                    f"got {self.num_transition_frames}"
                )
            for text, frames in self.segments:
                segment_frames = int(frames)
                if segment_frames < 2:
                    raise BackendContractError(
                        f"multi-prompt segment {text!r} frame count must be in 2..10000; got {frames}"
                    )
                if transition_frames >= segment_frames:
                    raise BackendContractError(
                        f"num_transition_frames={transition_frames} must be shorter than "
                        f"every multi-prompt segment ({text!r} has {frames} frames)"
                    )
            if sum(int(frames) for _text, frames in self.segments) > 10000:
                raise BackendContractError(
                    "total multi-prompt frames must be in 1..10000; got "
                    f"{sum(int(frames) for _text, frames in self.segments)}"
                )
        if not math.isfinite(float(self.first_heading_angle)):
            raise BackendContractError(
                f"first_heading_angle must be finite; got {self.first_heading_angle}"
            )
        if self.cfg_type not in (None, "nocfg", "regular", "separated"):
            raise BackendContractError(f"cfg_type must be nocfg/regular/separated; got {self.cfg_type!r}")
        if self.cfg_type in ("regular", "separated") and self.cfg_weights is None:
            raise BackendContractError(f"cfg_type={self.cfg_type!r} requires cfg_weights")
        if self.cfg_weights is not None:
            for weight in self.cfg_weights:
                if not math.isfinite(float(weight)):
                    raise BackendContractError(f"CFG weights must be finite; got {self.cfg_weights}")
            if self.cfg_type is None:
                if len(self.cfg_weights) not in (1, 2):
                    raise BackendContractError(
                        f"CFG needs one weight (regular) or two weights [text, constraint]; "
                        f"got {self.cfg_weights}"
                    )
            elif self.cfg_type == "separated" and len(self.cfg_weights) != 2:
                raise BackendContractError(
                    f"separated CFG needs two weights [text, constraint]; got {self.cfg_weights}"
                )
            elif self.cfg_type == "regular" and len(self.cfg_weights) != 1:
                raise BackendContractError(f"regular CFG needs one weight; got {self.cfg_weights}")
            elif self.cfg_type == "nocfg":
                raise BackendContractError("--cfg_weight is not used with cfg_type=nocfg")
        if self.output_dir is not None and Path(self.output_dir).exists() and not Path(self.output_dir).is_dir():
            raise BackendContractError(f"output_dir exists and is not a directory: {self.output_dir}")
        return self

    def text_cfg(self) -> float | None:
        if not self.cfg_weights:
            return None
        return float(self.cfg_weights[0])

    def constraint_cfg(self) -> float | None:
        if not self.cfg_weights:
            return None
        if self.cfg_type == "regular":
            return float(self.cfg_weights[0])
        return float(self.cfg_weights[1]) if len(self.cfg_weights) > 1 else None


@dataclass
class GenerationResult:
    """Output of one backend generation run."""

    samples: list[SampleFeatures]
    command: list[str] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    features_dir: Path | None = None
    binary: str = ""
    elapsed_seconds: float = 0.0
    effective_seed: int | None = None


@dataclass
class CommandPlan:
    """A prepared subprocess invocation (returned by `plan()`, consumed by `generate()`)."""

    argv: list[str]
    style: str = "unknown"
    features_dir: Path | None = None
    # True only when this bridge created a temporary scratch directory.  A
    # caller-supplied directory (--cpp-output-dir or the fixture behind
    # --features) is never removed by cleanup.
    has_created_features_directory: bool = False
    meta_out: Path | None = None
    effective_seed: int | None = None
    notes: list[str] = field(default_factory=list)

    def shell(self) -> str:
        return shlex.join(self.argv)


# --------------------------------------------------------------------------------------
# Capabilities probe
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BackendCapabilities:
    """CLI surface discovered by running `<binary> --help`."""

    binary: str
    help_text: str = ""
    help_exit_code: int | None = None
    flags: frozenset[str] = frozenset()
    usage: str = ""
    style: str = "unknown"
    probed: bool = False

    @classmethod
    def from_help(
        cls,
        binary: str | os.PathLike[str],
        help_text: str,
        help_exit_code: int | None = None,
    ) -> "BackendCapabilities":
        flags = frozenset(_HELP_OPTION_RE.findall(help_text))
        usage_lines = [
            line.strip()
            for line in help_text.splitlines()
            if "usage:" in line.lower() or "usage " in line.lower()
        ]
        usage = usage_lines[0] if usage_lines else ""
        lower = help_text.lower()
        positional_indicator = ("motion.gguf" in lower) or (".gguf" in lower and "--gguf" not in flags)
        positional_prefix = "motion.gguf" in lower and (
            "text_bundle" in lower or "text bundle" in lower or "text_encoder" in lower
        )
        has_features = any(alias in flags for alias in OPTION_ALIASES["features_out"])
        has_prompt_flag = any(alias in flags for alias in OPTION_ALIASES["prompt"] + OPTION_ALIASES["prompt_file"])
        has_frames_flag = any(alias in flags for alias in OPTION_ALIASES["frames"])
        if has_features and positional_prefix and (has_prompt_flag or has_frames_flag):
            # e.g. T8's kmd-generate: MOTION.gguf TEXT_BUNDLE followed by --text/--frames/...
            style = "positional_flags"
        elif has_features and (has_prompt_flag or has_frames_flag):
            style = "flags"
        elif has_features and positional_indicator:
            style = "positional"
        elif positional_indicator:
            style = "positional"
        else:
            style = "unknown"
        return cls(
            binary=str(binary),
            help_text=help_text,
            help_exit_code=help_exit_code,
            flags=flags,
            usage=usage,
            style=style,
            probed=True,
        )

    def has(self, *aliases: str) -> bool:
        return any(alias in self.flags for alias in aliases)

    def option(self, *aliases: str) -> str | None:
        for alias in aliases:
            if alias in self.flags:
                return alias
        return None

    def group_option(self, group: str) -> str | None:
        """Resolve one logical option group (`features_out`, `frames`, ...) to a CLI flag."""
        return self.option(*OPTION_ALIASES[group])

    def require_option(self, group: str, *, reason: str = "") -> str:
        flag = self.group_option(group)
        if flag is None:
            aliases = "/".join(OPTION_ALIASES[group])
            extra = f" ({reason})" if reason else ""
            raise BackendContractError(
                f"the C++ generation CLI at {self.binary!r} does not advertise any of {aliases}{extra}. "
                "Rebuild it with the kimodo.cpp-plus feature-output flags (T8) or pass an explicit "
                "--command-template / KIMODO_PLUS_CPP_TEMPLATE for your CLI."
            )
        return flag

    @property
    def supports_features_output(self) -> bool:
        return self.group_option("features_out") is not None

    def _option_usage_text(self, flag: str) -> str:
        index = self.help_text.find(flag)
        if index < 0:
            return ""
        remainder = self.help_text[index + len(flag):]
        return re.split(r"\s+--", remainder, maxsplit=1)[0]

    @property
    def is_cfg_weight_multi_token(self) -> bool:
        """True when `--cfg-weight` is documented as a space-separated list.

        CLIs built on argparse `nargs='*'` (or similar) expect
        `--cfg-weight W W` rather than the single comma-separated token the
        kimodo.cpp-plus CLI accepts (`--cfg-weight W[,W]`).
        """
        usage = self._option_usage_text("--cfg-weight").strip()
        if not usage:
            return False
        if "..." in usage:
            return True
        return len(usage.split()) >= 2

    @property
    def supports_sequence(self) -> bool:
        return self.has(*OPTION_ALIASES["sequence"]) or "--sequence" in self.flags

    @property
    def supports_multi_prompt(self) -> bool:
        """True when the CLI exposes the T8b multi-prompt surface.

        Needs a per-segment frame-count list flag plus either an explicit
        `--multi-prompt` switch or help text documenting repeatable prompt flags.
        """
        if self.option(*OPTION_ALIASES["frames_list"]) is None:
            return False
        if self.has(*OPTION_ALIASES["multi_prompt"]):
            return True
        return "repeatable" in self.help_text.lower()

    @property
    def is_usable(self) -> bool:
        return (
            self.probed
            and self.style in ("flags", "positional_flags")
            and self.supports_features_output
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "binary": self.binary,
            "style": self.style,
            "probed": self.probed,
            "help_exit_code": self.help_exit_code,
            "flags": sorted(self.flags),
            "usage": self.usage,
            "supports_features_output": self.supports_features_output,
            "supports_sequence": self.supports_sequence,
        }

    def describe(self) -> str:
        if not self.probed:
            return f"{self.binary} (not probed)"
        return (
            f"{self.binary} (style={self.style}, features-out="
            f"{'yes' if self.supports_features_output else 'no'}, "
            f"sequence={'yes' if self.supports_sequence else 'no'})"
        )


# --------------------------------------------------------------------------------------
# Binary discovery
# --------------------------------------------------------------------------------------


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_binary_search_dirs(env: Mapping[str, str] | None = None) -> list[Path]:
    """Directories searched for a C++ generation executable (order matters)."""
    environment = os.environ if env is None else env
    dirs: list[Path] = []

    def add(path: Path) -> None:
        try:
            resolved = path.expanduser().resolve()
        except OSError:  # pragma: no cover
            return
        if resolved not in dirs:
            dirs.append(resolved)

    raw = environment.get("KIMODO_PLUS_CPP_SEARCH_DIRS")
    if raw:
        for part in raw.split(os.pathsep):
            if part.strip():
                add(Path(part.strip()))
    repo = _repo_root()
    for candidate in (
        repo / "build",
        repo / "build-release",
        repo / "cmake-build-release",
        repo / "cmake-build-debug",
        repo / "build" / "bin",
        Path.cwd() / "build",
        Path.cwd() / "build" / "bin",
        Path.cwd(),
    ):
        add(candidate)
    try:
        for pattern in ("build*", "cmake-build*"):
            for candidate in repo.glob(pattern):
                if candidate.is_dir():
                    add(candidate)
                    add(candidate / "bin")
    except OSError:  # pragma: no cover
        pass
    return [path for path in dirs if path.is_dir()]


def _resolve_candidate(path: str | os.PathLike[str], *, env_path: str | None = None) -> Path | None:
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate
    if candidate.parent != Path(".") and not candidate.is_file():
        return None
    found = shutil.which(str(path), path=env_path)
    return Path(found) if found else None


def discover_binary(
    explicit: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    search_dirs: Sequence[str | os.PathLike[str]] | None = None,
    names: Sequence[str] = DEFAULT_BINARY_NAMES,
) -> Path:
    """Locate the C++ generation executable.

    Resolution order:
      1. explicit `--binary` / `binary=` argument,
      2. `$KIMODO_PLUS_CPP` (path or executable name),
      3. `$KIMODO_PLUS_CPP_DIR` and explicit `search_dirs` + default names,
      4. `PATH` (default binary names),
      5. build directories (`$KIMODO_PLUS_CPP_SEARCH_DIRS`, `<repo>/build*`,
         `cmake-build*`, `<cwd>/build*`, plus their `bin/`).

    Raises :class:`BackendDiscoveryError` with every location tried on failure.
    """
    environment = os.environ if env is None else env
    env_path = environment.get("PATH", os.environ.get("PATH", os.defpath))
    tried: list[str] = []

    if explicit is not None:
        resolved = _resolve_candidate(explicit, env_path=env_path)
        if resolved is not None:
            return resolved
        raise BackendDiscoveryError(
            f"generation binary not found: {explicit!r} (from --binary / KIMODO_PLUS_CPP). "
            "Pass --binary /path/to/kmd-generate or build the project."
        )

    env_binary = environment.get("KIMODO_PLUS_CPP")
    if env_binary:
        resolved = _resolve_candidate(env_binary, env_path=env_path)
        if resolved is not None:
            return resolved
        raise BackendDiscoveryError(
            f"$KIMODO_PLUS_CPP={env_binary!r} does not point to an existing executable. "
            "Fix the environment variable or unset it and use --binary."
        )

    env_dir = environment.get("KIMODO_PLUS_CPP_DIR")
    priority_dirs: list[Path] = []
    if env_dir:
        env_directory_path = Path(env_dir).expanduser()
        if not env_directory_path.is_dir():
            raise BackendDiscoveryError(f"$KIMODO_PLUS_CPP_DIR={env_dir!r} is not a directory")
        priority_dirs.append(env_directory_path)
    if search_dirs:
        priority_dirs.extend(Path(item).expanduser() for item in search_dirs)

    seen: set[Path] = set()

    def search_directory(directory: Path) -> Path | None:
        if directory in seen or not directory.is_dir():
            return None
        seen.add(directory)
        for name in names:
            for candidate in (directory / name, directory / "bin" / name):
                tried.append(str(candidate))
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    return candidate
        try:
            for item in directory.iterdir():
                if item.is_file() and os.access(item, os.X_OK):
                    lowered = item.name.lower()
                    if any(token in lowered for token in ("kmd", "kimodo")) and "generate" in lowered:
                        return item
        except OSError:  # pragma: no cover
            return None
        return None

    for directory in priority_dirs:
        found = search_directory(directory)
        if found is not None:
            return found

    for name in names:
        found = shutil.which(name, path=env_path)
        if found:
            return Path(found)
        tried.append(f"PATH:{name}")

    for directory in default_binary_search_dirs(environment):
        found = search_directory(directory)
        if found is not None:
            return found

    raise BackendDiscoveryError(
        "could not find the C++ generation executable. Tried:\n  "
        + "\n  ".join(tried)
        + "\nSet $KIMODO_PLUS_CPP=/path/to/kmd-generate, or pass --binary /path/to/kmd-generate "
        "(after building kimodo.cpp-plus). For a weights-free pipeline run, pass --features DIR "
        "with precomputed features instead."
    )


# --------------------------------------------------------------------------------------
# C++ subprocess backend
# --------------------------------------------------------------------------------------


class CppBackend:
    """Subprocess backend around a C++ `kmd-generate`-style executable."""

    name = "cpp"

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        command_template: str | Sequence[str] | None = None,
        search_dirs: Sequence[str | os.PathLike[str]] | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
        runner: Callable[..., subprocess.CompletedProcess] | None = None,
        probe: bool = True,
        verbose: bool = False,
    ) -> None:
        self._binary = binary
        if command_template is None:
            environment = env if env is not None else os.environ
            command_template = environment.get("KIMODO_PLUS_CPP_TEMPLATE") or None
        self._command_template = command_template
        self._search_dirs = list(search_dirs) if search_dirs else None
        self._extra_env = dict(env) if env else {}
        self._timeout = timeout
        self._runner = runner or subprocess.run
        self._probe_help = probe
        self._verbose = verbose
        self._caps: BackendCapabilities | None = None
        self._resolved_binary: Path | None = None

    # -- discovery / probe -----------------------------------------------------------------

    @property
    def binary(self) -> Path:
        if self._resolved_binary is None:
            self._resolved_binary = discover_binary(
                self._binary, env=self._extra_env or None, search_dirs=self._search_dirs
            )
        return self._resolved_binary

    def capabilities(self, refresh: bool = False) -> BackendCapabilities:
        """Probe the binary's `--help` output (cached)."""
        if self._caps is not None and not refresh:
            return self._caps
        if self._command_template is not None:
            self._caps = BackendCapabilities(
                binary=str(self._binary or "<command-template>"),
                style="template",
                probed=False,
                help_text="",
            )
            return self._caps
        binary = self.binary
        if not self._probe_help:
            self._caps = BackendCapabilities(binary=str(binary), style="unknown", probed=False)
            return self._caps
        argv = [str(binary), "--help"]
        try:
            completed = self._runner(
                argv,
                capture_output=True,
                text=True,
                timeout=60,
                env=self._child_env(None),
            )
        except FileNotFoundError as error:
            raise BackendDiscoveryError(f"generation binary disappeared: {binary}") from error
        except subprocess.TimeoutExpired:
            self._caps = BackendCapabilities(
                binary=str(binary),
                style="unknown",
                probed=False,
                help_text="<--help timed out; pass command_template to bind this CLI>",
            )
            return self._caps
        help_text = (completed.stdout or "") + (completed.stderr or "")
        self._caps = BackendCapabilities.from_help(binary, help_text, completed.returncode)
        return self._caps

    def _child_env(self, request: GenerationRequest | None) -> dict[str, str]:
        env = os.environ.copy()
        env.update(self._extra_env)
        if request is not None:
            env.update(request.env)
        return env

    # -- command planning ------------------------------------------------------------------

    def plan(self, request: GenerationRequest) -> CommandPlan:
        """Create the subprocess invocation (and prompt files) for a request."""
        request.validate()
        caps = self.capabilities()
        if caps.style == "template":
            return self._plan_template(request)
        if caps.style == "flags":
            return self._plan_flags(request, caps)
        if caps.style == "positional_flags":
            return self._plan_positional_flags(request, caps)
        if caps.style == "positional":
            raise BackendContractError(
                f"{caps.binary!r} advertises only the legacy positional kimodo.cpp CLI shape, "
                "which cannot write --features-out features (any flag switches it into flag mode). "
                "Rebuild kimodo.cpp-plus, pass --command-template, or use a CLI that exposes "
                "flag-style generation options."
            )
        raise BackendContractError(
            f"could not determine the CLI style of {caps.binary!r} from --help. "
            "Expected either a flag-style CLI advertising --features-out (plus --text/--prompt "
            "and --frames), or the legacy positional CLI "
            "'MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR' extended with "
            "--features-out. Use --command-template to bind a custom CLI."
        )

    def build_command(self, request: GenerationRequest) -> list[str]:
        """Convenience wrapper returning only the argv (also usable for `--dry-run`)."""
        return self.plan(request).argv

    def _prepare_output_dir(self, request: GenerationRequest) -> tuple[Path, bool]:
        if request.output_dir is not None:
            path = Path(request.output_dir)
            path.mkdir(parents=True, exist_ok=True)
            return path, False
        path = Path(tempfile.mkdtemp(prefix="kimodo-plus-cpp-"))
        return path, True

    @staticmethod
    def _prompt_files(request: GenerationRequest, features_dir: Path) -> list[Path]:
        written: list[Path] = []
        for index, (text, _frames) in enumerate(request.segments):
            name = "prompt.txt" if len(request.segments) == 1 else f"prompt_{index:02d}.txt"
            path = features_dir / name
            path.write_text(text, encoding="utf-8")
            written.append(path)
        return written

    def _effective_seed(self, request: GenerationRequest) -> int:
        if request.seed is not None:
            return int(request.seed)
        return int.from_bytes(os.urandom(8), "little") % (2**63)

    @staticmethod
    def _extra_args_override_request(extra_args: Sequence[str], option_groups: Sequence[str]) -> bool:
        aliases = {alias for group in option_groups for alias in OPTION_ALIASES[group]}
        for token in extra_args:
            for alias in aliases:
                if token == alias or token.startswith(alias + "="):
                    return True
        return False

    def _append_multi_prompt_args(
        self,
        argv: list[str],
        caps: BackendCapabilities,
        features_dir: Path,
        request: GenerationRequest,
    ) -> None:
        """Append the T8b multi-prompt flags: repeated prompts + per-segment `--num-frames`.

        Mirrors the C++ surface: `MOTION.gguf TEXT_BUNDLE [--multi-prompt]
        (--text T1 --text T2 ... | --prompt F1 --prompt F2 ... | --embedding E)
        --num-frames N1,N2[, ...] [--num-transition-frames N]`.
        """
        if not caps.supports_multi_prompt:
            raise BackendContractError(
                f"{caps.binary!r} does not advertise multi-prompt support (needs --multi-prompt / "
                "repeatable --text/--prompt plus a --num-frames per-segment list). Generate one "
                "prompt at a time or rebuild the C++ CLI with the T8b multi-prompt surface."
            )
        multi_flag = caps.option(*OPTION_ALIASES["multi_prompt"])
        if multi_flag is not None:
            argv.append(multi_flag)
        if request.embedding is not None:
            flag = caps.require_option("embedding", reason="a precomputed embedding was passed")
            argv.extend([flag, str(request.embedding)])
        else:
            text_flag = caps.group_option("prompt")
            prompt_file_flag = caps.group_option("prompt_file")
            if text_flag is not None:
                for text in request.texts:
                    argv.extend([text_flag, text])
            elif prompt_file_flag is not None:
                for prompt_file in self._prompt_files(request, features_dir):
                    argv.extend([prompt_file_flag, str(prompt_file)])
            else:
                raise caps.require_option("prompt", reason="multi-prompt text prompts were passed")
        frames_list_flag = caps.option(*OPTION_ALIASES["frames_list"])
        if frames_list_flag is None:  # pragma: no cover - guarded by supports_multi_prompt
            raise BackendContractError("multi-prompt requires a --num-frames per-segment list flag")
        if not self._extra_args_override_request(request.extra_args, ("frames_list", "frames")):
            argv.extend([frames_list_flag, ",".join(str(int(value)) for value in request.num_frames)])

    def _append_prompt_and_frames(
        self,
        argv: list[str],
        caps: BackendCapabilities,
        features_dir: Path,
        request: GenerationRequest,
    ) -> None:
        """Append prompt/embedding + frame-count flags (single-prompt or multi-prompt)."""
        if request.is_multi_prompt:
            self._append_multi_prompt_args(argv, caps, features_dir, request)
            return
        if request.embedding is not None:
            flag = caps.require_option("embedding", reason="a precomputed embedding was passed")
            argv.extend([flag, str(request.embedding)])
        else:
            text = request.texts[0]
            prompt_flag = caps.group_option("prompt")
            prompt_file_flag = caps.group_option("prompt_file")
            if prompt_flag is not None:
                argv.extend([prompt_flag, text])
            elif prompt_file_flag is not None:
                prompt_file = self._prompt_files(request, features_dir)[0]
                argv.extend([prompt_file_flag, str(prompt_file)])
            else:
                raise caps.require_option("prompt", reason="a text prompt was passed")
        if self._extra_args_override_request(request.extra_args, ("frames", "frames_list")):
            return
        frames_flag = caps.require_option("frames", reason="the number of frames must be forwarded")
        argv.extend([frames_flag, ",".join(str(int(value)) for value in request.num_frames)])

    def _append_feature_flags(
        self,
        argv: list[str],
        caps: BackendCapabilities,
        features_dir: Path,
        request: GenerationRequest,
        notes: list[str],
    ) -> Path | None:
        """Append the feature-output (+ optional meta/constraints/cfg/heading) flags."""
        features_flag = caps.require_option(
            "features_out",
            reason="the Python bridge needs the unnormalized [T,D] features to run the "
            "vendored upstream inverse/post-processing/export stack",
        )
        meta_out: Path | None = None
        meta_flag = caps.group_option("meta_out")
        if meta_flag is not None:
            meta_out = features_dir / "meta.json"
            argv.extend([meta_flag, str(meta_out)])
        argv.extend([features_flag, str(features_dir)])

        constraints_flag = caps.group_option("constraints")
        if request.constraints_path is not None:
            if constraints_flag is None:
                raise caps.require_option(
                    "constraints",
                    reason="constraints were requested but this CLI has no constraints flag",
                )
            argv.extend([constraints_flag, str(request.constraints_path)])
        elif constraints_flag is not None:
            pass

        cfg_type_flag = caps.group_option("cfg_type")
        if request.cfg_type is not None and cfg_type_flag is not None:
            argv.extend([cfg_type_flag, str(request.cfg_type)])
        elif request.cfg_type == "nocfg":
            raise BackendContractError(
                f"cfg_type=nocfg was requested but {caps.binary!r} does not advertise a CFG-type "
                "flag (--cfg-type/--cfg_type); the bridge cannot silently fall back to CFG guidance"
            )
        elif request.cfg_type is not None and request.cfg_weights is None:
            raise BackendContractError(
                f"cfg_type={request.cfg_type!r} was requested but {caps.binary!r} advertises neither "
                "a CFG-type flag nor CFG weights"
            )
        if request.cfg_weights:
            effective_cfg_type = request.cfg_type
            if effective_cfg_type is None:
                effective_cfg_type = "regular" if len(request.cfg_weights) == 1 else "separated"
            if effective_cfg_type in (None, "separated"):
                text_flag = caps.group_option("text_cfg")
                constraint_flag = caps.group_option("constraint_cfg")
                if text_flag is not None and constraint_flag is not None:
                    argv.extend([text_flag, f"{float(request.cfg_weights[0]):g}"])
                    argv.extend([constraint_flag, f"{float(request.cfg_weights[1]):g}"])
                else:
                    weight_flag = caps.require_option(
                        "cfg_weight", reason="two CFG weights [text, constraint] were requested"
                    )
                    # The fallback flag takes ONE comma-separated token
                    # (--cfg-weight TEXT,CONSTRAINT).  Two separate argv tokens
                    # would be parsed as an unknown positional option.
                    if caps.is_cfg_weight_multi_token:
                        argv.extend(
                            [
                                weight_flag,
                                f"{float(request.cfg_weights[0]):g}",
                                f"{float(request.cfg_weights[1]):g}",
                            ]
                        )
                    else:
                        argv.extend(
                            [
                                weight_flag,
                                f"{float(request.cfg_weights[0]):g},{float(request.cfg_weights[1]):g}",
                            ]
                        )
            elif effective_cfg_type == "regular":
                weight_value = f"{float(request.cfg_weights[0]):g}"
                weight_flag = caps.group_option("cfg_weight")
                if weight_flag is not None:
                    argv.extend([weight_flag, weight_value])
                else:
                    text_flag = caps.group_option("text_cfg")
                    constraint_flag = caps.group_option("constraint_cfg")
                    if text_flag is not None and constraint_flag is not None:
                        argv.extend([text_flag, weight_value, constraint_flag, weight_value])
                    elif text_flag is not None:
                        argv.extend([text_flag, weight_value])
                    elif constraint_flag is not None:
                        argv.extend([constraint_flag, weight_value])
                    else:
                        raise BackendContractError(
                            "regular CFG requires a --cfg-weight, --text-cfg or --constraint-cfg "
                            "flag in the C++ CLI"
                        )

        heading_flag = caps.group_option("first_heading")
        if heading_flag is not None:
            argv.extend([heading_flag, f"{float(request.first_heading_angle):g}"])

        if int(request.num_samples) > 1:
            samples_flag = caps.group_option("num_samples")
            if samples_flag is None:
                raise BackendContractError(
                    f"num_samples={request.num_samples} requested but the C++ CLI has no "
                    "--num-samples flag"
                )
            argv.extend([samples_flag, str(int(request.num_samples))])

        transition_flag = caps.group_option("transition")
        if transition_flag is not None and request.is_multi_prompt:
            argv.extend([transition_flag, str(int(request.num_transition_frames))])
        return meta_out

    def _plan_flags(self, request: GenerationRequest, caps: BackendCapabilities) -> CommandPlan:
        features_dir, has_created_features_directory = self._prepare_output_dir(request)
        notes: list[str] = []
        argv: list[str] = [str(self.binary)]

        # motion model / text bundle ------------------------------------------------------
        motion_path = request.model_path
        model_name = request.model
        if motion_path is None and model_name and str(model_name).lower().endswith(".gguf"):
            motion_path = model_name
            model_name = None
        motion_flag_used: str | None = None
        if motion_path is not None:
            motion_flag_used = caps.group_option("gguf") or caps.group_option("model")
            if motion_flag_used is None:
                raise BackendContractError(
                    "the C++ CLI has no motion-GGUF flag (--gguf / --model); cannot pass the motion model"
                )
            argv.extend([motion_flag_used, str(motion_path)])
        if model_name is not None:
            flag = caps.group_option("model")
            if flag is not None and flag != motion_flag_used:
                argv.extend([flag, str(model_name)])
            elif flag == motion_flag_used:
                notes.append(
                    f"model name {model_name!r} not forwarded separately (this CLI uses the same "
                    "--model flag for the GGUF path)"
                )
            else:
                notes.append(f"model name {model_name!r} not forwarded (CLI has no --model flag)")
        if request.text_bundle is not None:
            flag = caps.group_option("text_bundle")
            if flag is not None:
                argv.extend([flag, str(request.text_bundle)])
            else:
                notes.append("text bundle not forwarded (CLI has no text-bundle flag)")

        # prompt / embedding (+ frame counts) ---------------------------------------------
        self._append_prompt_and_frames(argv, caps, features_dir, request)

        # steps / seed --------------------------------------------------------------------
        steps_flag = caps.group_option("steps")
        if steps_flag is not None:
            argv.extend([steps_flag, str(int(request.steps))])
        seed_flag = caps.group_option("seed")
        effective_seed = self._effective_seed(request)
        if seed_flag is not None:
            argv.extend([seed_flag, str(effective_seed)])

        meta_out = self._append_feature_flags(argv, caps, features_dir, request, notes)
        argv.extend(str(item) for item in request.extra_args)
        return CommandPlan(
            argv=argv,
            style="flags",
            features_dir=features_dir,
            has_created_features_directory=has_created_features_directory,
            meta_out=meta_out,
            effective_seed=effective_seed,
            notes=notes,
        )

    def _plan_positional_flags(self, request: GenerationRequest, caps: BackendCapabilities) -> CommandPlan:
        """Hybrid CLI: `MOTION.gguf TEXT_BUNDLE` positional prefix + flag-style options.

        This is the shape of kimodo.cpp-plus's own `kmd-generate` (T8, see
        docs/CONSTRAINT_INPUT_SPEC.md 9.4): the model and text bundle stay positional
        (`TEXT_BUNDLE` may be `-` for the precomputed-embedding path), every generation
        parameter is a flag, and `--features-out DIR` writes `features.f32` /
        `features_XX.f32` + `meta*.json`.
        """
        features_dir, has_created_features_directory = self._prepare_output_dir(request)
        notes: list[str] = []
        if request.model_path is None:
            raise BackendContractError(
                "this CLI takes the motion GGUF as its first positional argument; pass "
                "--model-path /path/to/motion.gguf (or --model /path/to/motion.gguf)"
            )
        argv: list[str] = [str(self.binary), str(request.model_path)]
        if request.embedding is not None:
            # Documented contract: TEXT_BUNDLE may be '-' on the precomputed-embedding path.
            argv.append("-")
        else:
            if request.text_bundle is None:
                raise BackendContractError(
                    "this CLI takes the text-encoder GGUF as its second positional argument; pass "
                    "--text-bundle /path/to/text.gguf (or set KIMODO_GGUF_DIR / KIMODO_DATA_DIR so "
                    "the bridge can discover it)"
                )
            argv.append(str(request.text_bundle))

        self._append_prompt_and_frames(argv, caps, features_dir, request)

        steps_flag = caps.group_option("steps")
        if steps_flag is not None:
            argv.extend([steps_flag, str(int(request.steps))])
        seed_flag = caps.group_option("seed")
        effective_seed = self._effective_seed(request)
        if seed_flag is not None:
            argv.extend([seed_flag, str(effective_seed)])

        meta_out = self._append_feature_flags(argv, caps, features_dir, request, notes)
        argv.extend(str(item) for item in request.extra_args)
        return CommandPlan(
            argv=argv,
            style="positional_flags",
            features_dir=features_dir,
            has_created_features_directory=has_created_features_directory,
            meta_out=meta_out,
            effective_seed=effective_seed,
            notes=notes,
        )

    def _plan_template(self, request: GenerationRequest) -> CommandPlan:
        features_dir, has_created_features_directory = self._prepare_output_dir(request)
        prompt_files = self._prompt_files(request, features_dir)
        effective_seed = self._effective_seed(request)
        meta_out = features_dir / "meta.json"
        template = self._command_template
        if isinstance(template, str):
            tokens = shlex.split(template)
        else:
            tokens = list(template or ())
        has_binary_reference = False
        for token in tokens:
            try:
                parsed_fields = [
                    field_name for _, field_name, _, _ in string.Formatter().parse(token) if field_name
                ]
            except ValueError as error:
                raise BackendContractError(f"invalid command template: {error}") from error
            for field_name in parsed_fields:
                root_name = field_name.split(".")[0].split("[")[0]
                if root_name == "binary":
                    has_binary_reference = True
        if has_binary_reference:
            binary_token = str(self.binary)
        elif self._binary or self._resolved_binary:
            binary_token = str(self.binary)
        else:
            binary_token = ""
        mapping = {
            "binary": binary_token,
            "model": request.model or "",
            "model_path": request.model_path or "",
            "gguf": request.model_path or "",
            "text_bundle": request.text_bundle or "",
            "prompt": request.texts[0] if request.texts else "",
            "texts_joined": ". ".join(request.texts),
            "prompt_file": str(prompt_files[0]) if prompt_files else "",
            "frames": str(request.num_frames[0]) if request.num_frames else "",
            "frames_csv": ",".join(str(value) for value in request.num_frames),
            "steps": str(int(request.steps)),
            "seed": str(request.seed) if request.seed is not None else "",
            "effective_seed": str(effective_seed),
            "constraints": str(request.constraints_path) if request.constraints_path else "",
            "cfg_type": str(request.cfg_type) if request.cfg_type else "",
            "cfg_weight": " ".join(f"{float(value):g}" for value in request.cfg_weights or ()),
            "text_cfg": f"{float(request.cfg_weights[0]):g}" if request.cfg_weights else "",
            "constraint_cfg": (
                f"{float(request.cfg_weights[1]):g}" if request.cfg_weights and len(request.cfg_weights) > 1 else ""
            ),
            "first_heading_angle": f"{float(request.first_heading_angle):g}",
            "num_samples": str(int(request.num_samples)),
            "num_transition_frames": str(int(request.num_transition_frames)),
            "embedding": request.embedding or "",
            "features_out": str(features_dir),
            "meta_out": str(meta_out),
            "output_dir": str(features_dir),
        }
        try:
            argv = [token.format_map(_TemplateDict(mapping)) for token in tokens]
        except (IndexError, ValueError) as error:
            raise BackendContractError(f"invalid command template: {error}") from error
        argv = [token for token in argv if token != ""]
        if not argv:
            raise BackendContractError("command template expanded to an empty command")
        if argv[0].startswith("-"):
            raise BackendContractError(
                "command template expanded to a command without an executable name: "
                f"argv starts with {argv[0]!r}. Reference {{binary}} first or supply a literal "
                "executable name."
            )
        notes: list[str] = []
        if not any(str(features_dir) == token for token in argv):
            notes.append(
                "command template does not reference {features_out}; the bridge may not find the "
                "feature files (they will still be searched under {output_dir})"
            )
        argv.extend(str(item) for item in request.extra_args)
        return CommandPlan(
            argv=argv,
            style="template",
            features_dir=features_dir,
            has_created_features_directory=has_created_features_directory,
            meta_out=meta_out,
            effective_seed=effective_seed,
            notes=notes,
        )

    # -- execution -------------------------------------------------------------------------

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Run the C++ CLI and load the emitted features/meta."""
        request.validate()
        plan = self.plan(request)
        if plan.features_dir is not None:
            _remove_stale_feature_outputs(plan.features_dir)
        env = self._child_env(request)
        started = time.time()
        if self._verbose:
            print(f"[kimodo_plus] backend command: {plan.shell()}")
        effective_timeout = request.timeout if request.timeout is not None else self._timeout
        try:
            completed = self._runner(
                plan.argv,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                env=env,
                cwd=request.workdir,
            )
        except FileNotFoundError as error:
            raise BackendDiscoveryError(
                f"generation binary not found while executing: {plan.argv[0]!r}"
            ) from error
        except subprocess.TimeoutExpired as error:
            raise BackendExecutionError(
                f"generation timed out after {effective_timeout}s: {plan.shell()}"
            ) from error
        except OSError as error:  # pragma: no cover - permission problems
            raise BackendExecutionError(f"could not execute {plan.argv[0]!r}: {error}") from error
        elapsed = time.time() - started
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        if completed.returncode != 0:
            tail = stderr[-_MAX_STDERR_TAIL:] if stderr else stdout[-_MAX_STDERR_TAIL:]
            raise BackendExecutionError(
                f"C++ generation failed with exit code {completed.returncode}: {plan.shell()}\n"
                f"--- stderr tail ---\n{tail}"
            )
        if plan.features_dir is None:
            raise BackendExecutionError("internal error: no feature output directory in the command plan")
        try:
            samples = load_features_dir(
                plan.features_dir,
                num_samples=int(request.num_samples),
                expected_skeleton=request.expected_skeleton or request.expected_joints,
                fallback_fps=request.fps,
            )
        finally:
            # Only remove a directory this bridge created.  A --features fixture
            # or an explicit --cpp-output-dir belongs to the caller and must
            # survive even when loading the emitted features failed.
            if (
                plan.has_created_features_directory
                and plan.features_dir is not None
                and plan.features_dir.exists()
                and not request.keep_output
            ):
                shutil.rmtree(plan.features_dir, ignore_errors=True)
        return GenerationResult(
            samples=samples,
            command=list(plan.argv),
            stdout=stdout,
            stderr=stderr,
            features_dir=plan.features_dir,
            binary=str(self._resolved_binary or self._binary),
            elapsed_seconds=elapsed,
            effective_seed=plan.effective_seed,
        )

    # -- convenience -----------------------------------------------------------------------

    def probe_contract(self) -> dict[str, Any]:
        """Human-readable capability probe (used by `--verbose` and T11 integration)."""
        caps = self.capabilities()
        data = caps.as_dict()
        if not caps.supports_features_output:
            data["warning"] = (
                "this CLI cannot emit unnormalized features; the Python pipeline needs "
                "--features-out (see python/README_BRIDGE.md)"
            )
        return data


# --------------------------------------------------------------------------------------
# Mock / precomputed-features backend
# --------------------------------------------------------------------------------------


class MockBackend:
    """Backend that replays precomputed `features.f32`/`meta.json` fixtures.

    Used by `kimodo-plus-generate --features DIR` and by the tests so the complete
    features -> inverse -> postprocess -> exports pipeline can be exercised without
    GGUF weights or a built C++ binary.
    """

    name = "mock"

    def __init__(
        self,
        samples: Sequence[SampleFeatures] | None = None,
        *,
        fixture_dir: str | os.PathLike[str] | None = None,
        label: str = "mock-generate",
        expected_skeleton: str | None = None,
    ) -> None:
        if fixture_dir is not None:
            samples = load_features_dir(fixture_dir, expected_skeleton=expected_skeleton)
        self.samples: list[SampleFeatures] = [replace(sample) for sample in (samples or [])]
        self.label = label
        self.fixture_dir = Path(fixture_dir) if fixture_dir is not None else None

    @classmethod
    def from_directory(
        cls, directory: str | os.PathLike[str], *, expected_skeleton: str | None = None
    ) -> "MockBackend":
        return cls(fixture_dir=directory, expected_skeleton=expected_skeleton)

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(binary=self.label, style="mock", probed=True, help_text="<mock backend>")

    def plan(self, request: GenerationRequest) -> CommandPlan:
        request.validate()
        if request.num_samples != len(self.samples):
            raise BackendExecutionError(
                f"{self.label}: fixture provides {len(self.samples)} sample(s) but the request asks "
                f"for num_samples={request.num_samples}; write features_00.f32/features_01.f32/... "
                "for multi-sample fixtures"
            )
        return CommandPlan(
            argv=[self.label],
            style="mock",
            features_dir=self.fixture_dir,
            # The fixture directory belongs to the caller (--features), so the
            # bridge must never delete it, not even on a dry run.
            has_created_features_directory=False,
            effective_seed=request.seed,
        )

    def build_command(self, request: GenerationRequest) -> list[str]:
        return self.plan(request).argv

    def generate(self, request: GenerationRequest) -> GenerationResult:
        plan = self.plan(request)
        return GenerationResult(
            samples=[replace(sample, index=index) for index, sample in enumerate(self.samples)],
            command=list(plan.argv),
            stdout="",
            stderr="",
            features_dir=self.fixture_dir,
            binary=self.label,
            elapsed_seconds=0.0,
            effective_seed=plan.effective_seed,
        )


def create_backend(
    kind: str = "auto",
    *,
    binary: str | os.PathLike[str] | None = None,
    command_template: str | Sequence[str] | None = None,
    features: str | os.PathLike[str] | None = None,
    search_dirs: Sequence[str | os.PathLike[str]] | None = None,
    env: Mapping[str, str] | None = None,
    expected_skeleton: str | None = None,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    verbose: bool = False,
) -> CppBackend | MockBackend:
    """Build a backend from CLI options / environment.

    `kind`:
      - `auto` (default): `--features DIR` -> :class:`MockBackend`; else the C++ backend.
      - `cpp`: always the C++ subprocess backend (cannot be combined with features).
      - `mock`/`features`: replay a features fixture (requires `features`).

    `$KIMODO_PLUS_FEATURES` supplies a fixture directory for any kind and
    `$KIMODO_PLUS_CPP_TEMPLATE` supplies a default command template when
    `command_template` is not passed explicitly.
    """
    environment = os.environ if env is None else env
    resolved_kind = (kind or "auto").strip().lower()
    if command_template is None:
        command_template = environment.get("KIMODO_PLUS_CPP_TEMPLATE") or None
    if features is None:
        features = environment.get("KIMODO_PLUS_FEATURES") or None
    if resolved_kind == "auto":
        resolved_kind = (
            "mock" if features else environment.get("KIMODO_PLUS_BACKEND", "cpp").strip().lower() or "cpp"
        )
        if resolved_kind in ("mock", "features") and not features:
            raise BackendContractError(
                "mock/features backend selected but no --features DIR was provided "
                "(or $KIMODO_PLUS_FEATURES)"
            )
    if resolved_kind == "cpp":
        if features is not None:
            raise BackendContractError(
                "the cpp backend cannot be combined with --features / $KIMODO_PLUS_FEATURES; "
                "omit one or use --backend auto/mock to replay a precomputed features fixture"
            )
        return CppBackend(
            binary,
            command_template=command_template,
            search_dirs=search_dirs,
            env=env,
            timeout=timeout,
            verbose=verbose,
        )
    if resolved_kind in ("mock", "features"):
        if not features:
            raise BackendContractError("the mock/features backend needs --features DIR with features.f32/meta.json")
        return MockBackend(fixture_dir=features, expected_skeleton=expected_skeleton)
    raise BackendContractError(f"unknown backend {kind!r}; expected auto/cpp/mock/features")


__all__ = [
    "FEATURES_FORMAT",
    "DEFAULT_BINARY_NAMES",
    "DEFAULT_TIMEOUT_SECONDS",
    "OPTION_ALIASES",
    "TEMPLATE_PLACEHOLDERS",
    "SampleFeatures",
    "GenerationRequest",
    "GenerationResult",
    "CommandPlan",
    "BackendCapabilities",
    "CppBackend",
    "MockBackend",
    "discover_binary",
    "default_binary_search_dirs",
    "find_features_files",
    "read_meta_file",
    "read_feature_file",
    "load_features_dir",
    "save_features_fixture",
    "create_backend",
]
