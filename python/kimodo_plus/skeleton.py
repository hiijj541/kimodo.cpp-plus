# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""Skeleton / motion-representation / stats helpers built on the vendored upstream code.

Nothing here re-implements upstream math: skeletons come from the vendored
`kimodo.skeleton` package, the motion representation from the vendored
`kimodo.motion_rep.KimodoMotionRep`, and normalization statistics from the
vendored `kimodo.motion_rep.stats.Stats`.

The C++ sampler emits UNNORMALIZED features (`is_normalized=false`), so the
inverse path only needs `is_normalized=False`; statistics are still supported for
(a) self-describing fixtures/meta files produced by the C++ side and (b) encoding
fixtures / re-encoding after multi-prompt processing.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from kimodo.motion_rep import KimodoMotionRep
from kimodo.motion_rep.stats import Stats
from kimodo.safe_io import load_npy_array, open_safe_npz
from kimodo.skeleton import (
    G1Skeleton34,
    SkeletonBase,
    SMPLXSkeleton22,
    SOMASkeleton30,
    SOMASkeleton77,
    build_skeleton,
)

from .errors import FeatureFormatError

SUPPORTED_FPS = 30.0

# Canonical bridge skeleton keys -> (joint count, vendored class).
_SKELETON_CLASSES: dict[str, tuple[int, type[SkeletonBase]]] = {
    "smplx22": (22, SMPLXSkeleton22),
    "soma30": (30, SOMASkeleton30),
    "soma77": (77, SOMASkeleton77),
    "g1skel34": (34, G1Skeleton34),
}

# Accept the alias spellings used by upstream assets/models/C++ (GGUF `kimodo.skeleton`)
# and by the spec documents (`somaskel30`, `soma30`, ...).
SKELETON_ALIASES: dict[str, str] = {}
for _canonical, _aliases in {
    "smplx22": ("smplx22", "smplx", "smpl-x", "smplx_22", "somaskel22"),
    "soma30": ("soma30", "somaskel30", "soma-30", "soma_30", "soma"),
    "soma77": ("soma77", "somaskel77", "soma-77", "soma_77"),
    "g1skel34": ("g1skel34", "g1", "g1skel", "g1-34", "g1_34", "g1skel_34"),
}.items():
    for _alias in _aliases:
        SKELETON_ALIASES[_alias] = _canonical

_NBJOINTS_TO_KEY = {joints: key for key, (joints, _) in _SKELETON_CLASSES.items()}


def canonical_skeleton_key(key: str | int) -> str:
    """Normalize a skeleton key/alias or joint count to a canonical bridge key.

    Canonical keys: `smplx22`, `soma30`, `soma77`, `g1skel34`.
    """
    if isinstance(key, (int, np.integer)):
        joints = int(key)
        if joints not in _NBJOINTS_TO_KEY:
            raise ValueError(
                f"Unsupported joint count {joints}; supported: "
                + ", ".join(f"{j} ({k})" for j, k in sorted(_NBJOINTS_TO_KEY.items()))
            )
        return _NBJOINTS_TO_KEY[joints]
    raw = str(key).strip().lower().replace(" ", "")
    if raw in SKELETON_ALIASES:
        return SKELETON_ALIASES[raw]
    if raw in _SKELETON_CLASSES:
        return raw
    raise ValueError(
        f"Unknown skeleton {key!r}; supported keys/aliases: "
        + ", ".join(sorted(SKELETON_ALIASES))
    )


def skeleton_nbjoints(key: str | int) -> int:
    """Joint count for a skeleton key/alias."""
    return _SKELETON_CLASSES[canonical_skeleton_key(key)][0]


def skeleton_vendored_name(key: str | int) -> str:
    """Upstream skeleton `name` attribute (`somaskel30`, `smplx22`, ...)."""
    return _SKELETON_CLASSES[canonical_skeleton_key(key)][1].name


def build_skeleton_for(source: Any) -> SkeletonBase:
    """Build a vendored skeleton from a canonical key, alias, joint count or meta dict.

    Accepted `source` forms:
      - str: bridge key/alias or upstream name (e.g. `soma30`, `somaskel30`, `g1`)
      - int: joint count (22/30/34/77)
      - Mapping: a C++ `meta.json`-like dict with `skeleton` and/or `joints`
      - SkeletonBase instance (returned unchanged)
    """
    if isinstance(source, SkeletonBase):
        return source
    if isinstance(source, Mapping):
        key = skeleton_key_from_meta(source)
        return build_skeleton_for(key)
    key = canonical_skeleton_key(source)
    return build_skeleton(_SKELETON_CLASSES[key][0])


def skeleton_key_from_meta(meta: Mapping[str, Any]) -> str:
    """Infer the canonical skeleton key from a features/meta dict.

    `meta["skeleton"]` is the authority when it canonicalizes (it is what the C++ writer
    copies from the GGUF metadata); `meta["joints"]` is required to agree when both are
    present.  If a real model emits an unexpected skeleton spelling but a valid joint
    count, fall back to the joints with a warning (documented degradation).
    """
    key: str | None = None
    skeleton_error: ValueError | None = None
    skeleton_raw = meta.get("skeleton")
    if skeleton_raw is not None:
        try:
            key = canonical_skeleton_key(str(skeleton_raw))
        except ValueError as error:
            skeleton_error = error
    joints_raw = meta.get("joints")
    if joints_raw is not None:
        joints = int(joints_raw)
        key_from_joints = canonical_skeleton_key(joints)
        if key is not None and key != key_from_joints:
            raise FeatureFormatError(
                f"meta is inconsistent: skeleton={skeleton_raw!r} implies "
                f"{skeleton_nbjoints(key)} joints but joints={joints}"
            )
        key = key_from_joints
    if key is None:
        if skeleton_error is not None:
            raise FeatureFormatError(
                f"meta 'skeleton' value {skeleton_raw!r} is not a supported skeleton "
                f"({skeleton_error}) and there is no 'joints' fallback"
            ) from None
        raise FeatureFormatError(
            "meta must contain 'skeleton' (e.g. 'somaskel30') and/or 'joints' (22/30/34/77)"
        )
    if skeleton_error is not None:
        warnings.warn(
            f"meta 'skeleton' value {skeleton_raw!r} is not a recognized skeleton spelling; "
            f"falling back to joints={joints_raw} -> {key}",
            UserWarning,
            stacklevel=2,
        )
    return key


def skeleton_from_meta(meta: Mapping[str, Any]) -> SkeletonBase:
    """Build the session skeleton described by a features/meta dict."""
    return build_skeleton_for(skeleton_key_from_meta(meta))


def skeleton_from_joints(nbjoints: int) -> SkeletonBase:
    """Build a vendored skeleton from its joint count."""
    return build_skeleton_for(int(nbjoints))


def motion_dim(skeleton_or_key: SkeletonBase | str | int) -> int:
    """Kimodo motion-representation feature dimension: `9 + 12 * J`."""
    nbjoints = (
        skeleton_or_key.nbjoints
        if isinstance(skeleton_or_key, SkeletonBase)
        else skeleton_nbjoints(skeleton_or_key)  # type: ignore[arg-type]
    )
    return 9 + 12 * int(nbjoints)


def fps_from_meta(meta: Mapping[str, Any] | None, default: float = SUPPORTED_FPS) -> float:
    """Feature frame rate from a meta dict (the released models are all 30 fps)."""
    if not meta:
        return float(default)
    for key in ("fps", "frame_rate", "source_fps"):
        if meta.get(key) is not None:
            return float(meta[key])
    return float(default)


def get_motion_rep(
    skeleton: SkeletonBase,
    fps: float = SUPPORTED_FPS,
    *,
    stats: Stats | Mapping[str, Any] | str | Path | None = None,
    stats_path: str | Path | None = None,
) -> KimodoMotionRep:
    """Create a vendored `KimodoMotionRep` for a skeleton.

    Args:
        skeleton: vendored skeleton instance.
        fps: feature frame rate (30 for released models).
        stats: optional normalization statistics as a `Stats` object, a C++
            `meta["stats"]` mapping (`{"global_root": {...}, "body": {...}}`), or a
            path accepted by :func:`load_stats`. Only needed to encode/normalize
            features; the raw inverse path does not need statistics.
        stats_path: upstream split-stats folder (`global_root/`, `local_root/`,
            `body/`), forwarded to `KimodoMotionRep`.
    """
    if stats_path is not None:
        rep = KimodoMotionRep(skeleton, float(fps), stats_path=str(stats_path))
    else:
        rep = KimodoMotionRep(skeleton, float(fps))
    resolved_stats = load_stats(stats, skeleton=skeleton) if stats is not None else None
    if resolved_stats is not None:
        expected = motion_dim(skeleton)
        if int(resolved_stats.mean.shape[0]) != expected:
            raise FeatureFormatError(
                f"stats dimension {int(resolved_stats.mean.shape[0])} does not match "
                f"motion_rep_dim {expected} for {skeleton.nbjoints} joints"
            )
        rep.stats = resolved_stats
    assert rep.motion_rep_dim == motion_dim(skeleton)
    return rep


def stats_from_spec(spec: Mapping[str, Any] | None) -> Stats | None:
    """Build vendored `Stats` from a C++ `meta["stats"]` / `stats.json` mapping.

    Accepted shapes:
      - `{"global_root": {"mean": [...5], "std": [...5]}, "body": {"mean": [...], "std": [...]}}`
        (the C++ features-meta contract; `local_root` is ignored here because the
        motion-representation normalizer only covers `[global_root | body]`),
      - `{"mean": [...], "std": [...]}` (flat motion-representation statistics).
    """
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise FeatureFormatError(f"stats spec must be a mapping, got {type(spec).__name__}")

    if "mean" in spec and "std" in spec:
        mean = torch.as_tensor(np.asarray(spec["mean"], dtype=np.float32))
        std = torch.as_tensor(np.asarray(spec["std"], dtype=np.float32))
    else:
        parts_mean: list[np.ndarray] = []
        parts_std: list[np.ndarray] = []
        for part in ("global_root", "body"):
            if part not in spec:
                raise FeatureFormatError(
                    f"stats spec is missing the {part!r} block (expected global_root and body)"
                )
            block = spec[part]
            if not isinstance(block, Mapping) or "mean" not in block or "std" not in block:
                raise FeatureFormatError(f"stats block {part!r} must contain 'mean' and 'std'")
            parts_mean.append(np.asarray(block["mean"], dtype=np.float32).reshape(-1))
            parts_std.append(np.asarray(block["std"], dtype=np.float32).reshape(-1))
        mean = torch.as_tensor(np.concatenate(parts_mean))
        std = torch.as_tensor(np.concatenate(parts_std))

    if mean.shape != std.shape:
        raise FeatureFormatError(f"stats mean/std shape mismatch: {tuple(mean.shape)} vs {tuple(std.shape)}")
    stats = Stats()
    stats.register_from_tensors(mean, std)
    return stats


def load_stats(
    source: Stats | Mapping[str, Any] | str | Path | None,
    *,
    skeleton: SkeletonBase | str | int | None = None,
) -> Stats | None:
    """Load normalization statistics from a `Stats` object, C++ stats mapping or file.

    Supported file/dir forms:
      - a C++ `meta["stats"]`-style JSON file (or a stats.json with the same layout),
      - an `.npz` with `mean`/`std` arrays,
      - a split stats folder (`global_root/`, `local_root/`, `body/` each with
        `mean.npy`/`std.npy`) -- the upstream checkpoint layout,
      - a flat stats folder (`mean.npy`, `std.npy`) of length `motion_dim + 4`
        (`[global_root | local_root | body]`, upstream flat layout) or `motion_dim`.
    """
    if source is None or isinstance(source, Stats):
        return source
    if isinstance(source, Mapping):
        return stats_from_spec(source)

    path = Path(source).expanduser()
    if not path.exists():
        raise FeatureFormatError(f"stats path does not exist: {path}")

    if path.is_dir():
        if (path / "global_root" / "mean.npy").is_file():
            mean, std = _load_split_stats_dir(path)
        elif (path / "mean.npy").is_file():
            mean = load_npy_array(path / "mean.npy", description="stats mean").astype(np.float32).reshape(-1)
            std = load_npy_array(path / "std.npy", description="stats std").astype(np.float32).reshape(-1)
            mean, std = _maybe_slice_flat_stats(mean, std, skeleton)
        else:
            raise FeatureFormatError(
                f"stats folder {path} has neither global_root/mean.npy nor mean.npy"
            )
    elif path.suffix == ".json":
        with open(path, encoding="utf-8") as handle:
            loaded = stats_from_spec(json.load(handle))
        if loaded is None:
            raise FeatureFormatError(f"stats JSON {path} did not contain a statistics mapping")
        if skeleton is not None:
            expected = motion_dim(skeleton)
            if int(loaded.mean.shape[0]) != expected:
                raise FeatureFormatError(
                    f"stats {path} has dimension {int(loaded.mean.shape[0])}, expected {expected} "
                    "for the skeleton"
                )
        return loaded
    elif path.suffix == ".npz":
        with open_safe_npz(path, description="stats NPZ") as data:
            if "mean" not in data or "std" not in data:
                raise FeatureFormatError(f"stats npz {path} must contain 'mean' and 'std'")
            mean = np.asarray(data["mean"], dtype=np.float32).reshape(-1)
            std = np.asarray(data["std"], dtype=np.float32).reshape(-1)
            mean, std = _maybe_slice_flat_stats(mean, std, skeleton)
    else:
        raise FeatureFormatError(f"unsupported stats file format: {path}")

    if skeleton is not None:
        expected = motion_dim(skeleton)
        if mean.shape[0] != expected:
            raise FeatureFormatError(
                f"stats {path} has dimension {mean.shape[0]}, expected {expected} for the skeleton"
            )
    stats = Stats()
    stats.register_from_tensors(torch.from_numpy(mean), torch.from_numpy(std))
    return stats


def _load_split_stats_dir(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    global_root_mean = load_npy_array(folder / "global_root" / "mean.npy", description="stats mean").astype(np.float32).reshape(-1)
    global_root_std = load_npy_array(folder / "global_root" / "std.npy", description="stats std").astype(np.float32).reshape(-1)
    body_mean = load_npy_array(folder / "body" / "mean.npy", description="stats mean").astype(np.float32).reshape(-1)
    body_std = load_npy_array(folder / "body" / "std.npy", description="stats std").astype(np.float32).reshape(-1)
    local_root_path = folder / "local_root" / "mean.npy"
    if local_root_path.is_file():
        local_root_mean = load_npy_array(local_root_path, description="local root stats mean").astype(np.float32).reshape(-1)
        local_root_std = load_npy_array(folder / "local_root" / "std.npy", description="local root stats std").astype(np.float32).reshape(-1)
        if local_root_mean.shape != (4,) or local_root_std.shape != (4,):
            raise FeatureFormatError(
                f"local_root stats must have 4 values, got {local_root_mean.shape} / {local_root_std.shape}"
            )
    return (
        np.concatenate([global_root_mean, body_mean]),
        np.concatenate([global_root_std, body_std]),
    )


def _maybe_slice_flat_stats(
    mean: np.ndarray, std: np.ndarray, skeleton: SkeletonBase | str | int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Accept both the flat upstream layout [global_root(5)|local_root(4)|body] and raw D."""
    if skeleton is None:
        return mean, std
    expected = motion_dim(skeleton)
    if mean.shape[0] == expected:
        return mean, std
    if mean.shape[0] == expected + 4:
        # upstream flat layout: [global_root | local_root | body]
        keep = np.r_[0:5, 9 : expected + 4]
        return mean[keep], std[keep]
    raise FeatureFormatError(
        f"flat stats have dimension {mean.shape[0]}, expected {expected} (or {expected + 4} "
        "for the upstream [global_root|local_root|body] flat layout)"
    )


def encode_features(
    local_rot_mats: torch.Tensor | np.ndarray,
    root_positions: torch.Tensor | np.ndarray,
    skeleton: SkeletonBase,
    fps: float = SUPPORTED_FPS,
    *,
    rep: KimodoMotionRep | None = None,
    to_normalize: bool = False,
    stats: Stats | Mapping[str, Any] | str | Path | None = None,
    to_numpy: bool = True,
) -> np.ndarray | torch.Tensor:
    """Encode `(local_rot_mats [T,J,3,3], root_positions [T,3])` into features `[T,D]`.

    Thin wrapper around the vendored `KimodoMotionRep.__call__` used to build
    fixtures/tests and to re-encode multi-prompt outputs; not part of the C++ path.
    """
    local = torch.as_tensor(local_rot_mats, dtype=torch.float32)
    root = torch.as_tensor(root_positions, dtype=torch.float32)
    if rep is None:
        rep = get_motion_rep(skeleton, fps, stats=stats)
    features = rep(local, root, to_normalize=bool(to_normalize))
    return features.cpu().numpy() if to_numpy else features


def export_skeleton_for(skeleton: SkeletonBase) -> SkeletonBase:
    """Skeleton used for exports: SOMA30 expands to SOMA77 (upstream output contract)."""
    if isinstance(skeleton, SOMASkeleton30):
        return skeleton.somaskel77
    return skeleton


def is_soma_skeleton(skeleton: SkeletonBase) -> bool:
    return isinstance(skeleton, (SOMASkeleton30, SOMASkeleton77))


def is_soma30_skeleton(skeleton: SkeletonBase) -> bool:
    return isinstance(skeleton, SOMASkeleton30)


def is_g1_skeleton(skeleton: SkeletonBase) -> bool:
    return isinstance(skeleton, G1Skeleton34)


def is_smplx_skeleton(skeleton: SkeletonBase) -> bool:
    return isinstance(skeleton, SMPLXSkeleton22)


__all__ = [
    "SUPPORTED_FPS",
    "SKELETON_ALIASES",
    "canonical_skeleton_key",
    "skeleton_nbjoints",
    "skeleton_vendored_name",
    "build_skeleton_for",
    "skeleton_key_from_meta",
    "skeleton_from_meta",
    "skeleton_from_joints",
    "motion_dim",
    "fps_from_meta",
    "get_motion_rep",
    "stats_from_spec",
    "load_stats",
    "encode_features",
    "export_skeleton_for",
    "is_soma_skeleton",
    "is_soma30_skeleton",
    "is_g1_skeleton",
    "is_smplx_skeleton",
]
