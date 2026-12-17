# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the skeleton-data and FK-golden generators.

They import the *read-only* upstream reference implementation
(`upstream-src/kimodo`) without executing `kimodo/__init__.py` (which pulls the
full model stack and optional heavy dependencies), and instantiate its skeleton
classes from an asset directory.

The upstream snapshot ships two corrupt (download-error text) skeleton assets;
see `tools/asset_fallbacks/README.md`. `prepare_assets()` materializes a small
temporary asset tree that replaces exactly those files with the checked-in
fallback copies, so `SkeletonBase.__init__` can run unmodified.
"""

from __future__ import annotations

import hashlib
import pathlib
import shutil
import sys
import tempfile
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
# The tracked vendored upstream subset under repo/python is self-contained, so
# generators work from a clean checkout.  A sibling upstream-src snapshot is
# still accepted as an explicit override (or fallback when python/ is absent).
VENDORED_UPSTREAM = REPO_ROOT / "python"
SIBLING_UPSTREAM = REPO_ROOT.parent / "upstream-src"
DEFAULT_UPSTREAM = (
    VENDORED_UPSTREAM
    if (VENDORED_UPSTREAM / "kimodo" / "skeleton" / "definitions.py").is_file()
    else SIBLING_UPSTREAM
)
DEFAULT_ASSETS = REPO_ROOT / "assets" / "skeletons"
FALLBACK_DIR = pathlib.Path(__file__).resolve().parent / "asset_fallbacks"

# (upstream class name, asset folder name, canonical key, GGUF/model alias keys)
SKELETON_SPECS = (
    ("SMPLXSkeleton22", "smplx22", "smplx22", ()),
    ("SOMASkeleton30", "somaskel30", "somaskel30", ("soma30",)),
    ("SOMASkeleton77", "somaskel77", "somaskel77", ("soma77",)),
    ("G1Skeleton34", "g1skel34", "g1skel34", ("g1",)),
)

# Corrupt asset -> checked-in fallback file name (in tools/asset_fallbacks/).
FALLBACK_FILES = {
    "smplx22/joints.p": "smplx22_joints.p",
    "somaskel77/standard_t_pose_global_offsets_rots.p": (
        "somaskel77_standard_t_pose_global_offsets_rots.p"
    ),
}

def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _looks_like_serialized_tensor(path: pathlib.Path) -> bool:
    """A real torch save (torch>=1.6 default) is a zip archive starting with PK."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(8)
    except OSError:
        return False
    return head[:2] == b"PK"


def load_upstream_package(upstream_root: pathlib.Path | str | None = None) -> types.ModuleType:
    """Import `kimodo` as a namespace package rooted at upstream-src/kimodo.

    `kimodo/__init__.py` imports the model stack; bypassing it keeps the
    generators dependent only on the skeleton/geometry modules.
    """
    root = pathlib.Path(upstream_root or DEFAULT_UPSTREAM)
    package_dir = (root / "kimodo").resolve()
    if not (package_dir / "skeleton" / "definitions.py").is_file():
        raise SystemExit(f"upstream kimodo package not found at {package_dir}")
    module = sys.modules.get("kimodo")
    if module is not None:
        # L-016: never silently reuse a different already-imported kimodo
        # package (e.g. an installed release instead of the reference tree).
        package_paths = getattr(module, "__path__", None)
        if package_paths is None or all(
            pathlib.Path(path).resolve() != package_dir for path in package_paths
        ):
            raise SystemExit(
                f"kimodo module is already imported from {package_paths!r}, "
                f"expected the reference package {str(package_dir)}"
            )
        return module
    module = types.ModuleType("kimodo")
    module.__path__ = [str(package_dir)]
    module.__file__ = str(package_dir / "__init__.py")
    sys.modules["kimodo"] = module
    return module


def read_upstream_version(upstream_root: pathlib.Path | str | None = None) -> str:
    """Read the kimodo package version from an upstream pyproject.toml."""
    root = pathlib.Path(upstream_root or DEFAULT_UPSTREAM)
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            import tomllib

            with open(pyproject, "rb") as handle:
                parsed = tomllib.load(handle)
            version = parsed.get("project", {}).get("version")
            if version:
                return str(version)
        except Exception:
            pass
    return "unknown"


def prepare_assets(assets_root: pathlib.Path | str, workdir: pathlib.Path | str | None = None):
    """Materialize an asset tree usable by upstream `SkeletonBase`.

    Valid files are symlinked, corrupt ones are replaced by the checked-in
    fallback copies. Returns `(asset_tree_path, substitutions)` where
    `substitutions` is a list of dicts describing what was substituted.
    """
    assets_root = pathlib.Path(assets_root)
    if not assets_root.is_dir():
        raise SystemExit(f"skeleton asset directory not found: {assets_root}")
    tree = pathlib.Path(workdir) if workdir is not None else pathlib.Path(
        tempfile.mkdtemp(prefix="kimodo-skel-assets-")
    )
    tree.mkdir(parents=True, exist_ok=True)
    substitutions = []
    for folder in sorted({spec[1] for spec in SKELETON_SPECS}):
        source_dir = assets_root / folder
        if not source_dir.is_dir():
            raise SystemExit(f"missing skeleton asset folder: {source_dir}")
        for source in sorted(source_dir.iterdir()):
            if not source.is_file():
                continue
            rel = f"{folder}/{source.name}"
            target = tree / folder / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            fallback_name = FALLBACK_FILES.get(rel)
            needs_fallback = source.suffix == ".p" and not _looks_like_serialized_tensor(source)
            if fallback_name is not None:
                # Also substitute any *other* non-torch .p (defensive).
                needs_fallback = needs_fallback or not _looks_like_serialized_tensor(source)
            if needs_fallback:
                if fallback_name is None:
                    raise SystemExit(
                        f"corrupt upstream asset {source} ({source.stat().st_size} B) and no fallback is registered"
                    )
                fallback = FALLBACK_DIR / fallback_name
                if not fallback.is_file():
                    raise SystemExit(f"missing fallback asset {fallback}")
                shutil.copyfile(fallback, target)
                substitutions.append(
                    {
                        "asset": source.relative_to(assets_root).as_posix(),
                        "fallback": "tools/asset_fallbacks/" + fallback.name,
                        "asset_sha256": sha256_file(source),
                        "fallback_sha256": sha256_file(fallback),
                        "bytes": fallback.stat().st_size,
                    }
                )
            else:
                try:
                    target.symlink_to(source.resolve())
                except OSError:
                    shutil.copyfile(source, target)
    return tree, substitutions


def build_skeletons(assets_root: pathlib.Path | str | None = None,
                    upstream_root: pathlib.Path | str | None = None):
    """Instantiate the four upstream skeletons and return (dict, provenance).

    The dict is keyed by the canonical names ("smplx22", "somaskel30",
    "somaskel77", "g1skel34").
    """
    assets_root = pathlib.Path(assets_root or DEFAULT_ASSETS)
    load_upstream_package(upstream_root)
    from kimodo.skeleton import definitions as definitions_module  # noqa: PLC0415

    tree, substitutions = prepare_assets(assets_root)
    skeletons = {}
    for class_name, folder, key, _aliases in SKELETON_SPECS:
        skeleton_class = getattr(definitions_module, class_name)
        skeletons[key] = skeleton_class(folder=str(tree / folder))
    return skeletons, {"asset_tree": str(tree), "substitutions": substitutions}


def inject_soma77(soma30, soma77) -> None:
    """Make `SOMASkeleton30.to_SOMASkeleton77` use our already-built 77 instance.

    The upstream helper lazily builds `SOMASkeleton77()` from the *package*
    assets; injecting the instance keeps the generators independent of the
    corrupt package copy (and makes runs deterministic).
    """
    soma30._somaskel77 = soma77


