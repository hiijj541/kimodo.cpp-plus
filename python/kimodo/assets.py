# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent

# --- kimodo.cpp-plus vendoring adapter -------------------------------------------------------
# Upstream resolves the data assets relative to the python package itself:
#   PACKAGE_ROOT / "assets"
# In this repository the (verbatim-copied, Apache-2.0) assets live in the shared
# repository tree at <repo>/assets (also used by the C++ side), i.e. two levels above
# the package directory (<repo>/python/kimodo). To keep the upstream semantics when the
# canonical in-package directory exists, resolution order is:
#   1. $KIMODO_ASSETS_DIR  (explicit override; path to the directory containing
#                           skeletons/ and demo/, i.e. <repo>/assets)
#   2. PACKAGE_ROOT / "assets"                 (canonical upstream layout, unchanged)
#   3. PACKAGE_ROOT.parent.parent / "assets"   (<repo>/assets, this repository)
# Function signatures and semantics below are unchanged from upstream.
_CANONICAL_ASSETS_ROOT = PACKAGE_ROOT / "assets"
_REPO_ASSETS_ROOT = PACKAGE_ROOT.parent.parent / "assets"


def _resolve_assets_root() -> Path:
    env_assets_root = os.environ.get("KIMODO_ASSETS_DIR")
    if env_assets_root:
        return Path(env_assets_root).expanduser().resolve()
    if _CANONICAL_ASSETS_ROOT.is_dir():
        return _CANONICAL_ASSETS_ROOT
    if _REPO_ASSETS_ROOT.is_dir():
        return _REPO_ASSETS_ROOT
    return _CANONICAL_ASSETS_ROOT


ASSETS_ROOT = _resolve_assets_root()
DEMO_ASSETS_ROOT = ASSETS_ROOT / "demo"
DEMO_EXAMPLES_ROOT = DEMO_ASSETS_ROOT / "examples"
SKELETONS_ROOT = ASSETS_ROOT / "skeletons"
SOMA_ASSETS_ROOT = ASSETS_ROOT / "SOMA"


def _missing_asset_error(asset_path: Path) -> FileNotFoundError:
    """Build the actionable error raised when a vendored asset cannot be found.

    An editable install finds the repository assets through the resolution order
    above, but a wheel installed into site-packages has neither candidate unless
    the wheel was built by setup.py's build_py hook (which bundles the assets).
    Without this hint the caller only sees a bare torch.load/open failure and
    cannot tell that KIMODO_ASSETS_DIR is the intended escape hatch.
    """
    return FileNotFoundError(
        f"Kimodo asset not found: {asset_path}. "
        "This install cannot find the vendored skeletons/ and demo/ tree. "
        "Reinstall a wheel built from a kimodo.cpp-plus repository checkout "
        "(it bundles assets/ as kimodo/assets), or set KIMODO_ASSETS_DIR to a "
        "directory that contains skeletons/ and demo/."
    )


def skeleton_asset_path(*parts: str) -> Path:
    """Return the path to a vendored skeleton asset without touching the filesystem.

    Upstream semantics: callers decide whether a missing asset is an error.  In
    particular the exporters use this helper as a default argument, so it must
    never fail at import time (a missing asset falls back to zeros there).
    """
    return SKELETONS_ROOT.joinpath(*parts)


def demo_asset_path(*parts: str) -> Path:
    """Return the path to a vendored demo asset without touching the filesystem."""
    return DEMO_ASSETS_ROOT.joinpath(*parts)


def require_skeleton_asset(*parts: str) -> Path:
    """Resolve a skeleton asset path and raise an actionable error when it is missing.

    Use this from callers that cannot degrade gracefully (for example loading a
    skeleton's neutral joints); the exporters keep using :func:`skeleton_asset_path`
    so their zero-array fallbacks remain reachable.
    """
    asset_path = skeleton_asset_path(*parts)
    if not asset_path.exists():
        raise _missing_asset_error(asset_path)
    return asset_path


def require_demo_asset(*parts: str) -> Path:
    """Resolve a demo asset path and raise an actionable error when it is missing."""
    asset_path = demo_asset_path(*parts)
    if not asset_path.exists():
        raise _missing_asset_error(asset_path)
    return asset_path
