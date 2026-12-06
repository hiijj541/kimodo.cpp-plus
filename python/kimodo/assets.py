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


def skeleton_asset_path(*parts: str) -> Path:
    return SKELETONS_ROOT.joinpath(*parts)


def demo_asset_path(*parts: str) -> Path:
    return DEMO_ASSETS_ROOT.joinpath(*parts)
