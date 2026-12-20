# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import hmac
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

# --- kimodo.cpp-plus asset integrity (audit P1-6) --------------------------------------------
# KIMODO_ASSETS_DIR can redirect the asset root, so a malicious/tampered tree must not silently
# replace the vendored skeleton tensors.  The skeleton files loaded by the Python stack are
# pinned by SHA-256 and verified before deserialization (see verify_skeleton_asset()).  The
# hashes are over the verbatim vendored files in <repo>/assets/skeletons (recorded in
# assets/README.md provenance); updating an asset requires updating this manifest.
SKELETON_ASSET_SHA256: dict[str, str] = {
    "g1skel34/joints.p": "16b6c234face0b93143a45db7677f02da4a62835300da5401b6acf89dc7d985e",
    "g1skel34/rest_pose_local_rot.p": "23b364230e55d67bd6400a4618a2e22c4b99924f1f86fccb19b725766990fa41",
    "g1skel34/xml/g1.xml": "5d76cf92f00dd49d6eb9fae38d7d38e46886848b602ac691051e886c3bcccfb1",
    "smplx22/beta.npy": "abfc1cc9e819d017580739e4a65b39458ae840808f01819ad54260283575fa11",
    "smplx22/joints.p": "cb4a2fdb4f1a5b49314b3e13eb33bf35700f4a2aef09c7a1976123f9154976e9",
    "smplx22/mean_hands.npy": "eff97ce9d98bfb1495501d8f00a883c08bfdfc05079037e9832f5d64b58d0e39",
    "somaskel30/joints.p": "f8582822d4f7cdd7c9cbb5ee8003f07d3116155fc49be11ed125d373d13e4e8a",
    "somaskel30/soma_base_fit_mhr_params.npz": "61f0b96c8386a19d44823faf4399816642b7e20691ed5b398c7402921090096e",
    "somaskel77/bvh_joints.p": "acea0ea0902e5a0215f0e2bc6ba75d05f2e73a62dc820017d233dce2202ed109",
    "somaskel77/joints.p": "dc5fd8e39e0ff312f5d0f536a87ac22ac58445e13443fcb8ab54e6817cb97ce7",
    "somaskel77/relaxed_hands_rest_pose.npy": "64a3828e0d1ef1f1de8228c74eba8040c0810d898169f1892d8997a213b2b64c",
    "somaskel77/skin_standard.npz": "90ee2cdf50f168382a7dd7e9c88b118298aba0aca4b72022080c89c4bab0ceb2",
    "somaskel77/somaskel77_standard_tpose.bvh": "3e8cdaf72d2b12a25450ff1af7da261175a830e186c1e07ff094f99ef604d85b",
    "somaskel77/standard_t_pose_global_offsets_rots.p": "464a8a95159d5e26ad24a702107aec86698935deeb034e02c9fe51e55472d75b",
}

ALLOW_UNVERIFIED_ASSETS_ENV_VAR = "KIMODO_ALLOW_UNVERIFIED_ASSETS"
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


class AssetIntegrityError(ValueError):
    """Raised when a vendored skeleton asset fails SHA-256 integrity verification."""


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY_VALUES


def _validate_asset_parts(parts: tuple[str, ...]) -> tuple[str, ...]:
    """Reject absolute or parent-traversing path components for asset lookups."""
    validated: list[str] = []
    for part in parts:
        text = os.fspath(part)
        candidate = Path(text)
        if candidate.is_absolute():
            raise ValueError(f"Kimodo asset path component must be relative: {text!r}")
        if os.path.pardir in candidate.parts:
            raise ValueError(f"Kimodo asset path must not contain '..': {text!r}")
        validated.append(text)
    return tuple(validated)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_skeleton_asset(path: str | Path, *, expected_key: str | None = None) -> Path:
    """Verify a skeleton asset against the pinned vendored SHA-256 manifest.

    Args:
        path: Asset file path (for example ``<assets>/skeletons/somaskel30/joints.p``).
        expected_key: Canonical manifest key (``"<skeleton>/<relative path>"``).  When
            omitted, the key is derived relative to :data:`SKELETONS_ROOT`.

    Returns:
        The same path, after successful verification.

    Raises:
        FileNotFoundError: The asset does not exist.
        AssetIntegrityError: The asset is outside the configured skeleton root, has no
            manifest entry, or its bytes differ from the pinned hash.

    The explicit ``KIMODO_ALLOW_UNVERIFIED_ASSETS=1`` opt-out exists for custom
    skeleton asset trees; it disables this check only and does not disable the safe
    deserializers (``weights_only=True`` / ``allow_pickle=False``) used by loaders.
    """
    asset_path = Path(path)
    if _env_flag_enabled(ALLOW_UNVERIFIED_ASSETS_ENV_VAR):
        return asset_path
    if not asset_path.exists():
        raise _missing_asset_error(asset_path)
    if not asset_path.is_file():
        raise AssetIntegrityError(f"Kimodo asset is not a regular file: {asset_path}")

    key = expected_key
    if key is None:
        try:
            key = asset_path.resolve().relative_to(SKELETONS_ROOT.resolve()).as_posix()
        except ValueError:
            raise AssetIntegrityError(
                f"Refusing to load unverified skeleton asset outside the configured skeleton "
                f"root ({SKELETONS_ROOT}): {asset_path}. Set "
                f"{ALLOW_UNVERIFIED_ASSETS_ENV_VAR}=1 only for trusted custom asset trees."
            ) from None

    expected = SKELETON_ASSET_SHA256.get(key)
    if expected is None:
        raise AssetIntegrityError(
            f"Refusing to load skeleton asset {asset_path}: {key!r} is not in the pinned "
            f"vendored-asset SHA-256 manifest. Set {ALLOW_UNVERIFIED_ASSETS_ENV_VAR}=1 only "
            "for trusted custom asset trees."
        )

    actual = _sha256_file(asset_path)
    if not hmac.compare_digest(actual, expected):
        raise AssetIntegrityError(
            f"Skeleton asset integrity check failed for {asset_path}: expected SHA-256 "
            f"{expected}, got {actual}. The tampered file was not loaded."
        )
    return asset_path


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
    Absolute or parent-traversing components are rejected as a path boundary check.
    """
    return SKELETONS_ROOT.joinpath(*_validate_asset_parts(parts))


def demo_asset_path(*parts: str) -> Path:
    """Return the path to a vendored demo asset without touching the filesystem."""
    return DEMO_ASSETS_ROOT.joinpath(*_validate_asset_parts(parts))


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
