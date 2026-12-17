#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate (or verify) python/VENDOR_MANIFEST.sha256.

Scope: the vendored upstream package (kimodo/), the vendored MotionCorrection
extension sources, the vendored smoke tests, and the packaging/evidence files
that this repository maintains.  Generated files (compiled extensions,
__pycache__, .egg-info, build/) are intentionally excluded.

Usage:
    python tools/gen_vendor_manifest.py            # rewrite the manifest
    python tools/gen_vendor_manifest.py --check    # verify the current manifest
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parent.parent / "python"
MANIFEST_PATH = PYTHON_ROOT / "VENDOR_MANIFEST.sha256"

EXCLUDED_PARTS = ("__pycache__", ".egg-info", "build", ".pytest_cache")
EXCLUDED_SUFFIXES = (".so", ".pyc", ".pyo")


def _is_excluded(path: Path) -> bool:
    """Return True when a path lies in an excluded build/cache directory.

    The parts must be evaluated relative to PYTHON_ROOT: an absolute
    checkout path can itself contain a directory named ``build`` (for example
    ``/tmp/build/ws12``), and inspecting the absolute parts used to silently
    drop every vendored file from the manifest in that layout (M-22).
    """
    relative_parts = path.relative_to(PYTHON_ROOT).parts
    for part in relative_parts[:-1]:
        if part in EXCLUDED_PARTS or part.endswith(".egg-info"):
            return True
    return path.suffix in EXCLUDED_SUFFIXES


def manifest_paths() -> list[Path]:
    paths: list[Path] = []
    for path in sorted((PYTHON_ROOT / "kimodo").rglob("*.py")):
        if path.is_file() and not _is_excluded(path):
            paths.append(path)
    for path in sorted((PYTHON_ROOT / "MotionCorrection").rglob("*")):
        if path.is_file() and not _is_excluded(path):
            paths.append(path)
    tests_directory = PYTHON_ROOT / "tests"
    for name in ("conftest.py", "evidence.py", "run_all.py"):
        paths.append(tests_directory / name)
    paths.extend(sorted(tests_directory.glob("test_0[1-9]_*.py")))
    for name in ("pyproject.toml", "README.md", "SMOKE_TEST.md", "setup.py"):
        paths.append(PYTHON_ROOT / name)
    return sorted(path.relative_to(PYTHON_ROOT) for path in paths)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def render() -> str:
    lines = [f"{digest(PYTHON_ROOT / path)}  {path.as_posix()}" for path in manifest_paths()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify instead of rewriting")
    args = parser.parse_args(argv)
    expected = render()
    if args.check:
        if not MANIFEST_PATH.is_file():
            print(f"missing {MANIFEST_PATH}", file=sys.stderr)
            return 1
        actual = MANIFEST_PATH.read_text(encoding="utf-8")
        if actual != expected:
            print("VENDOR_MANIFEST.sha256 is stale; rerun tools/gen_vendor_manifest.py", file=sys.stderr)
            return 1
        print(f"VENDOR_MANIFEST.sha256 is current ({len(expected.splitlines())} entries)")
        return 0
    MANIFEST_PATH.write_text(expected, encoding="utf-8")
    print(f"wrote {MANIFEST_PATH} ({len(expected.splitlines())} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
