#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""Source-tree identity and git state for the parity evidence chain.

The parity report/results record the *tree* they were produced from, not just
the commit hash.  This makes the evidence valid for an uncommitted working tree
(the state of this audit-fix effort) while still failing as soon as any
non-evidence source, input, test or documentation file changes after the
evidence was generated.

The fingerprint is deliberately independent of run artifacts and gitignored
paths.  It covers every file git would ship or show as an untracked,
non-ignored file, with two exceptions: the evidence files themselves
(tests/parity/REPORT.md and tests/parity/results.json).  Submodules are
represented by the checked-out submodule commit.

Only the Python standard library and the `git` command are used so both the
harness (with numpy/torch available) and the lightweight check_report.py gate
can share exactly one implementation.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Iterable

EVIDENCE_FILES = (
    "tests/parity/REPORT.md",
    "tests/parity/results.json",
)
SOURCE_TREE_ALGORITHM = "sha256-sorted-path-nul-content-sha256-lf-v1"
_CHUNK = 1 << 20


def _run_git(repository: Path, *arguments: str, binary: bool = False):
    # `-c safe.directory=*` keeps fingerprinting deterministic when a
    # submodule's gitdir is owned by a different uid (the usual container /
    # Android-proot layout reports "dubious ownership" for a plain
    # `git -C submodule` query and would otherwise fall back to a different
    # digest string).
    return subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(repository), *arguments],
        capture_output=True,
        text=not binary,
        check=False,
    )


def _git_text(repository: Path, *arguments: str) -> str:
    result = _run_git(repository, *arguments)
    return result.stdout.strip() if result.returncode == 0 else "<git failed>"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tracked_modes(repository: Path) -> dict[str, str]:
    """Map repo-relative path -> git mode for every tracked index entry."""
    result = _run_git(repository, "ls-files", "-s", "-z", binary=True)
    if result.returncode != 0:
        return {}
    modes: dict[str, str] = {}
    for entry in result.stdout.split(b"\0"):
        if not entry:
            continue
        metadata, separator, raw_path = entry.partition(b"\t")
        if not separator:
            continue
        fields = metadata.split(b" ")
        if len(fields) < 3:
            continue
        modes[raw_path.decode("utf-8", "surrogateescape")] = fields[0].decode("ascii")
    return modes


def _enumerate_paths(repository: Path) -> list[str]:
    """Tracked + untracked non-ignored repo-relative paths, sorted."""
    result = _run_git(
        repository,
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        binary=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "cannot enumerate repository files: " + result.stderr.decode("utf-8", "replace").strip()
        )
    paths = {
        entry.decode("utf-8", "surrogateescape")
        for entry in result.stdout.split(b"\0")
        if entry
    }
    return sorted(paths)


def source_tree_fingerprint(
    repository: Path | str,
    *,
    excluded: Iterable[str] = EVIDENCE_FILES,
) -> dict[str, Any]:
    """Compute the deterministic source-tree fingerprint for ``repository``.

    Returns ``algorithm``, ``fingerprint``, ``file_count`` and the normalised
    exclusion list.  Any content/mode-relevant-file change in the tree changes
    the fingerprint; the two evidence files themselves are excluded so
    regenerating evidence does not invalidate its own declaration.
    """
    repository = Path(repository).resolve()
    excluded_set = {path.replace("\\", "/") for path in excluded}
    modes = _tracked_modes(repository)
    lines: list[bytes] = []
    file_count = 0
    for relative in _enumerate_paths(repository):
        normalised = relative.replace("\\", "/")
        if normalised in excluded_set:
            continue
        candidate = repository / relative
        if modes.get(relative) == "160000":
            submodule_head = _run_git(candidate, "rev-parse", "HEAD")
            if submodule_head.returncode == 0 and submodule_head.stdout.strip():
                digest = "submodule:" + submodule_head.stdout.strip()
            else:
                digest = "submodule-index:" + _git_text(
                    repository, "rev-parse", f":{relative}"
                )
        elif candidate.is_file():
            digest = _file_sha256(candidate)
        elif candidate.is_dir():
            digest = "<directory>"
        else:
            digest = "<missing>"
        lines.append(digest.encode("ascii") + b"\0" + relative.encode("utf-8", "surrogateescape") + b"\n")
        file_count += 1
    manifest = b"".join(lines)
    return {
        "algorithm": SOURCE_TREE_ALGORITHM,
        "fingerprint": hashlib.sha256(manifest).hexdigest(),
        "file_count": file_count,
        "excluded": sorted(excluded_set),
    }


def _exclude_pathspecs(excluded: Iterable[str]) -> list[str]:
    return [f":(exclude){path}" for path in excluded]


def source_git_state(
    repository: Path | str,
    *,
    excluded: Iterable[str] = EVIDENCE_FILES,
) -> dict[str, Any]:
    """Git metadata plus the filtered dirty-file list.

    ``working_tree`` and ``status_lines`` intentionally ignore the two evidence
    files so regenerating REPORT.md/results.json does not make the source tree
    look dirty.  ``describe`` carries ``-dirty`` exactly when the source tree is
    dirty.
    """
    repository = Path(repository).resolve()
    excluded_list = list(excluded)
    pathspecs = [".", *_exclude_pathspecs(excluded_list)]
    raw_status = _run_git(repository, "status", "--porcelain", "--", *pathspecs)
    status_text = raw_status.stdout if raw_status.returncode == 0 else ""
    status_lines = [line for line in status_text.splitlines() if line.strip()]
    working_tree = "dirty" if status_lines else "clean"
    try:
        raw_status_output = _run_git(repository, "status", "--porcelain").stdout or ""
    except Exception:  # pragma: no cover - git invocation unexpected failure
        raw_status_output = ""
    describe = _git_text(repository, "describe", "--always")
    if working_tree == "dirty" and not describe.endswith("-dirty"):
        describe += "-dirty"
    diff_result = _run_git(repository, "diff", "HEAD", "--", *pathspecs, binary=True)
    diff_bytes = diff_result.stdout if diff_result.returncode == 0 else b""
    return {
        "commit": _git_text(repository, "rev-parse", "HEAD"),
        "branch": _git_text(repository, "rev-parse", "--abbrev-ref", "HEAD"),
        "describe": describe,
        "working_tree": working_tree,
        "status_lines": status_lines,
        "dirty_files": status_lines,
        "tracked_diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
        "raw_working_tree": "dirty" if raw_status_output.strip() else "clean",
    }


def current_evidence_state(repository: Path | str) -> dict[str, Any]:
    """Convenience: git state + source-tree fingerprint for one repository."""
    repository = Path(repository).resolve()
    git = source_git_state(repository)
    tree = source_tree_fingerprint(repository)
    git["source_tree"] = tree
    return git
