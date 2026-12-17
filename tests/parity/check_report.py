#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the committed parity REPORT/results evidence chain (C-01, M-28).

Checks performed:
  * REPORT.md records a clean working tree at the tested commit (no -dirty hash).
  * The tested commit is HEAD itself, or an ancestor of HEAD where every commit
    since the tested commit only touched committed evidence files
    (tests/parity/REPORT.md and tests/parity/results.json).
  * REPORT Overall is PASS with zero failed and zero skipped checks.
  * REPORT records the tested CLI sha256 and reference manifest sha256, and the
    committed slim results.json records the same values and PASS summary.
  * REPORT points at the committed results.json.

This script is intentionally independent of model weights and run artifacts
(only git and committed files are read), so CI can run it on every push.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

EVIDENCE_FILES = {
    "tests/parity/REPORT.md",
    "tests/parity/results.json",
}
GIT_LINE = re.compile(
    r"^- Git: ([0-9a-f]{40}) \(([^,]+), ([^)]+)\); working tree (clean|dirty)$",
    re.MULTILINE,
)
OVERALL_LINE = re.compile(r"^- Overall: \*\*(PASS|FAIL)\*\*$", re.MULTILINE)
CHECKS_LINE = re.compile(
    r"^- Checks: (\d+) passed, (\d+) failed, (\d+) skipped \(total (\d+)\)$",
    re.MULTILINE,
)
CLI_LINE = re.compile(r"^- Tested CLI: .* sha256 ([0-9a-f]{64})$", re.MULTILINE)
MANIFEST_LINE = re.compile(r"^- Reference manifest sha256: ([0-9a-f]{64})$", re.MULTILINE)


def run_git(repository: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repository), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def verify_report(repository: Path, report_path: Path, results_path: Path) -> list[str]:
    problems: list[str] = []
    if not report_path.is_file():
        return [f"missing report {report_path}"]
    if not results_path.is_file():
        return [f"missing public results {results_path}"]
    report_text = report_path.read_text(encoding="utf-8")
    try:
        results: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001
        return [f"results JSON is unreadable: {error}"]

    git_match = GIT_LINE.search(report_text)
    if git_match is None:
        problems.append("REPORT is missing the standard '- Git: <sha> (<branch>, <describe>); working tree ...' line")
    else:
        tested_commit, _branch, describe, working_tree = git_match.groups()
        if working_tree != "clean":
            problems.append(f"REPORT records a {working_tree} working tree at the tested commit")
        if "-dirty" in describe:
            problems.append(f"REPORT Git describe contains a dirty suffix: {describe}")
        head_result = run_git(repository, "rev-parse", "HEAD")
        if head_result.returncode != 0:
            problems.append(f"cannot resolve HEAD: {head_result.stderr.strip()}")
        else:
            head = head_result.stdout.strip()
            exists = run_git(repository, "cat-file", "-e", f"{tested_commit}^{{commit}}")
            if exists.returncode != 0:
                problems.append(f"REPORT tested commit {tested_commit} does not exist in this clone")
            elif tested_commit != head:
                ancestor = run_git(repository, "merge-base", "--is-ancestor", tested_commit, head)
                if ancestor.returncode != 0:
                    problems.append(
                        f"REPORT tested commit {tested_commit} is not an ancestor of HEAD {head}"
                    )
                else:
                    changed = run_git(repository, "diff", "--name-only", tested_commit, head)
                    changed_files = {line.strip() for line in changed.stdout.splitlines() if line.strip()}
                    unexpected = sorted(changed_files - EVIDENCE_FILES)
                    if unexpected:
                        problems.append(
                            "commits after the tested revision changed non-evidence files: "
                            + ", ".join(unexpected)
                        )
                    if not changed_files:
                        problems.append("REPORT tested commit differs from HEAD but no evidence files changed")

    overall_match = OVERALL_LINE.search(report_text)
    if overall_match is None or overall_match.group(1) != "PASS":
        problems.append("REPORT Overall line is missing or not PASS")
    checks_match = CHECKS_LINE.search(report_text)
    if checks_match is None:
        problems.append("REPORT checks summary line is missing")
    else:
        passed, failed, skipped, total = (int(value) for value in checks_match.groups())
        if failed != 0 or skipped != 0:
            problems.append(f"REPORT records failed={failed} skipped={skipped} (expected zero)")
        if passed + failed + skipped != total:
            problems.append("REPORT check counts do not sum to the reported total")

    summary = results.get("summary") or {}
    if summary.get("overall") != "PASS":
        problems.append(f"results.json summary.overall is {summary.get('overall')!r}, not PASS")
    if summary.get("failed") != 0 or summary.get("skipped") != 0:
        problems.append(
            f"results.json records failed={summary.get('failed')} skipped={summary.get('skipped')} (expected zero)"
        )
    if summary.get("failures"):
        problems.append("results.json summary.failures is non-empty")

    cli_match = CLI_LINE.search(report_text)
    results_cli_sha = (results.get("cli") or {}).get("sha256")
    if cli_match is None:
        problems.append("REPORT is missing the tested CLI sha256 line")
    elif results_cli_sha != cli_match.group(1):
        problems.append("REPORT CLI sha256 does not match results.json cli.sha256")

    manifest_match = MANIFEST_LINE.search(report_text)
    results_manifest_sha = (results.get("reference") or {}).get("manifest_sha256")
    if manifest_match is None:
        problems.append("REPORT is missing the reference manifest sha256 line")
    elif results_manifest_sha != manifest_match.group(1):
        problems.append("REPORT manifest sha256 does not match results.json reference.manifest_sha256")

    if "tests/parity/results.json" not in report_text:
        problems.append("REPORT does not point at the committed tests/parity/results.json")

    if results.get("format") != "kimodo-parity-results-public-v1":
        problems.append(f"unexpected public results format {results.get('format')!r}")

    tested_git = (results.get("environment") or {}).get("git") or {}
    if git_match is not None and tested_git.get("commit") != git_match.group(1):
        problems.append("results.json environment.git.commit does not match REPORT Git line")
    if tested_git.get("working_tree") != "clean":
        problems.append("results.json environment.git.working_tree is not clean")

    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    repository_default = Path(__file__).resolve().parents[2]
    parser.add_argument("--repo", type=Path, default=repository_default)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=None)
    arguments = parser.parse_args(argv)
    repository = arguments.repo.resolve()
    report_path = arguments.report or repository / "tests" / "parity" / "REPORT.md"
    results_path = arguments.results or repository / "tests" / "parity" / "results.json"
    problems = verify_report(repository, report_path, results_path)
    if problems:
        print("parity evidence check FAILED:", file=sys.stderr)
        for problem in problems:
            print("  - " + problem, file=sys.stderr)
        return 1
    print(f"parity evidence check PASS: {report_path} matches HEAD-relative evidence rules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
