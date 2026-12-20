#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""Verify the parity REPORT/results evidence chain against the current tree.

The evidence may describe either a clean checkout or an uncommitted working
tree, but it must be bound to the exact tree it was produced from:

  * REPORT.md records the tested commit, working-tree state and a SHA-256
    source-tree fingerprint over every tracked/untracked non-ignored file except
    the two evidence files themselves (tests/parity/REPORT.md and
    tests/parity/results.json).
  * results.json records the same commit/working-tree state, the same source
    tree fingerprint (algorithm, file count, exclusions) and the dirty-file
    list; recomputing the fingerprint on the current working tree must match
    byte-for-byte, so any later edit to a source, test, input, generator or
    documentation file fails the gate as stale evidence.
  * The tested commit exists in this clone and is HEAD or an ancestor of HEAD
    followed only by commits touching the evidence files.
  * The working-tree state, dirty-file list and tracked diff hash recorded in
    the evidence still match the repository.
  * REPORT Overall is PASS with zero failed and zero skipped checks, and the
    reported counts agree with results.json.
  * REPORT and results.json agree on the tested CLI sha256 and reference
    manifest sha256, and results.json uses the public v2 schema.

Only git and the Python standard library are needed (no model weights, torch,
numpy or run artifacts), so CI can run it on every push.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_PARITY_DIR = Path(__file__).resolve().parent
if str(_PARITY_DIR) not in sys.path:
    sys.path.insert(0, str(_PARITY_DIR))

import evidence_tree  # noqa: E402

PUBLIC_RESULTS_FORMAT = "kimodo-parity-results-public-v2"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
GIT_LINE = re.compile(
    r"^- Git: ([0-9a-f]{40}) \(([^,]+), ([^)]+)\); working tree (clean|dirty)$",
    re.MULTILINE,
)
TREE_LINE = re.compile(
    r"^- Source tree fingerprint: sha256 ([0-9a-f]{64}) "
    r"\((\d+) files; algorithm ([a-z0-9-]+); evidence files excluded\)$",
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


def _describe_list_delta(recorded: list[str], current: list[str]) -> str:
    recorded_set, current_set = set(recorded), set(current)
    added = sorted(current_set - recorded_set)
    removed = sorted(recorded_set - current_set)
    parts = []
    if added:
        parts.append("now present: " + ", ".join(added[:12]) + (" ..." if len(added) > 12 else ""))
    if removed:
        parts.append("no longer present: " + ", ".join(removed[:12]) + (" ..." if len(removed) > 12 else ""))
    return "; ".join(parts)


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

    current_git = evidence_tree.source_git_state(repository)
    current_tree = evidence_tree.source_tree_fingerprint(repository)

    git_match = GIT_LINE.search(report_text)
    if git_match is None:
        problems.append("REPORT is missing the standard '- Git: <sha> (<branch>, <describe>); working tree ...' line")
    else:
        tested_commit, _branch, describe, working_tree = git_match.groups()
        if working_tree == "clean" and "-dirty" in describe:
            problems.append(f"REPORT records a clean working tree with a dirty describe suffix: {describe}")
        if working_tree == "dirty" and not describe.endswith("-dirty"):
            problems.append(f"REPORT records a dirty working tree without a -dirty describe suffix: {describe}")
        head = current_git.get("commit", "")
        if not head or head == "<git failed>":
            problems.append(f"cannot resolve HEAD: {run_git(repository, 'rev-parse', 'HEAD').stderr.strip()}")
        else:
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
                    unexpected = sorted(changed_files - set(evidence_tree.EVIDENCE_FILES))
                    if unexpected:
                        problems.append(
                            "commits after the tested revision changed non-evidence files: "
                            + ", ".join(unexpected)
                        )
                    if not changed_files:
                        problems.append(
                            "REPORT tested commit differs from HEAD but no evidence files changed"
                        )
        if working_tree != current_git.get("working_tree"):
            problems.append(
                "REPORT working tree is "
                f"{working_tree!r} but the current non-evidence tree is "
                f"{current_git.get('working_tree')!r}"
            )
        describe_result = run_git(repository, "describe", "--always", tested_commit)
        if describe_result.returncode == 0:
            expected_describe = describe_result.stdout.strip()
            if working_tree == "dirty" and not expected_describe.endswith("-dirty"):
                expected_describe += "-dirty"
            if describe != expected_describe:
                problems.append(
                    f"REPORT describe {describe!r} does not match tested commit {tested_commit} "
                    f"(expected {expected_describe!r})"
                )
        else:
            problems.append(f"cannot describe tested commit {tested_commit}: {describe_result.stderr.strip()}")

    tree_match = TREE_LINE.search(report_text)
    results_environment = results.get("environment") or {}
    results_tree = results_environment.get("source_tree") or {}
    if tree_match is None:
        problems.append(
            "REPORT is missing the '- Source tree fingerprint: sha256 <hex> (<N> files; algorithm ...; "
            "evidence files excluded)' line"
        )
    else:
        report_fingerprint, report_count, report_algorithm = tree_match.groups()
        if results_tree.get("fingerprint") != report_fingerprint:
            problems.append("REPORT source-tree fingerprint does not match results.json environment.source_tree")
        if results_tree.get("file_count") != int(report_count):
            problems.append("REPORT source-tree file count does not match results.json environment.source_tree")
        if results_tree.get("algorithm") != report_algorithm:
            problems.append("REPORT source-tree algorithm does not match results.json environment.source_tree")

    if not results_tree:
        problems.append("results.json is missing environment.source_tree")
    else:
        if results_tree.get("algorithm") != evidence_tree.SOURCE_TREE_ALGORITHM:
            problems.append(
                f"unexpected source-tree algorithm {results_tree.get('algorithm')!r} "
                f"(expected {evidence_tree.SOURCE_TREE_ALGORITHM!r})"
            )
        excluded = results_tree.get("excluded")
        if not isinstance(excluded, list) or sorted(excluded) != sorted(evidence_tree.EVIDENCE_FILES):
            problems.append(
                "results.json environment.source_tree.excluded does not list exactly "
                f"{sorted(evidence_tree.EVIDENCE_FILES)}"
            )
        recorded_fp = results_tree.get("fingerprint")
        if not isinstance(recorded_fp, str) or not HEX64.match(recorded_fp):
            problems.append("results.json environment.source_tree.fingerprint is not a sha256 hex digest")
        elif recorded_fp != current_tree["fingerprint"]:
            problems.append(
                "source tree changed since the evidence was generated "
                f"(recorded sha256 {recorded_fp} over {results_tree.get('file_count')} files, "
                f"current sha256 {current_tree['fingerprint']} over {current_tree['file_count']} files); "
                "rerun tests/parity/run_parity.sh to refresh the evidence"
            )
        if results_tree.get("file_count") != current_tree["file_count"]:
            problems.append(
                "source-tree file count changed since the evidence was generated "
                f"(recorded {results_tree.get('file_count')}, current {current_tree['file_count']})"
            )

    overall_match = OVERALL_LINE.search(report_text)
    if overall_match is None or overall_match.group(1) != "PASS":
        problems.append("REPORT Overall line is missing or not PASS")
    report_counts: tuple[int, int, int, int] | None = None
    checks_match = CHECKS_LINE.search(report_text)
    if checks_match is None:
        problems.append("REPORT checks summary line is missing")
    else:
        passed, failed, skipped, total = (int(value) for value in checks_match.groups())
        report_counts = (passed, failed, skipped, total)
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
    if report_counts is not None:
        results_counts = (
            summary.get("passed"),
            summary.get("failed"),
            summary.get("skipped"),
            summary.get("total"),
        )
        if results_counts != report_counts:
            problems.append(
                f"results.json summary counts {results_counts} do not match REPORT counts {report_counts}"
            )
    if report_counts is not None and summary.get("top_level_checks") != report_counts[3]:
        problems.append("results.json summary.top_level_checks does not match the REPORT total")

    cli_match = CLI_LINE.search(report_text)
    results_cli_sha = (results.get("cli") or {}).get("sha256")
    if cli_match is None:
        problems.append("REPORT is missing the tested CLI sha256 line")
    else:
        if not HEX64.match(cli_match.group(1)):
            problems.append("REPORT tested CLI sha256 is not a sha256 hex digest")
        if results_cli_sha != cli_match.group(1):
            problems.append("REPORT CLI sha256 does not match results.json cli.sha256")

    manifest_match = MANIFEST_LINE.search(report_text)
    results_manifest_sha = (results.get("reference") or {}).get("manifest_sha256")
    if manifest_match is None:
        problems.append("REPORT is missing the reference manifest sha256 line")
    else:
        if not HEX64.match(manifest_match.group(1)):
            problems.append("REPORT reference manifest sha256 is not a sha256 hex digest")
        if results_manifest_sha != manifest_match.group(1):
            problems.append("REPORT manifest sha256 does not match results.json reference.manifest_sha256")

    if "tests/parity/results.json" not in report_text:
        problems.append("REPORT does not point at the parity results.json")

    if results.get("format") != PUBLIC_RESULTS_FORMAT:
        problems.append(
            f"unexpected public results format {results.get('format')!r} "
            f"(expected {PUBLIC_RESULTS_FORMAT!r})"
        )

    tested_git = results_environment.get("git") or {}
    if git_match is not None:
        if tested_git.get("commit") != git_match.group(1):
            problems.append("results.json environment.git.commit does not match REPORT Git line")
        if tested_git.get("branch") != git_match.group(2):
            problems.append("results.json environment.git.branch does not match REPORT Git line")
        if tested_git.get("describe") != git_match.group(3):
            problems.append("results.json environment.git.describe does not match REPORT Git line")
        if tested_git.get("working_tree") != git_match.group(4):
            problems.append("results.json environment.git.working_tree does not match REPORT Git line")
    if tested_git.get("working_tree") not in {"clean", "dirty"}:
        problems.append(
            f"results.json environment.git.working_tree is {tested_git.get('working_tree')!r}, "
            "expected 'clean' or 'dirty'"
        )
    if tested_git.get("working_tree") != current_git.get("working_tree"):
        problems.append(
            "results.json environment.git.working_tree is "
            f"{tested_git.get('working_tree')!r} but the current non-evidence tree is "
            f"{current_git.get('working_tree')!r}"
        )
    recorded_dirty = tested_git.get("dirty_files")
    if not isinstance(recorded_dirty, list):
        problems.append("results.json environment.git.dirty_files is missing or not a list")
    else:
        if sorted(recorded_dirty) != sorted(current_git.get("dirty_files", [])):
            detail = _describe_list_delta(recorded_dirty, current_git.get("dirty_files", []))
            problems.append(
                "working-tree dirty-file list changed since the evidence was generated"
                + (f" ({detail})" if detail else "")
            )
    recorded_diff = tested_git.get("tracked_diff_sha256")
    if not isinstance(recorded_diff, str) or not HEX64.match(recorded_diff):
        problems.append("results.json environment.git.tracked_diff_sha256 is not a sha256 hex digest")
    elif recorded_diff != current_git.get("tracked_diff_sha256"):
        problems.append(
            "tracked working-tree diff changed since the evidence was generated "
            f"(recorded {recorded_diff}, current {current_git.get('tracked_diff_sha256')})"
        )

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
    print(
        f"parity evidence check PASS: {report_path} matches the current non-evidence "
        "source tree and its git state"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
