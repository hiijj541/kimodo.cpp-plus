#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the parity evidence-chain guards.

The tests run without model weights or built binaries.  They exercise the
negative paths introduced for the evidence-chain audit items:
  * M-22 relative-path filtering in gen_vendor_manifest.py
  * M-23 stale verifier JSON removal / non-zero exit rejection
  * M-24 empty T5 manifest and missing-model coverage guards
  * L-026 exact mask comparison (no booleanization)
  * H-06 T5 provenance without a sibling upstream checkout
  * L-102 crop_move probe windows, zero-frame divergence and coverage guards
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PARITY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = PARITY_DIR.parents[1]
if str(PARITY_DIR) not in sys.path:
    sys.path.insert(0, str(PARITY_DIR))
if str(REPOSITORY_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

import compare  # noqa: E402
import check_report  # noqa: E402
import evidence_tree  # noqa: E402
import gen_reference  # noqa: E402
import gen_vendor_manifest  # noqa: E402
import parity_common  # noqa: E402
import verify_cpp_pipeline  # noqa: E402


class ManifestPathTests(unittest.TestCase):
    def test_build_directory_in_absolute_prefix_does_not_drop_entries(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            build_root = Path(temporary_root) / "build" / "ws_guard_test"
            python_root = build_root / "python"
            files = [
                python_root / "kimodo" / "module.py",
                python_root / "MotionCorrection" / "src" / "extension.cpp",
                python_root / "MotionCorrection" / "__pycache__" / "cache.pyc",
                python_root / "MotionCorrection" / "build" / "generated.cpp",
                python_root / "tests" / "test_01_smoke.py",
                python_root / "tests" / "test_10_pipeline.py",
                python_root / "pyproject.toml",
            ]
            for path in files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("contents\n", encoding="utf-8")
            with mock.patch.object(gen_vendor_manifest, "PYTHON_ROOT", python_root):
                relative_paths = [
                    path.as_posix() for path in gen_vendor_manifest.manifest_paths()
                ]
            self.assertIn("kimodo/module.py", relative_paths)
            self.assertIn("MotionCorrection/src/extension.cpp", relative_paths)
            self.assertNotIn("MotionCorrection/__pycache__/cache.pyc", relative_paths)
            self.assertNotIn("MotionCorrection/build/generated.cpp", relative_paths)
            self.assertIn("tests/test_01_smoke.py", relative_paths)
            self.assertIn("pyproject.toml", relative_paths)


class MaskComparisonTests(unittest.TestCase):
    def test_exact_zero_one_masks_match(self):
        result = parity_common.mask_compare(
            np.asarray([[0.0, 1.0]], dtype=np.float32),
            np.asarray([[0.0, 1.0]], dtype=np.float32),
        )
        self.assertEqual(result["mismatch_count"], 0)

    def test_non_boolean_value_is_not_hidden(self):
        result = parity_common.mask_compare(
            np.asarray([[0.0, 1.0]], dtype=np.float32),
            np.asarray([[0.0, 2.0]], dtype=np.float32),
        )
        self.assertEqual(result["mismatch_count"], 1)
        self.assertEqual(result["invalid_actual"], 1)

    def test_equal_invalid_boolean_value_fails(self):
        result = parity_common.mask_compare(
            np.asarray([[0.5]], dtype=np.float32),
            np.asarray([[0.5]], dtype=np.float32),
        )
        self.assertNotEqual(result["mismatch_count"], 0)

    def test_nan_mask_fails(self):
        result = parity_common.mask_compare(
            np.asarray([[1.0]], dtype=np.float32),
            np.asarray([[np.nan]], dtype=np.float32),
        )
        self.assertGreater(result["mismatch_count"], 0)


class T5GuardTests(unittest.TestCase):
    def test_empty_manifest_fails_inventory_guard(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            manifest_path = Path(temporary_root) / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "format": "kimodo-constraint-conditioning-golden-v1",
                        "upstream": {},
                        "assets": {},
                        "oracle": {},
                        "cases": [],
                    }
                ),
                encoding="utf-8",
            )
            result = gen_reference.verify_t5_goldens(manifest_path)
        self.assertFalse(result["pass"])
        self.assertEqual(result["coverage"]["actual_case_count"], 0)
        self.assertGreater(result["coverage"]["expected_case_count"], 0)
        self.assertTrue(
            any("inventory mismatch" in problem for problem in result["problems"])
        )

    def test_stats_provenance_uses_committed_fixture(self):
        fixture = gen_reference.UPSTREAM_STATS_FIXTURE
        self.assertTrue(fixture.is_file())
        self.assertEqual(
            parity_common.sha256_file(fixture),
            "87e8cf74021779d1a2f6db5c340d6a39207f095b973b1564601ee54dcfbfb796",
        )
        diff = gen_reference._documented_adaptation_diff(
            fixture, parity_common.VENDORED_KIMODO_DIR / "motion_rep" / "stats.py"
        )
        self.assertTrue(diff["ok"], diff)
        kinds = {hunk["kind"] for hunk in diff["hunks"]}
        self.assertEqual(
            kinds,
            {
                "torch_compile_guard_shim",
                "security_safe_io_import",
                "security_safe_io_np_load",
            },
        )

    def test_constraints_provenance_uses_pinned_adaptation_patch(self):
        fixture = gen_reference.UPSTREAM_CONSTRAINTS_FIXTURE
        self.assertTrue(fixture.is_file())
        self.assertEqual(
            parity_common.sha256_file(fixture),
            "f438dd7114b04e000472eb319dc3ebb1c5b32a21515c43f7da6fc6325345100d",
        )
        diff = gen_reference._documented_constraints_adaptation_diff(
            fixture, parity_common.VENDORED_KIMODO_DIR / "constraints.py"
        )
        self.assertTrue(diff["ok"], diff)
        self.assertEqual({hunk["kind"] for hunk in diff["hunks"]}, {"canonical_digest_payload_v2"})
        self.assertGreater(len(diff["added"]), 100)

    def test_extra_constraints_edit_is_rejected(self):
        vendored = parity_common.VENDORED_KIMODO_DIR / "constraints.py"
        text = vendored.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_root:
            candidate = Path(temporary_root) / "constraints.py"
            candidate.write_text(text.replace("def _canonical_frame_indices", "def _extra\n\n\ndef _canonical_frame_indices", 1),
                                 encoding="utf-8")
            diff = gen_reference._documented_constraints_adaptation_diff(
                gen_reference.UPSTREAM_CONSTRAINTS_FIXTURE, candidate
            )
        self.assertFalse(diff["ok"], diff)
        self.assertIn("pinned canonical-digest payload adaptation patch", diff["reason"])

    def test_identical_upstream_fixture_is_accepted(self):
        fixture = gen_reference.UPSTREAM_STATS_FIXTURE
        diff = gen_reference._documented_adaptation_diff(fixture, fixture)
        self.assertTrue(diff["ok"], diff)
        self.assertEqual(diff["hunks"], [])

    def test_legacy_compile_guard_only_adaptation_is_accepted(self):
        fixture = gen_reference.UPSTREAM_STATS_FIXTURE
        legacy = fixture.read_text(encoding="utf-8").replace(
            "if torch.compiler.is_compiling():",
            'if getattr(torch.compiler, "is_compiling", lambda: False)():',
        )
        with tempfile.TemporaryDirectory() as temporary_root:
            candidate = Path(temporary_root) / "stats.py"
            candidate.write_text(legacy, encoding="utf-8")
            diff = gen_reference._documented_adaptation_diff(fixture, candidate)
        self.assertTrue(diff["ok"], diff)
        self.assertEqual([hunk["kind"] for hunk in diff["hunks"]], ["torch_compile_guard_shim"])

    def test_partial_safe_io_edit_is_rejected(self):
        fixture = gen_reference.UPSTREAM_STATS_FIXTURE
        upstream_text = fixture.read_text(encoding="utf-8")
        import_only = upstream_text.replace(
            "import torch\n", "import torch\n\nfrom kimodo.safe_io import load_npy_array\n", 1
        )
        loads_only = upstream_text.replace(
            "mean = torch.from_numpy(np.load(mean_path))",
            'mean = torch.from_numpy(load_npy_array(mean_path, description="stats mean"))',
            1,
        )
        for label, text in (("import-only", import_only), ("loads-only", loads_only)):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary_root:
                candidate = Path(temporary_root) / "stats.py"
                candidate.write_text(text, encoding="utf-8")
                diff = gen_reference._documented_adaptation_diff(fixture, candidate)
                self.assertFalse(diff["ok"], diff)

    def test_extra_edit_beyond_documented_adaptations_is_rejected(self):
        vendored = parity_common.VENDORED_KIMODO_DIR / "motion_rep" / "stats.py"
        text = vendored.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_root:
            candidate = Path(temporary_root) / "stats.py"
            candidate.write_text(text.replace("import logging\n", "import logging  # extra\n", 1),
                                 encoding="utf-8")
            diff = gen_reference._documented_adaptation_diff(
                gen_reference.UPSTREAM_STATS_FIXTURE, candidate
            )
        self.assertFalse(diff["ok"], diff)
        self.assertIn("unexpected diff hunk", diff["reason"])


class VerifierFreshnessTests(unittest.TestCase):
    def test_stale_json_is_removed_and_nonzero_exit_fails(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            result_path = Path(temporary_root) / "stale.json"
            result_path.write_text(json.dumps({"status": "PASS"}), encoding="utf-8")

            def fake_run(command, timeout=0.0):
                return subprocess.CompletedProcess(
                    command, 1, stdout="", stderr="simulated verifier crash"
                )

            with mock.patch.object(compare.pc, "run_command", side_effect=fake_run):
                section = compare.run_script_section(
                    "verify_static_parity.py",
                    result_path,
                    "synthetic",
                    False,
                    False,
                )
        self.assertEqual(section["status"], "FAIL")
        self.assertIn("exit 1", section["reason"])
        self.assertFalse(result_path.exists())

    def test_nonzero_exit_names_the_skipped_sub_checks(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            result_path = Path(temporary_root) / "result.json"

            def fake_run(command, timeout=0.0):
                result_path.write_text(
                    json.dumps(
                        {
                            "status": "PASS",
                            "summary": {"passed": 2, "skipped": 1},
                            "checks": [
                                {"name": "schedule[100->100]", "status": "PASS"},
                                {"name": "cli_flag_surface[cpp]", "status": "SKIPPED"},
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 1, stdout="", stderr="")

            with mock.patch.object(compare.pc, "run_command", side_effect=fake_run):
                section = compare.run_script_section(
                    "verify_static_parity.py", result_path, "synthetic", False, False
                )
        self.assertEqual(section["status"], "FAIL")
        self.assertIn("skipped sub-checks: cli_flag_surface[cpp]", section["reason"])

    def test_nonzero_exit_rejects_pass_json(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            result_path = Path(temporary_root) / "result.json"

            def fake_run(command, timeout=0.0):
                result_path.write_text(
                    json.dumps({"status": "PASS", "checks": [], "summary": {}}),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(
                    command, 2, stdout="", stderr="simulated verifier failure"
                )

            with mock.patch.object(compare.pc, "run_command", side_effect=fake_run):
                section = compare.run_script_section(
                    "verify_static_parity.py",
                    result_path,
                    "synthetic",
                    False,
                    False,
                )
        self.assertEqual(section["status"], "FAIL")


ZERO_FRAME_MESSAGE = (
    "cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension "
    "size -1 can be any value and is ambiguous"
)


class CropMoveProbeTests(unittest.TestCase):
    """L-102: the crop_move probe driver and its documented zero-frame divergence."""

    class FakeFrameIndices:
        def __init__(self, frame_count):
            self.frame_count = frame_count

        def numel(self):
            return self.frame_count

    class FakeConstraint:
        def __init__(self, frame_count):
            self.frame_indices = CropMoveProbeTests.FakeFrameIndices(frame_count)

    class FakeRepresentation:
        def __init__(self, raise_for_zero_frame_entries, message=ZERO_FRAME_MESSAGE):
            self.raise_for_zero_frame_entries = raise_for_zero_frame_entries
            self.message = message
            self.calls = []

        def create_conditions_from_constraints(self, constraints, length, to_normalize, device):
            self.calls.append([int(c.frame_indices.numel()) for c in constraints])
            if self.raise_for_zero_frame_entries and any(int(c.frame_indices.numel()) == 0 for c in constraints):
                raise RuntimeError(self.message)
            return "observed", "mask"

    def test_windows_are_deterministic_and_cut_the_case(self):
        windows = compare.crop_move_windows(135)
        self.assertEqual(
            windows,
            [("interior", 27, 108), ("head", 0, 67), ("tail", 67, 135), ("final_frame", 134, 135)],
        )
        self.assertEqual(
            compare.crop_move_windows(4),
            [("whole", 0, 4), ("head", 0, 2), ("tail", 2, 4), ("final_frame", 3, 4)],
        )
        for _label, start, end in compare.crop_move_windows(5):
            self.assertGreaterEqual(start, 0)
            self.assertLess(start, end)
            self.assertLessEqual(end, 5)

    def test_zero_frame_runtime_error_is_retried_without_the_empty_entries(self):
        representation = self.FakeRepresentation(raise_for_zero_frame_entries=True)
        constraints = [self.FakeConstraint(0), self.FakeConstraint(3)]
        observed, mask, has_raised = compare._upstream_create_conditions(representation, constraints, 4, False)
        self.assertTrue(has_raised)
        self.assertEqual((observed, mask), ("observed", "mask"))
        self.assertEqual(representation.calls, [[0, 3], [3]])

    def test_unrelated_runtime_error_propagates(self):
        representation = self.FakeRepresentation(raise_for_zero_frame_entries=True, message="device mismatch")
        with self.assertRaises(RuntimeError):
            compare._upstream_create_conditions(representation, [self.FakeConstraint(0)], 4, False)
        self.assertEqual(representation.calls, [[0]])

    def test_rejection_row_requires_structured_error(self):
        probe_binary = PARITY_DIR / "crop_move_probe"  # never executed: run_command is mocked
        case = {"name": "synthetic_case", "skeleton": "somaskel30", "dir": "cases/synthetic_case"}
        expected_message = (
            "crop_move: constraint was resolved against skeleton 'somaskel30', cannot crop it "
            "for skeleton 'g1skel34'"
        )

        def rejected_run(command, timeout=0.0):
            return subprocess.CompletedProcess(command, 3, stdout=expected_message + "\n", stderr="")

        with mock.patch.object(compare.pc, "run_command", side_effect=rejected_run):
            row = compare.measure_crop_move_rejection(probe_binary, case, "g1skel34", ("interior", 1, 4))
        self.assertEqual(row["status"], "PASS", row["problems"])

        def accepted_run(command, timeout=0.0):
            return subprocess.CompletedProcess(command, 0, stdout="UNEXPECTED_OK\n", stderr="")

        with mock.patch.object(compare.pc, "run_command", side_effect=accepted_run):
            row = compare.measure_crop_move_rejection(probe_binary, case, "g1skel34", ("interior", 1, 4))
        self.assertEqual(row["status"], "FAIL")
        self.assertTrue(any("expected 3" in problem for problem in row["problems"]))

    def test_coverage_guard_fails_when_a_skeleton_has_no_rejection(self):
        case = {"name": "synthetic_case", "skeleton": "somaskel30", "dir": "cases/synthetic_case", "frames": 4}
        with tempfile.TemporaryDirectory() as temporary_root, mock.patch.object(
            compare, "compile_crop_move_probe", return_value={"returncode": 0, "binary": "/dev/null"}
        ), mock.patch.object(compare, "measure_crop_move", return_value={"status": "PASS", "problems": []}), mock.patch.object(
            compare, "measure_crop_move_rejection", return_value={"status": "PASS", "problems": []}
        ):
            section = compare.run_crop_move_section("unused", [case], Path(temporary_root))
        self.assertEqual(section["status"], "FAIL")
        self.assertTrue(any("no non-empty reference case for skeleton" in problem for problem in section["problems"]))

    def test_filtered_run_reports_partial_coverage_without_failing(self):
        case = {"name": "synthetic_case", "skeleton": "somaskel30", "dir": "cases/synthetic_case", "frames": 4}
        with tempfile.TemporaryDirectory() as temporary_root, mock.patch.object(
            compare, "compile_crop_move_probe", return_value={"returncode": 0, "binary": "/dev/null"}
        ), mock.patch.object(compare, "measure_crop_move", return_value={"status": "PASS", "problems": []}), mock.patch.object(
            compare, "measure_crop_move_rejection", return_value={"status": "PASS", "problems": []}
        ):
            section = compare.run_crop_move_section(
                "unused", [case], Path(temporary_root), is_filtered=True
            )
        self.assertTrue(section["is_filtered"])
        self.assertEqual(section["status"], "PASS", section["problems"])


class CppPipelineCoverageTests(unittest.TestCase):
    def test_no_models_reports_skipped_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            output_path = Path(temporary_root) / "cpp.json"
            with mock.patch.object(verify_cpp_pipeline, "discover_models", return_value=[]), \
                 mock.patch.object(
                     verify_cpp_pipeline,
                     "discover_generate_binary",
                     return_value=None,
                 ), \
                 mock.patch.object(
                     verify_cpp_pipeline,
                     "discover_constraint_dump",
                     return_value=None,
                 ):
                exit_code = verify_cpp_pipeline.main(["--json-out", str(output_path)])
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "SKIPPED")
        self.assertEqual(payload["skip_kind"], "no_motion_models")

    def test_no_models_with_require_models_fails(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            output_path = Path(temporary_root) / "cpp.json"
            with mock.patch.object(verify_cpp_pipeline, "discover_models", return_value=[]), \
                 mock.patch.object(
                     verify_cpp_pipeline,
                     "discover_generate_binary",
                     return_value=None,
                 ), \
                 mock.patch.object(
                     verify_cpp_pipeline,
                     "discover_constraint_dump",
                     return_value=None,
                 ):
                exit_code = verify_cpp_pipeline.main(
                    ["--json-out", str(output_path), "--require-models"]
                )
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(exit_code, 1)
        self.assertEqual(payload["status"], "FAIL")

    def test_partial_model_set_fails_coverage_guard(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            model_path = Path(temporary_root) / "kimodo-soma-rp-v1.1-f32.gguf"
            model_path.write_bytes(b"placeholder")
            output_path = Path(temporary_root) / "cpp.json"
            partial_models = [
                {
                    "path": model_path,
                    "skeleton_guess": "somaskel30",
                    "name": model_path.name,
                }
            ]
            with mock.patch.object(
                verify_cpp_pipeline, "discover_models", return_value=partial_models
            ), mock.patch.object(
                verify_cpp_pipeline, "discover_generate_binary", return_value=None
            ), mock.patch.object(
                verify_cpp_pipeline,
                "discover_constraint_dump",
                return_value=None,
            ):
                exit_code = verify_cpp_pipeline.main(["--json-out", str(output_path)])
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(exit_code, 1)
        self.assertEqual(payload["status"], "FAIL")
        coverage_checks = [
            check
            for check in payload["checks"]
            if check["name"] == "motion_gguf_coverage"
        ]
        self.assertTrue(coverage_checks and coverage_checks[0]["status"] == "FAIL")


class EvidenceChainTests(unittest.TestCase):
    """P0-2: report/results evidence must be bound to the exact current tree."""

    CLI_SHA = "a" * 64
    MANIFEST_SHA = "b" * 64

    def _git(self, repo: Path, *arguments: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(repo), *arguments],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout

    def _init_repo(self, repo: Path) -> None:
        repo.mkdir(parents=True, exist_ok=True)
        self._git(repo, "init", "-q")
        self._git(repo, "config", "user.email", "evidence-tests@example.invalid")
        self._git(repo, "config", "user.name", "Evidence Tests")
        (repo / "src").mkdir()
        (repo / "src" / "source.txt").write_text("one\n", encoding="utf-8")
        (repo / "tests" / "parity").mkdir(parents=True)
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "initial source")

    def _documents(self, repo: Path) -> tuple[str, dict]:
        state = evidence_tree.current_evidence_state(repo)
        git = dict(state)
        tree = git.pop("source_tree")
        git.pop("raw_working_tree", None)
        git.pop("status_lines", None)
        report_lines = [
            "# Synthetic parity report",
            "",
            "- Overall: **PASS**",
            "- Checks: 3 passed, 0 failed, 0 skipped (total 3)",
            f"- Git: {git['commit']} ({git['branch']}, {git['describe']}); "
            f"working tree {git['working_tree']}",
            f"- Source tree fingerprint: sha256 {tree['fingerprint']} ({tree['file_count']} files; "
            f"algorithm {tree['algorithm']}; evidence files excluded)",
            f"- Tested CLI: tests/parity/out/build/src/constraint/kmd-constraint-dump sha256 {self.CLI_SHA}",
            f"- Reference manifest sha256: {self.MANIFEST_SHA}",
            "",
            "Machine-readable results: `tests/parity/results.json`.",
        ]
        results = {
            "format": check_report.PUBLIC_RESULTS_FORMAT,
            "environment": {
                "git": {
                    "commit": git["commit"],
                    "branch": git["branch"],
                    "describe": git["describe"],
                    "working_tree": git["working_tree"],
                    "tracked_diff_sha256": git["tracked_diff_sha256"],
                    "dirty_files": git["dirty_files"],
                },
                "source_tree": tree,
            },
            "reference": {"manifest_sha256": self.MANIFEST_SHA},
            "cli": {"sha256": self.CLI_SHA},
            "summary": {
                "overall": "PASS",
                "passed": 3,
                "failed": 0,
                "skipped": 0,
                "total": 3,
                "failures": [],
                "top_level_checks": 3,
            },
        }
        return "\n".join(report_lines) + "\n", results

    def _write(self, repo: Path, report_text: str, results: dict) -> tuple[Path, Path]:
        report_path = repo / "tests" / "parity" / "REPORT.md"
        results_path = repo / "tests" / "parity" / "results.json"
        report_path.write_text(report_text, encoding="utf-8")
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return report_path, results_path

    def _generate(self, repo: Path) -> tuple[Path, Path, str, dict]:
        report_text, results = self._documents(repo)
        report_path, results_path = self._write(repo, report_text, results)
        return report_path, results_path, report_text, results

    def test_clean_and_dirty_tree_evidence_passes(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            repo = Path(temporary_root) / "repo"
            self._init_repo(repo)
            report_path, results_path, _, results = self._generate(repo)
            self.assertEqual(check_report.verify_report(repo, report_path, results_path), [])
            self.assertEqual(results["environment"]["git"]["working_tree"], "clean")
            # Dirty tracked source + untracked source: evidence regenerated on
            # that tree must pass and record the dirty state plus a fingerprint.
            (repo / "src" / "source.txt").write_text("two\n", encoding="utf-8")
            (repo / "src" / "new_source.txt").write_text("new\n", encoding="utf-8")
            report_path, results_path, _, results = self._generate(repo)
            self.assertEqual(results["environment"]["git"]["working_tree"], "dirty")
            self.assertEqual(len(results["environment"]["git"]["dirty_files"]), 2)
            self.assertEqual(check_report.verify_report(repo, report_path, results_path), [])
            # The evidence files themselves are excluded from the dirty state.
            self.assertNotIn(
                "tests/parity/REPORT.md",
                "\n".join(results["environment"]["git"]["dirty_files"]),
            )

    def test_source_edit_after_evidence_is_stale(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            repo = Path(temporary_root) / "repo"
            self._init_repo(repo)
            report_path, results_path, _, _ = self._generate(repo)
            self.assertEqual(check_report.verify_report(repo, report_path, results_path), [])
            (repo / "src" / "source.txt").write_text("changed\n", encoding="utf-8")
            problems = check_report.verify_report(repo, report_path, results_path)
            self.assertTrue(any("source tree changed" in problem for problem in problems), problems)
            self.assertEqual(
                check_report.main(["--repo", str(repo), "--report", str(report_path),
                                   "--results", str(results_path)]),
                1,
            )

    def test_untracked_file_after_evidence_is_stale(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            repo = Path(temporary_root) / "repo"
            self._init_repo(repo)
            report_path, results_path, _, _ = self._generate(repo)
            (repo / "src" / "added_later.txt").write_text("late\n", encoding="utf-8")
            problems = check_report.verify_report(repo, report_path, results_path)
            self.assertTrue(any("source tree changed" in problem for problem in problems), problems)
            self.assertTrue(any("dirty-file list changed" in problem for problem in problems), problems)

    def test_tampered_results_fail(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            repo = Path(temporary_root) / "repo"
            self._init_repo(repo)
            report_path, results_path, report_text, results = self._generate(repo)
            mutations = {
                "passed_count": lambda r: r["summary"].__setitem__("passed", 4),
                "failed_count": lambda r: r["summary"].__setitem__("failed", 1),
                "fingerprint": lambda r: r["environment"]["source_tree"].__setitem__(
                    "fingerprint", "0" * 64
                ),
                "cli_sha": lambda r: r["cli"].__setitem__("sha256", "c" * 64),
                "manifest_sha": lambda r: r["reference"].__setitem__("manifest_sha256", "d" * 64),
                "dirty_files": lambda r: r["environment"]["git"]["dirty_files"].append(" M fake.txt"),
                "format": lambda r: r.__setitem__("format", "kimodo-parity-results-public-v1"),
                "failures": lambda r: r["summary"].__setitem__("failures", ["x"]),
            }
            for label, mutate in mutations.items():
                with self.subTest(label=label):
                    import copy

                    tampered = copy.deepcopy(results)
                    mutate(tampered)
                    results_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
                    problems = check_report.verify_report(repo, report_path, results_path)
                    self.assertTrue(problems, f"tampered {label} was accepted")
            results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def test_tampered_report_fails(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            repo = Path(temporary_root) / "repo"
            self._init_repo(repo)
            report_path, results_path, report_text, _ = self._generate(repo)
            # Replace the fingerprint digest with a different digest.
            tree = evidence_tree.source_tree_fingerprint(repo)
            mutated = report_text.replace(tree["fingerprint"], "f" * 64)
            report_path.write_text(mutated, encoding="utf-8")
            problems = check_report.verify_report(repo, report_path, results_path)
            self.assertTrue(any("source-tree fingerprint" in problem for problem in problems), problems)
            mutated = report_text.replace("- Checks: 3 passed", "- Checks: 4 passed")
            report_path.write_text(mutated, encoding="utf-8")
            problems = check_report.verify_report(repo, report_path, results_path)
            self.assertTrue(any("counts" in problem for problem in problems), problems)

    def test_evidence_commit_after_tested_commit_is_allowed(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            repo = Path(temporary_root) / "repo"
            self._init_repo(repo)
            report_path, results_path, _, _ = self._generate(repo)
            self._git(repo, "add", "tests/parity/REPORT.md", "tests/parity/results.json")
            self._git(repo, "commit", "-qm", "add evidence")
            self.assertEqual(check_report.verify_report(repo, report_path, results_path), [])
            # A later commit that changes a non-evidence file invalidates it.
            (repo / "src" / "source.txt").write_text("three\n", encoding="utf-8")
            self._git(repo, "add", "src/source.txt")
            self._git(repo, "commit", "-qm", "change source")
            problems = check_report.verify_report(repo, report_path, results_path)
            self.assertTrue(
                any("commits after the tested revision" in problem for problem in problems),
                problems,
            )

    def test_non_ancestor_tested_commit_fails(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            repo = Path(temporary_root) / "repo"
            self._init_repo(repo)
            report_path, results_path, _, _ = self._generate(repo)
            head = self._git(repo, "rev-parse", "HEAD").strip()
            # A dangling object that is not HEAD and not an ancestor.
            self._git(repo, "checkout", "-qb", "other")
            (repo / "src" / "source.txt").write_text("other\n", encoding="utf-8")
            self._git(repo, "commit", "-qam", "other commit")
            other = self._git(repo, "rev-parse", "HEAD").strip()
            self._git(repo, "checkout", "-q", "master" if self._git(
                repo, "branch", "--list", "master"
            ).strip() else "main")
            report_text = report_path.read_text(encoding="utf-8").replace(head, other)
            report_path.write_text(report_text, encoding="utf-8")
            problems = check_report.verify_report(repo, report_path, results_path)
            self.assertTrue(any("is not an ancestor" in problem for problem in problems), problems)


if __name__ == "__main__":
    unittest.main()
