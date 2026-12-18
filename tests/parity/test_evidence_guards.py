#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


if __name__ == "__main__":
    unittest.main()
