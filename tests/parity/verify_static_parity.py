#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T9 Phase-2 static parity: diffusion/CFG/padding formulas + CLI flag surface.

Two independent sections, neither of which needs model weights:

  A. Numeric formula parity.  phase2_formula_probe.cpp compiles the C++
     diffusion primitives (src/diffusion.cpp -- pure C++23, no GGML) and dumps
     their outputs.  This script recomputes the same quantities from a direct
     transcription of the upstream Python implementation
     (kimodo/model/diffusion.py, kimodo/model/cfg.py,
     kimodo/motion_rep/feature_utils.py::length_to_mask) with torch CPU f32; the
     upstream source files are pinned as committed fixtures with recorded SHA-256
     values (tests/parity/fixtures/upstream/MANIFEST.json), and the script
     compares elementwise:
       * cosine beta schedule + space_timesteps subsampling (exact timestep
         integers, alpha_cumprod/alpha_cumprod_prev floats),
       * DDIM eta=0 step,
       * CFG batch construction (branch order, text zeroing, mask zeroing,
         observed replication, headings/pad masks) for nocfg/regular/separated,
       * CFG reduction formulas,
       * x_pad_mask validation (contiguous-prefix semantics, lengths),
       * attention padding bias (full [batch, query, key] matrix) and the
         production per-key [batch, seq] bias used with ggml_repeat.

  B. CLI flag parity vs upstream kimodo/scripts/generate.py.  The upstream
     argparse surface is extracted from the upstream source with the ast module
     and compared (option strings, dest, defaults, choices, nargs) with the
     kimodo_plus.generate parser (the bridge CLI that mirrors it).  When the
     C++ kmd-generate binary is discoverable, the C++ flag surface is checked to
     cover the same generation parameters.

Output: tests/parity/out/static_verification.json (consumed by compare.py).
Exit code 0 when no check failed (missing upstream source/probe -> SKIP).
"""

from __future__ import annotations

import argparse
import ast
import datetime
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import parity_common as pc

FORMAT = "kimodo-parity-static-verification-v1"
RUN_DIR = pc.OUT_DIR / "static"
FIXTURE_ROOT = pc.PARITY_DIR / "fixtures" / "upstream"
UPSTREAM_GENERATE = FIXTURE_ROOT / "kimodo" / "scripts" / "generate.py"
# L-093: the formula section below is a transcription of the upstream modules;
# record and verify the exact upstream source SHA-256 values it was derived
# from via committed byte-identical fixtures (no sibling checkout required).
PINNED_UPSTREAM_SHA256 = {
    "kimodo/model/diffusion.py": "52acbdc3f5f2b95511aa01bda5c8b579490b203f743735c3db3394def635b273",
    "kimodo/model/cfg.py": "e8713de29f4c1534ce1e7be4ecc3c60b2d44ae739dbd80448d19a72584236ae7",
    "kimodo/model/backbone.py": "8c3cb09b52706bab140873c5453ed5a0a182688c1659a3ba0596db07ea2867a5",
    "kimodo/motion_rep/stats.py": "87e8cf74021779d1a2f6db5c340d6a39207f095b973b1564601ee54dcfbfb796",
    "kimodo/scripts/generate.py": "b9e3395a495dff1af91d7ffd516c0a842b2145bf16a2f281c33a20960cd1be5e",
}
CPP_DIFFUSION_SOURCE = pc.REPO_ROOT / "src" / "diffusion.cpp"
PROBE_SOURCE = Path(__file__).resolve().parent / "phase2_formula_probe.cpp"


class Checker:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, name: str, status: str, detail: str = "", measured: Any = "", data: Any = None) -> None:
        entry: dict[str, Any] = {
            "name": name,
            "status": status,
            "detail": detail,
            "measured": measured if isinstance(measured, str) else str(measured),
        }
        if data is not None:
            entry["data"] = data
        self.checks.append(entry)
        print(f"[static] {status:4s} {name}: {entry['measured']}", flush=True)

    def ok(self, name: str, passed: bool, detail: str = "", measured: Any = "", data: Any = None) -> bool:
        self.add(name, "PASS" if passed else "FAIL", detail, measured, data)
        return bool(passed)

    def skip(self, name: str, reason: str) -> None:
        self.add(name, "SKIPPED", reason, "n/a")

    def fail(self, name: str, reason: str) -> None:
        self.add(name, "FAIL", reason, "n/a")

    def summary(self) -> dict[str, Any]:
        return {
            "passed": sum(1 for check in self.checks if check["status"] == "PASS"),
            "failed": sum(1 for check in self.checks if check["status"] == "FAIL"),
            "skipped": sum(1 for check in self.checks if check["status"] == "SKIPPED"),
            "total": len(self.checks),
        }

    def status(self) -> str:
        return "FAIL" if any(check["status"] == "FAIL" for check in self.checks) else "PASS"


def max_abs_diff(a: Any, b: Any) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.shape != right.shape:
        return float("inf")
    if left.size == 0:
        return 0.0
    return float(np.abs(left - right).max())


# ===========================================================================
# Independent torch transcription of the upstream Python formulas.
# ===========================================================================
class UpstreamReference:
    """Direct transcription of the upstream formulas the C++ port reproduces.

    Sources (read-only snapshot):
      kimodo/model/diffusion.py  get_beta_schedule / Diffusion.space_timesteps /
                                 Diffusion.calc_diffusion_vars / DDIMSampler.__call__
      kimodo/model/cfg.py        ClassifierFreeGuidedModel.forward (nocfg/regular/separated)
      kimodo/motion_rep/feature_utils.py  length_to_mask
      kimodo/model/backbone.py / twostage_denoiser.py  src_key_padding_mask semantics
    """

    def __init__(self) -> None:
        import torch

        self.torch = torch

    # -- diffusion ---------------------------------------------------------
    def get_beta_schedule(self, num_diffusion_timesteps: int, max_beta: float = 0.999):
        torch = self.torch
        import math

        def alpha_bar(t: float) -> float:
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

        betas = []
        for i in range(num_diffusion_timesteps):
            t1 = i / num_diffusion_timesteps
            t2 = (i + 1) / num_diffusion_timesteps
            betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
        return torch.tensor(betas, dtype=torch.float)

    def diffusion_vars(self, num_base_steps: int, num_denoising_steps: int) -> dict[str, Any]:
        torch = self.torch
        betas_base = self.get_beta_schedule(num_base_steps)
        alphas_cumprod_base = torch.cumprod(1.0 - betas_base, dim=0)
        frac_stride = (num_base_steps - 1) / max(1, num_denoising_steps - 1)
        use_timesteps = torch.round(torch.arange(num_base_steps) * frac_stride).to(torch.long)
        use_timesteps = torch.clamp(use_timesteps, max=num_base_steps - 1)
        alphas_cumprod = alphas_cumprod_base[use_timesteps]
        last_alpha_cumprod = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])
        betas = 1.0 - alphas_cumprod / last_alpha_cumprod
        alphas = 1.0 - betas
        alphas_cumprod = torch.clamp(torch.cumprod(alphas, dim=0), min=1e-9)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])
        sqrt_recip_alphas_cumprod = torch.rsqrt(alphas_cumprod)
        sqrt_recipm1_alphas_cumprod = torch.rsqrt(alphas_cumprod / (1.0 - alphas_cumprod))
        # space_timesteps builds a length-N array; only the first sample_steps
        # entries are consumed by the DDIM loop (spec 8.8).  The prefix does not
        # depend on the truncated tail, so slicing the torch arrays is exact.
        return {
            "use_timesteps": use_timesteps[:num_denoising_steps],
            "alphas_cumprod": alphas_cumprod[:num_denoising_steps],
            "alphas_cumprod_prev": alphas_cumprod_prev[:num_denoising_steps],
            "sqrt_recip_alphas_cumprod": sqrt_recip_alphas_cumprod[:num_denoising_steps],
            "sqrt_recipm1_alphas_cumprod": sqrt_recipm1_alphas_cumprod[:num_denoising_steps],
        }

    def ddim_step(self, schedule: Mapping[str, Any], index: int, x_t: np.ndarray, pred: np.ndarray) -> np.ndarray:
        torch = self.torch
        x_t_t = torch.from_numpy(np.asarray(x_t, np.float32))
        pred_t = torch.from_numpy(np.asarray(pred, np.float32))
        alpha = schedule["alphas_cumprod"][index]
        alpha_prev = schedule["alphas_cumprod_prev"][index]
        eps = (
            schedule["sqrt_recip_alphas_cumprod"][index] * x_t_t - pred_t
        ) / schedule["sqrt_recipm1_alphas_cumprod"][index]
        result = pred_t * torch.sqrt(alpha_prev) + torch.sqrt(1 - alpha_prev) * eps
        return result.numpy()

    # -- padding masks -----------------------------------------------------
    def length_to_mask(self, lengths: Sequence[int], max_len: int | None = None) -> np.ndarray:
        torch = self.torch
        length = torch.tensor(list(lengths), dtype=torch.long)
        if max_len is None:
            max_len = int(length.max())
        mask = torch.arange(max_len)[None, :] < length[:, None]
        return mask.numpy()

    def attention_padding_bias(
        self, pad_mask: np.ndarray, prefix_tokens: int
    ) -> np.ndarray:
        """src_key_padding_mask=True means IGNORE; upstream passes ~mask."""
        pad_mask = np.asarray(pad_mask, np.float32)
        batch, frames = pad_mask.shape
        sequence = prefix_tokens + frames
        bias = np.zeros((batch, sequence, sequence), np.float32)
        for b in range(batch):
            for key in range(prefix_tokens, sequence):
                if not (pad_mask[b, key - prefix_tokens] > 0.5):
                    bias[b, :, key] = -np.inf
        return bias

    # -- CFG ---------------------------------------------------------------
    def cfg_batch(
        self,
        cfg_type: str,
        motion: np.ndarray,
        embeddings: np.ndarray,
        observed: np.ndarray,
        observed_mask: np.ndarray,
        headings: np.ndarray,
        pad_mask: np.ndarray,
    ) -> dict[str, Any]:
        """Transcription of ClassifierFreeGuidedModel.forward branch concatenation.

        Returns the tensors that reach the denoiser: the motion branch input is
        cat([x*(1-mask)+observed*mask, mask], -1) (concat motion-mask mode).
        """
        torch = self.torch
        x = torch.from_numpy(np.asarray(motion, np.float32))
        text_feat = torch.from_numpy(np.asarray(embeddings, np.float32))
        obs = torch.from_numpy(np.asarray(observed, np.float32))
        mask = torch.from_numpy(np.asarray(observed_mask, np.float32))
        heading = torch.from_numpy(np.asarray(headings, np.float32))
        pad = torch.from_numpy(np.asarray(pad_mask, np.float32))

        if cfg_type == "nocfg":
            motions = x
            masks = mask
            texts = text_feat
            headings_out = heading
            pads = pad
        elif cfg_type == "regular":
            motions = torch.concatenate([x, x], dim=0)
            masks = torch.concatenate([mask, 0 * mask], dim=0)
            texts = torch.concatenate([text_feat, 0 * text_feat], dim=0)
            headings_out = torch.concatenate([heading, heading], dim=0)
            pads = torch.concatenate([pad, pad], dim=0)
            obs = torch.concatenate([obs, obs], dim=0)
        elif cfg_type == "separated":
            motions = torch.concatenate([x, x, x], dim=0)
            masks = torch.concatenate([0 * mask, mask, 0 * mask], dim=0)
            texts = torch.concatenate([text_feat, 0 * text_feat, 0 * text_feat], dim=0)
            headings_out = torch.concatenate([heading, heading, heading], dim=0)
            pads = torch.concatenate([pad, pad, pad], dim=0)
            obs = torch.concatenate([obs, obs, obs], dim=0)
        else:
            raise ValueError(cfg_type)
        blended = motions * (1 - masks) + obs * masks
        motion_and_mask = torch.cat([blended, masks], dim=-1)
        return {
            "motion_and_mask": motion_and_mask.numpy(),
            "text": texts.numpy(),
            "headings": headings_out.numpy(),
            "pad_mask": pads.numpy(),
        }

    def reduce_cfg(
        self,
        cfg_type: str,
        prediction: np.ndarray,
        text_weight: float,
        constraint_weight: float,
    ) -> np.ndarray:
        torch = self.torch
        prediction_t = torch.from_numpy(np.asarray(prediction, np.float32))
        if cfg_type == "nocfg":
            return prediction_t.numpy()
        if cfg_type == "regular":
            out, uncond = torch.chunk(prediction_t, 2)
            return (uncond + text_weight * (out - uncond)).numpy()
        text, constraint, uncond = torch.chunk(prediction_t, 3)
        return (
            uncond + text_weight * (text - uncond) + constraint_weight * (constraint - uncond)
        ).numpy()


# ===========================================================================
# Section A: formula probe (C++ vs upstream transcription).
# ===========================================================================
def build_and_run_probe(checker: Checker) -> Path | None:
    if not PROBE_SOURCE.is_file():
        checker.fail("formula_probe_source", f"missing probe source {PROBE_SOURCE}")
        return None
    if not CPP_DIFFUSION_SOURCE.is_file():
        checker.fail("formula_probe_source", f"missing C++ diffusion source {CPP_DIFFUSION_SOURCE}")
        return None
    probe_dir = RUN_DIR / "formula"
    if probe_dir.exists():
        shutil.rmtree(probe_dir)
    probe_dir.mkdir(parents=True, exist_ok=True)
    binary = probe_dir / "phase2_formula_probe"
    compile_command = [
        "g++",
        "-std=c++23",
        "-O2",
        f"-I{CPP_DIFFUSION_SOURCE.parent}",
        str(PROBE_SOURCE),
        str(CPP_DIFFUSION_SOURCE),
        "-o",
        str(binary),
    ]
    compiled = pc.run_command(compile_command, timeout=300.0)
    checker.ok(
        "formula_probe_compile",
        compiled.returncode == 0,
        "compile phase2_formula_probe.cpp together with src/diffusion.cpp (no GGML needed)",
        f"exit={compiled.returncode} command={' '.join(compile_command)}",
        data={"stderr": compiled.stderr[-2000:]},
    )
    if compiled.returncode != 0:
        return None
    run = pc.run_command([str(binary), str(probe_dir)], timeout=300.0)
    checker.ok(
        "formula_probe_run",
        run.returncode == 0,
        "run the C++ formula probe",
        f"exit={run.returncode} stdout={run.stdout.strip()[:200]}",
        data={"stderr": run.stderr[-2000:]},
    )
    return probe_dir if run.returncode == 0 else None


def _read_f32(path: Path) -> np.ndarray:
    return np.fromfile(str(path), dtype="<f4")


def _read_u32(path: Path) -> np.ndarray:
    return np.fromfile(str(path), dtype="<u4")


def section_schedule(checker: Checker, probe_dir: Path, reference: UpstreamReference) -> None:
    schedules = [(100, 100), (100, 50), (1000, 100), (1000, 10), (1000, 1000)]
    for base, sample in schedules:
        prefix = f"schedule_{base}_{sample}"
        try:
            cpp_timesteps = _read_u32(probe_dir / f"{prefix}_timesteps.u32").astype(np.int64)
            cpp_alpha = _read_f32(probe_dir / f"{prefix}_alpha.f32")
            cpp_prev = _read_f32(probe_dir / f"{prefix}_alpha_prev.f32")
            expected = reference.diffusion_vars(base, sample)
            expected_timesteps = expected["use_timesteps"].numpy().astype(np.int64)
            expected_alpha = expected["alphas_cumprod"].numpy()
            expected_prev = expected["alphas_cumprod_prev"].numpy()
            timesteps_equal = bool(np.array_equal(cpp_timesteps, expected_timesteps))
            alpha_error = max_abs_diff(cpp_alpha, expected_alpha)
            prev_error = max_abs_diff(cpp_prev, expected_prev)
            checker.ok(
                f"schedule[{base}->{sample}]",
                timesteps_equal and alpha_error <= 3e-6 and prev_error <= 3e-6,
                "cosine beta schedule + space_timesteps: C++ vs upstream diffusion.py transcription",
                f"timesteps_exact={timesteps_equal} alpha_max_abs={alpha_error:.3e} "
                f"alpha_prev_max_abs={prev_error:.3e}",
                data={
                    "cpp_timesteps": cpp_timesteps.tolist(),
                    "expected_timesteps": expected_timesteps.tolist(),
                },
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"schedule[{base}->{sample}]", f"{type(error).__name__}: {error}")


def section_ddim(checker: Checker, probe_dir: Path, reference: UpstreamReference) -> None:
    schedule = reference.diffusion_vars(100, 100)
    for index in (0, 1, 7, 50, 99):
        try:
            cpp_out = _read_f32(probe_dir / f"ddim_{index}_out.f32")
            # Reconstruct the deterministic inputs used by the probe.
            values = 12
            x_t = np.asarray(
                [0.01 * ((i * 13 + index) % 19 - 9) for i in range(values)], np.float32
            )
            prediction = np.asarray(
                [0.02 * ((i * 7 + index) % 23 - 11) for i in range(values)], np.float32
            )
            expected = reference.ddim_step(schedule, index, x_t, prediction)
            error = max_abs_diff(cpp_out, expected)
            checker.ok(
                f"ddim_step[{index}]",
                error <= 1e-5,
                "DDIM eta=0 update: C++ vs upstream DDIMSampler.__call__ transcription",
                f"max_abs={error:.3e}",
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"ddim_step[{index}]", f"{type(error).__name__}: {error}")


def _load_cfg_inputs(probe_dir: Path) -> dict[str, np.ndarray]:
    return {
        "motion": _read_f32(probe_dir / "cfg_input_motion.f32").reshape(2, 4, 6),
        "embeddings": _read_f32(probe_dir / "cfg_input_embeddings.f32").reshape(2, 4096),
        "observed": _read_f32(probe_dir / "cfg_input_observed.f32").reshape(2, 4, 6),
        "observed_mask": _read_f32(probe_dir / "cfg_input_observed_mask.f32").reshape(2, 4, 6),
        "headings": _read_f32(probe_dir / "cfg_input_headings.f32"),
        "pad_mask": _read_f32(probe_dir / "cfg_input_pad_mask.f32").reshape(2, 4),
    }


def section_cfg(checker: Checker, probe_dir: Path, reference: UpstreamReference) -> None:
    inputs = _load_cfg_inputs(probe_dir)
    for cfg_type in ("nocfg", "regular", "separated"):
        try:
            dims_text = (probe_dir / f"cfg_{cfg_type}_dims.txt").read_text(encoding="utf-8").split()
            multiplier, batch, frames, dim = (int(value) for value in dims_text)
            branches = {"nocfg": 1, "regular": 2, "separated": 3}[cfg_type]
            prefix = f"cfg_{cfg_type}"
            cpp_motion_and_mask = _read_f32(probe_dir / f"{prefix}_motion_and_mask.f32").reshape(
                multiplier * batch, frames, 2 * dim
            )
            cpp_text = _read_f32(probe_dir / f"{prefix}_text.f32").reshape(multiplier * batch, 4096)
            cpp_headings = _read_f32(probe_dir / f"{prefix}_headings.f32")
            cpp_pad = _read_f32(probe_dir / f"{prefix}_pad_mask.f32").reshape(multiplier * batch, frames)
            expected = reference.cfg_batch(
                cfg_type,
                inputs["motion"],
                inputs["embeddings"],
                inputs["observed"],
                inputs["observed_mask"],
                inputs["headings"],
                inputs["pad_mask"],
            )
            if multiplier != branches:
                raise RuntimeError(f"probe multiplier {multiplier} != {branches}")
            motion_error = max_abs_diff(cpp_motion_and_mask, expected["motion_and_mask"])
            text_error = max_abs_diff(cpp_text, expected["text"])
            heading_error = max_abs_diff(cpp_headings, expected["headings"])
            pad_error = max_abs_diff(cpp_pad, expected["pad_mask"])
            checker.ok(
                f"cfg_batch[{cfg_type}]",
                motion_error <= 1e-6
                and text_error == 0.0
                and heading_error == 0.0
                and pad_error == 0.0,
                "CFG batch construction (cfg.py forward): branch order/text zeroing/mask zeroing/observed replication",
                f"motion_and_mask={motion_error:.3e} text={text_error:.3e} "
                f"headings={heading_error:.3e} pad_mask={pad_error:.3e}",
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"cfg_batch[{cfg_type}]", f"{type(error).__name__}: {error}")

    for cfg_type in ("nocfg", "regular", "separated"):
        try:
            branches = {"nocfg": 1, "regular": 2, "separated": 3}[cfg_type]
            prefix = f"reduce_{cfg_type}"
            prediction = _read_f32(probe_dir / f"{prefix}_prediction.f32")
            cpp_out = _read_f32(probe_dir / f"{prefix}_out.f32")
            cpp_out = cpp_out.reshape(2, 4, 6)
            prediction = prediction.reshape(branches, 2, 4, 6)
            expected = reference.reduce_cfg(cfg_type, prediction, 2.5, 3.5)
            expected = np.asarray(expected, np.float32).reshape(2, 4, 6)
            error = max_abs_diff(cpp_out, expected)
            checker.ok(
                f"cfg_reduce[{cfg_type}]",
                error <= 1e-6,
                "CFG reduction (uncond + w*(cond-uncond), separated two-weight form)",
                f"max_abs={error:.3e}",
            )
        except Exception as error:  # noqa: BLE001
            checker.fail(f"cfg_reduce[{cfg_type}]", f"{type(error).__name__}: {error}")


def section_pad_attention(checker: Checker, probe_dir: Path, reference: UpstreamReference) -> None:
    try:
        lines = (probe_dir / "pad_validation.txt").read_text(encoding="utf-8").splitlines()
        results = {}
        for line in lines:
            fields = line.split("|")
            results[fields[0]] = fields[1:]
        expected_ok = {
            "valid_prefix": [4, 3],
            "all_padding": [0],
            "full": [3, 3],
        }
        for case_name, expected_lengths in expected_ok.items():
            fields = results.get(case_name, ["MISSING"])
            got_ok = fields[0] == "OK"
            got_lengths = [int(value) for value in fields[1:]] if len(fields) > 1 else []
            checker.ok(
                f"pad_validation[{case_name}]",
                got_ok and got_lengths == expected_lengths,
                "validate_pad_mask accepts contiguous-prefix masks and reports lengths",
                f"result={fields}",
            )
        for case_name in ("hole", "non_finite"):
            fields = results.get(case_name, ["MISSING"])
            checker.ok(
                f"pad_validation[{case_name}]",
                fields[0] == "ERR",
                "validate_pad_mask rejects a hole / non-finite mask",
                f"result={fields[:2]}",
            )
        # Python side: length_to_mask must produce the same masks the C++ port consumes.
        mask = reference.length_to_mask([4, 3], max_len=4)
        expected = np.asarray([[1, 1, 1, 1], [1, 1, 1, 0]], np.float32)
        checker.ok(
            "length_to_mask_semantics",
            np.array_equal(mask.astype(np.float32), expected),
            "upstream length_to_mask(contiguous prefix) matches the C++ pad-mask contract",
            f"mask={mask.astype(int).tolist()}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("pad_validation", f"{type(error).__name__}: {error}")

    try:
        cpp_bias = _read_f32(probe_dir / "attention_bias.f32")
        dims = (probe_dir / "attention_dims.txt").read_text(encoding="utf-8").split()
        batch, frames, prefix_tokens = (int(value) for value in dims)
        cpp_bias = cpp_bias.reshape(batch, prefix_tokens + frames, prefix_tokens + frames)
        inputs = _load_cfg_inputs(probe_dir)
        expected = reference.attention_padding_bias(inputs["pad_mask"], prefix_tokens)
        same_finite = np.array_equal(np.isfinite(cpp_bias), np.isfinite(expected))
        finite_mask = np.isfinite(expected)
        finite_error = max_abs_diff(cpp_bias[finite_mask], expected[finite_mask])
        checker.ok(
            "attention_padding_bias",
            same_finite and finite_error == 0.0,
            "attention bias: prefix tokens always valid, padded motion keys -inf (src_key_padding_mask semantics)",
            f"finite_pattern_equal={same_finite} finite_max_abs={finite_error:.3e}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("attention_padding_bias", f"{type(error).__name__}: {error}")

    try:
        # L-094: production per-key bias [batch, seq] emitted by the C++ probe.
        cpp_key_bias = _read_f32(probe_dir / "attention_key_bias.f32")
        dims = (probe_dir / "attention_dims.txt").read_text(encoding="utf-8").split()
        batch, frames, prefix_tokens = (int(value) for value in dims)
        sequence = prefix_tokens + frames
        cpp_key_bias = cpp_key_bias.reshape(batch, sequence)
        inputs = _load_cfg_inputs(probe_dir)
        full_expected = reference.attention_padding_bias(inputs["pad_mask"], prefix_tokens)
        key_expected = full_expected[:, 0, :]
        broadcast_expected = np.broadcast_to(
            key_expected[:, None, :], full_expected.shape
        ).astype(np.float32)
        same_finite = np.array_equal(np.isfinite(cpp_key_bias), np.isfinite(key_expected))
        finite_mask = np.isfinite(key_expected)
        finite_error = max_abs_diff(cpp_key_bias[finite_mask], key_expected[finite_mask])
        broadcast_cpp = np.broadcast_to(
            cpp_key_bias[:, None, :], full_expected.shape
        ).astype(np.float32)
        same_broadcast_pattern = np.array_equal(
            np.isfinite(broadcast_cpp), np.isfinite(broadcast_expected)
        )
        broadcast_finite_mask = np.isfinite(broadcast_expected)
        broadcast_error = max_abs_diff(
            broadcast_cpp[broadcast_finite_mask],
            broadcast_expected[broadcast_finite_mask],
        )
        checker.ok(
            "attention_padding_key_bias",
            same_finite
            and finite_error == 0.0
            and same_broadcast_pattern
            and broadcast_error == 0.0
            and np.array_equal(cpp_key_bias[:, :prefix_tokens], np.zeros((batch, prefix_tokens), np.float32)),
            "per-key attention padding bias [batch, seq]: prefix always valid, padded keys -inf, "
            "ggml_repeat broadcast equals the full [batch, query, key] matrix",
            f"finite_pattern_equal={same_finite} finite_max_abs={finite_error:.3e} "
            f"broadcast_pattern_equal={same_broadcast_pattern} "
            f"broadcast_finite_max_abs={broadcast_error:.3e}",
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("attention_padding_key_bias", f"{type(error).__name__}: {error}")


# ===========================================================================
# Section B: CLI flag parity vs upstream generate.py.
# ===========================================================================
def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:  # noqa: BLE001
        return "<dynamic>"


def upstream_argument_specs(path: Path) -> list[dict[str, Any]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    specs: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            continue
        options = [
            argument.value
            for argument in node.args
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
        ]
        kwargs: dict[str, Any] = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                continue
            kwargs[keyword.arg] = _literal(keyword.value)
        action = kwargs.get("action")
        if "default" not in kwargs and action in ("store_true", "store_false"):
            kwargs["default"] = action == "store_false"
        dest = kwargs.get("dest")
        if not dest:
            long_options = [option for option in options if option.startswith("--")]
            if long_options:
                dest = long_options[0].lstrip("-").replace("-", "_")
            elif options:
                dest = options[0].lstrip("-").replace("-", "_")
        specs.append({"options": options, "dest": dest, "kwargs": kwargs})
    return specs


def plus_argument_specs() -> dict[str, dict[str, Any]]:
    """Introspect the kimodo_plus.generate argparse parser (bridge CLI surface)."""
    from kimodo_plus.generate import build_parser

    parser = build_parser()
    specs: dict[str, dict[str, Any]] = {}
    for action in parser._actions:
        if action.dest in ("help",):
            continue
        if not getattr(action, "option_strings", None) and action.dest in ("prompt",):
            specs[action.dest] = {
                "options": [],
                "default": action.default if action.default is not argparse.SUPPRESS else "<SUPPRESS>",
                "choices": None,
                "nargs": action.nargs,
                "type": getattr(action.type, "__name__", None),
                "positional": True,
            }
            continue
        if not getattr(action, "option_strings", None):
            continue
        default = action.default
        if default is argparse.SUPPRESS:
            default = "<SUPPRESS>"
        choices = action.choices
        if choices is not None:
            choices = sorted(str(choice) for choice in choices)
        specs[action.dest] = {
            "options": list(action.option_strings),
            "default": default,
            "choices": choices,
            "nargs": action.nargs,
            "type": getattr(action.type, "__name__", None),
        }
    return specs


def _normalize_default(value: Any) -> Any:
    if value is argparse.SUPPRESS or value == "<SUPPRESS>":
        return "<SUPPRESS>"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_normalize_default(item) for item in value]
    return value


def verify_fixture_pins(checker: Checker) -> dict[str, Any]:
    """Verify the committed upstream source fixtures against pinned SHA-256."""
    details: dict[str, Any] = {}
    problems: list[str] = []
    manifest_path = FIXTURE_ROOT / "MANIFEST.json"
    manifest_files: dict[str, Any] = {}
    if not manifest_path.is_file():
        problems.append(f"missing fixture manifest {manifest_path}")
    else:
        try:
            manifest_files = pc.read_json(manifest_path).get("files", {})
        except Exception as error:  # noqa: BLE001
            problems.append(f"unreadable fixture manifest: {error}")
    for relative, expected_sha in sorted(PINNED_UPSTREAM_SHA256.items()):
        path = FIXTURE_ROOT / relative
        if not path.is_file():
            problems.append(f"missing fixture {relative}")
            details[relative] = {"path": relative, "sha256": None, "matches_pin": False}
            continue
        actual = pc.sha256_file(path)
        manifest_sha = (manifest_files.get(relative) or {}).get("sha256")
        matches = actual == expected_sha
        if not matches:
            problems.append(f"{relative} sha256 {actual} != pinned {expected_sha}")
        if manifest_sha != expected_sha:
            problems.append(f"MANIFEST.json sha256 for {relative} ({manifest_sha}) != pinned {expected_sha}")
        details[relative] = {
            "path": f"tests/parity/fixtures/upstream/{relative}",
            "sha256": actual,
            "matches_pin": matches,
        }
    checker.ok(
        "upstream_source_fixtures",
        not problems,
        "pinned upstream source fixtures for formula transcription / argparse surface (L-093, H-06)",
        f"{len(PINNED_UPSTREAM_SHA256)} files verified; "
        f"diffusion.py={details.get('kimodo/model/diffusion.py', {}).get('sha256', 'n/a')[:16]} "
        f"cfg.py={details.get('kimodo/model/cfg.py', {}).get('sha256', 'n/a')[:16]}",
        data={"files": details, "problems": problems},
    )
    return details


def section_cli_flags(checker: Checker) -> None:
    if not UPSTREAM_GENERATE.is_file():
        checker.fail("upstream_generate_py", f"missing committed upstream generate.py fixture at {UPSTREAM_GENERATE}")
        return
    try:
        upstream = upstream_argument_specs(UPSTREAM_GENERATE)
        checker.ok(
            "upstream_generate_py",
            len(upstream) >= 15,
            "extracted the upstream argparse surface from kimodo/scripts/generate.py (ast)",
            f"{len(upstream)} arguments",
            data={"destinations": [spec["dest"] for spec in upstream]},
        )
    except Exception as error:  # noqa: BLE001
        checker.fail("upstream_generate_py", f"{type(error).__name__}: {error}")
        return

    try:
        plus = plus_argument_specs()
    except Exception as error:  # noqa: BLE001
        checker.fail("plus_generate_parser", f"{type(error).__name__}: {error}")
        return
    checker.ok(
        "plus_generate_parser",
        len(plus) >= 15,
        "introspected kimodo_plus.generate parser (bridge CLI mirrors upstream generate.py)",
        f"{len(plus)} options",
    )

    missing: list[str] = []
    mismatches: list[dict[str, Any]] = []
    unverifiable: list[dict[str, Any]] = []
    for spec in upstream:
        dest = spec["dest"]
        if dest not in plus:
            missing.append(f"{dest} ({' '.join(spec['options'])})")
            continue
        expected_default = _normalize_default(spec["kwargs"].get("default"))
        if expected_default == "<dynamic>":
            unverifiable.append({"dest": dest, "kind": "default", "upstream": "<dynamic>"})
        else:
            actual_default = _normalize_default(plus[dest]["default"])
            if expected_default != actual_default:
                mismatches.append(
                    {
                        "dest": dest,
                        "kind": "default",
                        "upstream": expected_default,
                        "plus": actual_default,
                    }
                )
        expected_choices = spec["kwargs"].get("choices")
        if expected_choices is not None and expected_choices != "<dynamic>":
            expected_choices = sorted(str(choice) for choice in expected_choices)
            if actual_choices := plus[dest]["choices"]:
                if expected_choices != actual_choices:
                    mismatches.append(
                        {
                            "dest": dest,
                            "kind": "choices",
                            "upstream": expected_choices,
                            "plus": actual_choices,
                        }
                    )
        elif expected_choices == "<dynamic>":
            unverifiable.append({"dest": dest, "kind": "choices", "upstream": "<dynamic>"})
        expected_nargs = spec["kwargs"].get("nargs")
        if expected_nargs is not None and expected_nargs != "<dynamic>" and plus[dest]["nargs"] != expected_nargs:
            mismatches.append(
                {
                    "dest": dest,
                    "kind": "nargs",
                    "upstream": expected_nargs,
                    "plus": plus[dest]["nargs"],
                }
            )
        for option in spec["options"]:
            if option.startswith("-") and option not in plus[dest]["options"]:
                mismatches.append(
                    {"dest": dest, "kind": "option_string", "upstream": option, "plus": plus[dest]["options"]}
                )
    checker.ok(
        "cli_flag_surface[upstream->plus]",
        not missing and not mismatches,
        "every upstream generate.py argument exists in the bridge CLI with matching defaults/options",
        f"missing={len(missing)} mismatches={len(mismatches)} unverifiable={len(unverifiable)}",
        data={"missing": missing, "mismatches": mismatches, "unverifiable": unverifiable},
    )

    # C++ backend flag surface (only when a built kmd-generate is discoverable).
    cli = discover_generate_binary()
    if cli is None:
        checker.skip("cli_flag_surface[cpp]", "no built kmd-generate binary discoverable")
        return
    help_result = pc.run_command(
        [str(cli), "/nonexistent-model.gguf", "-", "--help"], timeout=120.0
    )
    help_text = help_result.stdout + help_result.stderr
    required_flags = [
        "--prompt",
        "--text",
        "--embedding",
        "--frames",
        "--num-frames",
        "--num-samples",
        "--steps",
        "--seed",
        "--cfg-type",
        "--cfg-weight",
        "--text-cfg",
        "--constraint-cfg",
        "--first-heading-angle",
        "--constraints",
        "--observed",
        "--mask",
        "--noise-file",
        "--features-out",
        "--condition-out",
        "--stats-out",
        "--out",
    ]
    missing_flags = [flag for flag in required_flags if flag not in help_text]
    checker.ok(
        "cli_flag_surface[cpp]",
        help_result.returncode == 0 and not missing_flags,
        "C++ kmd-generate exposes the feature-generation parameter surface",
        f"binary={cli} exit={help_result.returncode} missing={missing_flags}",
        data={"help_head": help_text.splitlines()[:8]},
    )


def discover_generate_binary() -> Path | None:
    candidates: list[Path] = []
    env = os.environ.get("KMD_GENERATE")
    if env:
        candidates.append(Path(env))
    candidates.append(pc.OUT_DIR / "build" / "kmd-generate")
    candidates.append(pc.OUT_DIR / "ggml-build" / "kmd-generate")
    for build_dir in sorted(pc.REPO_ROOT.glob("build*")):
        candidates.append(build_dir / "kmd-generate")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


# ===========================================================================
# Driver.
# ===========================================================================
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T9 Phase-2 static parity verification")
    parser.add_argument("--json-out", type=Path, default=pc.OUT_DIR / "static_verification.json")
    parser.add_argument(
        "--allow-skips",
        action="store_true",
        help="return success even when checks were skipped (default: skips exit non-zero)",
    )
    args = parser.parse_args(argv)

    started = datetime.datetime.now(datetime.timezone.utc)
    pc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    checker = Checker()
    reference = UpstreamReference()
    fixture_provenance = verify_fixture_pins(checker)
    probe_dir = build_and_run_probe(checker)
    if probe_dir is not None:
        section_schedule(checker, probe_dir, reference)
        section_ddim(checker, probe_dir, reference)
        section_cfg(checker, probe_dir, reference)
        section_pad_attention(checker, probe_dir, reference)
    else:
        checker.skip("formula_sections", "formula probe unavailable")
    try:
        section_cli_flags(checker)
    except Exception as error:  # noqa: BLE001
        checker.fail("cli_flag_surface", f"{type(error).__name__}: {error}")

    result = {
        "format": FORMAT,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds(),
        "environment": pc.environment_manifest(),
        "status": checker.status(),
        "summary": checker.summary(),
        "checks": checker.checks,
        "provenance": {
            "upstream_source_fixtures": fixture_provenance,
            "upstream_pin_revision": "e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954",
            "transcription_note": (
                "formula transcriptions verified against the pinned upstream source fixture hashes"
            ),
        },
    }
    result["allow_skips"] = bool(args.allow_skips)
    pc.write_json(args.json_out, result)
    summary = result["summary"]
    print(
        f"[static] {result['status']}: {summary['passed']} passed, {summary['failed']} failed, "
        f"{summary['skipped']} skipped -> {args.json_out}",
        flush=True,
    )
    if result["status"] == "FAIL":
        return 1
    if summary["skipped"] and not args.allow_skips:
        print(
            f"[static] {summary['skipped']} check(s) skipped; exiting non-zero "
            "(pass --allow-skips to accept partial coverage)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
