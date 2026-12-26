# PARITY.md: vendored upstream code policy and final change summary

Status: **finalized by T10**. This is the policy + summary document for the
vendored NVIDIA Kimodo Python/C++ post-processing code in `repo/python/`. The
authoritative, file-by-file audit trail (hashes, repairs, every one-line
change, build evidence) is
[docs/PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md); this file keeps the rules and
the merged summary so a reviewer can see the whole vendoring decision in one
place. Companion: [docs/FEATURE_PARITY.md](FEATURE_PARITY.md) (what is vendored
and why), [docs/CONSTRAINT_INPUT_SPEC.md](CONSTRAINT_INPUT_SPEC.md) (semantics
that must not drift), [docs/OFFICIAL_TORCH_CPU_COMPARISON.md](OFFICIAL_TORCH_CPU_COMPARISON.md)
(official PyTorch CPU reference vs C++ diffusion numerical comparison).

## 1. Principle

The plus project splits responsibilities deliberately:

- C++ (`repo/src`) implements **only** the constraint → diffusion-input path,
  the sampler extensions and the public C/C++ APIs.
- Python (`repo/python`) is **vendored upstream code, byte-identical wherever
  possible**, plus a thin new bridge package (`repo/python/kimodo_plus`).

For every vendored file the default is: copy verbatim, keep the SPDX header,
keep the math and default values identical. Any deviation must be minimal,
mechanical, justified, tested, and recorded in the change log. If a deviation
changes observed behaviour, it needs parity-fixture evidence. **No upstream
math was rewritten**: inverse, normalization, FK, smooth root, foot contacts,
post-processing and exporters are the upstream implementations.

## 2. What may change

Allowed change types (used in the change log):

| code | change | examples |
|---|---|---|
| COPY | verbatim copy, no edits (preferred) | `kimodo/geometry.py`, `motion_rep/stats.py` (apart from the one-line shim) |
| IMPORT | import path / relative-import fix caused by the vendored package layout | `kimodo/__init__.py` replaced with a light package init; submodules no longer re-export model code |
| INIT | package `__init__` changes (do not re-export heavy subpackages) | `kimodo/__init__.py`, `kimodo/motion_rep/__init__.py` |
| PATH | asset/path resolution changed from package-relative to the plus asset root | `kimodo/assets.py` (`$KIMODO_ASSETS_DIR` or `repo/assets`) |
| DEPS | lazy/optional import of heavy or unavailable third-party deps, identical behaviour when present | `exports/bvh.py` lazy `bvhio`/`glm`/`SpatialTransform`; `postprocess.py` lazy `motion_correction` |
| SHIM | small compatibility/version shim that does not alter math | `torch.compiler.is_compiling` fallback for torch < 2.3 |
| OMIT | file intentionally not vendored (heavy model stack, demo, viz, metrics, benchmark, text encoder) | see FEATURE_PARITY §11 and PARITY_VENDOR_LOG §2.3 |
| NAMING | package/module rename only where unavoidable (prefer COPY) | none: the package keeps the upstream `kimodo` name inside `repo/python` |
| BUILD | build/packaging files for the vendored subset | `python/pyproject.toml`, `MotionCorrection/setup.py`, `MotionCorrection/CMakeLists.txt` |
| REPAIR | corruption of the fetched upstream snapshot repaired with the real upstream bytes (verified against two independent CDNs) | `Math/Quaternion.h`, `AnimProcessing/TrajectoryCorrector.cpp` |

NOT allowed without an explicit decision recorded here and in
[docs/FEATURE_PARITY.md](FEATURE_PARITY.md):

- re-implementing math (inverse, normalization, FK, smooth root, postprocess)
  in Python "for simplicity";
- changing default parameter values (contact thresholds 0.15/0.10,
  `contact_threshold=0.5`, `root_margin=0.04`, eps 1e-5, fps 30, smooth-root
  margins 0.06, ADMM parameters, CFG defaults 2.0/2.0, `num_transition_frames=5`);
- changing the order of feature blocks / writes / tensor concatenations;
- changing log/exception behaviour that tests rely on (the documented upstream
  `ValueError` messages are part of the parity contract);
- editing vendored data assets in place (`repo/assets` is verbatim; see
  `repo/assets/README.md`).

## 3. Headers and licensing

Every vendored `.py`/`.cpp`/`.h` file keeps its upstream header:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

For C++ files the same SPDX lines are the first content lines of the file
comment. Rules: keep the header as the first content lines for every copied
upstream file; new plus code is Apache-2.0 and carries
`SPDX-FileCopyrightText: Copyright (c) 2026 LocalAI authors.` New files that
port NVIDIA Kimodo code (the `src/constraint/` module) additionally carry
`SPDX-FileCopyrightText: Portions derived from NVIDIA Kimodo, Copyright (c)
2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.` so NVIDIA's
upstream copyright and attribution are retained alongside the LocalAI authors
copyright; the global derivation statement and vendored-file provenance remain
in `NOTICE`, `ATTRIBUTIONS.md` and `docs/PARITY_VENDOR_LOG.md`; do not
remove/alter NOTICE/ATTRIBUTIONS content (LLM2Vec MIT; Unitree MuJoCo
BSD-3-Clause for the G1 XML lineage; ggml and sse2neon MIT — see
`repo/assets/README.md` and `ATTRIBUTIONS.md`); model weights are **not**
redistributed (NVIDIA model licences).

## 4. Vendored tree (final) and provenance manifest

```text
repo/python/
  kimodo/                  vendored upstream package subset (same module paths)
    __init__.py            INIT: light; imports no model code
    assets.py              PATH + asset-integrity SHA-256 manifest (§3.2/§3.11)
    constraints.py         COPY
    geometry.py            COPY
    sanitize.py            COPY
    tools.py               COPY
    meta.py                COPY
    postprocess.py         ADAPTED (scope merge fix §3.10; lazy MotionCorrection import)
    optional_deps.py       NEW helper (extension availability probe)
    safe_io.py             NEW helper (safe NPZ/NPY/PyTorch deserialization §3.11)
    skeleton/              base/definitions adapted for verified safe loading (§3.11); others COPY
    motion_rep/            COPY (conditioning, feature_utils, feet, stats[+shim,+safe npy], smooth_root, reps/**)
    exports/               motion_io/motion_formats/motion_convert_lib/mujoco/smplx adapted §3.11; bvh COPY
    scripts/               COPY (motion_convert.py)
  MotionCorrection/        COPY of upstream MotionCorrection/ (pybind11 extension)
  kimodo_plus/             NEW bridge (not vendored): backend, motion, skeleton, generate, convert, models, errors
  pyproject.toml           BUILD (packaging + dependency pins)
  README.md                provenance + how to run
  README_BRIDGE.md         bridge architecture & CLI contract
  SMOKE_TEST.md            numeric smoke-test evidence report
  VENDOR_MANIFEST.sha256   89-entry SHA-256 manifest of the vendored state
  tests/                   vendored-stack + bridge tests
```

Files intentionally NOT vendored (OMIT): `kimodo/model/**` (the C++ sampler +
`kimodo_plus.models` registry replace it), `kimodo/scripts/generate.py`
(hard-imports the model stack; replaced by `kimodo_plus.generate` — see
`README_BRIDGE.md`), `kimodo/demo/**`, `kimodo/viz/**`, `kimodo/metrics/**`,
`benchmark/**`, upstream docs/Docker files, and the demo/ops scripts
(`gradio_theme`, `lock_requirements`, `mujoco_load`, `run_text_encoder_server`).

Data assets are **not duplicated** inside the Python package: the verbatim
Apache-2.0 assets live in the shared repository tree `repo/assets/` (also used
by the C++ side); `kimodo/assets.py` resolves them there.

The exact upstream revision pin is `nv-tlabs/kimodo` commit
`e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954` (2026-10-15T20:41:05Z), recorded in
[PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md) §1; the per-file SHA-256 bytes of
the vendored state are recorded in PARITY_VENDOR_LOG.md §5 and
`python/VENDOR_MANIFEST.sha256`. The minimum pinned reference for the constraint
semantics is the upstream `kimodo/constraints.py` SHA-256
`f438dd7114b04e000472eb319dc3ebb1c5b32a21515c43f7da6fc6325345100d`
(pinned as `tests/parity/fixtures/upstream/kimodo/constraints.py`; the vendored
copy differs only by the documented canonical v2 payload digest adaptation in
PARITY_VENDOR_LOG §3.12).

## 5. Summary of every vendored change (merged from PARITY_VENDOR_LOG.md)

### 5.1 `python/kimodo/` — 37 Python files (35 upstream + 2 new helpers)

| Group / file | Upstream state | Change | Reason | Evidence |
|---|---|---|---|---|
| Core: `geometry.py`, `tools.py`, `sanitize.py`, `meta.py` | byte-identical upstream | COPY | — | SHA-256 vs upstream; python/tests/test_02–06 |
| `constraints.py` | upstream constraint loader | FIX | attaches/preserves the canonical v2 input payload used for deterministic conflict ordering shared with C++ conditioning (PARITY_VENDOR_LOG §3.12); numeric parsing/FK unchanged | python/tests/test_12_conflict_policy.py; test_06_constraints.py; constraint_conflict_test |
| `postprocess.py` | upstream output-table merge | FIX | scoped, order-independent multi-constraint target merge: end-effector writes only its limb ancestor chain; deterministic priority `fullbody` > `root2d` > end-effector; root x/z from `root2d` and root y preserved from end-effector; canonical v2 payload digest for JSON-loaded constraints (shared byte-for-byte with C++) and legacy fallback for programmatic objects; single/empty runs bit-identical (PARITY_VENDOR_LOG §3.10/§3.12) | python/tests/test_11_postprocess_constraints.py; test_12_conflict_policy.py; test_09_postprocess.py; parity §4 pipeline conflict section |
| `skeleton/`: `base.py`, `definitions.py`, `kinematics.py`, `transforms.py`, `registry.py`, `bvh.py`, `__init__.py` | `base.py` and `definitions.py` adapted, others byte-identical upstream | PATH + SECURITY | strict asset helper in `base.py` (M-21); SHA-256 verification + `torch.load(weights_only=True)`/safe `.npy` loading (§3.11) | SHA-256; test_05_skeleton.py; test_02_assets.py; test_12_security.py; PARITY_VENDOR_LOG §3.11 |
| `motion_rep/`: `conditioning.py`, `feature_utils.py`, `feet.py`, `smooth_root.py`, `__init__.py`, `reps/**` | byte-identical upstream | COPY | — | SHA-256; test_06/07 |
| `motion_rep/stats.py` | byte-identical + small shims | SHIM + SECURITY | torch<2.3 fallback for `torch.compiler.is_compiling()` using `torch._dynamo.is_compiling()` on torch 2.2 (host torch 2.2; L-090); safe `mean.npy`/`std.npy` loading via `load_npy_array` (§3.11) | test_04_misc.py Stats normalize/unnormalize + compile guard; test_12_security.py; PARITY_VENDOR_LOG §3.3/§3.11 |
| `exports/`: `motion_io.py`, `motion_formats.py`, `motion_convert_lib.py`, `bvh.py`, `mujoco.py`, `smplx.py`, `__init__.py` | `motion_io`, `motion_formats`, `motion_convert_lib`, `mujoco`, `smplx` adapted; `bvh.py`, `__init__.py` byte-identical upstream | SECURITY | pickle-free NPZ/NPY loading (`open_safe_npz`/`load_npy_array`), AMASS `mocap_frame_rate` safe read, G1 XML/`smplx22` asset SHA-256 verification (§3.11) | test_08_exports.py; test_12_security.py; PARITY_VENDOR_LOG §3.11 |
| `scripts/motion_convert.py`, `scripts/__init__.py` | byte-identical upstream | COPY | — | test_08_exports/test_10_convert_cli |
| `assets.py` | package-relative asset root | PATH + SECURITY | assets live in repo/assets or `$KIMODO_ASSETS_DIR` (shared with C++); pinned SHA-256 manifest + `verify_skeleton_asset` + traversal guard (`KIMODO_ALLOW_UNVERIFIED_ASSETS` opt-out; §3.11) | test_01_imports.py, test_02_assets.py, test_12_security.py; PARITY_VENDOR_LOG §3.2/§3.11 |
| `__init__.py` | imports the heavy model stack | INIT | importable with only torch/numpy/einops/scipy | test_01_imports.py; PARITY_VENDOR_LOG §3.1 |
| `optional_deps.py` | new file (no upstream counterpart) | NEW | runtime extension-availability probe used by the bridge | test_09_postprocess.py; PARITY_VENDOR_LOG §3.4 |
| `safe_io.py` | new file (no upstream counterpart) | NEW | central safe deserialization helpers: header-scanning `open_safe_npz`, `allow_pickle=False` `.npy`, `torch.load(weights_only=True)`; explicit `KIMODO_ALLOW_UNSAFE_PICKLE` opt-in (default off) | test_12_security.py; PARITY_VENDOR_LOG §3.11 |

### 5.2 `python/MotionCorrection/` — 36 tracked files (34 upstream + 2 added; upstream layout preserved)

| File | Upstream state | Change | Reason | Evidence |
|---|---|---|---|---|
| 32 upstream source files (`python/motion_correction/**`, `src/cpp/**`, `setup.py`, `MANIFEST.in`, `run_test.py`) | byte-identical upstream, except the repaired/adapted rows below | COPY | — | SHA-256; extension build + run_test.py; PARITY_VENDOR_LOG §5.3 |
| `python/MotionCorrection/src/cpp/Math/Quaternion.h`, `python/MotionCorrection/src/cpp/AnimProcessing/TrajectoryCorrector.cpp` | corrupt/truncated in the fetched snapshot | REPAIR | replaced with real upstream bytes (verified via two CDNs) | SHA-256 in PARITY_VENDOR_LOG §4 |
| `python/MotionCorrection/src/cpp/Math/SIMD.h` | x86 `<immintrin.h>` only | SHIM | aarch64 / MSVC ARM64: include vendored sse2neon + `_mm_permutevar_ps` shim; x86 path unchanged (L-091) | extension builds/imports, run_test.py passes; PARITY_VENDOR_LOG §3.6 |
| `python/MotionCorrection/src/cpp/AnimProcessing/Utility.cpp` | upstream | SAFETY FIX | H-03 frame-count guard (`N==0` return, `N==1` skip `velocity_weights[1]`); numerically identical for `N>=2` | python/tests/test_09_postprocess.py; PARITY_VENDOR_LOG §2.2 |
| `python/MotionCorrection/src/cpp/Math/sse2neon.h` | new third-party header (not upstream) | NEW | MIT, DLTcollab/sse2neon v1.9.1, license retained | hash in PARITY_VENDOR_LOG §3.6 |
| `python/MotionCorrection/CMakeLists.txt` | x86 flags / FetchContent pybind11 | BUILD | aarch64 flags (-O3, no -msse4.1/-mavx); ARM64 checked before MSVC so `/arch:AVX` is not passed to MSVC ARM64 (L-091) + pip-pybind11 discovery | build evidence; PARITY_VENDOR_LOG §3.7/3.8 |
| `python/MotionCorrection/AARCH64.md` | new documentation | NEW | aarch64 / MSVC ARM64 build and numerical-equivalence notes | this document + PARITY_VENDOR_LOG §3.6–3.8 |

### 5.3 `python/` packaging and bridge

| File | Change | Notes |
|---|---|---|
| `python/pyproject.toml` | NEW (upstream pyproject not vendored) | name `kimodo-plus` 1.0.0; setuptools>=77 with `license-files = ["LICENSE", "NOTICE"]` (H-08); deps `numpy>=1.24,<2`, `scipy>=1.14`, `einops>=0.7`, `torch>=2.0`; optional `bvh`; scripts `kimodo-plus-generate`, `kimodo-plus-convert`, `kimodo_convert` |
| `python/kimodo_plus/**` | NEW bridge (Apache-2.0, not vendored) | subprocess backend, orchestration, CLIs, model registry; contains no upstream math |
| `python/LICENSE`, `python/NOTICE` | NEW copies of repository root license files | shipped by the wheel under `<dist-info>/licenses/` (H-08) |
| `python/README.md`, `SMOKE_TEST.md`, `python/setup.py`, `VENDOR_MANIFEST.sha256` | NEW documentation/evidence | provenance, numeric evidence, 89-entry hash manifest |

All other vendored files are byte-identical to upstream. The full per-file
SHA-256 audit trail, repair evidence and build logs are in
[PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md) §2–§5.

## 6. Approved shims / known deviations (final status)

| # | Deviation | Final status |
|---|---|---|
| 1 | SHIM torch<2.3: `stats.py` `torch.compiler.is_compiling` fallback (uses `torch._dynamo.is_compiling()` on torch 2.2, L-090) | implemented, compile-time cache guard preserved and eager numerics unchanged; evidence test_04_misc + PARITY_VENDOR_LOG §3.3 |
| 2 | INIT `kimodo/__init__.py` light package init | implemented; `import kimodo` works without model deps; test_01_imports |
| 3 | PATH `kimodo/assets.py` resolution (`$KIMODO_ASSETS_DIR` > in-package > repo/assets) | implemented; test_01/02; env override verified in fresh interpreters |
| 4 | DEPS lazy `bvhio`/`glm`/`SpatialTransform` in `exports/bvh.py` | kept lazy (upstream already lazy); clear error when missing; tests skip without bvhio |
| 5 | DEPS lazy `motion_correction` in `postprocess.py` | kept; upstream `RuntimeError` preserved; bridge offers `--no-postprocess` and a clear diagnostic |
| 6 | OPTIONAL Ardy/TMR reps | vendored as byte-identical COPY and not re-exported heavily; import smoke-tested; not used by the plus pipeline |
| 7 | scipy dependency for `smooth_root.py` | declared (`scipy>=1.14`); ADMM smoother unchanged |
| 8 | numpy<2 pin for torch 2.2 | declared in pyproject; documented in README/BUILD; verified in test env |
| 9 | aarch64 MotionCorrection (sse2neon + flags) | implemented; builds, imports, upstream run_test.py passes; x86 path unchanged |
| 10 | FIX `kimodo/postprocess.py` multi-constraint target merge | implemented; single/empty/non-conflicting output bit-identical, overlapping end-effector pairs keep both limbs, list order independent; evidence `test_11_postprocess_constraints.py`, PARITY_VENDOR_LOG §3.10 |
| 12 | FIX `constraints.py`/`postprocess.py` canonical v2 payload digest shared with C++ | implemented for JSON-loaded constraints (from_dict/crop_move preserve raw input payload); legacy fallback for programmatic objects; evidence `test_12_conflict_policy.py`, `constraint_conflict_test`, parity conflict section, PARITY_VENDOR_LOG §3.12 |
| 11 | SECURITY P1-6: safe NPZ/NPY/`torch.load` deserialization + skeleton asset SHA-256 verification | implemented; default pickle-free (`allow_pickle=False`, `weights_only=True`) and pinned vendored assets; explicit `KIMODO_ALLOW_UNSAFE_PICKLE` / `KIMODO_ALLOW_UNVERIFIED_ASSETS` escape hatches default off; valid assets and numeric NPZ outputs unchanged; evidence `test_12_security.py`, PARITY_VENDOR_LOG §3.11 |

## 7. Vendoring procedure (repeatable)

1. Pin the upstream revision (commit/date) and record hashes.
2. Copy files with tools that preserve bytes (`cp -a`); do not reformat (no
   autoformatters, no line-ending changes, no import sorting).
3. Apply only pre-approved deviations; each deviation = one change-log row in
   [PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md).
4. Add the provenance manifest row (path, upstream path, SHA-256, change types).
5. Run the vendored smoke tests:
   - `python -c "import kimodo.constraints, kimodo.motion_rep.reps.kimodo_motionrep"`
   - `build_skeleton(30/34/77/22)` loads from `repo/assets`;
   - `KimodoMotionRep.inverse` on synthetic/encoded features produces finite
     tensors of the expected shapes;
   - the demo `constraints.json` files load with the vendored loader;
   - `python -m pytest python/tests -q` passes.
6. Record the test output in [python/SMOKE_TEST.md](../python/SMOKE_TEST.md).
7. Do not add undocumented local fixes to vendored files to make the bridge work;
   adjust the bridge instead. The approved correctness fix is recorded in §6
   row 10 / PARITY_VENDOR_LOG §3.10 and the P1-6 security hardening in §6 row 11 /
   PARITY_VENDOR_LOG §3.11; any further vendored fix needs the same change-log
   row and parity evidence.

## 8. Review checklist (final)

- [x] Every vendored file has the SPDX header intact (SHA-256 manifest checked).
- [x] No vendored math or default values changed (diff review; the torch<2.3
  guard is inert outside `torch.compile`, the only behavioural fix is the
  documented multi-constraint merge in §6 row 10, and the §6 row 11 security
  hardening only rejects unsafe/tampered inputs while preserving valid outputs).
- [x] Every deviation has a change-log entry + test evidence.
- [x] Provenance manifest complete and reproducible
  (`cd python && sha256sum -c VENDOR_MANIFEST.sha256`; regenerate with
  `python tools/gen_vendor_manifest.py`, verify with `--check`).
- [x] Vendored package imports without model/demo/viz/metrics dependencies.
- [x] Assets resolve from `repo/assets` (no silent fallback; no symlinks).
- [x] numpy<2 / scipy>=1.14 / torch 2.2 compatibility recorded and pinned.
- [x] NOTICE/ATTRIBUTIONS retained (root `ATTRIBUTIONS.md` plus
  `assets/skeletons/g1skel34/ATTRIBUTIONS.md`); model weights not redistributed.
- [x] [docs/FEATURE_PARITY.md](FEATURE_PARITY.md) links the vendored files and
  carries final status + evidence for every row.

## 9. Full audit trail

For the authoritative file-by-file audit (provenance table of all 89 manifest
entries, the fetch-snapshot corruption repairs, the aarch64 SIMD port details,
the MotionCorrection build recipe and the measured smoke-suite results) see
[docs/PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md). It is intentionally kept as
the detailed log; this document is the policy + merged summary.
