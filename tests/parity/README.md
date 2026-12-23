# T9 parity harness: C++ constraint input vs upstream Python

This directory is the **independent parity test suite** for kimodo.cpp-plus. It
checks, with reproducible elementwise evidence, a defined set of surfaces
against the upstream NVIDIA Kimodo reference implementation (the vendored
Python package under `python/kimodo` plus the pinned upstream source fixtures
under `fixtures/upstream/`):

* the C++ constraint-conditioning path: constraint JSON loading and resolution,
  per-segment constraint cropping (`crop_move`) and the resulting
  observed/mask conditioning tensors;
* the C++ CLI error and edge paths;
* the vendored Python motion pipeline (encode/inverse round trips,
  post-processing against the demo constraints, SOMA 30->77 expansion, export
  round trips) and the `kimodo_plus` bridge contract built on top of it;
* the Phase-2 diffusion formulas (cosine schedule, DDIM step, CFG batch
  construction, attention padding bias) and the CLI flag surface;
* the C++ feature pipeline end to end, **only when the released motion GGUF
  files are available** (section 6).

The harness does **not** compare complete sampler outputs with the upstream
PyTorch denoiser: the transformer forward pass with real weights, masked
attention inside the graph, the text encoder and GGUF weight loading are
outside its scope (they are covered by the weight-gated `ctest` suites, not
here), and section 6 feeds the C++ sampler output through the vendored Python
pipeline without an upstream sampler reference. "Parity" in this directory
therefore means parity of the listed surfaces, not of the complete sampler.

```text
tests/parity/
  parity_common.py          shared helpers (paths, sha256, f32 buffers, vendored
                            stack access, numpy oracle loader, stats recipes)
  gen_reference.py          reference generator (vendored upstream Python) +
                            --verify-t5 mode (independent T5 fixture check)
  compare.py                parity driver: runs the C++ CLI, compares against
                            both references, checks error paths, writes REPORT.md
  verify_pipeline.py        Python pipeline parity (encode/inverse/postprocess/
                            30->77/exports/kimodo_plus bridge contract)
  verify_static_parity.py   Phase 2: diffusion/CFG/padding formula parity vs
                            upstream formulas + CLI flag parity vs generate.py
  phase2_formula_probe.cpp  C++ probe for the diffusion/CFG/padding primitives
  verify_cpp_pipeline.py    Phase 2: C++ --condition-out parity + features.f32/
                            meta.json -> vendored pipeline E2E (real GGUF models)
  conditioning_error_probe.cpp  C++ probe for the library-level
                            "global positions require smooth root" guard
  crop_move_probe.cpp       C++ probe for the library-level crop_move()
                            per-segment constraint cropping (section 1b)
  independent_gguf.py       minimal GGUF reader that extracts normalization
                            statistics without the tested code (M-27)
  fixtures/upstream/        pinned upstream source files + MANIFEST.json
                            (sha256 values) used for provenance checks
  evidence_tree.py          stdlib-only git state + source-tree fingerprint
                            shared by the harness and the evidence gate
  check_report.py           verifies REPORT.md/results.json against the
                            current non-evidence tree and git state
                            (C-01, M-28, P0-2)
  test_evidence_guards.py   unit tests for the negative paths of the guards
  results.json              slim host-path-free public results document v2
                            (commit/dirty state, source-tree fingerprint,
                            dirty-file list + compact check results)
  run_parity.sh             one-command entry point
  REPORT.md                 generated report (overwritten on every run)
  out/                      generated artifacts (gitignored)
```

## One command

```bash
tests/parity/run_parity.sh                # build CLI (if needed) + run everything
tests/parity/run_parity.sh --regen        # force reference regeneration
tests/parity/run_parity.sh --skip-pipeline
PARITY_SKIP_BUILD=1 KMD_CONSTRAINT_DUMP=/path/to/kmd-constraint-dump tests/parity/run_parity.sh
```

The script derives every path from its own location, sets
`KIMODO_ASSETS_DIR` / `PYTHONPATH`, builds
`kmd-constraint-dump` (pure C++23 constraint module; no GGML model files
required) and exits non-zero unless every check passes.  It is safe to run
repeatedly.

## What is verified

### 1. Constraint conditioning (`compare.py`, section 1)

For 30 deterministic cases (10 upstream demo constraint files, five of them also
evaluated on a 77-joint session for the SOMA 30->77 branch, all 7 constraint
types on all four skeletons, 77->30 conversion, the 3-component
`smooth_root_2d` quirk, duplicate-frame last-wins, empty constraints, a
shared-constraint batch, and canonical + custom normalization statistics):

* run `kmd-constraint-dump` twice (raw feature space, normalized) with
  `--fk-dump`;
* compare elementwise against the **vendored upstream Python stack**
  (`kimodo.constraints.load_constraints_lst` +
  `KimodoMotionRep.create_conditions_from_constraints`, torch CPU f32) and
  against the **independent numpy oracle** `docs/ref_conditioning.py`;
* validate the CLI `meta.json` contract (dims, masked counts, self-consistent
  sha256, stats round-trip, batch/lengths fields).

Tolerances: observed raw/normalized max_abs <= 1e-5, FK intermediates max_abs
<= 1e-5, mask bit-identical (exact 0/1 f32), CLI-vs-oracle max_abs <= 2e-5.

#### 1b. `crop_move` parity (section 1b of the report)

`crop_move(start, end)` is the per-segment constraint cropping of the
multi-prompt path. It is a library-level operation on resolved constraints and
cannot be reached through `kmd-constraint-dump`, so no case of the
`gen_reference.py` matrix exercises it. Instead `crop_move_probe.cpp` is
compiled against the same `kimodo_constraint` library as the tested CLI, and
every reference case is cropped to up to four deterministic windows (whole,
head, tail, final single frame). The probe runs the production sequence
`load_constraints_lst` -> `crop_move` for every constraint ->
`create_conditions` and its raw/normalized observed and mask buffers are
compared elementwise with the vendored upstream
`<class>.crop_move` + `create_conditions_from_constraints` (selected frame
count equal, observed max_abs <= 1e-5, mask bit-identical). A cross-skeleton
crop must return the structured rejection error (one row per skeleton).

Documented divergence: when a window leaves a constraint with zero frames,
upstream `create_conditions` may raise `RuntimeError: cannot reshape tensor of
0 elements` (its `write_frames` helper on an empty gathered list), while the
C++ module treats zero-frame constraints as no-ops. Such segments are marked in
the report and the C++ buffers are compared with upstream applied to the
non-empty constraints only (see `docs/CONSTRAINT_INPUT_SPEC.md` section 9.5).

### 2. T5 committed golden fixtures (`compare.py`, section 2)

The 21 fixtures under `tests/constraint/data/conditioning/` (the 19 original
T5 goldens plus `synthetic_zero_frame_condition_somaskel30` and
`synthetic_smooth_root_fallback_somaskel30`, added by the issue #1 audit) are
**recomputed from scratch** (vendored upstream Python + numpy oracle) -- not by
re-running T5's own test binaries -- and additionally compared against a real
`kmd-constraint-dump` run.  This includes the recorded provenance: T5's
upstream module hashes vs the vendored copies (accepted differences are the
documented `stats.py` torch<2.3 shim and the documented security-only
`safe_io` loaders; any other hunk fails), `tools/skeleton_data.json`
hash, file sha256 claims and the FK intermediates.

### 3. CLI error and edge paths (`compare.py`, section 3)

Invalid/edge constraints JSON is fed **both** to the vendored upstream Python
implementation and to the CLI; accept/reject behaviour and message content are
compared semantically: missing fields (`joint_names`,
`smooth_root_2d`, `local_joints_rot`, `root_positions`), unknown
EE names, joint-count mismatch (exact upstream ValueError), out-of-range and
negative frame indices, non-array/non-object JSON, unknown constraint types,
empty constraints, duplicate frames, custom stats.  CLI-only argument handling is
covered too (`--help`, usage errors, unknown skeleton/option/recipe, stats
dimension errors, empty batch lengths, batch out-of-range).  Flag-spelling and
skeleton-alias equivalence is checked by byte equality.  Documented divergences
(negative frame indices are rejected by C++ but silently wrap upstream) are
asserted as such.  A tiny C++ probe cross-checks the library-level
"global positions without smooth root" guard against upstream's exact
`ValueError` text (that guard cannot be triggered through JSON: every JSON
constraint type writes the smooth root with the positions).

### 4. Python pipeline (`verify_pipeline.py`, section 4)

`motion.npz` -> derived local rotations / root -> `KimodoMotionRep`
encode -> inverse round-trip (local/global/root/posed), normalized round-trip
with upstream split stats, `post_process_motion` on the demo constraints
(finite, orthonormal, FK-consistent, constraint error before/after; the
vendored `postprocess.py` carries the documented scoped, order-independent
multi-constraint target merge fix in `docs/PARITY_VENDOR_LOG.md` §3.10 and the
canonical v2 payload digest shared with C++ in §3.12, with dedicated Python
regressions in `python/tests/test_11_postprocess_constraints.py` and
`python/tests/test_12_conflict_policy.py`),
`output_to_SOMASkeleton77` (shapes, FK, 4->6 foot contacts), export
round-trips (Kimodo NPZ, SOMA BVH, G1 MuJoCo CSV, AMASS NPZ, G1 real-robot
projection, `convert_motion_files` hub), and the `kimodo_plus` bridge
contract: fake unnormalized `features.f32` + `meta.json` ->
`process_sample` -> postprocess -> SOMA expansion -> `save_outputs` ->
reload, feature-directory loading, negative meta validation, and the
`kimodo-plus-generate --features` feature-replay CLI (runs without GGUF
weights).  The same section runs `section_conflict_policy`: for 17 conflicting
constraints files (concrete `fullbody` + `left-hand` in both JSON orders,
root2d/fullbody/EE/feet combinations, same-type digest tie-breaks, a 4-way
overlap), every JSON permutation is evaluated with
`kmd-constraint-dump --constraint-conflict-policy priority`; the check asserts
identical C++ order keys/digests, bit-identical priority observed/mask across
orders, root/position/rotation targets against Python
`extract_input_motion_from_constraints` + FK, and that upstream default remains
JSON-order-sensitive with warnings naming winner/Python rule/flag.

### 5. Phase-2 static parity (`verify_static_parity.py`, section 5)

Two independent checks, no model weights needed:

* **Formula parity.** `phase2_formula_probe.cpp` compiles the C++ diffusion
  primitives (`src/diffusion.cpp`, pure C++23, no GGML) and dumps their outputs;
  the script recomputes the same quantities from a direct transcription of the
  upstream Python implementation and compares elementwise: cosine beta schedule
  + `space_timesteps` subsampling (selected timestep integers exact; alpha
  arrays <= 5e-7 f32 accumulation), DDIM eta=0 step, CFG batch construction for
  all three CFG types (branch order, text zeroing, mask zeroing, observed
  replication, headings/pad masks), CFG reduction formulas, x_pad_mask
  validation (contiguous-prefix semantics/lengths) and the attention padding
  bias (prefix tokens always valid, padded keys -inf).
* **CLI flag parity.** The upstream `kimodo/scripts/generate.py` argparse
  surface is extracted with `ast` and compared with the bridge CLI
  (`kimodo_plus.generate`): every upstream option exists with matching
  defaults/choices/nargs (dynamic Python-name defaults are reported as
  unverifiable). When a built `kmd-generate` is discoverable, its help surface
  is checked to expose all 21 feature-generation flags.

### 6. Phase-2 C++ feature pipeline E2E (`verify_cpp_pipeline.py`, section 6)

Uses the released motion GGUF files (SOMA and/or SMPLX) and the C++ generation
CLI; the text encoder is not required (precomputed-embedding route +
`--noise-file` deterministic sampling). For each available model:

* `--condition-out` (the C++ constraint integration with the real model
  statistics) is compared bit-for-bit against `kmd-constraint-dump` with the
  same stats and elementwise against the vendored upstream
  `create_conditions` and the numpy oracle; the condition meta.json contract,
  multi-sample conditions and the external `--observed`/`--mask` raw and
  normalized input paths are validated too.  A conflicting
  `fullbody`+`root2d` condition is run with both `--constraint-conflict-policy
  priority` and `upstream`, checking meta policy/warnings, masked root targets
  normalized with the real model statistics, and exact agreement with
  `kmd-constraint-dump` in priority mode.
* `features.f32` + `meta.json` (unnormalized) are fed through the vendored
  pipeline: `KimodoMotionRep.inverse(is_normalized=False)` ->
  `post_process_motion` -> skeleton-specific exports (Kimodo NPZ always; SOMA
  30->77 + BVH; SMPLX AMASS NPZ; G1 CSV) with reload round-trips, constraint
  error before/after post-processing, the `kimodo_plus` bridge contract
  (`process_sample`/`save_outputs` vs the manual pipeline), determinism of two
  runs, the C++ legacy `--out` decode vs the Python inverse of the features,
  CFG flag resolution vs the upstream `resolve_cfg_kwargs` rules,
  multi-sample/variable-length batches and the feature-pipeline error paths.

Section 5 runs without any model weight. Section 6 needs the released motion
GGUF files and a GGML build of `kmd-generate`: without all three motion models
(SOMA, SMPLX, G1) it reports **SKIPPED** (`skip_kind=no_motion_models`), the
harness still exits 0 and the skip is visible in `REPORT.md`; a partial model
set is a failure, not a skip. Set `PARITY_REQUIRE_MODELS=1` to turn the missing
models into a failure for release evidence. Every other skip (a missing
verifier script, a failed bridge import, a skipped sub-check) fails the run
unless `PARITY_ALLOW_SKIPS=1` is given explicitly.

## Reference data generation (`gen_reference.py`)

Case inputs are deterministic (integer formulas, no RNG).  For every case the
generator writes, under `tests/parity/out/reference/`:

```text
cases/<case>/
  constraints.json        exact JSON evaluated
  stats.json              only for non-canonical statistics cases
  observed_raw.f32        [T*D] upstream raw observed
  observed_norm.f32       [T*D] upstream normalized observed
  mask.f32                [T*D] f32 0/1
  oracle_raw.f32          independent numpy-oracle raw observed
  oracle_norm.f32         independent numpy-oracle normalized observed
  oracle_mask.f32         independent numpy-oracle mask
  fk/<i>/...              from_dict FK intermediates (same layout as the CLI
                          --fk-dump: frame_indices.i32, global_joints_rots.f32,
                          global_joints_positions.f32, root_y_pos.f32,
                          global_root_heading.f32, heading.f32,
                          smooth_root_2d.f32)
  fk/meta.json            FK inventory + EE pos/rot indices
  meta.json               per-case provenance / summary (sha256 of every file)
manifest.json             case list + environment + module hashes + oracle
                          agreement + sha256 inventory
```

The reference implementation is the **vendored upstream package** in
`repo/python/kimodo`; the numpy oracle is only accepted as a second
opinion when it agrees within 2e-5 (measured <= 8e-7 on this matrix), and the
generator fails otherwise.  Reference regeneration is automatic when
`gen_reference.py`, `docs/ref_conditioning.py` or the case matrix
changes.

## Outputs

* `tests/parity/REPORT.md` -- human-readable report (environment, git
  commit + working-tree state, every case's max errors, T5 provenance table,
  error-path table, pipeline table, reproduction commands).
* `tests/parity/out/results.json` -- one machine-readable result document
  with all per-case measurements (local, gitignored).
* `tests/parity/results.json` -- slim host-path-free public results document
  (format `kimodo-parity-results-public-v2`) next to `REPORT.md`; it records
  the tested commit, working-tree state, dirty-file list and the source-tree
  fingerprint.  `check_report.py` verifies that both files agree with each
  other and with the current non-evidence tree.
* `tests/parity/out/commands.log` -- exact build/run command lines.
* `tests/parity/out/reference/`, `out/work/`, `out/pipeline/`
  -- generated reference data and scratch outputs (safe to delete; regenerated).

## Requirements

* `python3` with numpy, scipy, torch 2.2 CPU (vendored stack; editable
  install or `PYTHONPATH=python`).
* `motion_correction` aarch64 extension for the post-processing checks and
  `bvhio` (+ PyGLM/SpatialTransform) for the BVH export checks. They are
  optional dependencies of the bridge itself, but **not** of a passing parity
  run: when one is unavailable the affected checks report SKIPPED and the
  harness fails under the strict skip policy (pass `PARITY_ALLOW_SKIPS=1` only
  for an explicitly partial run).
* cmake + ninja + a C++23 compiler for the CLI (or pass a prebuilt binary).
* No GGUF model weights are needed for sections 1-5. A GGML build of
  `kmd-generate` (the `ggml` submodule must be initialized:
  `git submodule update --init`) is needed for the C++ flag-surface sub-check
  of section 5 and for section 6. Section 6 additionally needs the three
  released motion GGUF files (`kimodo-soma-rp-v1.1-f32.gguf`,
  `kimodo-smplx-rp-v1-f32.gguf`, `kimodo-g1-rp-v1-f32.gguf`); they are
  looked up in `PARITY_MOTION_GGUF`, `PARITY_MOTION_MODEL_DIR`, `models/` and
  the sibling `kimodo-data/models` directory of the checkout, and are never
  committed. Without all three models section 6 reports SKIPPED and the run
  still passes; without the GGML build the flag-surface sub-check is SKIPPED
  and the strict skip policy fails the run (use `PARITY_ALLOW_SKIPS=1` for an
  explicitly partial run on a checkout without GGML).
* `g++` (or the compiler used for the CLI) also compiles the two small C++
  probes against the built `kimodo_constraint` library.
* `git` is used to record the tested revision, working-tree state and the
  source-tree fingerprint in the report.  Evidence may be generated on a clean
  or dirty working tree; the fingerprint binds it to the exact non-evidence tree
  it tested, so any later edit to a source, generator, test, input or
  documentation file makes `check_report.py` fail as stale until the parity
  harness is re-run.  The tested commit may be HEAD or an ancestor followed only
  by commits that touch the two evidence files.
* No sibling checkout of the upstream Python repository is required: the
  upstream sources used for provenance and formula checks are pinned under
  `fixtures/upstream/` with sha256 values in `fixtures/upstream/MANIFEST.json`.

## Counting and evidence chain

`REPORT.md` states three numbers (M-25): **sections** (the seven top-level
groups 1, 2a, 2b, 3, 4, 5, 6), **top-level checks** (30 conditioning cases +
the `crop_move` probe result + T5 verification + one row per T5 CLI case and
per error path + one result per section 4/5/6) and **individual assertions**
(the atomic comparisons inside those results, defined in `compare.py`
`compute_individual_assertions`). `python3 tests/parity/check_report.py`
verifies that `REPORT.md` and `results.json` agree with each other and with the
repository: the tested commit exists and is `HEAD` or an ancestor of `HEAD`
followed only by commits touching `REPORT.md`/`results.json`; the recorded
working-tree state, non-evidence dirty-file list and tracked-diff hash still
match git; the recorded source-tree fingerprint (SHA-256 over the sorted
path/content digest of every tracked or untracked non-ignored file except the
two evidence files, with submodules represented by their checked-out commit)
matches a fresh computation on the current tree; the overall result is PASS
with zero failed and zero skipped checks; and the CLI and reference-manifest
sha256 values agree.  A dirty working tree is valid evidence when its
fingerprint matches; any subsequent non-evidence edit makes the gate fail.

## Adding a case

Add an entry to `gen_reference.build_cases()` (deterministic JSON input +
skeleton + frame count + stats recipe), then re-run
`tests/parity/run_parity.sh`; the generator, the CLI comparison and the
`crop_move` section 1b pick it up automatically. The T5 golden inventory
(`tests/constraint/data/conditioning/manifest.json`) is a separate, fixed set
of 21 cases whose exact name list is asserted by the T5 coverage guard
(M-24: an empty or shortened inventory fails).
