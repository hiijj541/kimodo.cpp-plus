# T9 parity harness: C++ constraint input vs upstream Python

This directory is the **independent parity test suite** for kimodo.cpp-plus. It
proves, with reproducible elementwise evidence, that the C++ constraint
conditioning path and the vendored Python motion pipeline are equivalent to the
upstream NVIDIA Kimodo reference implementation.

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
<= 1e-5, mask bit-identical, CLI-vs-oracle max_abs <= 2e-5.

### 2. T5 committed golden fixtures (`compare.py`, section 2)

The 19 fixtures under `tests/constraint/data/conditioning/` are
**recomputed from scratch** (vendored upstream Python + numpy oracle) -- not by
re-running T5's own test binaries -- and additionally compared against a real
`kmd-constraint-dump` run.  This includes the recorded provenance: T5's
upstream module hashes vs the vendored copies (the only accepted difference is
the documented `stats.py` torch<2.3 shim), `tools/skeleton_data.json`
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
(finite, orthonormal, FK-consistent, constraint error before/after),
`output_to_SOMASkeleton77` (shapes, FK, 4->6 foot contacts), export
round-trips (Kimodo NPZ, SOMA BVH, G1 MuJoCo CSV, AMASS NPZ, G1 real-robot
projection, `convert_motion_files` hub), and the `kimodo_plus` bridge
contract: fake unnormalized `features.f32` + `meta.json` ->
`process_sample` -> postprocess -> SOMA expansion -> `save_outputs` ->
reload, feature-directory loading, negative meta validation, and the
`kimodo-plus-generate --features` feature-replay CLI (runs without GGUF
weights).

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
  normalized input paths are validated too.
* `features.f32` + `meta.json` (unnormalized) are fed through the vendored
  pipeline: `KimodoMotionRep.inverse(is_normalized=False)` ->
  `post_process_motion` -> skeleton-specific exports (Kimodo NPZ always; SOMA
  30->77 + BVH; SMPLX AMASS NPZ; G1 CSV) with reload round-trips, constraint
  error before/after post-processing, the `kimodo_plus` bridge contract
  (`process_sample`/`save_outputs` vs the manual pipeline), determinism of two
  runs, the C++ legacy `--out` decode vs the Python inverse of the features,
  CFG flag resolution vs the upstream `resolve_cfg_kwargs` rules,
  multi-sample/variable-length batches and the feature-pipeline error paths.

Both Phase-2 sections are skipped automatically when the binary/model/GGUF
artifacts are unavailable (e.g. on a clean checkout before models are
downloaded); the rest of the harness still runs.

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
  with all per-case measurements.
* `tests/parity/out/commands.log` -- exact build/run command lines.
* `tests/parity/out/reference/`, `out/work/`, `out/pipeline/`
  -- generated reference data and scratch outputs (safe to delete; regenerated).

## Requirements

* `python3` with numpy, scipy, torch 2.2 CPU (vendored stack; editable
  install or `PYTHONPATH=python`).
* `motion_correction` aarch64 extension for the post-processing checks
  (the section is skipped with a SKIP status when unavailable).
* `bvhio` (+ PyGLM/SpatialTransform) for BVH export checks, skipped when
  unavailable.
* cmake + ninja + a C++23 compiler for the CLI (or pass a prebuilt binary).
* No GGUF model weights are needed for any Phase 1 parity check.

## Adding a case

Add an entry to `gen_reference.build_cases()` (deterministic JSON input +
skeleton + frame count + stats recipe), then re-run
`tests/parity/run_parity.sh`; the generator and the CLI comparison pick it
up automatically.
