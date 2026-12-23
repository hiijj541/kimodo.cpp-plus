# Acceptance report — kimodo.cpp-plus (final integration, T11)

Status: **release validated** on the frozen tree; this document is part of the
release-validation commit on `main` (functional snapshot `006da64`; history kept,
no rewrite). This document is the acceptance artifact for the plus project: it maps
every upstream feature area to its implementation and to reproducible verification
evidence, and records the host-level end-to-end runs. Feature-by-feature status lives
in [FEATURE_PARITY.md](FEATURE_PARITY.md); this file is about *evidence*.

- Baseline: kimodo.cpp commit `75ed52d`, plus the kimodo.cpp-plus work committed as
  functional snapshot `006da64` (T1–T12) and this release-validation commit (final
  numbers, DDIM/schedule golden update, docs).

> **Audit-fix note (2026-12-20).** The multi-agent audit fixes
> (constraint finiteness/overlap/FMA flags, Python safe I/O + asset integrity,
> CFG/mask regression tests, masked graph cache, C API/CLI hardening, evidence
> chain v2) were committed to `main` on 2026-12-20 on top of `74d63db`, together
> with the legal/attribution completion (copyright headers, ggml fork provenance,
> full MIT license texts). Sections §3–§13 below are retained as historical
> measurements for the trees they name. The latest verification is in
> [§14](#14-final-audit-fix-verification-2026-12-20).
- Verified host: aarch64 (ARM64), 8 cores, 11 GB RAM, **no GPU** (CPU-only), Ubuntu 24.04
  userland (glibc 2.39) running on a Linux 5.15 Android kernel — the parity report
  records the kernel version and the userland separately — GCC 13.3, CMake 4.5.1,
  Ninja 1.13.2, Python 3.12.3, numpy 1.26.4, torch 2.2.0 CPU, scipy 1.14.1; GGML pinned
  at `8c63e70982c95ceb862e3a1073a2c1beef75d60a` (v0.20.2).
- All commands below are written with generic path placeholders: `REPO` = this
  checkout, `BUILD` = an out-of-tree Release build dir, `BUILD_DEBUG` = a Debug build
  dir (asserts enabled), `DATA` = local model directory (weights are **not** in the
  repo and are never committed).

## 1. Artifacts used for the acceptance runs

| Artifact | Size | SHA-256 |
|---|---:|---|
| Text encoder (LLM2Vec Llama-3 8B, Q8_0 monolith) `Llama-3-Kimodo-Q8_0.gguf` | 8,142,058,752 B | `b26d0e74b115b33a7f2df5aca04426548365e99217cd590986f8abc4172e4c5c` |
| Tokenizer `tokenizer.gguf` (sibling of the monolith) | 7,295,054 B | `81614aca62a98846c02b72cc2e5378e5bdce8b4d507b88f96eb1faa90dae607e` |
| Motion model SOMA-RP v1.1 f32 | 1,133,166,784 B | `3bf1229f4c1eff1d28f5196a854113da2df9a11a5e21c60694630903bf948ee4` |
| Motion model G1-RP v1 f32 | 1,134,150,368 B | `720c0c5fc33c76d6e7a39bc667af7b57c170d4c78ba509ae4df86e383c8985cb` |
| Motion model SMPLX-RP v1 f32 (internal-R&D terms, local only) | 1,131,199,392 B | `a3c87c7b595024d4e711c23551a43d7eb03d3ae869518a45d33c5b78fac8c743` |
| Upstream reference fixture `smplx-zero-embedding` (51 files) | 11.8 MB | generated from the upstream PyTorch checkpoint (see [PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md) §5) |

GGML is the repository-pinned submodule; the `motion_correction` post-processing
extension (aarch64 sse2neon build) is installed in the Python environment.

## 2. Builds

### 2.1 Release (CPU only)

```sh
cmake -S "$REPO" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DKIMODO_ENABLE_VULKAN=OFF \
  -DKIMODO_ROOT_PARITY_MODEL="$DATA/models/kimodo-smplx-rp-v1-f32.gguf" \
  -DKIMODO_ROOT_PARITY_FIXTURE="$DATA/fixtures/smplx-zero-embedding" \
  -DKIMODO_LLM_TEXT_BUNDLE="$DATA/Llama-3-Kimodo-Q8_0.gguf" \
  -DKIMODO_LLM_TEXT_FIXTURE="$DATA/fixtures/llm2vec-real-prompt" \
  -DKIMODO_MULTIPROMPT_E2E_MODEL="$DATA/models/kimodo-soma-rp-v1.1-f32.gguf"
cmake --build "$BUILD" -j4
```

Result on the frozen tree: configure **OK** (GGML 0.20.2, pinned commit detected,
CPU backend ARM/NEON+FMA), **181/181 targets** built (all library binaries, CLIs
and test executables; `kmd-generate`, `kmd-constraint-dump`, `kmd-inspect`,
`kmd-encode`, sampler tools, `kimodo-*` tests); only the known baseline warnings
(ggml-header `-Wshadow`, two unused Vulkan helpers when Vulkan is off).

### 2.2 Debug (assert-enabled, for the weight-dependent fixture tests)

Same configure with `-DCMAKE_BUILD_TYPE=Debug` (and the same fixture/model paths,
including `-DKIMODO_MULTIPROMPT_E2E_MODEL` so the gated E2E runs).
Result on the audit-fix tree: build exit 0, full ctest with asserts enabled
(see §3.2). Assert-driven baseline tests are now compiled with `-UNDEBUG` in
both configurations (§3.1), so Release checks are no longer compiled out; the
Debug tree additionally re-runs the whole matrix, including the weight-dependent
fixture tests, in an assertion-enabled build.

## 3. C++ test matrix

### 3.1 Release build — full suite (`BUILD`)

```sh
ctest --test-dir "$BUILD" --output-on-failure -E 'llm-text-session' -j2
```

Result: **43/43 pass** on the audit-fix tree `a651fbb` (320.9 s measured while the Debug and
no-GGML validation builds were running concurrently). 44 tests were registered at that
tree; 57 are registered on the current tree (regression tests added by the issue #1
audit). The full matrix with the real reference fixture was re-run on the final
issue #1 audit-fix tree — see §13.1.
`ctest -E 'llm-text-session'` excludes only the host-blocked
`kimodo-llm-text-session-cpu` fixture test. Composition: 16 baseline tests
(sampler/denoiser/quantization/converter, real-weight parity/decode/smoke,
tokenizer, sampler2; 15 run after the exclusion), 7 constraint-module tests and
21 integration tests. All assert-driven baseline targets and the integration
targets are compiled with `-UNDEBUG` so their `assert()`s stay active in
Release; tests that need a missing host fixture return 77 and ctest reports SKIP
instead of a vacuous pass.

New registrations in the audit-fix revision: `kimodo-llm-tokenizer-test`,
`kimodo-sampler2-test` (both were previously built but never registered) and
`kimodo-integration-cli-constraints-observed-conflict-test`.

`ctest -R 'constraint|integration'`: **28/28 pass** on the audit-fix tree `a651fbb`
(7 constraint-module + 21 integration tests, incl. the gated multiprompt E2E and the
audit-fix regressions). On the issue #1 audit-fix tree (2026-12-18): **38 passed,
1 skipped** of 39 registered — the regression tests added by the audit are included
and the skip is the weight-gated `kimodo-integration-multiprompt-e2e` (§13.1).

### 3.2 Debug build — full suite (`BUILD_DEBUG`, asserts enabled, real GGUFs + fixture)

```sh
ctest --test-dir "$BUILD_DEBUG" --output-on-failure -E 'llm-text-session' -j1
```

Result on the pre-fix frozen tree (`006da64`) was **40/40 pass** (asserts
enabled; single-pass sweep 1311.2 s; the gated multiprompt E2E passed separately in
1683.2 s after its assert-build timeout was raised to 3600 s, see §9). The Debug
matrix has **not** been re-run since — neither for the post-audit fix commits nor
for the issue #1 audit fixes; that re-validation is an open item, not a completed
result. The Release numbers in §3.1 are the latest full-suite evidence, the same
`-UNDEBUG`/SKIP-77 policies apply to both configs, and the subsets that were re-run
on the issue #1 audit-fix tree are listed in §13.1. Included: `kimodo-capi-test` (143 s — full C API text→embedding→motion path with
the 8B text bundle + SMPLX motion GGUF), `kimodo-integration-capi-features-test`
(129 s, weight-gated C API batch path), `kimodo-root-parity` (19.5 s),
`kimodo-body-parity` (18.3 s), `kimodo-denoiser-runtime-{root,body,full}`,
`kimodo-ggml-weights-test`, `kimodo-fixture-sampler-parity`, `kimodo-decode-test`,
`kimodo-generate-smoke` (27.2 s), the gated
`kimodo-integration-multiprompt-e2e` (assert builds are ~15× slower than Release —
its ctest timeout is 3600 s for that reason), plus all constraint/integration
tests. The Release run (§3.1) is the primary full-suite evidence; this Debug run
re-validates everything with `assert()` active.

Blocked host limitation: `kimodo-llm-text-session-cpu` (and the
`kimodo-llm-{layer,final-norm,embedding}-parity` tools, which are built but not
registered as ctests without the fixture) need a captured 8B LLM2Vec reference
fixture (`fixtures/llm2vec-real-prompt`, a ≥16 GB-RAM / GPU capture task) that cannot
be produced on this CPU-only 11 GB host. The native text path itself **is** verified:
`kimodo-capi-test` exercises it against the real monolithic text bundle, and the
end-to-end text-prompt runs in §6 do full LLM2Vec encoding + generation.

### 3.3 Python suite (vendored upstream stack + bridge)

```sh
cd "$REPO" && python3 -m pytest python/tests -q
```

Result: **199 passed, 5 skipped in 99.1 s** (204 collected: vendored upstream smoke
tests + bridge tests, including the new audit-fix regressions; the skips are the
documented optional-dependency degradation
case and the opt-in real-binary/real-weights modules when their environment variables
are not set). Re-run on the issue #1 audit-fix tree (2026-12-18, same command with
Python 3.12.3): **253 passed, 5 skipped in 91.3 s** (§13.1). The real-binary module was separately run against the built
`kmd-generate` with the real text bundle (3 passed, 1 skipped). Test map:
[python/README_BRIDGE.md](../python/README_BRIDGE.md) §10.

## 4. Independent parity harness (C++ vs upstream Python)

```sh
PARITY_REQUIRE_MODELS=1 tests/parity/run_parity.sh   # exit 0
python3 tests/parity/check_report.py                 # exit 0
```

The evidence is [tests/parity/REPORT.md](../tests/parity/REPORT.md) with the
machine-readable [tests/parity/results.json](../tests/parity/results.json) (slim,
host-path-free, public format v2).  **Evidence-chain v2 (P0-2):** the report
records the tested commit, the working-tree state and a SHA-256 **source-tree
fingerprint** over every tracked/untracked non-ignored file except the two
evidence files (submodules represented by their checked-out commit); results v2
records the same fingerprint, file count, exclusion list and the filtered
dirty-file list.  Evidence is therefore valid either on a clean checkout or on
a working tree with uncommitted changes, but any subsequent edit to a source,
test, generator, input or documentation file changes the fingerprint and makes
`check_report.py` fail as stale until the parity harness is re-run.  The current
report was regenerated on the committed audit-fix + legal-files tree (an
evidence-only follow-up commit); the earlier committed clean-tree evidence
(`1a8ea6d`) is superseded.
`check_report.py` verifies: tested commit exists and is `HEAD` or an ancestor of
`HEAD` followed only by commits touching the two evidence files; explicit commit,
branch, describe and working-tree state agree between report and results and
match the current non-evidence tree; dirty-file list and tracked-diff hash match
git; the source-tree fingerprint matches a fresh computation; Overall is PASS
with zero failed and zero skipped checks; the reported counts agree; and the
tested-CLI and reference-manifest sha256 values are identical in both files.

Result on the issue #1 audit-fix tree (2026-12-18; aarch64 CPU host, Python 3.12.3,
numpy 1.26.4, torch 2.2.0, scipy 1.14.1): **PASS — 86 top-level checks, 0 failed,
0 skipped, 1410 individual assertions in 7 sections** (about 4 minutes wall clock).
The current committed-tree re-run is recorded in §14.  Counting definitions: a *section* is one of the seven top-level groups below, a
*top-level check* is one aggregated result, and an *individual assertion* is one
atomic comparison inside a result.

| Section | Top-level checks | Rows / sub-checks | Key numbers |
|---|---:|---:|---|
| 1. Constraint-conditioning parity (C++ CLI vs vendored upstream + independent numpy oracle) | 30 | 11 assertions per case | observed raw ≤ 4.77e-07, normalized ≤ 8.64e-07, **mask bit-identical** in 30/30, FK ≤ 4.77e-07 (tolerance 1e-5) |
| 1b. `crop_move` parity (C++ library probe vs upstream Python) | 1 | 120 cropped segments + 4 cross-skeleton rejections | selected frame count equal, observed raw ≤ 4.77e-07, normalized ≤ 8.64e-07, mask bit-identical in all segments; 17 segments hit the documented zero-frame divergence |
| 2a. T5 committed goldens recomputed independently | 1 | 21 cases | max_abs 0.0 in 21/21 (bit-identical) |
| 2b. T5 fixtures evaluated with the real CLI | 21 | 4 assertions per case | observed ≤ 9.54e-07 vs the committed files, mask identical, FK ≤ 5.66e-07 |
| 3. CLI error/edge paths vs upstream semantics | 30 | 30 rows | exact upstream error messages, all documented divergences asserted |
| 4. Python pipeline (inverse → postprocess → SOMA 30→77 → exports → bridge contract) | 1 | 83 sub-checks | export reload round-trips at 0.0; bridge contract on fake and real feature files |
| 5. Phase-2 static parity (schedule/DDIM/CFG/argparse) | 1 | 31 sub-checks | cosine schedule **bit-identical** to torch on all five released step counts (`alpha_cumprod`/`alpha_cumprod_prev` max_abs 0.0); DDIM ≤ 1.49e-08; CFG batch construction exactly 0; upstream source fixtures verified by sha256 |
| 6. Phase-2 feature pipeline with **real GGUFs** (SOMA+SMPLX+G1) | 1 | 85 sub-checks | `--condition-out` bit-identical to `kmd-constraint-dump`; normalization statistics cross-checked by an independent GGUF parser (0 mismatches); features→inverse→postprocess→exports deterministic |

Sections 1–5 need no model weights and regenerate their reference data deterministically
(`gen_reference.py` + `docs/ref_conditioning.py` oracle); the upstream sources they
compare against are pinned under `tests/parity/fixtures/upstream/`. Section 6 needs the
three released motion GGUF files and a GGML build of `kmd-generate`: without all three
models it reports SKIPPED (`skip_kind=no_motion_models`) and the harness still exits 0,
unless `PARITY_REQUIRE_MODELS=1` turns the missing models into a failure. Any other
skip (verifier, bridge import, optional dependency) fails the run. The harness compares
the listed surfaces only; it does not compare complete sampler outputs with the upstream
PyTorch denoiser (scope: [tests/parity/README.md](../tests/parity/README.md)).

## 5. Constraint-conditioning bit-identity (C++ sampler vs parity CLI)

The sampler writes the exact normalized condition tensors it consumes via
`--condition-out`. For the same inputs/stats they are byte-identical to
`kmd-constraint-dump`:

| Case | skeleton | observed.f32 sha256 | mask.f32 sha256 |
|---|---|---|---|
| SOMA-RP, demo `04_ee_constraint` (151 frames, 4 EE constraints) | somaskel30 | `7ae42a817aaa0bc2bcd2199b229f4e6987ae566b72e75907717a65930ff622e0` | `bfd26165f8c9ff62192b94fd9e9b8c4a3e05c9c3d46b26474897eaa3087930ca` |
| SMPLX, root2d waypoints (60 frames) | smplx22 | `2d095fd4e75db5322ba777272e790ae2ac6bad9a93a59b6087fe490382ba1f82` | `795211961a044c520dae3247e3e1a52d9152a65eb0ee5b18b0a81d891cb91739` |
| G1, root2d waypoints (60 frames) | g1skel34 | `d06aa598d3a0e8324812ed81e6c9f88e5f0395fe15d5aae91073ac3d2cba4f7d` | `52dfe7d0211f388395e73b7ec09e31035cf5532424f6aaecc96877e4fa37c620` |

## 6. Real-model end-to-end runs (CPU, real GGUFs)

All runs use `kmd-generate` (Release build) with a real motion GGUF and (except the
embedding-only cases) the real 8B text encoder. Python stages use the vendored upstream
stack through `kimodo-plus-generate` / `kimodo_plus.motion`; post-processing uses the
real `motion_correction` extension. Diffusion steps were kept at 2 for runtime reasons
(host throughput), which is why the pre-postprocess constraint error is large; the
upstream post-processing stage is what enforces the constraints exactly.

| # | Model | Prompt/conditioning | Constraints | Output chain | Result |
|---|---|---|---|---|---|
| E1 | SOMA-RP v1.1 (30 j, D=369) | precomputed 4096-float embedding | upstream demo `04_ee_constraint` (L/R hand+foot, 151 frames) | features → inverse → postprocess → SOMA 30→77 → Kimodo NPZ + SOMA BVH + demo example dir | ✅ see §6.1 |
| E2 | SOMA-RP v1.1 | **real text prompt** (Llama-3-Kimodo Q8_0 monolith) | upstream demo `04_ee_constraint` (151 frames) | features → inverse → postprocess → 30→77 → Kimodo NPZ + BVH | ✅ see §6.2 |
| E3 | SMPLX-RP v1 (22 j, D=273) | precomputed embedding | root2d waypoints (60 frames) | features → inverse → postprocess → Kimodo NPZ + **AMASS NPZ** | ✅ see §6.3 |
| E4 | G1-RP v1 (34 j, D=417) | precomputed embedding | root2d waypoints (60 frames) | features → inverse → (no postprocess: upstream rule) → Kimodo NPZ + **G1 MuJoCo CSV** | ✅ see §6.4 |
| E5 | SOMA-RP v1.1 | real text prompts (2 segments) | root2d waypoints over the stitched 60 frames | features → inverse → postprocess (whole sequence) → SOMA 30→77 → Kimodo NPZ + BVH | ✅ see §6.5 |

Independent corroboration (Python bridge text-path E2E, separate run, same host):
SOMA (12 frames) / SMPLX / G1 text prompts produced NPZ + (BVH | AMASS | CSV) +
AMASS/G1 reloads in 46.16 / 63.96 / 102.28 s, all finite (G1 prints
`Post-processing: disabled` per the upstream rule); a fresh post-resume SOMA run
(6 frames, real Llama encoder) reproduced NPZ (6,77,3) + foot contacts (6,6) in
46.31 s; `--num_samples 2` with per-sample frames 8/10 produced C++ features_00
11,808 B / features_01 14,760 B with per-sample meta frames 8/10 and Python motions
(8,77,3) / (10,77,3) in 125.45 s; a 2-prompt multi-prompt run (`--duration 0.4 0.4`,
transition 3) produced C++ meta `multi_prompt=true`, `segment_frames=[12,12]`,
frames=24 and a finite (24,77,3) output in 81.81 s. The bridge suite's final full
run is **192 passed / 5 skipped in 220 s** (`python -m pytest python/tests -q`);
the real-binary module adds real text-encoder runs when its environment is set.
Full log: [python/README_BRIDGE.md](../python/README_BRIDGE.md) §11.

### 6.1 E1 — SOMA embedding → EE constraints → 77-joint exports

Commands (abridged; see §8 for the full reproduction script):

```sh
"$BUILD/kmd-generate" "$DATA/models/kimodo-soma-rp-v1.1-f32.gguf" - \
  --embedding embedding.f32 --frames 151 --steps 2 --seed 42 \
  --constraints "$REPO/assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json" \
  --features-out out/features --condition-out out/condition --stats-out out/stats.json --out out/decoded
python -m kimodo_plus.generate "A person picks up an object ..." \
  --features out/features --constraints .../04_ee_constraint/constraints.json \
  --output out/replay --bvh --save_example_dir
```

Measured (all finite, no NaN/Inf):

| Metric | Value |
|---|---|
| `features.f32` | 222,876 B = 151 × 369 × 4 (unnormalized, `is_normalized=false`) |
| meta.json | `format=kimodo-motion-features-v1`, skeleton `somaskel30`, joints 30, D 369, fps 30, seed 42, separated CFG 2.0/2.0 |
| inverse → 30-joint motion | local/global rot mats (151,30,3,3), posed joints (151,30,3), contacts (151,4), all finite |
| local rotation orthonormality | max abs deviation from identity 5.96e-07 |
| EE constraint error, **before** postprocess | mean 136.2 mm (feet 85.8/90.6 mm, hands 194.3/173.9 mm) |
| EE constraint error, **after** postprocess | mean **1.97 mm** (feet 2.50/5.05 mm, hands 0.057/0.283 mm) |
| SOMA 30→77 expansion | local/global rot mats (151,77,3,3), posed joints (151,77,3), foot contacts 4→6 (151,6), 30 shared joints FK-consistent (≤6.0e-02 m — 77 presentation skeleton rest-pose difference; the exported motion is the upstream 77-joint form) |
| Kimodo NPZ | 8 canonical upstream keys; reload equals in-memory pipeline output exactly (max 0.0) |
| SOMA BVH export | 347,608 B, 151 frames, 77 joints + Root; parse-back posed joints ≤ 8.89e-06 m, root ≤ 1.19e-07 m, fps 30 |
| demo example dir | `motion.npz` + `constraints.json` + `meta.json` written |

### 6.2 E2 — SOMA real text prompt → EE constraints → exports

```sh
KIMODO_TEXT_LAYER_CHUNK=4 KIMODO_TEXT_RESIDENT_LIMIT_MIB=1024 \
"$BUILD/kmd-generate" "$DATA/models/kimodo-soma-rp-v1.1-f32.gguf" "$DATA/Llama-3-Kimodo-Q8_0.gguf" \
  --text "A person picks up an object in front of them with two hands and places it to the left side" \
  --frames 151 --steps 2 --seed 42 --constraints .../04_ee_constraint/constraints.json \
  --features-out out/features --condition-out out/condition --stats-out out/stats.json --out out/decoded
```

`KIMODO_TEXT_LAYER_CHUNK=4` bounds peak RAM: the 8B monolith is streamed through the
GGML graphs in 4-layer chunks (default 8). Result: **exit 0 in 39 s** including the full
LLM2Vec encode and the 151-frame / 2-step sampling (T8-hardened clean build).

| Metric | Value |
|---|---|
| `features.f32` / meta | 222,876 B = 151 × 369 × 4; `prompt` field is the exact text prompt; seed 42; separated CFG 2.0/2.0; unnormalized |
| condition tensors | bit-identical to `kmd-constraint-dump` (same sha256s as §5); the text conditioning does not change the constraint path |
| inverse → 30-joint motion | all finite; rotation orthonormality 5.96e-07 |
| EE constraint error, before postprocess | mean 226.0 mm |
| EE constraint error, after postprocess | mean **5.41 mm** (feet 5.52/15.98 mm, hands 0.121/0.0017 mm) |
| SOMA 30→77 expansion | posed joints (151,77,3), foot contacts (151,6), all finite |
| Kimodo NPZ + SOMA BVH | NPZ reload = pipeline exactly (0.0); BVH 151 frames, parse-back posed ≤ 3.12e-06 m, root ≤ 1.19e-07 m; demo example dir written |

### 6.3 E3 — SMPLX embedding → root2d → AMASS export

| Metric | Value |
|---|---|
| `features.f32` | 65,520 B = 60 × 273 × 4 |
| meta.json | skeleton `smplx22`, joints 22, D 273, unnormalized |
| inverse | (60,22,...) all finite; rotation orthonormality 4.77e-07 |
| root2d waypoint error (root positions xz vs targets), before postprocess | mean 284.4 mm, max 513.0 mm |
| root2d waypoint error, after postprocess | mean **36.5 mm**, max 40.0 mm |
| Kimodo NPZ | (60,22,3) posed joints; reload equals pipeline exactly (0.0) |
| AMASS NPZ | `trans` (60,3), `root_orient` (60,3), `pose_body` (60,63), `pose_hand` (60,90), `betas` (16,) — upstream AMASS payload |
| AMASS → Kimodo reload | root max 5.96e-08, posed-joints max 1.64e-06 |

### 6.4 E4 — G1 embedding → root2d → G1 MuJoCo CSV

| Metric | Value |
|---|---|
| `features.f32` | 100,080 B = 60 × 417 × 4 |
| meta.json | skeleton `g1skel34`, joints 34, D 417, unnormalized |
| inverse | (60,34,...) all finite; rotation orthonormality 5.96e-07 |
| post-processing | **disabled** (upstream `generate.py` rule: never postprocess G1) |
| root2d tracking from conditioning only | mean 738.9 mm (2 DDIM steps; no correction stage by design) |
| Kimodo NPZ | (60,34,3) posed joints; reload equals pipeline exactly (0.0) |
| G1 MuJoCo CSV | (60,36) qpos, finite; CSV→qpos round trip: root exact 0.0, all 36 columns max 5.4e-04 |

### 6.5 E5 — multi-prompt (segment) generation, real text prompts + user constraints

T8b adds upstream `Kimodo._multiprompt` semantics to the C++ flag mode: one prompt per
segment, per-segment frame counts, C++-side transition blending with upstream
`alpha = torch.linspace(1, 0, nb)`, and per-segment constraint cropping (`crop_move`) of
the full-sequence constraint document. The stitched feature block is exactly
`sum(segment_frames)` frames (transition frames are blended into the overlap, never
appended).

Commands (real text prompts; the embedding variant is identical with
`--embedding FILE --multi-prompt`):

```sh
KIMODO_TEXT_LAYER_CHUNK=4 "$BUILD/kmd-generate" \
  "$DATA/models/kimodo-soma-rp-v1.1-f32.gguf" "$DATA/Llama-3-Kimodo-Q8_0.gguf" \
  --text "A person walks forward." --text "A person jumps over an obstacle." \
  --num-frames 30,30 --num-transition-frames 5 --steps 2 --seed 7 \
  --constraints constraints-root2d-60.json --features-out out/features --out out/decoded
python -m kimodo_plus.generate "A person walks forward. A person jumps over an obstacle." \
  --features out/features --constraints constraints-root2d-60.json \
  --output out/replay --bvh --save_example_dir
```

Measured:

| Metric | Text multi-prompt | Embedding multi-prompt |
|---|---|---|
| `features.f32` | 88,560 B = 60 × 369 × 4, all finite; sha256 `876c532dca1cc491d169ab4d8d8b2c80b94db53836c541c61d8ad93fd4b2bbcc` | 88,560 B, all finite; constrained sha256 `a4e4b043fb8fc1039db333ff3566ba192277acc3026b83f41652c00d65366300` (unconstrained control run differs — see influence row) |
| meta.json | `multi_prompt=true`, `prompts=["A person walks forward.","A person jumps over an obstacle."]`, `segment_frames=[30,30]`, `num_transition_frames=5`, `frames=60` | `multi_prompt=true`, `prompts=[]`, `segment_frames=[30,30]`, `num_transition_frames=5` |
| legacy `--out` decode | root_positions (60,3) 720 B, local_rotations_xyzw (60,30,4) 28,800 B, finite | same |
| seam continuity (root step frame 29→30 vs median step) | 0.0925 m vs median 0.0867 m | 0.0107 m vs median 0.0389 m |
| constraint influence (max abs feature diff vs unconstrained run) | — | 4.62 (conditioning active) |
| root2d waypoint error at constraint frames [0,20,40,59] (decoded root xz vs targets; constrained run) | 1.457 m mean / 3.338 m max | 0.282 m mean / 0.441 m max |
| same, unconstrained control run (no `--constraints`) | — | 0.778 m mean / 1.502 m max |
| `nb=1` regression run | — | 88,560 B finite, seam step 0.118 m (upstream `alpha=[1]` keeps previous frames; no 0.5/0.5 blend artifact) |
| 1-segment multi vs single-prompt | — | **byte-identical** `features.f32`, sha256 `a797c5d1a608ee801b92b8636715becb860c5c53e4433edcc7aeb45e1d4cbaf5` (single `--frames 60` vs `--multi-prompt --num-frames 60`, same seed/constraints) |
| 2-segment constrained run (reference hash) | — | 88,560 B; sha256 `a4e4b043fb8fc1039db333ff3566ba192277acc3026b83f41652c00d65366300` (same conditions, 2×30 frames nb=5) |
| Python replay | posed joints (60,77,3) finite, Kimodo NPZ (392,210 B) + SOMA BVH (147,895 B) + demo example dir | — |

## 7. API / determinism / batching checks

| Check | Command | Result |
|---|---|---|
| Single-prompt batch=1 bit-identity (release golden) | `kmd-generate SMPLX - --embedding tests/integration/data/multiprompt_embedding.f32 --frames 16 --steps 2 --seed 7 --features-out ...` twice | `features.f32` sha256 = `4acdbf8b17d7bc53109f6848eb09122d1117e6026a41311fa790a80d2777458e` in both runs, byte-identical to the checked-in golden `tests/integration/data/single_prompt_regression.f32`; identical `meta.json`. Supersedes the pre-hardening hash `b5b0a0d9…` after the T8 DDIM/schedule formulas were aligned with upstream PyTorch CPU arithmetic (golden regenerated by the T8 hardening; gated E2E Run E reports max_abs = 0). |
| Deterministic noise injection | `--noise-file` (1×16×273 f32) with seed 7 and seed 123 | identical `features.f32` sha256 `92b41e6e842239f161c07787a883a4e4b53769791dcd35acf959da15c7b8716a` for both seeds (seed is ignored when noise is supplied, as documented) |
| num_samples > 1 real run | `--num-samples 2 --frames 24 --steps 2` | `features_00.f32`/`features_01.f32` each 26,208 B, finite, different samples; per-sample `meta_XX.json` |
| Variable-length batch | `--num-frames 8,16 --num-samples 2` | sample files 8,736 B (8 frames) and 17,472 B (16 frames); per-sample meta frames 8/16 |
| C API weight path | `kimodo-capi-test MOTION.gguf TEXT.gguf` (Debug build) | PASS in 143 s: load model + text encoder, `kimodo_generate_embedding` (2 frames) and `kimodo_generate` (text prompt) both produce finite motion; the weight-gated `kimodo-integration-capi-features-test` additionally covers the batched-embedding/batch-accessor contract (129 s Debug / 13.3 s Release) |
| C++/C API ABI | `kimodo-capi-test` ABI assert + `kimodo-integration-capi-features-test` | ABI v1 unchanged; additive plus structs verified |

## 8. How to reproduce

```sh
REPO=$(pwd); BUILD=/path/to/kimodo-build; BUILD_DEBUG=/path/to/kimodo-build-debug; DATA=/path/to/kimodo-data; OUT=/path/to/out
# 1. Release + Debug builds as in §2 (point the KIMODO_* cache vars at local GGUFs/fixtures)
# 2. model-free tests
ctest --test-dir "$BUILD" -R 'constraint|integration|diffusion|converter|quantization' --output-on-failure
# full Release suite (real GGUFs/fixtures; only the host-blocked llm-text-session
# fixture test is excluded):
ctest --test-dir "$BUILD" --output-on-failure -E 'llm-text-session' -j2
# 3. Python vendored stack + bridge (vendor tests + bridge CLI tests)
python -m pytest python/tests -q
# 4. independent parity harness (sections 1-5 need no weights; section 6 needs the
#    three motion GGUFs and is SKIPPED without them unless PARITY_REQUIRE_MODELS=1)
tests/parity/run_parity.sh
python3 tests/parity/check_report.py
# 5. real end-to-end (needs the local GGUFs/fixtures; see §1)
#    -- C++ sampler -> raw features
"$BUILD/kmd-generate" "$DATA/models/kimodo-soma-rp-v1.1-f32.gguf" "$DATA/Llama-3-Kimodo-Q8_0.gguf" \
  --text "A person picks up an object ..." --frames 151 --steps 2 --seed 42 \
  --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
  --features-out "$OUT/features" --condition-out "$OUT/condition" --stats-out "$OUT/stats.json"
#    -- Python pipeline (inverse -> postprocess -> 30->77 -> exports)
python -m kimodo_plus.generate "A person picks up an object ..." --features "$OUT/features" \
  --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
  --output "$OUT/replay" --bvh --save_example_dir
# 6. deterministic single-prompt hash (regression guard)
"$BUILD/kmd-generate" "$DATA/models/kimodo-smplx-rp-v1-f32.gguf" - --embedding emb.f32 \
  --frames 16 --steps 2 --seed 7 --features-out "$OUT/one" && sha256sum "$OUT/one/features.f32"
```

The exact numeric verification scripts used for E1/E3/E4 are small Python programs that
call only the vendored upstream stack (`kimodo_plus.motion`, `kimodo_plus.backend`,
`kimodo.exports`); they are reproducible from the commands above. They are intentionally
not checked in because they embed local model paths; the equivalent assertions are
covered by the model-free tests and the parity harness.

## 9. Residuals and honest limitations

| Item | Status / reason |
|---|---|
| `kimodo-llm-text-session-cpu`, `kimodo-llm-{layer,final-norm,embedding}-parity` | **Blocked by host**: need a captured 8B LLM2Vec forward reference fixture (≥16 GB RAM / GPU capture). The native text path is exercised end-to-end instead (capi test + E2 run); tokenizer test with the real bundle is available. |
| Per-segment post-processing inside multi-prompt generation | C++ cannot run `MotionCorrection` (Python extension); flag-mode multi-prompt = upstream `post_processing=False` semantics. The Python orchestration path remains the documented option for per-segment postprocess. |
| Exact upstream text-mask toggle (`use_text_mask`) | Not exercised by the released GGUF configurations; baseline behaviour (padded token count from GGUF metadata) is retained and documented. |
| SMPLX checkpoint redistribution | NVIDIA internal-R&D licence: used locally for verification only; never committed. |
| G1 post-processing | Upstream disables post-processing for G1 (`generate.py` rule); the plus pipeline mirrors that. Constraint enforcement on G1 therefore relies on conditioning only. |
| Diffusion steps in acceptance runs | 2 steps (CPU-only host, runtime); the post-processing stage is the constraint-enforcement mechanism verified here. Full-quality runs use the default 100 steps. |
| Debug assert-build runtime of the gated multiprompt E2E | The assert-enabled Debug build is ~15× slower than Release, so the test's per-test ctest timeout was raised from 900 s to 3600 s for assert builds (`tests/integration/CMakeLists.txt`). In the final Debug sweep the test hit the old 900 s timeout while making correct progress (all earlier runs passed, including `max_abs = 0` bit-identical regression); it passed on re-run with the raised timeout in 1683.2 s. Release completes the same test in 100.9 s. |
| **Not verified on this host** (reviewer “could not verify” list) | Vulkan/GPU backend path; x86_64 `MotionCorrection` build (source textually untouched, only aarch64 compiled here); thread-safety/concurrency stress of concurrent generation on one model (mutexes present, not stress-tested); upstream checkpoint config values (`use_text_mask`/`num_text_tokens`) not in the repo — the text-mask conclusion relies on the documented released-config assumption; install/export rules were added later in L-109 (public headers, kimodo libraries, CLI tools and CMake package export verified by staging `DESTDIR=... cmake --install`), so this reviewer's pre-L-109 assessment of missing install rules no longer applies. |
| Model files, fixtures, build dirs | Never committed; downloaded/generated locally. |

## 10. Provenance of the evidence in this file

- C++ ctest results: §3 (transcripts captured from `ctest --output-on-failure`).
- Parity: §4 (generated by `tests/parity/run_parity.sh`, report committed).
- Condition sha256s: §5 (computed from `--condition-out` vs `kmd-constraint-dump`).
- E2E numbers: §6, §7 (measured on the verified host; commands reproduced in §8).
- Model/artifact hashes: §1 (independent `sha256sum` verification).
- Release validation: clean Release/Debug configure+build (181/181 targets), full test
  matrices, parity harness, Python suite, no-GGML build and re-measured E1–E5 runs were
  executed on the frozen tree (snapshot `006da64` + this docs revision).
- Issue #1 audit follow-up: §4 and §13.1 (parity report and public results committed and
  chain-verified; the other numbers of §13.1 are transcripts of the listed commands,
  not committed artifacts).

## 11. Independent code review (pre-release, cxx-core-1)

A second agent did an independent read-through of the whole plus diff plus model-free
probes before release. **CRITICAL findings: none.** The positive findings and the
explicitly unverified items are recorded here so the acceptance claim is honest.

### 11.1 Verified by review (independent of the test suite)

1. **Constraint module semantics** match upstream on everything testable without
   weights: gather/dedup last-wins + ascending unique order, the 3-component
   `smooth_root_2d` quirk, the `For constraining global positions...` error text,
   30↔77 cross-session paths, EE expansion, whole-buffer normalization, empty
   constraints = `normalize(0)` with all-false mask, `crop_move` rebuild semantics;
   the spec §9.5 intentional divergence (negative frame indices rejected) confirmed.
2. **JSON robustness** beyond the two fixed findings: missing/wrong-type/null/ragged
   fields, non-array documents, huge integer frames, int/float mixes produce clean
   `std::expected` errors; NaN/Infinity literals are rejected by nlohmann (stricter
   than Python `json.load`; acceptable); `1e39` finite double → inf features, same as
   the upstream f32 cast.
3. **Diffusion/CFG**: CFG branch tables match upstream `cfg.py` exactly
   (nocfg/regular/separated order, masks, text zeroing, same `x_pad_mask`), reduce
   formulas match; the DDIM timestep mapping is correct (upstream `t_map ==`
   `use_timesteps[t]` looks like a bug but is not); cosine schedule round-half-to-even
   validated.
4. **Denoiser**: attention padding-bias layout matches `backbone.py` (keys-only masking,
   always-valid prefix), cached-graph lifetimes/free coherent, text layout matches the
   released LLM2VecEncoder path, two-stage body input `4 + 2·D-5` matches, timestep and
   positional embeddings match.
5. **GGUF**: additive F32/BOOL scalar readers are length-checked, old callers
   unaffected; tensor directory/offset/size overflow checks OK; metadata string/count
   bounds OK.
6. **API/ABI**: all additions additive, ABI v1 layouts unchanged (static-asserted), new
   structs size-tagged, ownership documented, C ABI exception firewalls present.
7. **CMake**: unconditional constraint subdir and the no-GGML full build/test path
   verified (no-ggml ctest: 18/18 PASS).
8. **Python vendoring**: byte-identical apart from the documented `assets.py` /
   `stats.py` shim / `__init__` / `optional_deps` changes, plus the MotionCorrection
   corruption repairs, the aarch64 shim and the scoped multi-constraint
   post-processing merge fix in `kimodo/postprocess.py` (PARITY_VENDOR_LOG §3.10);
   the x86 path is untouched; the minimal-change policy holds.
9. **Baseline refactor evidence**: no-GGML configure+build OK (clean build, exit 0); `ctest` **18/18 PASS in 8.4 s** on the release tree (the shared `include/kimodo/cfg_type.h` alias works without the ggml submodule / public-include path).

### 11.2 Could not be verified by the reviewer (covered elsewhere or residual)

| Item | Coverage / status |
|---|---|
| Weight-dependent numeric parity of masked-attention bias, cached-graph reuse and two-stage CFG outputs with real weights | Reviewer had no model access; covered by the T11 E2E runs in §6–§7 and the Debug weight-dependent ctests (§3.2). |
| Vulkan/GPU backend path | Not built on this host (no GPU/Vulkan SDK); CPU-only acceptance. |
| x86_64 `MotionCorrection` build | Source textually untouched; only the aarch64 build was compiled here (upstream x86 path is the unchanged baseline). |
| Python vendored stack end-to-end execution | Reviewer did a static diff only; covered by `python -m pytest python/tests -q` and the E2E runs above. |
| Thread-safety/concurrency stress of generation on one model | Mutexes present, not stress-tested. |
| T8b files (`src/model.cpp`, `src/generate.cpp`, `src/sequence.cpp`) | Excluded from the original review because T8b landed concurrently; covered by the T8b tests, the gated multiprompt E2E and §6.5. The later T8 hardening (§12) is validated by the full Release/Debug ctests and the parity harness. |
| Real upstream checkpoint config values (`use_text_mask`, `num_text_tokens`) | Not in the repo; the text-mask conclusion relies on the documented released-config assumption. |
| `install()`/`export()` rules | Install/export rules were added in L-109: public headers, `libkimodo` libraries, CLI tools and a CMake package export under `lib/cmake/kimodo`; verified with `DESTDIR=... cmake --install` (third-party trees and test binaries are not installed). |

Review nits reported: the `src/constraint` target uses `-Wall -Wextra -Wpedantic` while
the project target also uses `-Wconversion -Wshadow` (consistency only, non-blocking);
the review MAJOR items (JSON numeric-overflow exception escape, nested-array stack depth
guard, C-API batched-embedding contract wording) were fixed before the final build; the
documented K15 batched-wrapper scope is shared-batch only (this document and
FEATURE_PARITY.md state that explicitly).

## 12. Post-review hardenings (T8 fixes) and the DDIM/schedule golden

The independent review in §11 identified several hardening items; they were all implemented
on the frozen release tree before the final build:

- **M2 (C API batching)**: one 4096-float embedding can now drive `num_samples > 1` — the C
  API replicates the shared embedding per sample (per-sample embeddings would need a new
  struct field; documented contract) and `num_frames` vectors set the effective batch.
- **m2 (validation order)**: `kimodo_generate_constraints` validates `options->size` before
  touching `constraints_json` (wrong-size structs always report `invalid kimodo_feature_options`).
- **m4 (GGML context leak)**: the denoiser's GGML metadata context is owned by RAII; a throw
  from graph construction no longer leaks the (up to 256 MB) metadata context.
- **m5+m6 (DDIM / schedule numerics)**: DDIM uses the upstream `rsqrt(alpha)` /
  `rsqrt(alpha/(1-alpha))` reciprocal forms, and the cosine schedule reproduces PyTorch CPU
  arithmetic exactly (the batched `cumprod` keeps a double accumulator and stores f32 each
  step; the selected-timestep `calc_diffusion_vars` reconstruction and the 1e-9 clamp are
  applied). All five released schedules now match torch `alpha_cumprod`/`alpha_cumprod_prev`
  **bit-for-bit** (alpha max_abs 0.0; previously 2.98e-07–4.77e-07, see §4).
- **m8 (pad-mask validation)**: `build_attention_padding_bias` returns `std::expected` and
  rejects zero batch/frames and size-mismatched masks; `pad_mask_all_valid` rejects
  degenerate shapes.
- **m9 (frame accessor)**: `kimodo_motion_features_frames` returns the first sample's valid
  frame count (documented in the header alongside `max_frames`/`sample_frames`).
- **m10 (dedupe)**: C-API feature-option translation is one shared helper for the embedding,
  text and constraint entry points (removes the divergence that caused M2).
- **n2 (enum unification)**: one shared `include/kimodo/cfg_type.h` enum used by the public
  API and `kimodo::detail`; the C ABI enum values are static-asserted against it.

**Numeric consequence and golden policy.** Because m5/m6 align the sampler with upstream, the
deterministic single-prompt regression output moved by ≤ 9.4e-07 (mean 9.1e-08). The checked-in
golden `tests/integration/data/single_prompt_regression.f32` was regenerated from the new
binary and the output is now byte-identical to it:
`sha256 4acdbf8b17d7bc53109f6848eb09122d1117e6026a41311fa790a80d2777458e` (supersedes the
pre-hardening `b5b0a0d9…`); the gated multiprompt E2E Run E prints `max_abs = 0` against the
new fixture, and parity phase-2 static checks now show bit-identical schedules (§4). No other
acceptance number moved beyond ulp/noise level; all §6–§7 runs were re-measured on this tree.

## 13. Post-audit hardening (this revision)

A third-party audit of the functional snapshot (`006da64`) reported 20 findings. Every
confirmed defect was fixed on top of the release-validation commit, with a regression test
for each item; the parity-report attribution and the PLAN/ACCEPTANCE status wording had
already been fixed by the `09be4a7` release commit before this pass. The main behavioural
changes are:

- `--dry-run` no longer removes the caller's `--features` fixture directory; only
  directories created by the bridge are cleaned up.
- The public constraint API validates raw and derived array extents and the resolved
  skeleton; `crop_move` rejects cross-skeleton reuse, so hand-built or truncated
  `constraint_set` values return `std::expected` errors instead of reading out of bounds.
- Frames/batch are bounded (10000 frames, 256 samples) with overflow-checked sizes; oversized
  CLI requests are structured errors, not `bad_alloc`.
- `-UNDEBUG` on all assert-driven test targets; missing fixtures return ctest SKIP 77.
- The Python bridge never deletes user data, forwards multi-prompt `--num_samples`, resolves
  G1/SMPL-X from `--model-path` alone, and emits one comma-separated `--cfg-weight` token.
- The C API honours per-sample `first_heading` with or without observed/mask and on the
  constraints path; `has_first_heading_angle` is now read (a non-finite value is always
  rejected, a finite value is replaced by 0 when the switch is off).
- The attention padding bias is kept as a per-key `[batch, seq]` host buffer and broadcast
  inside the GGML graph, removing the `batch*seq^2` host allocation/upload per DDIM step.
- Kimodo NPZ exports the upstream 8-key dict (including `posed_joints_norootpos`).
- Parity skips no longer exit 0: skipped sections/checks fail the harness unless
  `--allow-skips` / `PARITY_ALLOW_SKIPS=1` is given explicitly.
- Packaging: distribution renamed to `kimodo-plus` (the package namespace stays `kimodo`);
  wheels bundle the upstream assets via a `build_py` hook; missing-asset errors are
  actionable. The vendoring manifest is regenerated (88 entries) with a `--check` tool.
- Compliance: `ATTRIBUTIONS.md` and `assets/skeletons/g1skel34/ATTRIBUTIONS.md` retain the
  upstream LLM2Vec/Unitree notices; NOTICE/README now point at them.
- Docs re-aligned with the implementation (3-component smooth-root warning, dump meta stats
  keys, raw neutral-joint tables, multi-prompt support, as-built batched-API scope, SMOKE_TEST
  re-run, NPZ key count).

Verification of the audit-fix tree `a651fbb` (before the issue #1 audit): Release
ctest **43/43**, parity harness **83/83 with zero skips**, Python **199 passed / 5
skipped**, no-GGML build **18/18** (the model-dependent `kimodo-capi-test` reports
SKIP 77 there). These numbers belong to that tree; they are not measurements of the
later issue #1 audit-fix commits, and no committed artifact backs them beyond this
transcript. The Debug re-validation of that tree never took place (see §3.2).

### 13.1 Issue #1 audit follow-up: evidence re-validated on the audit-fix tree

The issue #1 audit fixes were verified on 2026-12-18 on the same aarch64 CPU host
with Python 3.12.3 / numpy 1.26.4 / torch 2.2.0 / scipy 1.14.1. Each number below
names the command that produces it; the parity evidence is the only one stored as a
committed artifact.

| Check | Command | Result |
|---|---|---|
| Independent parity harness | `PARITY_REQUIRE_MODELS=1 tests/parity/run_parity.sh` | **PASS**, see §4; committed `tests/parity/REPORT.md` + `tests/parity/results.json`, chain verified by `python3 tests/parity/check_report.py` |
| Constraint + integration tests (Release, GGML build) | `ctest --test-dir "$BUILD" -R 'constraint\|integration'` | **38 passed, 1 skipped** of 39 registered (the skip is the weight-gated `kimodo-integration-multiprompt-e2e`) |
| No-GGML build | configure with `-DKIMODO_GGML_SOURCE_DIR=<empty dir> -DKIMODO_BUILD_TESTS=ON`, build, `ctest` | **20 passed, 1 skipped** of 21 registered (SKIP 77 for `kimodo-capi-test`); configure and build exit 0 |
| Python suite | `python -m pytest python/tests -q` | **253 passed, 5 skipped** in 91.3 s |
| Evidence-chain unit tests | `python -m pytest tests/parity/test_evidence_guards.py -q` | **19 passed** |
| Full Release suite, real reference fixture (final audit-fix tree) | §2.1 configure with `KIMODO_ROOT_PARITY_FIXTURE` pointing at the `smplx-zero-embedding` directory, then `ctest --test-dir "$BUILD" --output-on-failure -j2` | **56 passed, 1 skipped** of 57 registered in 164 s; the skip is the host-blocked `kimodo-llm-text-session-cpu` |
| Full Release suite, reference fixture absent (final audit-fix tree) | same, with `KIMODO_ROOT_PARITY_FIXTURE` pointing at a missing directory | **48 passed, 0 failed, 9 skipped** of 57 registered; the nine skips are `kimodo-llm-text-session-cpu`, `kimodo-sampler2-test`, `kimodo-root-parity`, `kimodo-body-parity`, `kimodo-fixture-sampler-parity`, `kimodo-denoiser-runtime-{root,body,full}` and `kimodo-decode-test`, all reporting SKIP 77 |
| No-GGML build (final audit-fix tree) | configure with `-DKIMODO_GGML_SOURCE_DIR=<empty dir> -DKIMODO_BUILD_TESTS=ON`, build, `ctest` | **20 passed, 1 skipped** of 21 registered in 29 s (SKIP 77 for `kimodo-capi-test`) |
| Python suite with the real binary, motion GGUF, embedding file and text bundle (final audit-fix tree) | `KIMODO_PLUS_CPP=<build>/kmd-generate KIMODO_PLUS_REAL_MODEL=<motion GGUF> KIMODO_PLUS_REAL_EMBEDDING=<4096-float file> KIMODO_PLUS_REAL_TEXT_BUNDLE=<text GGUF> python -m pytest python/tests -q` | **257 passed, 1 skipped** in 119 s; the skip is the intentional `motion_correction is installed` case of `test_09_postprocess.py` |

On the final audit-fix tree the seven tests that compare against the reference
fixture report ctest SKIP (77) when the fixture directory is absent, the same
policy `kimodo-capi-test` and `kimodo-sampler2-test` already followed; a present
but incomplete fixture directory still fails them. Before that change a missing
fixture directory made these seven tests fail.

Not re-run on the audit-fix tree, and therefore **not claimed** for it: the Debug
assert-build sweep of §3.2 and the real-model end-to-end runs of §6–§7, which
remain measurements of the frozen tree `006da64`.

### 13.2 Multi-constraint post-processing target merge fix (2026-12-19)

A follow-up investigation reproduced a Python-bridge-only arm failure: with a
two-constraint JSON (`left-hand` and `right-hand` on the same 18 keyframes, generated from
an arm-swing walk), `--constraints` + default Python post-processing produced a nearly
motionless left arm while the right arm swung normally. C++ direct generation plus
feature replay without Python post-processing showed both arms swinging, isolating the
defect to the vendored Python post-processing layer.

- **Root cause:** `kimodo.postprocess.extract_input_motion_from_constraints()` wrote
  the complete joint pose of each end-effector constraint into
  `rotations_input[frame_indices]` and only sorted `FullBodyConstraintSet` to the end.
  Each end-effector JSON object carries a full 77-joint pose, so `right-hand` (later in
  the list) overwrote the `left-hand` constraint's modified left arm with its own
  unmodified left arm; the right arm kept its target. Swapping the JSON list order
  swapped the failed arm. The C++ `MotionCorrection` stage evaluates the target
  end-effector transform with `JointLocalToGlobal()` over the target local rotations,
  so every ancestor of the constrained joints must keep the target chain values.
- **Fix:** `python/kimodo/postprocess.py` now writes end-effector rotations only for the
  constrained joints and their skeleton ancestor closure (`rot_indices`/`pos_indices`
  plus ancestor chain), keeps `fullbody` writing all joints, and processes constraints
  in a deterministic order independent of the input list: rank end-effector < root2d <
  fullbody with a stable name/joint-names/SHA-256 payload tie-break. `root2d` writes
  only root x/z (root y from an end-effector target is preserved), `fullbody` retains
  final say on all joints and root x/y/z. Single-constraint, empty and non-conflicting
  outputs are bit-identical to the previous implementation (for a single end-effector
  constraint, non-scope joints in the intermediate `rotations_input` remain identity
  quaternions instead of copying the full constraint pose; final output is unchanged).
  For overlapping constraints, shared ancestor joints and the root row resolve to the
  constraint that sorts last by name/joint-names/payload SHA-256 (so `right-hand`
  supplies shared ancestors/root when paired with `left-hand`), and same-side
  duplicates resolve by payload digest; conflicting source poses for shared ancestors
  are not solved simultaneously. `python/VENDOR_MANIFEST.sha256` was regenerated
  (88 entries; the `kimodo/postprocess.py`, `python/README.md` and
  `python/SMOKE_TEST.md` digests changed relative to the previous manifest), and the
  divergence is recorded in `docs/PARITY_VENDOR_LOG.md` §3.10 and
  `docs/PARITY.md` §5.1/§6.
- **Replay verification** (weight-free; same C++ direct features, `--features` replay
  with `--constraints` and default post-processing; SOMA-77 projection along forward
  direction, keyframes 8/25/42/59/76/93/110/127):

  | replay inputs | left hand values | right hand values |
  |---|---|---|
  | before fix: `left-hand` + `right-hand` | `0.043, 0.069, 0.034, 0.045, 0.050, 0.059, -0.050, 0.040` | `-0.349, 0.558, -0.467, 0.561, -0.409, 0.585, -0.427, 0.569` |
  | after fix: `left-hand` + `right-hand` | `0.599, -0.395, 0.547, -0.406, 0.606, -0.377, 0.569, -0.390` | `-0.349, 0.558, -0.467, 0.561, -0.409, 0.585, -0.427, 0.569` |
  | after fix: reversed order `right-hand` + `left-hand` | bit-identical to the row above | bit-identical to the row above |

  Single `left-hand`, single `right-hand`, no-constraint post-processing and
  `--no-postprocess` replays were compared against pre-fix artifacts: all output arrays
  had maximum absolute difference 0.0 (bit-identical).
- **Real-weight bridge end-to-end:** one full `python -m kimodo_plus.generate` run
  (SOMA-RP v1.1 f32 + Q4_K text bundle, prompt with the 10-second arm-swing constraints
  JSON, seed 42, 10 diffusion steps, default post-processing; C++ sampler 150.57 s)
  produced the 300-frame SOMA-77 motion with the same hand metrics as the replay row
  above (`L = 0.599, -0.395, 0.547, ...`; `R = -0.349, 0.558, -0.467, ...`), and all
  eight output arrays are bit-identical (maximum absolute difference 0.0) to the
  fixed weight-free replay.
- **Tests:** `python/tests/test_11_postprocess_constraints.py` adds 10 fast weight-free
  regressions (both hands, both feet, order-swap equality, conflicting shared
  ancestor and same-side duplicate determinism, generic `end-effector`,
  root2d/end-effector and fullbody precedence, single/empty constraint behavior).
  Full Python suite: `python -m pytest python/tests -q` -> **263 passed, 5 skipped in
  84.57 s**; `python -m pytest tests/parity/test_evidence_guards.py -q` -> **19 passed
  in 12.05 s**. No C++ source or CMake change was needed (`ctest` unchanged).
- **Independent parity harness:** re-run on the clean code/docs tree with
  `PYTHON=/usr/bin/python3 PARITY_REQUIRE_MODELS=1 tests/parity/run_parity.sh` ->
  **Overall PASS**, **86 passed, 0 failed, 0 skipped** top-level checks (1410
  individual assertions, 7 sections, including the real-GGUF feature pipeline);
  committed evidence is `tests/parity/REPORT.md` and `tests/parity/results.json`,
  and `/usr/bin/python3 tests/parity/check_report.py` reports **PASS**.

## 14. Final audit-fix verification (2026-12-20)

All changes from the five serial audit-fix agents and this final verification
pass, together with the legal/attribution completion (copyright headers, ggml
fork provenance, full MIT license texts), were committed to `main` on top of
`74d63db` on 2026-12-20; the parity evidence was regenerated on that committed
tree (an evidence-only follow-up commit).  Host and local artifacts are the same aarch64 CPU-only
environment described in §1: 8 cores, 11 GiB RAM + swap, no GPU/Vulkan; Linux
5.15.197-android13 kernel / Ubuntu 24.04.5 userland, glibc 2.39; GCC 13.3,
CMake 4.5.1, Ninja 1.13.2; GGML 0.20.2 @ `84fc743`; Python 3.12.3, numpy
1.26.4, torch 2.2.0 CPU, scipy 1.14.1.  Real artifacts: SMPLX-RP v1,
SOMA-RP v1.1 and G1-RP v1 f32 motion GGUFs; the Q4_K text bundle with its
sibling `tokenizer.gguf`; and the 51-file `smplx-zero-embedding` reference
fixture.  The following audit items remain intentionally **skipped/unverified**
per scope: all build/environment work (Vulkan default, CMake presets,
`GGML_NATIVE`/ARM flags, install/RPATH, Dockerfile, CI workflows, Python
sdist/packaging); GGUF parser hardening (P1-5 text GGUF bounds, P2
alignment/fuzz); and supply-chain pin sync.  The copyright-header and
legal-file completion was applied after this verification pass (documentation,
headers, notice and license files only; it does not change the test results
above).  Vulkan/GPU and x86_64 execution were unavailable here.

### 14.1 Builds and test suites

| Check | Command (abridged) | Result |
|---|---|---|
| Isolated Release CPU build | `cmake -S . -B build/final-verify -G Ninja -DCMAKE_BUILD_TYPE=Release -DKIMODO_ENABLE_VULKAN=OFF -DKIMODO_BUILD_TESTS=ON -DKIMODO_ROOT_PARITY_MODEL=…smplx… -DKIMODO_ROOT_PARITY_FIXTURE=…/smplx-zero-embedding -DKIMODO_LLM_TEXT_BUNDLE=…Q4_K.gguf -DKIMODO_LLM_TEXT_FIXTURE=…/llm2vec-real-prompt -DKIMODO_MULTIPROMPT_E2E_MODEL=…soma…` + `cmake --build build/final-verify -j2` | configure and build exit 0 |
| Full ctest, real weights/fixture | `KIMODO_BACKEND=cpu KIMODO_THREADS=4 KIMODO_TEXT_LAYER_CHUNK=4 KIMODO_TEXT_RESIDENT_LIMIT_MIB=1024 ctest --test-dir build/final-verify --output-on-failure -j1` | **67 passed, 0 failed, 1 skipped of 68**, 171.70 s; the skip is the host-blocked `kimodo-llm-text-session-cpu` (needs the captured 8B fixture).  Selected durations: capi-test 10.28 s (real Q4_K text path), capi-features 26.45 s, multiplier E2E 40.43 s, cache-invalidation 25.52 s, synthetic cache parity 28.15 s, runtime cfg/sample/cache 4.12/4.29/2.86 s, CLI hardening 4.19 s, cfg-dedup 0.01 s, text-embedding-sparse 0.02 s, generator checks vendor-manifest 0.20 s / skeleton 2.93 s / FK golden 7.06 s |
| Constraint-only build (no GGML) | `cmake -S . -B build/final-verify-constraint … -DKIMODO_GGML_SOURCE_DIR=/tmp/final-verify-no-ggml` + `cmake --build … -j2` + `ctest … -j2` | configure/build exit 0; **22 passed, 1 skipped of 23**, 6.93 s; skip is `kimodo-capi-test` (no model configured) |
| Default-config build and ctest (no model/fixture/text overrides) | `cmake -S . -B build/final-verify-default -G Ninja -DCMAKE_BUILD_TYPE=Release -DKIMODO_ENABLE_VULKAN=OFF -DKIMODO_BUILD_TESTS=ON` + build + `ctest --output-on-failure -j1` | build and ctest exit 0; **50 passed, 0 failed, 18 skipped of 68**, 44.87 s.  The 18 skips are exactly the designed SKIP-77 artifact tests: capi-test; llm-tokenizer-test; llm-text-session-cpu; root/body parity; fixture-sampler parity; ggml-weights-test; denoiser-runtime-{root,body,full,cfg,sample,cache}; cache-invalidation-test; decode-test; generate-smoke; sampler2-test; multiprompt-e2e.  Model-free, synthetic-cache and CLI tests ran and passed |
| Python suite | `python3 -m pytest python/tests -q` | **279 passed, 5 skipped in 74.32 s** (exit 0); skips are the optional `motion_correction` RuntimeError-degradation case and the four opt-in real-binary/real-weights tests whose env vars are unset |
| Evidence-guard unit tests | `python3 -m pytest tests/parity/test_evidence_guards.py -q` | **30 passed, 10 subtests** in ~12 s (stale-edit, untracked-file, tampered-results/report, evidence-commit and non-ancestor cases; T5 documented-adaptation negative cases) |
| Generator gates | `tools/gen_vendor_manifest.py --check`; `tools/gen_fk_golden.py --check`; `tools/gen_skeleton_data.py --check` | all PASS (89 manifest entries; FK goldens verified byte-identical before regenerating provenance via the generator) |

Constraint/integration subset on the full real build:
`ctest -R 'constraint|integration'` -> **45/45 passed** (7 constraint-module
tests + 38 integration tests, including the new cfg-dedup, text-embedding,
backend-environment, masked-cache and CLI-hardening regressions and the three
real-model parity legs).

### 14.2 Parity harness and evidence chain (P0-2)

Command:

```sh
KIMODO_BACKEND=cpu KIMODO_THREADS=4 \
KMD_GENERATE=$PWD/build/final-verify/kmd-generate \
PARITY_REQUIRE_MODELS=1 PARITY_BUILD_JOBS=4 \
tests/parity/run_parity.sh --regen
python3 tests/parity/check_report.py
```

Result: **Overall PASS — 86/86 top-level checks, 0 failed, 0 skipped, 1410
individual assertions in 7 sections** (elapsed ~98 s on this host including
reference regeneration and real-GGUF section 6; the first diagnostic pass with
a cold constraint-CLI build took ~137 s).  Key measurements: 30 conditioning cases raw max_abs 4.77e-07,
normalized 7.75e-07, FK 4.77e-07, CLI-vs-oracle 5.96e-07, mask mismatches 0;
`crop_move` 120 cropped segments + 4 cross-skeleton rejections, raw/norm
≤ 4.77e-07/7.75e-07, mask bit-identical; T5 21 fixtures recomputed vs committed
max_abs 0.0 (raw/norm) with mask 0 mismatches, plus 21 CLI evaluations
≤ 8.05e-07/1.49e-06; 30/30 CLI error/edge paths; Python pipeline 83/83;
phase-2 static 31/31; phase-2 C++ real-GGUF pipeline 85/85 across SOMA, SMPLX
and G1 (`--condition-out` bit-identical to `kmd-constraint-dump`, independent
GGUF stats, features determinism/post-processing/exports).

Evidence chain v2 (new in this pass): `tests/parity/evidence_tree.py` computes
a SHA-256 fingerprint over the sorted path/content digests of every tracked
and untracked non-ignored file except `REPORT.md`/`results.json`, with
submodules represented by their checked-out commit (`git -c safe.directory=*`
for deterministic submodule queries).  `results.json` is public format v2 and
records commit, branch, describe, working-tree state, filtered dirty-file list,
tracked-diff hash, source-tree algorithm/fingerprint/file count/exclusions.
The evidence was regenerated on the committed audit-fix + legal-files tree; **any later edit
to a source, test, generator, input or doc changes the fingerprint and makes
`check_report.py` fail as stale** (negative tests cover this, tampered results,
tampered report, untracked additions, allowed evidence-only follow-up commits,
and non-ancestor tested commits).  The earlier committed clean-tree evidence
(`1a8ea6d`) is superseded by this v2 evidence.

The FK-golden provenance manifest was resolved without hand edits: all 82
golden binary files were first regenerated to a scratch directory and compared
byte-for-byte (identical), then `tools/gen_fk_golden.py` was run to update the
manifest's vendored-file hashes after the security-only I/O hardening; T5
provenance now accepts exactly the documented torch<2.3 shim plus the two
security `safe_io` hunks (any third hunk fails).

### 14.3 Constraint stack and real-weight constraint paths

* Unit/integration coverage (both full and constraint-only builds): all seven
  constraint types (`root2d`, `fullbody`, `left-hand`, `right-hand`,
  `left-foot`, `right-foot`, `end-effector`) on all four skeletons in the
  parity matrix (`synthetic_all7_{smplx22,somaskel30,somaskel77,g1skel34}`
  each carry all seven types); SOMA 30↔77 conversion goldens and cross-session
  cases; FK and math goldens with FMA contraction disabled
  (`-ffp-contract=off`); observed/mask conditioning vs vendored upstream and
  independent oracle; 3-component `smooth_root_2d` quirk; duplicate-frame
  last-wins; canonical/custom normalization; negative/out-of-range/conflict
  error paths; overlap warnings (`conditioning_test`: EE+fullbody,
  root2d+fullbody, swapped order, batched propagation, disjoint/duplicate
  no-false-warning cases); finiteness rejection (JSON `1e39`, `1e400`,
  NaN/Inf literals, programmatic non-finite fields, post-FK/local-subtraction/
  normalization overflow paths, legitimate near-FLT_MAX controls).
* Real-weight condition-out bit-identity vs `kmd-constraint-dump` verified on
  all three checkpoints with demo/custom constraints:
  * SOMA `04_ee_constraint`, 151 frames: observed sha256
    `8da2eb83634d63be0399b96824e3ecdea1578682de161e52a4e4f8f1830f284d`,
    mask `bfd26165f8c9ff62192b94fd9e9b8c4a3e05c9c3d46b26474897eaa3087930ca`
    (both `cmp`-identical between CLI and dump; the mask hash matches the
    historical §5 value, while the historical observed hash is not reproduced
    byte-for-byte on this working tree/run — the in-tree `--condition-out` vs
    `kmd-constraint-dump` bit-identity claim is re-verified here with current
    inputs and model statistics).
  * SMPLX root2d 60 frames: observed `45f2a55d…`, mask `f2cbebf0…` identical.
  * G1 `04_ee_constraint`, 130 frames: observed `085e4387…`, mask `0b3f0adc…`
    identical.
  * Parity section 6 additionally verifies full constrained generation
    (`--features-out` + `--constraints` + post-processing/exports) for all
    three models; the C API real-weight path (including
    `kimodo_generate_constraints` and heading merge) passes in
    `kimodo-integration-capi-features-test` (26.45 s).

### 14.4 Masked graph-cache verification and CPU benchmark

* Invalidation stress passed bit-exactly (cached vs `KIMODO_MOTION_GRAPH_CACHE=0`)
  for every required transition on **all three released checkpoints** with
  `kimodo-cache-invalidation-test` (SMPLX 23.4 s, SOMA 24.2 s, G1 24.3 s with
  `KIMODO_THREADS=4`; two-handle SMPLX+SOMA 28.9 s), and on synthetic weights
  (`kimodo-integration-motion-cache-parity-test`, ~27 s, including a
  G1-shaped second model).  Cases: batch/frames/layer-chunk changes, A→B→A
  single-slot eviction, mask-active toggle, pad-mask validity-fingerprint
  change, equivalent float-validity masks (0.6 vs 1.0), per-call
  motion/timestep/heading/embedding updates (plus invalid-input error paths),
  cache disable clears / re-enable rebuilds, root/body/shared cache and
  two-stage reuse, packed-vs-reference attention bit-exactness (unmasked),
  packed-off masked rejection, independent model handles and reload.
  No stale-cache or lifetime defect was found; no production cache code
  required fixing.
* Benchmark (SMPLX+SOMA, configs B=2/T=16 `[8,16]` and B=3/T=18 `[6,12,18]`,
  5 steps, 2 replicates, `KIMODO_THREADS=4`): all `features_XX.f32` outputs
  were byte-identical cached vs cache-disabled; the cache built 8 stage graphs
  on the first step and 0 on warm steps versus 8 stage graphs per step when
  disabled.  On this CPU host compute dominates (>99% of ~1.4–2.6 s/step) and
  the measured median step-time differences were within -3.4%..-0.1% with
  material run-to-run variance; the cache is therefore a structural overhead
  removal here rather than a large CPU speedup.  Full numbers, commands,
  scratch-memory figures, outlier discussion and the unmeasured-Vulkan caveat
  are in [docs/PROFILING.md](PROFILING.md).

### 14.5 Scope notes and residual risks

* Files owned/changed by this final verification pass: new
  `tests/parity/evidence_tree.py`, `tests/cache_invalidation_test.cpp`,
  `tests/integration/{cfg_dedup_test,text_embedding_sparse_test}.cpp`,
  `src/cfg_dedup.hpp` (pure factoring of the existing CFG dedup helpers out of
  `src/denoiser.cpp` so model-free tests can call them; no arithmetic change);
  extended `tests/parity/{check_report,compare,gen_reference,parity_common,
  verify_cpp_pipeline,test_evidence_guards,README}`; updated
  `tests/{denoiser_runtime_test,generate_smoke,ggml_weights_test}.cpp`,
  `tests/constraint/{golden_io.hpp,conditioning_golden_test.cpp,constraint_dump_test.cpp}`,
  `tests/integration/CMakeLists.txt`, root `CMakeLists.txt` (test + SKIP-77
  registration only), `tools/gen_fk_golden.py` provenance wording,
  `tests/constraint/data/{README.md,manifest.json}` (via generator), and
  test/evidence sections of `docs/{ACCEPTANCE,PROFILING,IMPLEMENTATION,BUILD,
  CONSTRAINT_INPUT_SPEC}.md` and `README.md`.
* Out-of-scope build/environment files, `src/gguf.*`,
  `src/llm_text_encoder.*`, packaging and CI files were not modified.
* Residual/unverified: Vulkan/GPU (including masked-cache GPU timing and
  one-time backend env under Vulkan), x86_64, ARM build flags/benchmarks,
  captured 8B text-encoder reference parity, text-GGUF bounds/alignment/fuzz
  hardening, install/RPATH and packaging, concurrent inference stress on one
  shared model handle, Debug assert-build re-run, and the deliberately skipped
  supply-chain/docs-pin items (legal/attribution completion applied separately
  after this pass).

## 15. Denoising progress display (2026-12-20, committed on top of `593d9d5`)

Added an optional real-time DDIM denoising progress display to `kmd-generate`
(documented in [docs/USAGE.md](USAGE.md#92-denoising-progress-display)):

* **Implementation:** `src/progress.hpp` / `src/progress.cpp` provide a
  fixed-buffer, allocation-free, single-`write(2)` stderr reporter and
  `--progress[=auto|on|off]` / `--no-progress` / `KIMODO_PROGRESS=auto|on|off`
  resolution (flag > env > default `auto`; TTY auto-on, non-TTY auto-off;
  server `auto` maps to off, explicit `on` opts in).  `src/denoiser.cpp` calls
  the reporter once after each DDIM `state.swap(next)` step boundary;
  `src/sequence.cpp` and `src/model.cpp` supply sample/segment/task context
  for multi-prompt and batched paths.  Only stderr is written; GGML graphs,
  threading, RNG and numerical code are untouched.  Library/C/C++ APIs leave
  the internal thread-local hook null (opt-in only; no public ABI change).
* **New tests:** `tests/integration/progress_test.cpp` (model-free reporter /
  option / width / cleanup unit tests; PASS, 0.03 s) and
  `tests/integration/progress_cli_test.cpp` (synthetic sparse GGUF end-to-end:
  auto-off piped, flag/env precedence, forced-on plain lines, steps=1 +
  `--condition-out`/`--stats-out`, batched multi-sample, 2-sample × 2-segment
  multi-prompt, byte-identical output files + stdout, library opt-in hook,
  quiet server; PASS, 57.2 s).  `tests/integration/sequence_test.cpp` stub
  signatures were updated for the optional reporter parameter.
* **Existing suites:** `ctest --test-dir build/agent-progress --output-on-failure
  -R 'progress|integration|constraint|diffusion|converter|quantization' -j1`
  -> **49 passed, 0 failed, 1 skipped of 50** in 130.16 s (skip:
  `kimodo-integration-multiprompt-e2e`, missing default SOMA model path).
  Constraint-only build (`-DKIMODO_GGML_SOURCE_DIR=/tmp/.../no-ggml`) ctest
  -> **23 passed, 0 failed, 1 skipped of 24** in 32.91 s (skip:
  `kimodo-capi-test`, no model).  Both the new progress tests pass in the
  constraint-only build.
* **Real-weight bit-exactness:** SMPLX-RP v1, SOMA-RP v1.1 and G1-RP v1 F32
  motion GGUFs, `--frames 16 --steps 5 --seed 42` embedding path, CPU
  4-thread runtime: pre-change `build/final-verify/kmd-generate` (HEAD
  `593d9d5`, sha256 `d71b2aed…`) vs new `--no-progress` vs new `--progress on`
  produced byte-identical `features.f32`, `meta.json`, `root_positions.f32`,
  `local_rotations_xyzw.f32` and stdout on all three models; new off stderr
  equalled baseline stderr, and forced-on stderr added exactly the six
  `progress denoise 0/5..5/5` lines.  Exact hashes and commands are in
  [docs/PROFILING.md](PROFILING.md#denoising-progress-reporting-overhead-cpu-aarch64-2026-12-20).
* **Overhead:** 5 interleaved real-model replicates per mode gave paired
  median wall-time deltas of -3.09% / +3.33% / -0.99% (SMPLX / SOMA / G1) with
  run-to-run spreads of -12.8%..+22.7%; the reporter microbenchmark measured
  452 ns/step (plain) and 653 ns/step (TTY redraw) to `/dev/null`, i.e. O(1)
  work at step boundaries only and no repeatable real-model overhead.  Details,
  all replicate times and caveats are in
  [docs/PROFILING.md](PROFILING.md#denoising-progress-reporting-overhead-cpu-aarch64-2026-12-20).
* **Evidence chain:** after all source/test/doc edits were committed, parity
  evidence v2 was regenerated on the committed tree with the documented command
  (`KIMODO_BACKEND=cpu KIMODO_THREADS=4 KMD_GENERATE=$PWD/build/agent-progress/kmd-generate
  PARITY_REQUIRE_MODELS=1 PARITY_BUILD_JOBS=4 tests/parity/run_parity.sh --regen`)
  and `python3 tests/parity/check_report.py` passed.

## 16. Unified constraint-conflict semantics (2026-12-23)

The audit follow-up found that the previous fix only warned about conflicting
constraints while leaving C++ conditioning and Python post-processing with
different winner rules.  This revision adds an explicit unified policy and
full test/parity coverage:

* **New policy surface.** `kimodo::constraint_conflict_policy` with
  `upstream_last_wins` (default; bit-exact upstream gather last-JSON-entry) and
  `deterministic_priority` (Python rank + name + joint_names + canonical
  payload SHA-256 order, stable JSON order only on exact key ties).  Exposed
  through C++ conditioning/model APIs, prefix-compatible `kimodo_feature_options`
  in the C ABI (old-size callers default to upstream), CLI flag
  `--constraint-conflict-policy upstream|priority`, and env
  `KIMODO_CONSTRAINT_CONFLICT_POLICY` (flag wins; invalid values fail before
  model load).  Propagated through `kmd-constraint-dump`, `kmd-generate`
  (`--condition-out`, features, multi-prompt segments), batch/shared
  conditioning, and `crop_move`.
* **Shared canonical v2 payload digest.** JSON-loaded constraints retain raw
  `local_joints_rot`/`root_positions`/effective smooth root/root_y/root2d
  heading in both C++ and vendored Python (`constraints.py` from_dict/crop_move)
  and hash them with one byte-identical protocol in
  `src/constraint/constraint_priority.cpp` and `postprocess.py`; the pinned
  upstream `constraints.py` fixture + adaptation patch are verified by T5
  provenance (PARITY_VENDOR_LOG §3.12).  Programmatic objects keep a
  deterministic fallback digest.  `tools/gen_vendor_manifest.py --check` passes
  (89 entries); `tools/gen_fk_golden.py --check` passes and T5 fixtures
  recompute at 0.0 vs committed.
* **Merge semantics.** Deterministic mode processes writes in Python order;
  the upstream mask is unchanged, and rotation cells on the upstream mask
  (end-effector `rot_indices`) receive the Python rotation-scope winner's
  resolved global rotation (so the concrete
  `[{fullbody, A}, {left_hand, B}]` file conditions and post-processes to the
  same fullbody A target in both JSON orders).  Single-constraint and
  non-conflicting inputs are bit-identical to upstream in both modes; every
  permutation of a conflicting list is bit-identical in deterministic mode.
  Unified-mode warnings are emitted only for identical-priority-key ties
  (`ambiguous_constraint_priority_tie`); upstream warnings name the chosen
  winner, conflicting constraints, Python priority rule and enable flag.
  Structured warnings/policy are exposed on `condition_tensors`,
  `motion_condition`, `motion_features`, C API warning getters, and CLI meta.
* **Residual limitations (documented in CONSTRAINT_INPUT_SPEC §9.4):**
  end-effector shared-ancestor pose conflicts that Python target extraction
  cannot satisfy simultaneously.  Deterministic mode also aligns `root2d` +
  end-effector local positions to the Python target pose (`world = (G - R) +
  H`), so world positions match Python FK as well as root/rotations.

Verification on the aarch64 CPU-only host (isolated build dirs, real GGUFs):

| Check | Command (abridged) | Result |
|---|---|---|
| Full Release build + real weights/fixtures | `build/agent-conflict`, `KIMODO_BACKEND=cpu KIMODO_THREADS=4 ctest --output-on-failure -j1` | **72 passed, 0 failed, 1 skipped of 73** (skip: `kimodo-llm-text-session-cpu`, missing captured 8B fixture; designed host-blocked skip). Includes new `kimodo-constraint-conflict-test` (257 checks), extended dump/CLI/CAPI/model/multi-prompt tests. |
| Constraint-only build (no GGML) | `build/agent-conflict-constraint`, `-DKIMODO_GGML_SOURCE_DIR=/tmp/no-ggml-conflict`, `ctest -j2` | configure/build exit 0; **24 passed, 1 skipped of 25** (skip: `kimodo-capi-test`, no model). |
| Python suite | `python3 -m pytest python/tests -q` | **285 passed, 6 skipped** in 156.74 s (exit 0); new `test_12_conflict_policy.py` adds 6 passed + 1 opt-in C++ cross-check skip (the other 5 are pre-existing optional/real-binary skips). |
| Evidence-guard unit tests | `python3 -m pytest tests/parity/test_evidence_guards.py -q` | **32 passed, 10 subtests** (incl. new constraints adaptation accept/reject guards). |
| Parity harness | `KIMODO_BACKEND=cpu KIMODO_THREADS=4 KMD_GENERATE=$PWD/build/agent-conflict/kmd-generate PARITY_REQUIRE_MODELS=1 PARITY_BUILD_JOBS=4 tests/parity/run_parity.sh --regen` then `python3 tests/parity/check_report.py` | **Overall PASS — 86/86 top-level checks, 0 failed, 0 skipped, 1431 individual assertions in 7 sections**. Pipeline 101/101 (incl. 17 conflict-policy cases across all JSON permutations with root/position/rotation comparisons vs Python), phase-2 static 31/31, real-GGUF phase-2 C++ 88/88 (incl. 3 real-model `--condition-out` conflict policy/warning checks verified against `kmd-constraint-dump`), crop_move 120 segments + 4 rejections, T5 21 fixtures 0.0 vs committed. |

Cross-path E2E evidence details: `tests/parity/verify_pipeline.py::section_conflict_policy`
covers the concrete fullbody+left-hand example in both orders, root2d/fullbody/
EE/feet combinations, same-type digest tie-breaks and a 4-way overlap; C++
priority observed/mask are bit-identical across JSON permutations and match
Python target extraction (root max delta 0.0, world position ≤ 1.20e-07,
rotation cont6d ≤ 2.38e-07; root2d + end-effector world positions are aligned
and no longer carry a shift).  `tests/integration/multiprompt_e2e_test.cpp` adds a
real SOMA multi-prompt conflict run comparing upstream vs priority features and
meta/stderr policy propagation; `tests/integration/capi_features_test.cpp`
exercises C API policy selection, old-size struct compatibility and warning
getters on the real SMPLX model.
