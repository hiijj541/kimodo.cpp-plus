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

The committed evidence is [tests/parity/REPORT.md](../tests/parity/REPORT.md) with the
machine-readable [tests/parity/results.json](../tests/parity/results.json) (slim,
host-path-free). The report is regenerated on a clean working tree; its `Git` line
names the tested revision, and the commit that adds the two evidence files is the
direct child of that revision and changes nothing else. `check_report.py` verifies this
chain: the tested revision is `HEAD` or an ancestor of `HEAD` followed only by commits
that touch the two evidence files, the working tree was clean, the overall result is
PASS with zero failed and zero skipped checks, and the tested-CLI and
reference-manifest sha256 values are identical in both files.

Result on the issue #1 audit-fix tree (2026-12-18; aarch64 CPU host, Python 3.12.3,
numpy 1.26.4, torch 2.2.0, scipy 1.14.1): **PASS — 86 top-level checks, 0 failed,
0 skipped, 1410 individual assertions in 7 sections** (about 4 minutes wall clock).
Counting definitions: a *section* is one of the seven top-level groups below, a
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
