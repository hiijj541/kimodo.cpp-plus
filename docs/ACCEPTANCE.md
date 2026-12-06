# Acceptance report — kimodo.cpp-plus (final integration, T11)

Status: **Phase A evidence collected on the working tree; final commit/push pending
LEAD FINALIZE.** This document is the acceptance artifact for the plus project: it
maps every upstream feature area to its implementation and to reproducible
verification evidence, and records the host-level end-to-end runs. Feature-by-feature
status lives in [FEATURE_PARITY.md](FEATURE_PARITY.md); this file is about *evidence*.

- Baseline: kimodo.cpp commit `75ed52d` plus the uncommitted plus work (T1–T11).
- Verified host: aarch64 (ARM64), 8 cores, 11 GB RAM, **no GPU** (CPU-only), Ubuntu 24.04,
  GCC 13.3, CMake 4.5.1, Ninja 1.13.2, Python 3.12.3, numpy 1.26.4, torch 2.2.0 CPU,
  scipy 1.14.1; GGML pinned at `8c63e70982c95ceb862e3a1073a2c1beef75d60a` (v0.20.2).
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
  -DKIMODO_LLM_TEXT_FIXTURE="$DATA/fixtures/llm2vec-real-prompt"
cmake --build "$BUILD" -j4
```

Result: configure **OK** (GGML 0.20.2, pinned commit detected, CPU backend
ARM/NEON+FMA), build **OK** (all library binaries, CLIs, and test executables;
`kmd-generate`, `kmd-constraint-dump`, `kmd-inspect`, `kmd-encode`, sampler tools,
`kimodo-*` tests).

### 2.2 Debug (assert-enabled, for the weight-dependent fixture tests)

Same configure with `-DCMAKE_BUILD_TYPE=Debug` and `-DKIMODO_BUILD_TESTS=ON`.
Result: build **OK**, full ctest with asserts enabled (see §3.2). The Debug tree is
required because several baseline tests are `assert()`-driven and `assert()` is
compiled out under `NDEBUG` (Release).

## 3. C++ test matrix

### 3.1 Weight-free suites (Release `BUILD`)

```sh
ctest --test-dir "$BUILD" --output-on-failure -R 'constraint|integration'
ctest --test-dir "$BUILD" --output-on-failure -R 'diffusion|converter|quantization'
```

Result: **19/19 pass** (7 constraint-module tests + 12 sampler/CFG/padding/
feature-contract/CLI tests) plus 3/3 baseline unit tests. The integration tests are
compiled with `-UNDEBUG` so their `assert()`s stay active even in Release.

### 3.2 Weight-dependent suites (Debug `BUILD_DEBUG`, real GGUF + upstream fixture)

```sh
ctest --test-dir "$BUILD_DEBUG" --output-on-failure -E 'llm-text-session' -j1
```

Result: **32/32 pass in 574 s**. Included: `kimodo-capi-test` (281 s — full C API
text→embedding→motion path with the 8B text bundle + SMPLX motion GGUF),
`kimodo-root-parity` (50 s), `kimodo-body-parity` (44 s),
`kimodo-fixture-sampler-parity`, `kimodo-ggml-weights-test`,
`kimodo-denoiser-runtime-{root,body,full}`, `kimodo-decode-test`,
`kimodo-generate-smoke`, plus all constraint/integration tests.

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

Result: **192 passed, 5 skipped in 220 s** (103 vendored upstream smoke tests + 89
selected bridge tests; the skips are the documented optional-dependency degradation
case and the opt-in real-binary/real-weights modules when their environment variables
are not set). The real-binary module was separately run against the built
`kmd-generate` with the real text bundle (3 passed, 1 skipped). Test map:
[python/README_BRIDGE.md](../python/README_BRIDGE.md) §10.

## 4. Independent parity harness (C++ vs upstream Python)

```sh
tests/parity/run_parity.sh          # exit 0
```

Result (generated [tests/parity/REPORT.md](../tests/parity/REPORT.md),
machine-readable `tests/parity/out/results.json`): **83/83 checks PASS, 0 failed,
0 skipped**.

| Section | Checks | Key numbers |
|---|---:|---|
| Constraint-conditioning parity (C++ CLI vs vendored upstream + independent numpy oracle) | 30 | observed raw max_abs ≤ 4.77e-07, normalized ≤ 8.64e-07, **mask bit-identical** in 30/30, FK ≤ 6.26e-07 (tolerance 1e-5) |
| T5 committed goldens recomputed independently | 19 | max_abs 0.0 in 19/19 (bit-identical) |
| CLI error/edge paths vs upstream semantics | 30 | exact upstream error messages, all documented divergences asserted |
| Python pipeline (inverse → postprocess → SOMA 30→77 → exports) | 81 | inverse ≤ 3.25e-06; postprocess on all 10 demo cases; NPZ reload 0.0; BVH 2.8e-06; AMASS 1.55e-06; G1 CSV 0.0 |
| Phase-2 static parity (schedule/DDIM/CFG/argparse) | 29 | schedule exact for key step counts, DDIM ≤ 2.24e-08, CFG batch construction exactly 0; all 16 upstream `generate.py` options present |
| Phase-2 feature pipeline with **real GGUFs** (SOMA+SMPLX+G1) | 71 | `--condition-out` bit-identical to `kmd-constraint-dump`; features→inverse→postprocess→exports deterministic; multi-sample variable lengths OK |

The harness is model-free/weight-free by default and regenerates its reference data
deterministically (`gen_reference.py` + `docs/ref_conditioning.py` oracle).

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
| local rotation orthonormality | max abs deviation from identity 6.6e-07 |
| EE constraint error, **before** postprocess | mean 136.2 mm (feet 85.8/90.6 mm, hands 194.3/173.9 mm) |
| EE constraint error, **after** postprocess | mean **1.97 mm** (feet 2.50/5.05 mm, hands 0.057/0.283 mm) |
| SOMA 30→77 expansion | local/global rot mats (151,77,3,3), posed joints (151,77,3), foot contacts 4→6 (151,6), 30 shared joints FK-consistent (≤6.0e-02 m — 77 presentation skeleton rest-pose difference; the exported motion is the upstream 77-joint form) |
| Kimodo NPZ | 7 canonical keys; reload equals in-memory pipeline output exactly (max 0.0) |
| SOMA BVH export | 347,552 B, 151 frames, 77 joints + Root; parse-back posed joints ≤ 1.95e-05 m, root ≤ 1.19e-07 m, fps 30 |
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
GGML graphs in 4-layer chunks (default 8). Result: **exit 0 in 63 s** including the full
LLM2Vec encode and the 151-frame / 2-step sampling.

| Metric | Value |
|---|---|
| `features.f32` / meta | 222,876 B = 151 × 369 × 4; `prompt` field is the exact text prompt; seed 42; separated CFG 2.0/2.0; unnormalized |
| condition tensors | bit-identical to `kmd-constraint-dump` (same sha256s as §5); the text conditioning does not change the constraint path |
| inverse → 30-joint motion | all finite; rotation orthonormality 6.0e-07 |
| EE constraint error, before postprocess | mean 226.0 mm |
| EE constraint error, after postprocess | mean **5.41 mm** (feet 5.52/15.98 mm, hands 0.121/0.0017 mm) |
| SOMA 30→77 expansion | posed joints (151,77,3), foot contacts (151,6), all finite |
| Kimodo NPZ + SOMA BVH | NPZ reload = pipeline exactly (0.0); BVH 151 frames, parse-back posed ≤ 2.92e-06 m, root ≤ 1.19e-07 m; demo example dir written |

### 6.3 E3 — SMPLX embedding → root2d → AMASS export

| Metric | Value |
|---|---|
| `features.f32` | 65,520 B = 60 × 273 × 4 |
| meta.json | skeleton `smplx22`, joints 22, D 273, unnormalized |
| inverse | (60,22,...) all finite; rotation orthonormality 6.0e-07 |
| root2d waypoint error (root positions xz vs targets), before postprocess | mean 284.4 mm, max 513.0 mm |
| root2d waypoint error, after postprocess | mean **36.5 mm**, max 40.0 mm |
| Kimodo NPZ | (60,22,3) posed joints; reload equals pipeline exactly (0.0) |
| AMASS NPZ | `trans` (60,3), `root_orient` (60,3), `pose_body` (60,63), `pose_hand` (60,90), `betas` (16,) — upstream AMASS payload |
| AMASS → Kimodo reload | root max 5.96e-08, posed-joints max 1.58e-06 |

### 6.4 E4 — G1 embedding → root2d → G1 MuJoCo CSV

| Metric | Value |
|---|---|
| `features.f32` | 100,080 B = 60 × 417 × 4 |
| meta.json | skeleton `g1skel34`, joints 34, D 417, unnormalized |
| inverse | (60,34,...) all finite; rotation orthonormality 4.8e-07 |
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
| `features.f32` | 88,560 B = 60 × 369 × 4, all finite | 88,560 B, all finite |
| meta.json | `multi_prompt=true`, `prompts=["A person walks forward.","A person jumps over an obstacle."]`, `segment_frames=[30,30]`, `num_transition_frames=5`, `frames=60` | `multi_prompt=true`, `prompts=[]`, `segment_frames=[30,30]`, `num_transition_frames=5` |
| legacy `--out` decode | root_positions (60,3) 720 B, local_rotations_xyzw (60,30,4) 28,800 B, finite | same |
| seam continuity (root step frame 29→30 vs median step) | 0.0196 m vs median 0.0337 m | 0.0107 m vs median 0.0389 m |
| constraint influence (max abs feature diff vs unconstrained run) | — | 4.62 (conditioning active) |
| root2d target error at joined frames 20 / 45 (constrained vs unconstrained) | — | 0.284 / 0.208 m vs 0.531 / 1.504 m |
| `nb=1` regression run | — | 88,560 B finite, seam step 0.118 m (upstream `alpha=[1]` keeps previous frames; no 0.5/0.5 blend artifact) |
| 1-segment multi vs single-prompt | — | **byte-identical** `features.f32` (sha256 `4a137d31…ed1`) |
| Python replay | posed joints (60,77,3) finite, Kimodo NPZ + SOMA BVH (147,725 B) + demo example dir | — |

## 7. API / determinism / batching checks

| Check | Command | Result |
|---|---|---|
| Single-prompt batch=1 bit-identity (pre-T8b baseline hash) | `kmd-generate SMPLX - --embedding E --frames 16 --steps 2 --seed 7 --features-out ...` twice | `features.f32` sha256 = `b5b0a0d90e3001b142ec7395ea5ea51312e33370eee02f48f4fc59d3d54c7edd` both runs; identical `meta.json`; equals the pre-T8b reference hash → no regression |
| Deterministic noise injection | `--noise-file` (1×16×273 f32) with seed 7 and seed 123 | identical `features.f32` sha256 `7500b2211d465fc6dc6bb4b4f50ef9748dbf13149b834bc2dc4ee4eeaadf9135` (seed is ignored when noise is supplied, as documented) |
| num_samples > 1 real run | `--num-samples 2 --frames 24 --steps 2` | `features_00.f32`/`features_01.f32` each 26,208 B, finite, different samples; per-sample `meta_XX.json` |
| Variable-length batch | `--num-frames 8,16 --num-samples 2` | sample files 8,736 B (8 frames) and 17,472 B (16 frames); per-sample meta frames 8/16 |
| C API weight path | `kimodo-capi-test MOTION.gguf TEXT.gguf` (Debug build) | PASS in 281 s: load model + text encoder, `kimodo_generate_embedding` (2 frames) and `kimodo_generate` (text prompt) both produce finite motion |
| C++/C API ABI | `kimodo-capi-test` ABI assert + `kimodo-integration-capi-features-test` | ABI v1 unchanged; additive plus structs verified |

## 8. How to reproduce

```sh
REPO=$(pwd); BUILD=/path/to/kimodo-build; BUILD_DEBUG=/path/to/kimodo-build-debug; DATA=/path/to/kimodo-data; OUT=/path/to/out
# 1. Release + Debug builds as in §2 (point the KIMODO_* cache vars at local GGUFs/fixtures)
# 2. model-free tests
ctest --test-dir "$BUILD" -R 'constraint|integration|diffusion|converter|quantization' --output-on-failure
# 3. Python vendored stack + bridge (vendor tests + bridge CLI tests)
python -m pytest python/tests -q
# 4. independent parity harness (no weights needed)
tests/parity/run_parity.sh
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
| **Not verified on this host** (reviewer “could not verify” list) | Vulkan/GPU backend path; x86_64 `MotionCorrection` build (source textually untouched, only aarch64 compiled here); thread-safety/concurrency stress of concurrent generation on one model (mutexes present, not stress-tested); upstream checkpoint config values (`use_text_mask`/`num_text_tokens`) not in the repo — the text-mask conclusion relies on the documented released-config assumption; **no `install()`/`export()` rules exist anywhere in the repository** (pre-existing in the kimodo.cpp baseline, so installation/consumption sanity could not be assessed and is out of scope). |
| Model files, fixtures, build dirs | Never committed; downloaded/generated locally. |

## 10. Provenance of the evidence in this file

- C++ ctest results: §3 (transcripts captured from `ctest --output-on-failure`).
- Parity: §4 (generated by `tests/parity/run_parity.sh`, report committed).
- Condition sha256s: §5 (computed from `--condition-out` vs `kmd-constraint-dump`).
- E2E numbers: §6, §7 (measured on the verified host; commands reproduced in §8).
- Model/artifact hashes: §1 (independent `sha256sum` verification).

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
   verified (no-ggml ctest: 17/17 PASS).
8. **Python vendoring**: byte-identical apart from the documented `assets.py` /
   `stats.py` shim / `__init__` / `optional_deps` changes, plus the MotionCorrection
   corruption repairs and the aarch64 shim; the x86 path is untouched; the
   minimal-change policy holds.
9. **Baseline refactor evidence**: no-GGML configure+build OK; `ctest` 17/17 PASS.

### 11.2 Could not be verified by the reviewer (covered elsewhere or residual)

| Item | Coverage / status |
|---|---|
| Weight-dependent numeric parity of masked-attention bias, cached-graph reuse and two-stage CFG outputs with real weights | Reviewer had no model access; covered by the T11 E2E runs in §6–§7 and the Debug weight-dependent ctests (§3.2). |
| Vulkan/GPU backend path | Not built on this host (no GPU/Vulkan SDK); CPU-only acceptance. |
| x86_64 `MotionCorrection` build | Source textually untouched; only the aarch64 build was compiled here (upstream x86 path is the unchanged baseline). |
| Python vendored stack end-to-end execution | Reviewer did a static diff only; covered by `python -m pytest python/tests -q` and the E2E runs above. |
| Thread-safety/concurrency stress of generation on one model | Mutexes present, not stress-tested. |
| T8b in-flight files (`src/model.cpp`, `src/generate.cpp`, `src/sequence.cpp`) | Excluded from the review because T8b was landing concurrently; the T8b tests + §6.5 E2E cover them. |
| Real upstream checkpoint config values (`use_text_mask`, `num_text_tokens`) | Not in the repo; the text-mask conclusion relies on the documented released-config assumption. |
| `install()`/`export()` rules | **No install/export rules exist anywhere in the repository** (pre-existing in the kimodo.cpp baseline) — installation/consumption could not be assessed; out of scope for this port. |

Review nits reported: the `src/constraint` target uses `-Wall -Wextra -Wpedantic` while
the project target also uses `-Wconversion -Wshadow` (consistency only, non-blocking);
the review MAJOR items (JSON numeric-overflow exception escape, nested-array stack depth
guard, C-API batched-embedding contract wording) were fixed before the final build; the
documented K15 batched-wrapper scope is shared-batch only (this document and
FEATURE_PARITY.md state that explicitly).
