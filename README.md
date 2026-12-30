# kimodo.cpp-plus

**Brought to you by the [LocalAI](https://github.com/mudler/LocalAI) team**, the folks behind LocalAI, the open-source AI engine that runs any model (LLMs, vision, voice, image, video) on any hardware, no GPU required.

[![LocalAI](https://img.shields.io/badge/LocalAI-Run_Locally-orange)](https://github.com/mudler/LocalAI)

**GGML/C++ inference for NVIDIA's [Kimodo](https://github.com/nv-tlabs/kimodo) text-to-motion model — plus the complete upstream constraint and post-processing stack.**

kimodo.cpp-plus is a functional superset of
[kimodo.cpp](https://github.com/localai-org/kimodo.cpp). It keeps the native
GGML/C++ text encoder, denoiser, DDIM sampler and C/C++ APIs, and adds the two
things kimodo.cpp deliberately left out:

1. **General kinematic constraint input in C++** — the seven upstream
   `constraints.json` types (root2d, fullbody, left/right hand, left/right foot,
   end-effector) are turned into the diffusion model's `observed_motion` /
   `motion_mask` conditioning tensors with the exact upstream semantics, and
   fed into the native sampler. All four skeletons are supported
   (`smplx22`, `somaskel30`, `somaskel77`, `g1skel34`), including SOMA 30↔77
   constraint conversion and exact upstream forward kinematics.
2. **The complete upstream Python post-processing / export stack, vendored
   verbatim** — motion-representation inverse, foot-skate and constraint
   correction (`MotionCorrection` C++ extension), SOMA 30→77 output expansion,
   and Kimodo NPZ / AMASS NPZ / SOMA BVH / G1 MuJoCo CSV export. The vendored
   code is unchanged upstream code (SPDX headers preserved); every change is
   recorded in [docs/PARITY_VENDOR_LOG.md](docs/PARITY_VENDOR_LOG.md).

The engineering split is deliberate: **C++ implements only "constraints →
diffusion-model input"**, while every post-processing step is the upstream
Python code carried over as-is. This keeps the sampler fast and the
post-processing numerically identical to NVIDIA's reference implementation.

## What plus adds over kimodo.cpp

| Capability | kimodo.cpp baseline | kimodo.cpp-plus |
|---|---|---|
| Constraint JSON → diffusion conditioning (7 types) | — | C++ (`src/constraint/`), exact upstream port |
| Skeleton FK for constraints (4 skeletons) | partial, transition-path only | `src/constraint/fk.*` + generated skeleton tables |
| SOMA 30↔77 constraint conversion | — | C++ (`src/constraint/skeleton_data.*`) |
| CFG modes | separated only | `nocfg` / `regular` / `separated` (upstream `cfg.py`) |
| Batched `num_samples` + per-sample frame counts | single sample | C++ feature API + CLI |
| Attention padding mask / variable-length batches | — | C++ denoiser |
| Opt-in diffusion perturbations + intermediate snapshot export | — | `src/perturbation.*`, `--perturbation-plan` / `--snapshot-*`; disabled path bit-exact |
| `first_heading_angle` input | internal graph only | C++ API, C API, CLI, Python CLI |
| Raw-feature output contract | raw quat/root f32 only | `features.f32` + `meta.json` (unnormalized `[T, 9+12J]`) |
| Motion-representation inverse | partial decode only | vendored upstream Python (`KimodoMotionRep.inverse`) |
| Post-processing (foot skate, root2d/EE/fullbody correction) | — | vendored upstream `postprocess.py` (with documented multi-constraint merge fix) + `MotionCorrection` extension |
| SOMA 30→77 output expansion + 4→6 foot contacts | — | vendored upstream Python |
| Exports | raw f32 + skeleton-only GLB | Kimodo NPZ, AMASS NPZ, SOMA BVH, G1 MuJoCo CSV, motion conversion CLI |
| Prompt sanitization / meta.json handling / model registry | — | vendored upstream helpers + `kimodo_plus` bridge |
| Everything kimodo.cpp already had (GGUF loading, text encoder, DDIM, C/C++ APIs, Go demo, quantization tools, GLB viewer) | retained | retained |

## Architecture

```text
            text prompt / precomputed LLM2Vec embedding (4096 f32)
                                   │
                                   ▼
              C++ sampler (ggml backend — unchanged baseline core)
  ┌────────────────────────────────────────────────────────────────────┐
  │ src/constraint/            NEW, pure C++23, no GGML dependency     │
  │   constraints_json.*       constraints.json → 7 constraint sets    │
  │   skeleton_data.*          smplx22 / soma30 / soma77 / g1 tables   │
  │   fk.*                     exact upstream forward kinematics       │
  │   conditioning.*           create_conditions() → observed/mask     │
  │                            ([T, D], D = 9 + 12J, normalized)       │
  ├────────────────────────────────────────────────────────────────────┤
  │ src/denoiser.cpp           two-stage denoiser + CFG nocfg/regular/ │
  │ src/diffusion.cpp          separated + DDIM sampling, pad mask     │
  │ src/model.cpp              batched feature API, constraint plumbing │
  └────────────────────────────────────────────────────────────────────┘
                                   │
                       unnormalized features.f32 [T, D] + meta.json
                                   │
                                   ▼
              Python (repo/python — vendored upstream, unchanged math)
  ┌────────────────────────────────────────────────────────────────────┐
  │ kimodo/            vendored upstream subset                        │
  │   KimodoMotionRep.inverse → local/global rotations + root          │
  │   post_process_motion → MotionCorrection extension (foot skate)    │
  │   output_to_SOMASkeleton77 → 77-joint output, foot contacts 4→6    │
  │   exports/** → Kimodo NPZ / AMASS / SOMA BVH / G1 CSV / convert    │
  │ kimodo_plus/       NEW bridge (no upstream math)                   │
  │   subprocess backend, generate CLI, convert CLI, orchestration     │
  └────────────────────────────────────────────────────────────────────┘
```

Contract details: [docs/CONSTRAINT_INPUT_SPEC.md](docs/CONSTRAINT_INPUT_SPEC.md)
(the normative port spec) and [docs/USAGE.md](docs/USAGE.md) (user guide).

## Build quickstart

Prerequisites: a C++23 compiler (GCC 13+ / Clang 16+), CMake ≥ 3.25, Ninja,
Python 3.10+ and git. Vulkan loader/headers are optional (CPU-only builds do
not need them).

```sh
# 1. GGML is a pinned submodule (commit 8c63e70982c95ceb862e3a1073a2c1beef75d60a).
git submodule update --init --recursive

# 2. Configure + build (CPU-only host: Vulkan OFF).
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DKIMODO_ENABLE_VULKAN=OFF
cmake --build build -j4

# 3. Run the model-free test suite (constraint module + sampler unit tests).
#    (A bare `ctest` also registers the weight-dependent tests; without local
#     GGUFs/fixtures they report SKIP (77), and a present-but-invalid artifact
#     fails — see docs/BUILD.md §6.)
ctest --test-dir build --output-on-failure -R 'constraint|integration|diffusion|converter|quantization'
```

If `github.com` is unreachable or too slow, initialize the same pinned commit
from a mirror (the superproject gitlink stays authoritative — do **not** edit
`.gitmodules`):

```sh
git clone --filter=blob:none --no-checkout https://gitee.com/mirrors/ggml.git "$HOME/ggml-mirror"
git -C "$HOME/ggml-mirror" checkout 8c63e70982c95ceb862e3a1073a2c1beef75d60a
mkdir -p .git/modules
mv "$HOME/ggml-mirror/.git" .git/modules/ggml
printf 'gitdir: ../.git/modules/ggml\n' > ggml/.git
git -C ggml remote set-url origin https://github.com/ggml-org/ggml.git
git submodule status ggml   # must show: " 8c63e70982c95ceb862e3a1073a2c1beef75d60a ggml"
```

CMake presets are available (`cmake --preset release`, `cmake --build --preset release`,
`cmake --preset debug`, `asan-ubsan`, `fuzz`). `build/` trees are git-ignored.

### Constraint-only build (no GGML, no model weights)

The constraint module is pure C++23 and is configured **unconditionally**, so a
checkout with an empty `ggml/` directory still configures and builds the
constraint library, `kmd-constraint-dump`, and the weight-free unit tests
(this is how the parity fixtures are produced in CI):

```sh
cmake -S . -B build-constraint -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-constraint -j4 --target kmd-constraint-dump
# optional: build/run the pure constraint unit tests
cmake --build build-constraint -j4
ctest --test-dir build-constraint --output-on-failure -R 'constraint|integration'
```

The GGML-dependent executables (`kmd-generate`, `kmd-encode`, the text/motion
parity tests) are added only when `ggml/CMakeLists.txt` exists. See
[docs/BUILD.md](docs/BUILD.md) for the full build matrix, aarch64 notes,
optional `MotionCorrection` build, and model download pointers.

### Python environment

```sh
pip install -e python/                     # vendored upstream stack + kimodo_plus bridge
# or a self-contained wheel (bundles the upstream skeleton/demo assets):
pip wheel --no-deps python/ -w dist/ && pip install dist/kimodo_plus-1.0.0-py3-none-any.whl
pip install -e python/MotionCorrection     # optional: C++ post-processing extension
pip install bvhio                          # optional: SOMA BVH import/export
```

The Python **distribution is named `kimodo-plus`**, while the Python package keeps
the upstream name `kimodo` (every vendored module imports it). Do not install it
alongside the upstream `kimodo` distribution in the same environment: both
provide the `kimodo` package namespace.

Required pins/reasons on the verified host: **numpy < 2** (torch 2.2 CPU is
built against numpy 1.x — numpy 2 breaks `torch.from_numpy`), **scipy ≥ 1.14**
(upstream `exports/mujoco.py` uses `Rotation.from_quat(..., scalar_first=True)`),
torch 2.2 CPU. Details in [docs/BUILD.md](docs/BUILD.md).

## Quick start

### (a) Constraint conditioning parity CLI — no weights needed

`kmd-constraint-dump` builds the exact `observed_motion` / `motion_mask`
tensors the sampler consumes, and writes raw f32 buffers for inspection and
parity tests:

```sh
build-constraint/src/constraint/kmd-constraint-dump \
  --skeleton somaskel30 \
  --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
  --frames 95 \
  --normalize \
  --fk-dump \
  --out out/constraint-dump

# → out/constraint-dump/observed.f32   [95 * 369] f32 (normalized)
#   out/constraint-dump/mask.f32       [95 * 369] 0/1
#   out/constraint-dump/meta.json      dims, mask count, stats, sha256
#   out/constraint-dump/fk/<i>/...     per-constraint FK intermediates
```

Use `--stats stats.json` with real GGUF statistics
(`{"global_root": {"mean": [5], "std": [5]}, "body": {"mean": [D-5], "std": [D-5]}}`)
for exact checkpoint-parity numbers; without it a documented deterministic
synthetic statistics recipe is used, so fixtures are dependency-free. The same
conditioning path is exercised by
`tests/constraint/*_test.cpp` and `tests/parity/gen_reference.py`.

### (b) C++ constraint-conditioned generation

`kmd-generate` takes the motion GGUF and text bundle as positional arguments
and accepts constraints, CFG parameters, and raw-feature output as flags:

```sh
build/kmd-generate \
  path/to/kimodo-soma-rp-v1.1-f32.gguf \
  path/to/Llama-3-Kimodo-Q8_0.gguf \
  --text "A person picks up an object in front of them." \
  --frames 150 --steps 100 --seed 42 \
  --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
  --features-out out/pickup/features \
  --out out/pickup/native \
  --stats-out out/pickup/stats.json

# → out/pickup/features/features.f32   unnormalized [150, 369] f32, row-major
#   out/pickup/features/meta.json      format "kimodo-motion-features-v1"
#   out/pickup/native/root_positions.f32, local_rotations_xyzw.f32
```

Useful variations (run `kmd-generate --help` for the full list):

```sh
# CFG modes / weights (default: separated 2.0 / 2.0)
build/kmd-generate MODEL.gguf TEXT.gguf --text "walk" --frames 150 --cfg-type regular --cfg-weight 2.0
build/kmd-generate MODEL.gguf TEXT.gguf --text "walk" --frames 150 --cfg-type nocfg

# Several samples with per-sample frame counts; output is features_00.f32 … + meta_00.json …
build/kmd-generate MODEL.gguf TEXT.gguf --text "jump" --num-frames 120,150 --num-samples 2 --features-out out/features

# Dump the normalized conditioning tensors exactly as the sampler sees them
build/kmd-generate MODEL.gguf - --embedding emb.f32 --frames 95 \
  --constraints constraints.json --condition-out out/condition --steps 1

# Precomputed 4096-float LLM2Vec embedding instead of text ("-" = no text bundle)
build/kmd-generate MODEL.gguf - --embedding embedding.f32 --frames 150 --features-out out/features

# Real-time DDIM denoising progress on stderr (default auto: on for a TTY,
# silent for pipes/CI; force with --progress[=auto|on|off] or --no-progress,
# or KIMODO_PROGRESS=auto|on|off; stdout and all outputs stay byte-identical)
build/kmd-generate MODEL.gguf - --embedding embedding.f32 --frames 150 --steps 100 \
  --progress on --features-out out/features

# Optional diffusion perturbation plan and raw-F32 intermediate snapshots
# (disabled by default; see docs/USAGE.md section 9.5 for the plan JSON schema)
build/kmd-generate MODEL.gguf - --embedding embedding.f32 --frames 95 --steps 4 \
  --perturbation-plan plan.json \
  --snapshot-steps 3,1,0 --snapshot-stage state_after \
  --snapshot-out out/snapshots --features-out out/features
```

The Python bridge calls exactly this CLI (`--binary` or `$KIMODO_PLUS_CPP`).

### (c) Python — full upstream post-processing and exports

`python -m kimodo_plus.generate` mirrors upstream `kimodo/scripts/generate.py`
and runs the vendored pipeline: features → `KimodoMotionRep.inverse` →
`post_process_motion` (optional) → SOMA 30→77 → exports.

```sh
python -m kimodo_plus.generate "A person picks up an object in front of them." \
  --model kimodo-soma-rp \
  --model-path path/to/kimodo-soma-rp-v1.1-f32.gguf \
  --text-bundle path/to/Llama-3-Kimodo-Q8_0.gguf \
  --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
  --duration 5 --seed 42 \
  --output out/pickup \
  --bvh --save_example_dir
```

`--bvh` requires `bvhio`; post-processing defaults ON for every non-G1 model
(upstream rule) and requires the `MotionCorrection` extension; pass
`--no-postprocess` to skip it. Output defaults mirror upstream: Kimodo NPZ
always, AMASS NPZ for SMPL-X models, G1 MuJoCo CSV for G1 models, BVH for SOMA
with `--bvh`. Use repeatable `--format {kimodo,amass,bvh,g1-csv}` to override.

The same CLI can replay precomputed features **without any model weights**
(useful for CI and for inspecting a C++ run):

```sh
# (after a C++ run that wrote features.f32 + meta.json, see (b))
python -m kimodo_plus.generate "A person picks up an object in front of them." \
  --features out/pickup/features \
  --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
  --output out/pickup/replay --bvh --save_example_dir
```

Console scripts `kimodo-plus-generate` and `kimodo-plus-convert` are installed
as well; `python -m kimodo_plus.generate --help` / `...motion_convert --help`
list the full parameter surface (upstream parameters C1–C15 plus documented
bridge extensions). Multi-prompt (segment) generation is supported by the C++
flag mode (`--multi-prompt` with repeatable `--text`/`--prompt` or
`--embedding`, per-segment `--num-frames` and `--num-transition-frames`) and by
the Python CLI/bridge; per-segment post-processing remains Python-side (see
[Status and limitations](#status-and-limitations)).

### (d) Post-processing and export formats

The Python pipeline delegates every numeric step to vendored upstream code:

| Stage | Upstream code used | Notes |
|---|---|---|
| Feature inverse | `KimodoMotionRep.inverse(is_normalized=False)` | full motion dict: local/global rotations, posed joints, root positions, smooth root, foot contacts, heading |
| Post-processing | `kimodo.postprocess.post_process_motion` + `MotionCorrection` extension | foot-skate cleanup, root2d trajectory correction, fullbody/EE constraint correction; scoped order-independent multi-constraint target merge (PARITY_VENDOR_LOG §3.10); `root_margin=0.04`, `contact_threshold=0.5`; disabled by default for G1 (upstream CLI rule) |
| SOMA expansion | `SOMASkeleton30.output_to_SOMASkeleton77` | 30→77 local rotations + FK, foot contacts 4→6 |
| Kimodo NPZ | `kimodo.exports.motion_io` | 8 canonical upstream keys (`local_rot_mats`, `global_rot_mats`, `posed_joints`, `posed_joints_norootpos`, `root_positions`, `smooth_root_pos`, `foot_contacts`, `global_root_heading`), 30 fps resampling |
| AMASS / SMPL-X NPZ | `kimodo.exports.smplx` | `trans`, `root_orient`, `pose_body`, `pose_hand`, `betas`, fps, Y-up/Z-up handling |
| SOMA BVH | `kimodo.exports.bvh` | needs `bvhio`; rest-pose standard-T-pose option |
| G1 MuJoCo CSV/qpos | `kimodo.exports.mujoco` | 36-column qpos; real-robot 1-DoF projection available |
| Format conversion CLI | `kimodo.exports.motion_convert_lib` | `kimodo`, `amass`, `soma-bvh`, `g1-csv`; `kimodo-plus-convert` / `python -m kimodo.scripts.motion_convert` |

## Constraints JSON in one minute

The upstream schema is a JSON array of constraint objects; the seven types are
`root2d`, `fullbody`, `left-hand`, `right-hand`, `left-foot`, `right-foot`,
`end-effector`:

```json
[
  {"type": "root2d", "frame_indices": [0, 30, 60],
   "smooth_root_2d": [[0.0, 0.0], [0.4, 0.1], [0.9, 0.2]]},
  {"type": "left-hand",
   "frame_indices": [40],
   "local_joints_rot": [[[0.0, 0.0, 0.0], "... [J,3] axis-angle ..."]],
   "root_positions": [[0.0, 0.95, 0.0]]}
]
```

The full field reference, per-type examples, skeleton keys, the 3-component
`smooth_root_2d` quirks and edge-case behaviour are in
[docs/USAGE.md](docs/USAGE.md#2-constraintsjson-schema) and the normative
[docs/CONSTRAINT_INPUT_SPEC.md](docs/CONSTRAINT_INPUT_SPEC.md). Constraint
JSON can be authored against the session skeleton (30/34/22) or the 77-joint
SOMA presentation skeleton; 30↔77 conversion is handled by both sides.

Overlapping constraints that write different values to the same frame/feature
cell follow the upstream-compatible default `upstream_last_wins` (last JSON
entry; bit-exact upstream conditioning) or the opt-in
`deterministic_priority` policy (`--constraint-conflict-policy priority` /
`KIMODO_CONSTRAINT_CONFLICT_POLICY=priority`), which applies the same
rank/name/joint_names/payload-digest order as Python post-processing so both
paths pick the same winner independent of JSON order.  Structured conflict
diagnostics are available in C++/C APIs and CLI metadata; see USAGE §9.3 and
CONSTRAINT_INPUT_SPEC §7.3/§9.4.

## C and C++ APIs

- C++ API: [include/kimodo/kimodo.hpp](include/kimodo/kimodo.hpp) —
  `kimodo::model::load`, legacy single-sample `generate_text` /
  `generate_embedding` / `generate_text_sequence`, and the plus additions
  `generate_text_features` / `generate_embedding_features` /
  `generate_text_with_constraints` / `generate_embedding_with_constraints` /
  `build_constraint_condition` / `decode_features`, returning
  `kimodo::motion_features`.
- C API: [include/kimodo/kimodo_capi.h](include/kimodo/kimodo_capi.h) — stable
  ABI v1 is unchanged; plus adds `kimodo_feature_options`,
  `kimodo_motion_features`, `kimodo_generate_features`,
  `kimodo_generate_text_features`, `kimodo_generate_constraints` and metadata
  getters. Existing structs/functions keep their v1 layout.
- Minimal examples: [docs/USAGE.md](docs/USAGE.md#7-c-api-example).

## Models and weights

Ready-to-run native GGML weights are published under the Hugging Face
`LocalAI-io` organisation (not GitHub's `localai-org`). The reusable
[Llama-3-Kimodo-GGML](https://huggingface.co/LocalAI-io/Llama-3-Kimodo-GGML)
text encoder is separate from the four redistributable motion repositories,
each of which preserves a one-to-one relationship to its NVIDIA upstream:

- [Kimodo-SOMA-RP-v1.1-GGML](https://huggingface.co/LocalAI-io/Kimodo-SOMA-RP-v1.1-GGML)
- [Kimodo-SOMA-SEED-v1.1-GGML](https://huggingface.co/LocalAI-io/Kimodo-SOMA-SEED-v1.1-GGML)
- [Kimodo-G1-RP-v1-GGML](https://huggingface.co/LocalAI-io/Kimodo-G1-RP-v1-GGML)
- [Kimodo-G1-SEED-v1-GGML](https://huggingface.co/LocalAI-io/Kimodo-G1-SEED-v1-GGML)

```sh
scripts/download_gguf_weights.sh --output "$PWD" --model soma-rp-v1.1 --model g1-rp-v1
```

Q8_0 is the default text encoder; pass `--text-quantization` with `bf16`,
`q8_0`, `q6_k`, `q5_k`, `q4_k`, or `q4_k_m` to install another level.
The installer verifies each published manifest and SHA-256 hashes. Use
`--motion-only` when supplying a precomputed 4096-float LLM2Vec embedding.
SMPL-X RP is deliberately absent from the published-weight installer: its
internal-R&D licence prohibits distributing derivative models, so it must be
converted locally after the user obtains the upstream checkpoint under its
gated terms.

The motion GGUFs use these session skeletons: SOMA → 30 joints (D = 369), G1 →
34 joints (D = 417), SMPL-X → 22 joints (D = 273). SOMA outputs are expanded to
77 joints in Python before export, as upstream does.

Network tip: when `huggingface.co` is unreachable, set
`HF_ENDPOINT=https://hf-mirror.com` (the download script honours it). Model
weights are **not** redistributed by this repository.

## Platform notes

| Topic | Detail |
|---|---|
| **aarch64 / ARM64** | The vendored `MotionCorrection` extension is x86-SSE C++ upstream. It builds on aarch64 through a vendored MIT-licensed [sse2neon](https://github.com/DLTcollab/sse2neon) header (v1.9.1) plus a small `_mm_permutevar_ps` shim and an aarch64 CMake flag branch; the x86 build path is unchanged. Post-processing was verified end-to-end on aarch64. See [docs/PARITY_VENDOR_LOG.md](docs/PARITY_VENDOR_LOG.md) §3.6–3.8 and [python/MotionCorrection/AARCH64.md](python/MotionCorrection/AARCH64.md). |
| **numpy < 2** | torch 2.2.0 CPU wheels are built against numpy 1.x; numpy 2 breaks `torch.from_numpy` with `TypeError: expected np.ndarray (got numpy.ndarray)`. The Python package pins `numpy>=1.24,<2`. |
| **scipy ≥ 1.14** | needed by vendored `kimodo/exports/mujoco.py` (`Rotation.from_quat(..., scalar_first=True)`); upstream's own requirement (`scipy>=1.10`) under-specifies it. |
| **torch 2.2 stats shim** | vendored `kimodo/motion_rep/stats.py` guards `torch.compiler.is_compiling()` (added in torch 2.3) with a one-line fallback; eager-mode numerics are unchanged. |
| **CPU-only hosts** | Configure with `-DKIMODO_ENABLE_VULKAN=OFF`; all tests and the Python pipeline run on CPU. The GGML CPU backend uses the host's NEON/FMA (aarch64) or AVX (x86) kernels. |
| **RAM** | The 8B text encoder (Q8_0 monolith) is ~8.1 GB of weights; the library/CLI default streams it in bounded 8-layer GGML graphs (~2–4 GB resident) and `KIMODO_TEXT_LAYER_CHUNK=1..32` tunes that on small hosts. Motion models need ~1–2 GB. Constraint conditioning, parity fixtures and the Python post-processing stack need no text model at all. |

## Status and limitations

**Audit-fix commit (2026-12-20).** The verification numbers below for
the issue #1 audit-fix tree are historical; the audit-fix changes from the
2026-12-20 multi-agent pass were committed to `main` on 2026-12-20 on top of
`74d63db`, together with the legal/attribution completion. The latest
verification — evidence-chain v2 (source-tree fingerprint, valid on dirty
trees), full ctest with real weights, parity re-run, Python suite, constraint
matrix and masked-cache benchmark — is recorded in
[docs/ACCEPTANCE.md](docs/ACCEPTANCE.md) §14 and [docs/PROFILING.md](docs/PROFILING.md).

**Post-processing follow-up (2026-12-19; re-verified 2026-12-20).** The Python
post-processing target merge was fixed so overlapping end-effector constraints no
longer overwrite each other's limb targets (`docs/PARITY_VENDOR_LOG.md` §3.10).
On the committed audit-fix tree: Python suite **279 passed / 5
skipped**, parity harness **86/86 top-level checks PASS, 0 failed, 0 skipped**
(1410 individual assertions; evidence regenerated in `tests/parity/REPORT.md`
and `tests/parity/results.json` v2) and `check_report.py` **PASS**; full
details in [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md) §14.

**Release status.** The functional snapshot of kimodo.cpp-plus is on `main`
(commit `006da64`, on top of kimodo.cpp `75ed52d`), followed by the
release-validation commit, the post-audit fix commits and `74d63db`.  On the
committed audit-fix tree (2026-12-20, aarch64 CPU host, real
SMPLX/SOMA/G1 + Q4_K text + reference fixture): parity harness **86/86 PASS,
0 failed, 0 skipped** (1410 assertions); full real-weight ctest **67 passed /
1 skipped of 68** (the skip is the host-blocked captured-8B fixture test);
constraint/integration subset **45/45 pass**; constraint-only ctest **22 passed /
1 skipped of 23**; default-config ctest **50 passed / 0 failed / 18 skipped of
68** (designed SKIP-77 artifact tests); Python suite **279 passed / 5 skipped**.
Earlier tree measurements (43/43, 56/1, etc.) remain historical records for the
trees named in [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md) §3, §6 and §13; §14 is
the current verification.

Implemented and verified on this branch:

- Constraint conditioning: **C++ vs upstream Python parity**. Four skeletons ×
  the 10 upstream demo constraint files + synthetic all-7-type cases, SOMA
  30↔77 conversion, duplicate-frame semantics, normalization: observed/mask
  compared element-wise against the vendored upstream stack and an independent
  numpy oracle. The parity harness reports **86/86 top-level checks PASS** (30
  conditioning cases with observed raw ≤ 4.77e-07, normalized ≤ 7.75e-07,
  oracle ≤ 5.96e-07 and bit-identical masks, 120 `crop_move` per-segment crops
  compared with upstream Python, T5-golden recomputation at 0.0 vs committed,
  CLI error/edge paths, Python pipeline, phase-2 static parity and the
  real-GGUF feature pipeline). It covers these surfaces only, not the
  complete sampler against the upstream PyTorch model. Harness:
  [tests/parity/](tests/parity/) — evidence in
  [tests/parity/REPORT.md](tests/parity/REPORT.md) and
  [tests/parity/results.json](tests/parity/results.json) (public format v2
  with tested commit/dirty state and a source-tree fingerprint; re-generated
  on the committed audit-fix tree, see docs/ACCEPTANCE.md §14).
- C++ unit/integration tests for the constraint module and the new sampler
  features (`ctest -R 'constraint|integration'`: **45/45 pass** on the full
  real-weight build, including new CFG-dedup, text-embedding, backend-env,
  masked-cache and CLI-hardening regressions; constraint-only ctest **22 passed /
  1 skipped of 23**; default-config ctest **50 passed / 18 skipped of 68** with
  designed SKIP-77 artifact tests).  Real-weight constrained generation
  (`--constraints --condition-out`, features, post-processing) is verified for
  SOMA, SMPLX and G1 in parity section 6.
- Real-time DDIM denoising progress (stderr only): auto-on for TTY stderr,
  auto-off for pipes/CI/server, explicit `--progress[=auto|on|off]` /
  `--no-progress` / `KIMODO_PROGRESS=auto|on|off` with flag-over-env
  precedence. One O(1) update per denoising step boundary (single, batched,
  multi-sample, multi-prompt/sequence paths); stdout and all output artifacts
  are byte-identical with progress off or on (synthetic CLI test plus
  SMPLX/SOMA/G1 real-weight `cmp`/sha256 verification; overhead measurement in
  [docs/PROFILING.md](docs/PROFILING.md), user guide in
  [docs/USAGE.md](docs/USAGE.md#92-denoising-progress-display)).
- C++ → Python feature contract: a C++ `--constraints --condition-out` run
  produced conditioning buffers **bit-identical** to `kmd-constraint-dump`
  for the same input on all three real models, and the Python bridge
  decoded/exported C++ features end-to-end.
- Host-real-model runs (local converted GGUFs, real 8B text encoder): the
  **text-prompt path** was validated end-to-end with constraints, post-processing
  and exports; a SOMA-RP demo case produced Kimodo NPZ, SOMA BVH and a demo
  example dir (post-process constraint error 136 mm → 1.97 mm before/after);
  the SMPL-X model produced Kimodo NPZ + AMASS NPZ (root2d error 284 mm →
  36.5 mm after post-processing); G1 produced Kimodo NPZ + MuJoCo CSV. Multi-
  prompt (text and embedding, with user constraints) also verified. Full numbers,
  commands and residuals: [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md).
- Vendored Python stack + bridge suite (inverse / postprocess / 30→77 / all
  exports / CLIs, including the security/hardening regressions): **279 passed,
  5 skipped** with `python -m pytest python/tests -q` on the committed
  audit-fix tree (the skips are the optional-dependency degradation case and the
  opt-in real-binary / real-weights modules when their environment variables
  are not set).  Numeric evidence: [python/SMOKE_TEST.md](python/SMOKE_TEST.md);
  bridge test map: [python/README_BRIDGE.md](python/README_BRIDGE.md) §10.

Remaining gaps / known limitations (full list in
[docs/ACCEPTANCE.md](docs/ACCEPTANCE.md) §9):

- **Text-encoder (LLM2Vec 8B) reference parity is not feasible on the
  CPU-only 11 GB development host** — capturing the upstream 8B forward
  fixtures needs ≥ 16 GB RAM / a GPU/CI machine. The native text path is
  nevertheless exercised end-to-end against the real monolithic text bundle
  (see above); model-free C++/Python parity and all constraint/post-processing
  parity are unaffected.
- **Per-segment post-processing** of multi-prompt runs is Python-only: the C++
  flag mode runs upstream `_multiprompt` with `post_processing=False`
  semantics, and the Python pipeline post-processes the whole stitched
  sequence. Multi-prompt with user constraints itself is implemented in C++.
- **Vulkan/GPU and x86_64 acceptance** were not verified on the aarch64
  CPU-only host; the x86 sources are unchanged and the CPU backend is fully
  tested.
- **Weight-dependent C++ tests** (`kimodo-*-parity`, `kmd-generate` smoke)
  require local GGUFs/fixtures and are skipped/omitted when those are absent;
  they are not part of the model-free quickstart.
- Not-upstream extras from kimodo.cpp (skeleton-only GLB viewer demo, text
  quantization tooling, Go demo) are retained but are not counted as upstream
  parity.

## Documentation map

| Document | Contents |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | User guide: constraints JSON schema + examples, skeleton keys, `kmd-constraint-dump`, feature-file format, C++/C API examples, Python pipeline, diffusion perturbation/snapshot export (§9.5), troubleshooting |
| [docs/BUILD.md](docs/BUILD.md) | Prerequisites, ggml pin/mirror recipe, CMake options/presets, CPU/aarch64 notes, optional `MotionCorrection` build, Python env, test matrix, model downloads |
| [docs/CONSTRAINT_INPUT_SPEC.md](docs/CONSTRAINT_INPUT_SPEC.md) | Normative C++ port spec (exact upstream semantics, layouts, formulas) + final implementation status |
| [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md) | Final acceptance report: test matrix, real-model E2E numbers, parity evidence, residuals/limitations |
| [docs/FEATURE_PARITY.md](docs/FEATURE_PARITY.md) | Upstream feature inventory → implementation location → status → test evidence |
| [docs/PARITY.md](docs/PARITY.md) | Vendored-code policy + summary of every vendored change |
| [docs/PARITY_VENDOR_LOG.md](docs/PARITY_VENDOR_LOG.md) | Detailed vendoring audit trail (hashes, shims, repairs) |
| [docs/PLAN.md](docs/PLAN.md) | Architecture, task ownership, final task status |
| [python/README.md](python/README.md) | Vendored Python package layout/provenance |
| [python/README_BRIDGE.md](python/README_BRIDGE.md) | Python bridge architecture, CLI contract, bridge tests |
| [python/SMOKE_TEST.md](python/SMOKE_TEST.md) | Vendored Python numeric evidence report |
| [tests/parity/README.md](tests/parity/README.md) | One-command parity harness documentation |
| Baseline docs | [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md), [docs/PROFILING.md](docs/PROFILING.md), [docs/QUANTIZATION.md](docs/QUANTIZATION.md), [docs/docker_portainer.md](docs/docker_portainer.md), [PORTING.md](PORTING.md) |

## The original kimodo.cpp demo and tooling (retained)

After building the release/debug preset and downloading the native GGUF bundle:

```sh
go run ./demo -addr 0.0.0.0:8094
```

Open `http://localhost:8094`. The left sidebar contains the prompt and a
persistent history plus motion-model and text-encoder-quantization selectors;
choosing a previous animation restores its prompt and encoder choice for a new
generation. Every successful animation also writes a standalone
`animation.glb` beside its raw streams, for example
`demo-output/<animation-id>/animation.glb` (selected animated node hierarchy,
no mesh), ready to copy into a Three.js project. It is also available from
`/api/animations/<animation-id>/animation.glb` while the demo is running.

The demo keeps all 32 layers of its default Q8 text encoder in VRAM for maximum
throughput, while executing them as bounded eight-layer GGML graphs; library
and command-line callers retain the lower-memory eight-layer default. Set
`KIMODO_TEXT_LAYER_CHUNK=1..32` to tune VRAM use and
`KIMODO_TEXT_RESIDENT_LIMIT_MIB` to enforce a VRAM-safe bundle-size ceiling.
Profiling controls and optimization targets: [docs/PROFILING.md](docs/PROFILING.md).
Quantisation comparisons: [docs/QUANTIZATION.md](docs/QUANTIZATION.md) and the
demo's `--comparisons` option (comparison view at
`http://localhost:8094/compare`). Docker deployment:
`docker compose up --build` (see [docs/docker_portainer.md](docs/docker_portainer.md)).

The text encoder is still LLM2Vec Llama-3 8B, quantized with the same tooling
as before (`kmd-quantize-text`, `kmd-pack-text`); the motion denoiser now also
accepts user constraints and can emit raw features for the Python stage.
Prompt embeddings use a bit-exact bounded cache (in-memory by default;
`KIMODO_TEXT_EMBEDDING_CACHE=disk` plus `KIMODO_TEXT_EMBEDDING_CACHE_DIR` adds
a persistent per-key cache) so repeated prompts, multi-prompt segments and
server requests can skip the encoder; see [docs/USAGE.md](docs/USAGE.md) §9.4.

## Repository layout (plus additions)

```text
src/constraint/          C++ constraint module (skeleton data, FK, JSON, conditioning, dump CLI)
src/denoiser.cpp …       constraint-conditioned sampling, CFG modes, padding mask (extended)
python/kimodo/           vendored upstream Python subset (post-process/inverse/exports)
python/MotionCorrection/ vendored upstream C++ post-processing extension (aarch64 shim)
python/kimodo_plus/      new bridge: generate/convert CLIs + pipeline orchestration
assets/skeletons/        vendored Apache-2.0 skeleton data (4 skeletons)
assets/demo/examples/    vendored upstream demo cases (constraints/meta/motion)
tests/constraint/        pure C++ unit tests for the constraint module
tests/integration/       weight-free sampler/CFG/padding/CLI tests
tests/parity/            independent C++ vs upstream-Python parity harness
docs/                    this documentation set
```

## License

The C++ port and its original tooling are licensed under Apache-2.0; see
[LICENSE](LICENSE). New source files authored for kimodo.cpp-plus carry the
LocalAI authors copyright under Apache-2.0; files that port NVIDIA Kimodo code
(the `src/constraint/` module) also carry an explicit NVIDIA Kimodo derivation
notice. GGML and the model weights retain their respective licences.

Vendored upstream code (Python subset, `MotionCorrection` extension, skeleton
and demo assets) is Apache-2.0 licensed NVIDIA Kimodo code, copied with SPDX
headers preserved; see [NOTICE](NOTICE), [assets/README.md](assets/README.md) and
[docs/PARITY_VENDOR_LOG.md](docs/PARITY_VENDOR_LOG.md).

The `ggml` submodule is pinned to the MIT-licensed fork
[hiijj541/ggml](https://github.com/hiijj541/ggml) (`kimodo-cpu-opt`, commit
`84fc743`, based on upstream ggml v0.20.2 `8c63e709`) with a bit-exact ARM64
CPU optimization patch; the fork provenance and changed files are recorded in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md). The complete MIT license texts for ggml
and for the aarch64 portability header `python/MotionCorrection/src/cpp/Math/sse2neon.h`
(sse2neon v1.9.1, DLTcollab) are shipped in `third_party/ggml/LICENSE.MIT` and
`third_party/sse2neon/LICENSE.MIT` (and copied into the container image and
CMake install tree under `licenses/`).

| Motion checkpoint | Upstream terms | Commercial use |
| --- | --- | --- |
| Kimodo-SMPLX-RP-v1 | [NVIDIA Internal Scientific Research and Development Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-internal-scientific-research-and-development-model-license/) | No; internal, non-production R&D only; derivative model redistribution is prohibited |
| SOMA RP/SEED v1.1 | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | Permitted by the model licence |
| G1 RP/SEED v1 | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | Permitted by the model licence |

The SMPL-X warning is about NVIDIA's trained Kimodo checkpoint, not the mere
fact that its output uses an SMPL-X-shaped 22-joint hierarchy. Converting that
checkpoint to GGUF is a new runtime representation of the same weights and does
not replace its licence. Skeleton names, parent links, and the Apache-2.0 port
source do not by themselves make the SOMA or G1 checkpoints non-commercial.
The SMPL-X Hugging Face metadata, model card, and access terms identify the
internal-R&D licence; treat those restrictive terms as controlling even though
an apparently inconsistent `LICENSE` file has also appeared in that upstream
repository.

The text bundle includes converted Meta Llama 3 material and retains its
separate terms. Review every selected model card before downloading or
redistributing.
