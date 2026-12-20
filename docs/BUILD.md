# Build and environment guide (kimodo.cpp-plus)

Status: current for the plus branch. This document covers everything needed to
go from a clean checkout to (a) the model-free constraint/parity stack, (b) the
full GGML sampler with downloaded weights, and (c) the Python
post-processing/export pipeline. It intentionally contains **no credentials**;
download steps assume the user's own Hugging Face authentication where
required.

## 1. Prerequisites

| Component | Minimum / tested version | Needed for |
|---|---|---|
| C++ compiler | GCC 13.3 / Clang 16+ (C++23) | C++ library, CLIs, tests |
| CMake | 3.25 (tested 4.5.1) | all builds |
| Ninja | 1.11 (tested 1.13.2) | recommended generator |
| Git | any recent | checkout + ggml submodule |
| Python | 3.10+ (tested 3.12.3) | Python post-processing/export stack and tests |
| numpy | **1.24 – 1.x** (tested 1.26.4) | Python stack |
| torch | 2.2 CPU (tested 2.2.0) | Python stack |
| scipy | **≥ 1.14** (tested 1.14.1) | Python stack (MuJoCo export) |
| einops | ≥ 0.7 (tested 0.8.2) | vendored motion-rep modules |
| pybind11 | ≥ 2.10 (tested 3.1.0) | optional `MotionCorrection` extension |
| Eigen3 | 3.4 (apt `libeigen3-dev`) | optional `MotionCorrection` extension |
| bvhio (+PyGLM, SpatialTransform) | tested 1.5.4 | optional SOMA BVH export |
| Go | ≥ 1.18 (not installed on the verified host; static check) | optional local web demo (`demo/`) |
| Vulkan loader/headers | optional | Vulkan backend (CPU-only hosts skip it) |

**Python version pins are not cosmetic.** torch 2.2.0 CPU wheels are built
against numpy 1.x: with numpy ≥ 2, `torch.from_numpy()` raises
`TypeError: expected np.ndarray (got numpy.ndarray)`. The editable install
declares `numpy>=1.24,<2` so a plain `pip install -e python/` cannot upgrade
it. scipy must be ≥ 1.14 because vendored upstream
`kimodo/exports/mujoco.py` calls
`scipy.spatial.transform.Rotation.from_quat(..., scalar_first=True)`, an API
added in 1.14 (upstream's `scipy>=1.10` is too loose). On aarch64 CPU hosts
these are the wheels verified in
[docs/PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md) §5.

## 2. GGML submodule (pinned commit, mirror recipe)

The superproject pins GGML as a gitlink:

```text
path  = ggml
url   = https://github.com/ggml-org/ggml.git
commit= 8c63e70982c95ceb862e3a1073a2c1beef75d60a   (tree 0193983b8b3cfaf1c3355e270b4e508cd49ffc93)
```

Normal initialization:

```sh
git submodule update --init --recursive
git -C ggml rev-parse HEAD    # must be 8c63e70982c95ceb862e3a1073a2c1beef75d60a
```

If `github.com` is unreachable or too slow, populate the **same commit** from a
mirror. The superproject gitlink remains authoritative; do not edit
`.gitmodules` or commit the mirror URL.

```sh
# a) clone a mirror without blobs, then check out the pinned commit
git clone --filter=blob:none --no-checkout https://gitee.com/mirrors/ggml.git "$HOME/ggml-mirror"
git -C "$HOME/ggml-mirror" checkout 8c63e70982c95ceb862e3a1073a2c1beef75d60a

# b) wire it into the repository's submodule machinery
mkdir -p .git/modules
mv "$HOME/ggml-mirror/.git" .git/modules/ggml
printf 'gitdir: ../.git/modules/ggml\n' > ggml/.git
git -C ggml remote set-url origin https://github.com/ggml-org/ggml.git

# c) verify path-for-path consistency with the pinned tree
git submodule status ggml      # " 8c63e70982c95ceb862e3a1073a2c1beef75d60a ggml"
git -C ggml rev-parse 'HEAD^{tree}'
git status --porcelain ggml    # must be empty
```

If the mirror does not advertise the pinned commit, fetch it from any host that
does (`git fetch <url> 8c63e70982c95ceb862e3a1073a2c1beef75d60a`) and repeat
step (b). `KIMODO_GGML_SOURCE_DIR` (CMake cache variable) can point the build at
a GGML source tree outside `ggml/` without touching the submodule.

**Why the pin matters:** GGML is compiled into the runtime and its CMake
options are forced by the superproject (`GGML_BUILD_TESTS=OFF`,
`GGML_BUILD_EXAMPLES=OFF`, `GGML_NATIVE=OFF`, `GGML_VULKAN=${KIMODO_ENABLE_VULKAN}`,
`GGML_BACKEND_DL=OFF`). Mixing GGML versions produces graph/layout mismatches
that the parity tests will catch.

## 3. C++ build

### 3.1 CPU-only release build (recommended)

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKIMODO_ENABLE_VULKAN=OFF
cmake --build build -j4
```

Artifacts (default static build): `build/libkimodo.a`,
`build/src/constraint/libkimodo_constraint.a`, `build/kmd-generate`,
`build/kmd-encode`, `build/kmd-inspect`, `build/kmd-quantize-text`,
`build/kmd-pack-text`, `build/kmd-sample-*`,
`build/src/constraint/kmd-constraint-dump`, plus the test executables.
`kimodo` is a static library by default; configure with
`-DBUILD_SHARED_LIBS=ON` to build `build/libkimodo.so` instead (on Windows,
`kimodo.dll`). The GGML backend libraries are always built shared when GGML is
present; the `BUILD_SHARED_LIBS` setting for GGML does not leak into `kimodo`
on subsequent reconfigures (L-106).

`KIMODO_ENABLE_VULKAN=OFF` is required on hosts without the Vulkan SDK/loader;
the default is `ON`, but the Vulkan backend is only built when GGML provides the
`ggml-vulkan` target.

### 3.2 Presets

```sh
cmake --preset release && cmake --build --preset release
cmake --preset debug   && cmake --build --preset debug
cmake --preset asan-ubsan && cmake --build --preset asan-ubsan
```

Presets write to `build/<preset>/` inside the source tree (git-ignored).
`fuzz` exists but requires Clang/libFuzzer and `KIMODO_BUILD_TESTS=OFF`.
See `CMakePresets.json`.

### 3.3 Constraint-only build (no GGML, no weights)

`src/constraint/` is a pure C++23 module added **unconditionally** by the root
`CMakeLists.txt`, before the `if(EXISTS ggml/CMakeLists.txt)` block. With an
empty/absent `ggml` directory, this still configures and builds the constraint
library, `kmd-constraint-dump`, `kmd-inspect`, the base `kimodo` library, and
all weight-free tests:

```sh
cmake -S . -B build-constraint -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-constraint -j4 --target kmd-constraint-dump
cmake --build build-constraint -j4
ctest --test-dir build-constraint --output-on-failure
```

This is the recommended CI configuration for constraint/conditioning changes:
no model downloads, no GPU, no text bundle.

### 3.4 CMake options (cache variables)

| Option | Default | Meaning |
|---|---|---|
| `KIMODO_BUILD_TESTS` | `ON` | build/register tests |
| `BUILD_TESTING` | `ON` (CTest) | enable test registration/build together with `KIMODO_BUILD_TESTS` (`-DBUILD_TESTING=OFF` skips all tests, including the constraint tests) |
| `KIMODO_ENABLE_VULKAN` | `ON` | build the GGML Vulkan backend when GGML provides it |
| `KIMODO_ENABLE_FUZZERS` | `OFF` | libFuzzer parser targets (Clang only) |
| `KIMODO_GGML_SOURCE_DIR` | `<repo>/ggml` | GGML source tree |
| `KIMODO_ROOT_PARITY_MODEL` | `models/kimodo-smplx-rp-v1-f32.gguf` | F32 motion GGUF used by weight-dependent parity tests |
| `KIMODO_ROOT_PARITY_FIXTURE` | `fixtures/smplx-zero-embedding` | extracted reference fixture directory |
| `KIMODO_LLM_TEXT_BUNDLE` | `generated/llm2vec-text-bundle` | native LLM2Vec text bundle (component directory or monolithic `.gguf`) |
| `KIMODO_LLM_TOKENIZER` | derived from `KIMODO_LLM_TEXT_BUNDLE` | optional explicit tokenizer GGUF override for `kimodo-llm-tokenizer-test`; the derived value is not written into the CMake cache |
| `KIMODO_LLM_TEXT_FIXTURE` | `fixtures/llm2vec-real-prompt` | captured 8B text-encoder fixture |
| `KIMODO_MULTIPROMPT_FIXTURE` | empty | optional extracted multi-prompt fixture directory (raw trajectory parity) |
| `KIMODO_MULTIPROMPT_E2E_MODEL` | `models/kimodo-soma-rp-v1.1-f32.gguf` | SOMA f32 motion GGUF used by the gated multi-prompt E2E test (`KIMODO_ROOT_PARITY_MODEL` = SMPLX also enables its single-prompt regression leg) |
| `BUILD_SHARED_LIBS` | `OFF` | build `kimodo` as a shared library (GGML remains shared when enabled) |

`KIMODO_LLM_TOKENIZER` is resolved at configure time immediately before the
tokenizer test is registered: unless explicitly overridden, a directory
`KIMODO_LLM_TEXT_BUNDLE` yields `<bundle>/tokenizer.gguf` and a monolithic
`<name>.gguf` yields `tokenizer.gguf` in the same directory. Because the
derived path is not cached, creating the bundle later and reconfiguring picks
it up instead of keeping a stale path (M-31).

### 3.5 Installation and CMake package export

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DKIMODO_ENABLE_VULKAN=OFF
cmake --build build -j4
cmake --install build --prefix /tmp/kimodo-install
# or stage into a package root:
DESTDIR=/tmp/kimodo-dest cmake --install build
```

The install tree contains:

- public headers under `include/kimodo/` (`cfg_type.h`, `kimodo.hpp`,
  `kimodo_capi.h`);
- `lib/libkimodo.a` (or `lib/libkimodo.so` with `-DBUILD_SHARED_LIBS=ON`) and
  `lib/libkimodo_constraint.a` (needed to link the static `kimodo` library);
- CLI tools under `bin/`: always `kmd-inspect` and `kmd-constraint-dump`; when
  GGML is built also `kmd-generate`, `kmd-encode`, `kmd-quantize-text`,
  `kmd-pack-text`, `kmd-sample-fixture` and `kmd-sample-embedding`;
- a CMake package under `lib/cmake/kimodo/` (`kimodoConfig.cmake`,
  `kimodoConfigVersion.cmake`, `kimodoTargets.cmake`) exporting
  `kimodo::kimodo` and `kimodo::kimodo_constraint`; consumers can use
  `find_package(kimodo CONFIG REQUIRED)` and link `kimodo::kimodo`.

Third-party trees (`ggml/`, `third_party/`) and test/parity binaries are not
installed. When built with GGML, the installed static `kimodo` library keeps
its GGML dependency out of the export (link the matching GGML libraries from
the build tree separately where the GGML-backed entry points are used), and the
installed CLI tools still need the GGML shared libraries from the build tree
(`build/ggml/src/libggml*.so`) at runtime, for example via `LD_LIBRARY_PATH`,
because third-party libraries are not installed.

### 3.6 Go demo build (optional)

The retained local web demo under `demo/` is a standard-library-only Go
program (the Docker image builds it with `go build -o /app/bin/kimodo-demo
./demo`). Its source uses `any` (introduced in Go 1.18) and no newer language or
standard-library features, so `go.mod` declares `go 1.18`; any Go ≥ 1.18 builds
and tests it offline with no module downloads, including with
`GOTOOLCHAIN=local` (L-110):

```sh
go build -o /tmp/kimodo-demo ./demo
go test ./demo
```

## 4. aarch64 / ARM64 notes

- CPU-only: configure with `-DKIMODO_ENABLE_VULKAN=OFF`; GGML detects ARM
  NEON/FMA kernels at build time.
- Numerical parity: `src/diffusion.cpp`, `src/motion_rep.cpp` and
  `src/sequence.cpp` are compiled with `-ffp-contract=off` on GCC/Clang
  (`/fp:precise` on MSVC), and normalization keeps the multiply and add in
  separate volatile-rounding statements. This prevents aarch64 FMA contraction
  from changing the DDIM/CFG/feature-normalization results by one ulp relative
  to the separate-operations PyTorch reference; integration tests that compile
  those sources directly use the same flag.
- **MotionCorrection** (Python post-processing extension) is x86-SSE C++
  upstream. The vendored copy adds an aarch64 branch:
  `src/cpp/Math/SIMD.h` includes the MIT-licensed `sse2neon.h` (v1.9.1) and
  defines the single missing AVX intrinsic `_mm_permutevar_ps`; the
  `CMakeLists.txt` uses `-Wall -Wextra -O3` instead of `-msse4.1 -mavx` on
  aarch64. The extension builds, imports and passes upstream `run_test.py` on
  the verified aarch64 host. See
  [python/MotionCorrection/AARCH64.md](../python/MotionCorrection/AARCH64.md)
  and [docs/PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md) §3.6–3.8.
- The native `MotionCorrection` build needs Eigen 3.4
  (`apt-get install -y libeigen3-dev`) and pybind11.

## 5. Python environment and optional dependencies

```sh
# required: vendored upstream post-processing stack + kimodo_plus bridge
pip install -e python/
# or a self-contained wheel (bundles the skeleton/demo assets into the package):
pip wheel --no-deps python/ -w dist/
pip install dist/kimodo_plus-1.0.0-py3-none-any.whl

# optional: C++ motion correction (post-processing); also installable from its dir
pip install -e python/MotionCorrection

# optional: BVH export/import
pip install bvhio
```

- Installed console scripts: `kimodo-plus-generate`, `kimodo-plus-convert`
  (plus the vendored `kimodo_convert`).
- Assets resolve from `<repo>/assets` (editable install) or the wheel's bundled
  `kimodo/assets`; override with `KIMODO_ASSETS_DIR=/path/to/assets`.
- Distribution name is `kimodo-plus`; the package namespace stays `kimodo` for
  the vendored imports, so do not co-install the upstream `kimodo` distribution.
- Verification:
  `python -c "from kimodo.skeleton import build_skeleton; print(build_skeleton(30).nbjoints)"`
  → `30`.
- Without the `MotionCorrection` extension, `post_process_motion()` raises the
  upstream `RuntimeError`; pass `--no-postprocess` (or use the library check
  `kimodo_plus.motion.postprocess_available()`) to run inverse+exports only.
  The pure target-extraction regression tests in
  `python/tests/test_11_postprocess_constraints.py` run without the extension;
  the post-processed end-to-end cases in that file skip when it is missing.
- Without `bvhio`, BVH export is unavailable; NPZ/AMASS/CSV still work.

## 6. Running tests

### 6.1 Weight-free (always runnable)

A bare `ctest` also registers the weight-dependent fixture tests below.  Those
return 77 (ctest SKIP) when their local model/fixture/text arguments are absent,
so a clean checkout reports SKIP instead of a vacuous pass or a failure (only a
present-but-invalid model/fixture fails).  Use the model-free filter for a
short clean-checkout run:

```sh
ctest --test-dir build --output-on-failure -R 'constraint|integration'
# plus the baseline model-free unit tests:
ctest --test-dir build --output-on-failure -R 'diffusion|converter|quantization'
```

Weight-free coverage:

| Group | ctest names |
|---|---|
| Constraint module (pure C++) | `kimodo-constraint-math-test`, `kimodo-constraint-skeleton-test`, `kimodo-constraint-fk-test`, `kimodo-constraint-json-test`, `kimodo-constraint-conditioning-test`, `kimodo-constraint-conditioning-golden-test`, `kimodo-constraint-dump-test` |
| Sampler/CFG/padding/feature contract | `kimodo-integration-cfg-test`, `kimodo-integration-cfg-dedup-test` (model-free CFG row deduplication mapping/key/shape), `kimodo-integration-schedule-test`, `kimodo-integration-padding-test`, `kimodo-integration-features-json-test`, `kimodo-integration-gguf-metadata-test`, `kimodo-integration-capi-features-test` (model-free assertions; weight-gated section runs when a model argument is present), `kimodo-integration-backend-environment-test`, `kimodo-integration-backend-environment-cpu-test` (one-time backend environment policy), `kimodo-integration-constraint-features-test`, `kimodo-integration-cli-constraint-test`, `kimodo-integration-sequence-test` (T8b transition-blend alpha math), `kimodo-integration-progress-test` (DDIM progress reporter: TTY/non-TTY modes, flags/env precedence, width fitting, finish/error cleanup) |
| GGML model-free / synthetic | `kimodo-integration-text-embedding-sparse-test` (tiny synthetic F32/Q8_0/Q4_K GGUFs: sparse vs dense token-embedding bit-exact), `kimodo-integration-motion-cache-parity-test` (sparse ~1 GiB synthetic motion GGUFs: masked graph-cache bit-exactness and invalidation stress; RUN_SERIAL, ~1 GiB RAM, ~30 s), `kimodo-integration-progress-cli-test` (sparse synthetic motion GGUF: progress auto-off/forced-on and flag/env precedence, multi-sample/multi-prompt/steps=1, byte-identical outputs + stdout, library opt-in hook and quiet server; ~50 s) |
| CLI argument/CFG rules | `kimodo-integration-cli-help-test`, `kimodo-integration-cli-bad-cfg-type-test`, `kimodo-integration-cli-nocfg-weights-test`, `kimodo-integration-cli-separated-single-weight-test`, `kimodo-integration-cli-multiprompt-help-test`, `kimodo-integration-cli-multiprompt-frames-test`, `kimodo-integration-cli-multiprompt-observed-test`, `kimodo-integration-cli-multiprompt-noise-test`, `kimodo-integration-cli-multiprompt-promptsfile-mix-test`, `kimodo-integration-cli-multiprompt-embedding-mix-test`, `kimodo-integration-cli-options-test` (parser/CFG/server path policy unit test), `kimodo-integration-cli-hardening-test` (synthetic-model early validation, output path conflicts, atomic condition/feature writes, `--server` path confinement) |
| Baseline unit tests | `kimodo-diffusion-test`, `kimodo-converter-test`, `kimodo-quantization-metrics-test` |
| Generator staleness checks (only when the configured Python can import torch and numpy) | `kimodo-gen-skeleton-data-check`, `kimodo-gen-fk-golden-check` |
| Vendored manifest check (needs only Python) | `kimodo-gen-vendor-manifest-check` (`tools/gen_vendor_manifest.py --check`) |

The generator checks run `tools/gen_skeleton_data.py --check`,
`tools/gen_fk_golden.py --check` and `tools/gen_vendor_manifest.py --check`;
`.github/workflows/generator-checks.yml` runs the same checks together with
`tests/parity/check_report.py` in CI (L-009, C-01).

The integration tests are compiled with `-UNDEBUG` so `assert()` stays active in
Release builds.

### 6.2 Weight-dependent (need local artifacts)

These are registered when the GGML backend is built (the multiprompt fixture
parity only when its fixture directory exists); each test validates its
arguments at runtime and returns 77 (ctest SKIP) when the required local
artifacts are absent, while a present-but-corrupt artifact fails:

| Test(s) | Requires |
|---|---|
| `kimodo-llm-text-session-cpu` (and `-vulkan`) | `KIMODO_LLM_TEXT_BUNDLE` + `KIMODO_LLM_TEXT_FIXTURE` |
| `kimodo-root-parity`, `kimodo-body-parity`, `kimodo-fixture-sampler-parity`, `kimodo-denoiser-runtime-{root,body,full,cfg,sample,cache}`, `kimodo-decode-test`, `kimodo-generate-smoke` | `KIMODO_ROOT_PARITY_MODEL` + `KIMODO_ROOT_PARITY_FIXTURE`; each returns SKIP 77 when the fixture directory (or, for `generate-smoke`, the model) is missing |
| `kimodo-ggml-weights-test`, `kimodo-capi-test`, `kimodo-cache-invalidation-test` | `KIMODO_ROOT_PARITY_MODEL` (+ `KIMODO_LLM_TEXT_BUNDLE` for `kimodo-capi-test`); SKIP 77 when the model path is missing (`kimodo-cache-invalidation-test` optionally accepts a second model path for the two-handle check) |
| `kimodo-multiprompt-fixture-parity` | `KIMODO_MULTIPROMPT_FIXTURE` |
| `kimodo-integration-multiprompt-e2e` | `KIMODO_MULTIPROMPT_E2E_MODEL` (SOMA); optional `KIMODO_ROOT_PARITY_MODEL` (SMPLX) for the single-prompt regression leg; skips (ctest SKIP) when SOMA is missing. Real run (5 CLI generations incl. the single-prompt regression) takes ~90-140 s CPU under load and needs ~2 GB RAM |
| `kimodo-llm-tokenizer-test` | tokenizer GGUF resolved from explicit `KIMODO_LLM_TOKENIZER` or derived from `KIMODO_LLM_TEXT_BUNDLE` (see §3.4); returns SKIP 77 when the tokenizer is missing |

The diagnostic parity executables `kimodo-llm-layer-parity`,
`kimodo-llm-final-norm-parity` and `kimodo-llm-embedding-parity` are built when
GGML is present but are **not** registered as ctest tests: they take per-layer
or embedding GGUF paths and captured 8B fixtures as command-line arguments (see
their usage strings in `tests/llm_*_parity.cpp`; a captured 8B forward reference
is not feasible on a CPU-only ≤ 11 GB RAM host and needs a larger-memory/GPU CI
machine). `set_tests_properties(... SKIP_RETURN_CODE 77)` marks the fixture-based
tests that return 77 when their local artifacts are absent.

```sh
# debug build keeps assert() enabled for the fixture-based tests
cmake -S . -B build-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DKIMODO_ENABLE_VULKAN=OFF \
  -DKIMODO_ROOT_PARITY_MODEL=/abs/path/kimodo-smplx-rp-v1-f32.gguf \
  -DKIMODO_ROOT_PARITY_FIXTURE=/abs/path/fixtures/smplx-zero-embedding
cmake --build build-debug -j4
ctest --test-dir build-debug --output-on-failure
```

### 6.3 Parity harness (C++ vs upstream Python)

Needs no GGUF weights and no GGML rebuild — it builds only
`kmd-constraint-dump` (or accepts a prebuilt one):

```sh
tests/parity/run_parity.sh                        # one command: build + run + REPORT.md
tests/parity/run_parity.sh --regen                # force reference regeneration
PARITY_SKIP_BUILD=1 KMD_CONSTRAINT_DUMP=/path/to/kmd-constraint-dump tests/parity/run_parity.sh
```

The generated report is `tests/parity/REPORT.md`; the slim public results
(v2, including the tested commit/dirty state and a source-tree fingerprint) are
in `tests/parity/results.json`, and the full local results are in
`tests/parity/out/results.json`.  `python3 tests/parity/check_report.py`
verifies the evidence against the current non-evidence tree (dirty working
trees are valid when the fingerprint matches; any later source/doc edit makes
stale evidence fail).  See `tests/parity/README.md`.

### 6.4 Python tests

```sh
python -m pytest python/tests -q          # vendored stack + bridge tests
python python/tests/run_all.py            # same without pytest
# focused multi-constraint post-processing regressions (fast, no weights):
python -m pytest python/tests/test_11_postprocess_constraints.py -q
python python/tests/evidence.py           # numeric evidence report
```

## 7. Model and weight downloads

GGUF weights are published by the LocalAI team on Hugging Face under
`LocalAI-io`:

- text encoder: `LocalAI-io/Llama-3-Kimodo-GGML` (monolithic quantizations +
  `tokenizer.gguf`);
- motion models: `Kimodo-SOMA-RP-v1.1-GGML`, `Kimodo-SOMA-SEED-v1.1-GGML`,
  `Kimodo-G1-RP-v1-GGML`, `Kimodo-G1-SEED-v1-GGML`.

```sh
scripts/download_gguf_weights.sh --output "$PWD" \
  --model soma-rp-v1.1 --model g1-rp-v1            # add all four if wanted
# other text levels: --text-quantization bf16|q8_0|q6_k|q5_k|q4_k|q4_k_m
# embedding-only workflow: --motion-only
```

The script verifies each published `MANIFEST.json` and SHA-256 hashes before
installing files. When `huggingface.co` is blocked, set
`HF_ENDPOINT=https://hf-mirror.com` (the Hugging Face CLI and script honour the
environment variable); no tokens are needed for the public redistributable
repositories.

For the **SMPLX** checkpoint (NVIDIA internal-R&D terms):
`LocalAI-io/Kimodo-SMPLX-RP-v1-GGML` intentionally contains no weights
(derivative redistribution is prohibited), so take the checkpoint from NVIDIA's
gated repository under its terms and convert it locally with the existing
conversion tooling (`scripts/convert_motion_to_gguf.py`); do not commit
weights or converted derivatives.

The baseline regression fixtures used by the weight-dependent C++ tests are
generated from the upstream PyTorch reference implementation and are **not**
checked in (`KIMODO_ROOT_PARITY_FIXTURE`, `KIMODO_LLM_TEXT_FIXTURE`); see
`reference/README.md` for the capture procedure and
[docs/PLAN.md](PLAN.md) for the current fixture-generation status.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `TypeError: expected np.ndarray (got numpy.ndarray)` from `torch.from_numpy` | numpy ≥ 2 installed. `pip install 'numpy<2'` (torch 2.2 CPU requires numpy 1.x). |
| `TypeError`/`AttributeError` in `Rotation.from_quat(..., scalar_first=True)` | scipy < 1.14. Upgrade: `pip install 'scipy>=1.14'`. |
| `c++: error: unrecognized command-line option '-msse4.1'` / `<immintrin.h> not found` | building upstream/unpatched MotionCorrection on aarch64. Use the vendored copy (already carries the sse2neon shim) or see `python/MotionCorrection/AARCH64.md`. |
| `torch.compiler has no attribute is_compiling` on torch < 2.3 | use the vendored `kimodo/motion_rep/stats.py` (falls back to `torch._dynamo.is_compiling()` on torch 2.2; L-090) — do not run upstream's unpatched file on torch 2.2. |
| Configure fails / GGML targets missing | `ggml/` is empty: run `git submodule update --init --recursive` or the mirror recipe in §2. The constraint-only build intentionally works without it. |
| `RuntimeError` from `post_process_motion` | `motion_correction` extension not installed. `pip install -e python/MotionCorrection` or pass `--no-postprocess`. |
| BVH export fails | `bvhio` not installed (`pip install bvhio`); NPZ/AMASS/CSV exports are unaffected. |
| `kmd-generate: unknown option` | the plus flags exist only on the plus branch — rebuild `kmd-generate`; check `kmd-generate --help`. |
| OOM while loading the text encoder | the 8B Q8_0 monolith needs ~9 GB. Use a smaller quantization (`q4_k_m`), the embedding path (`--embedding`), or a machine with more RAM (see `KIMODO_TEXT_LAYER_CHUNK` / `KIMODO_TEXT_RESIDENT_LIMIT_MIB` for the demo). |

## 9. Reproducibility notes

- The C++ skeleton tables are generated from the vendored upstream assets by
  `tools/gen_skeleton_data.py`; the generated `skeleton_data_gen.inc` is checked
  in, so builds do not require Python. `tools/gen_skeleton_data.py --check` and
  `tools/gen_fk_golden.py --check` verify the generated tables and FK goldens
  without writing to the tree (registered as ctests when Python has torch and
  numpy; also run by `.github/workflows/generator-checks.yml`).
- The parity goldens (`tests/constraint/data/`, `tests/parity/out/reference/`)
  are generated by `tools/gen_fk_golden.py`, `tools/gen_conditioning_golden.py`
  and `tests/parity/gen_reference.py` from the vendored upstream code; their
  provenance hashes are listed in [docs/CONSTRAINT_INPUT_SPEC.md](CONSTRAINT_INPUT_SPEC.md)
  Appendix E and in [docs/PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md) §5.
  The generators default to the tracked `python/kimodo` reference copy
  (falling back to a sibling `../upstream-src` snapshot only when it is
  absent/overridden), so they run from a clean checkout; recorded provenance
  paths are repo-relative.
- Tokenizer parity cases are embedded in `tests/llm_tokenizer_test.cpp`
  (`runs  fast`, `!\nA`, NBSP, tabs, contractions and multi-line whitespace)
  with expected ids derived from the official Llama-3 Split regex and the
  tokenizer GGUF vocabulary/merges; an optional `input_ids.i64` capture in
  `KIMODO_LLM_TEXT_FIXTURE` is still cross-checked when present.
- Vendored file hashes can be re-checked with
  `cd python && sha256sum -c VENDOR_MANIFEST.sha256` (or
  `python tools/gen_vendor_manifest.py --check`).
