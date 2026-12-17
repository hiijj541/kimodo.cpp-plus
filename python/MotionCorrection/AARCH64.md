# Building `MotionCorrection` on aarch64 (Linux/ARM64)

The upstream `MotionCorrection` C++/pybind11 extension is written against x86 SSE
intrinsics (`<immintrin.h>`, `__m128`, `-msse4.1 -mavx`). As shipped it cannot compile on
aarch64. This directory contains a **build-portability shim only** (no algorithmic change);
the correction logic in `src/cpp/AnimProcessing/**` and `src/cpp/Math/**` is upstream code.

## What the shim changes

| File | Change | Why |
|---|---|---|
| `src/cpp/Math/sse2neon.h` (new) | vendored DLTcollab/sse2neon **v1.9.1** (MIT) | translates the SSE/SSE4.1 intrinsics to NEON |
| `src/cpp/Math/SIMD.h` | on aarch64 include `sse2neon.h` instead of `<immintrin.h>`; adds an `_mm_permutevar_ps` helper (sse2neon has no AVX 128-bit lane permute) | x86 header/intrinsic unavailable |
| `CMakeLists.txt` | processor check runs before MSVC so aarch64 uses `-Wall -Wextra -O3` (MSVC ARM64 uses `/W4` without `/arch:AVX`, which is illegal on ARM64); before the network `FetchContent`, pybind11 is discovered from the active interpreter (`python -m pybind11 --cmakedir`) | x86 flags/headers are invalid on ARM; avoid network fetch of an already-installed pybind11 |

Non-AArch64/ARM64 builds are untouched: the upstream `<immintrin.h>` path and the
`-msse4.1 -mavx` (or MSVC `/arch:AVX`) flags remain exactly as upstream.
MSVC ARM64 is covered by the `_M_ARM64` preprocessor guard in `SIMD.h` and the
processor-first CMake branch.

sse2neon maps each supported SSE intrinsic onto NEON, but the mapping is not
guaranteed bit-identical to x86 SSE for every operation: reciprocal/reciprocal
square-root estimates (`rcp`/`rsqrt`) and NaN handling in `min`/`max` can differ
from the x86 instructions. For the MotionCorrection path the upstream
`run_test.py` passes within its tolerances; treat results as numerically
equivalent across architectures rather than proven bit-identical.

## Prerequisites (Ubuntu 24.04 aarch64, verified host)

```bash
sudo apt-get install -y build-essential libeigen3-dev   # Eigen 3.4.0 (CMake config in /usr/share/eigen3/cmake)
pip install --break-system-packages pybind11            # verified with pybind11 3.1.0
```

## Build + install (verified)

```bash
cd <repo>
pip install --break-system-packages -e python/MotionCorrection

# verification
python -c 'import motion_correction; print(motion_correction.correct_motion)'
python python/MotionCorrection/run_test.py     # upstream self-test -> 'Test completed successfully'
```

Equivalent manual CMake build (produces the extension in place):

```bash
cd python/MotionCorrection
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir) \
      -DEigen3_DIR=/usr/share/eigen3/cmake
cmake --build build -j4
cp build/_motion_correction*.so python/motion_correction/
```

Built artifact on the verified host:
`python/motion_correction/_motion_correction.cpython-312-aarch64-linux-gnu.so`
(463640 B). Build artifacts are git-ignored; do not commit them.

## Troubleshooting

- `Could not find a package configuration file provided by Eigen3` -> `apt-get install
  libeigen3-dev` (or pass `-DEigen3_DIR=/usr/share/eigen3/cmake`).
- `pybind11 not found, fetching from GitHub...` -> `pip install pybind11`; the patched
  `CMakeLists.txt` asks the active Python interpreter for its CMake dir automatically.
- `unrecognized command-line option '-msse4.1'` -> you are building an unpatched copy; use
  this directory's `CMakeLists.txt`.
- `fatal error: immintrin.h: No such file or directory` -> same; the aarch64 branch of
  `src/cpp/Math/SIMD.h` + `src/cpp/Math/sse2neon.h` are required.

See `../../docs/PARITY_VENDOR_LOG.md` sections 3.6-3.8 and 5.3 for provenance, exact diffs
and build evidence.
