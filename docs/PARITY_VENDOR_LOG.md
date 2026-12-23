# Vendored Python stack — change log (`docs/PARITY_VENDOR_LOG.md`)

Status: **complete** (task T6). This document is the authoritative audit trail for the
Python/extension code vendored into `repo/python/` from upstream `nv-tlabs/kimodo`.
It is intentionally separate from `docs/PARITY.md` (analyst-owned constraint/FK parity
document); this file only covers *vendoring*: what was copied, what was changed and why,
which files were repaired, and how the vendored tree was verified.

> **Pointer:** the policy + merged summary of every vendored change is in
> [docs/PARITY.md](PARITY.md); this file remains the authoritative file-by-file audit trail.

## 1. Provenance and scope

| Item | Value |
|---|---|
| Upstream repository | `https://github.com/nv-tlabs/kimodo` (branch `main`, commit `e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954`, authored/committed 2026-10-15T20:41:05Z) |
| Read-only reference snapshot | fetched copy of upstream at commit `e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954` (no git metadata; kept outside the repository; content includes the CHANGELOG entry dated 2026-10-15) |
| Vendored destination | `repo/python/kimodo/**`, `repo/python/MotionCorrection/**` |
| License | Apache-2.0 (upstream SPDX headers preserved verbatim in every copied file) |
| Additional third-party file | `MotionCorrection/src/cpp/Math/sse2neon.h` — MIT, DLTcollab/sse2neon v1.9.1 (license header retained) |
| Host verified on | Ubuntu 24.04 aarch64, Python 3.12.3, torch 2.2.0 CPU, numpy 1.26.4, scipy 1.14.1, einops 0.8.2, pybind11 3.1.0, g++ 13.3.0, CMake 4.5.1, Eigen 3.4.0 (`libeigen3-dev`) |

Design rule followed: **no upstream math was rewritten**. The only changes are
(a) import/asset-path adaptations required by the repository layout,
(b) two one-line compatibility/portability shims,
(c) a build-portability shim for the C++ extension on aarch64,
(d) two corrupt-file repairs (files were damaged in the fetched upstream snapshot),
(e) one post-processing correctness fix in `kimodo/postprocess.py` that merges
multi-constraint targets by joint scope and deterministic priority (§3.10),
plus the shared canonical v2 conflict payload digest in `constraints.py` /
`postprocess.py` (§3.12) needed for C++/Python ordering consistency,
(f) deserialization security hardening (pickle-free NPZ/NPY loading,
`torch.load(weights_only=True)`, and SHA-256 pinned skeleton-asset verification; §3.11).

## 2. Inventory

### 2.1 `python/kimodo/` — 37 Python files (35 from the vendored upstream subset + 2 new helpers)

| Group | Files | State |
|---|---|---|
| Core | `constraints.py`, `geometry.py`, `tools.py`, `sanitize.py`, `meta.py` | `geometry.py`, `tools.py`, `sanitize.py`, `meta.py` byte-identical upstream; `constraints.py` attaches the canonical v2 digest payload in `from_dict` and preserves it in `crop_move` (§3.12) |
| Post-processing | `postprocess.py` | adapted: multi-constraint target merge by joint scope and deterministic priority (§3.10); canonical v2 payload digest for JSON-loaded constraints (§3.12); lazy `motion_correction` import unchanged |
| `skeleton/` | `base.py`, `definitions.py`, `kinematics.py`, `transforms.py`, `registry.py`, `bvh.py`, `__init__.py` | `base.py` adapted for strict skeleton asset loading (M-21) and safe verified tensor loading (§3.11); `definitions.py` adapted for verified/safe `.npy` loading (§3.11); others byte-identical upstream |
| `motion_rep/` | `conditioning.py`, `feature_utils.py`, `feet.py`, `smooth_root.py`, `stats.py`, `__init__.py` | identical except `stats.py` (torch-2.2 compat shim + safe `.npy` loading §3.11) |
| `motion_rep/reps/` | `base.py`, `kimodo_motionrep.py`, `ardy_motionrep.py`, `tmr_motionrep.py`, `__init__.py` | byte-identical upstream |
| `exports/` | `motion_io.py`, `motion_formats.py`, `motion_convert_lib.py`, `bvh.py`, `mujoco.py`, `smplx.py`, `__init__.py` | `motion_io.py`, `motion_formats.py`, `motion_convert_lib.py`, `mujoco.py`, `smplx.py` adapted for safe NPZ/asset loading (§3.11); `bvh.py`, `__init__.py` byte-identical upstream |
| `scripts/` | `motion_convert.py`, `__init__.py` | byte-identical upstream |
| Package root | `assets.py` (adapted: path resolution + skeleton asset integrity §3.2/§3.11), `__init__.py` (rewritten minimal), `optional_deps.py` (new helper), `safe_io.py` (new safe-deserialization helper §3.11) | see §3 |

Data assets are **not** duplicated inside the Python package: the verbatim Apache-2.0
assets live in the shared repository tree `repo/assets/` (copied by the scaffolding task,
also consumed by the C++ side). `kimodo/assets.py` resolves them there (§3.2).

### 2.2 `python/MotionCorrection/` — 36 tracked files (34 upstream files + 2 added; upstream layout preserved)

`setup.py`, `CMakeLists.txt`, `README.md`, `MANIFEST.in`, `run_test.py`,
`python/motion_correction/{__init__.py,motion_postprocess.py}`,
`src/cpp/**` (Math, AnimProcessing, bindings, headers), plus the added
`AARCH64.md` and `src/cpp/Math/sse2neon.h`.  The 34 upstream files consist of 32
source files plus `CMakeLists.txt` and `README.md`.

| File | State |
|---|---|
| 32 upstream source files (`python/motion_correction/**`, `src/cpp/**`, `setup.py`, `MANIFEST.in`, `run_test.py`) | byte-identical to upstream commit `e1c219c` after the repairs below, except the adapted `SIMD.h` and `Utility.cpp` rows (30 byte-identical files) |
| `src/cpp/Math/Quaternion.h` | **repaired** (was GitHub-placeholder corruption in snapshot), now byte-identical upstream |
| `src/cpp/AnimProcessing/TrajectoryCorrector.cpp` | **repaired** (was truncated mid-statement in snapshot), now byte-identical upstream |
| `src/cpp/Math/SIMD.h` | adapted: aarch64 (and MSVC ARM64, `_M_ARM64`) includes sse2neon + `_mm_permutevar_ps` shim (§3.6, L-091) |
| `src/cpp/AnimProcessing/Utility.cpp` | adapted: zero/single-frame guard for `velocity_weights` (H-03, §3.9) |
| `CMakeLists.txt` | adapted: aarch64 flags (checked before MSVC so MSVC ARM64 never receives `/arch:AVX`) + pip-pybind11 discovery (§3.7, §3.8, L-091) |
| `src/cpp/Math/sse2neon.h` | **new** vendored third-party header (MIT, §3.6) |
| `AARCH64.md` | **new** documentation for the aarch64 / MSVC ARM64 build and numerical-equivalence limits |

Build artifacts (`build/`, `*.egg-info/`, `*.so`) are generated locally and git-ignored.

### 2.3 Not vendored (and why)

| Upstream path | Reason |
|---|---|
| `kimodo/__init__.py` model re-exports; `kimodo/model/**` | LLM/diffusion model stack; not part of post-processing; would drag transformers/hydra/gradio. The new bridge CLI is task T7's scope. |
| `kimodo/scripts/generate.py` | hard-imports `kimodo.model.{cfg,registry}` and `kimodo.load_model` (see upstream `generate.py:11-16`); cannot run without the model package. New CLI = T7. |
| `kimodo/demo/**`, `kimodo/viz/**`, `kimodo/metrics/**` | demo/visualisation/metrics; out of scope for the post-processing/export pipeline. |
| `benchmark/**`, `docs/**`, `Dockerfile`, `docker_requirements*` | not Python runtime code needed here. |
| `kimodo/assets/**` (data) | shared copy lives in `repo/assets/` (single source of truth for C++ and Python); resolved by the adapted `assets.py`. |
| `kimodo/scripts/{gradio_theme,lock_requirements,mujoco_load,run_text_encoder_server}.py` | demo/ops helpers, not needed by inverse/postprocess/export. |
| `MotionCorrection/run_test.py` | actually **included** (used as an upstream self-test). |

## 3. Adaptations (upstream file:line → change → reason)

Every change is listed here. Files not listed are byte-identical to upstream
(verified by SHA-256, §5).

### 3.1 `kimodo/__init__.py:5` — replaced with a minimal package init

- Upstream: `from .model.load_model import AVAILABLE_MODELS, DEFAULT_MODEL, load_model`
- Vendored: docstring + `__all__: list[str] = []` (no imports).
- Reason: `kimodo/model/**` is deliberately not vendored (heavy LLM/model deps); importing
  `kimodo` must stay cheap and must not fail. Callers import submodules explicitly
  (`from kimodo.skeleton import build_skeleton`, `from kimodo.motion_rep import KimodoMotionRep`, ...).
- Behaviour of vendored modules: unchanged (they never relied on the package-root exports).

### 3.2 `kimodo/assets.py:6-11` — asset-root resolution

- Upstream: `ASSETS_ROOT = PACKAGE_ROOT / "assets"` (+ derived constants).
- Vendored: added `_resolve_assets_root()`; resolution order:
  1. `$KIMODO_ASSETS_DIR` (explicit override; directory that contains `skeletons/` and `demo/`),
  2. `<python>/kimodo/assets` — the canonical upstream layout, used whenever it exists,
  3. `<repo>/assets` (= `PACKAGE_ROOT.parent.parent / "assets"`) — this repository's shared tree.
  Fallback to (2) if none exists.
- Public names/signatures/semantics unchanged: `PACKAGE_ROOT, ASSETS_ROOT, DEMO_ASSETS_ROOT,
  DEMO_EXAMPLES_ROOT, SKELETONS_ROOT, SOMA_ASSETS_ROOT, skeleton_asset_path(), demo_asset_path()`.
- Reason: upstream ships assets inside the package; this repository keeps one shared
  `repo/assets/` copy (used by C++ too). With the canonical in-package directory present the
  behaviour is exactly upstream.

### 3.3 `kimodo/motion_rep/stats.py:73` — torch<2.3 compatibility

- Upstream: `if torch.compiler.is_compiling():`
- Vendored: resolve `torch.compiler.is_compiling` when present (torch>=2.3), otherwise
  fall back to `torch._dynamo.is_compiling()` (available on torch 2.2), with a
  `lambda: False` guard only if neither exists.
- Reason: `torch.compiler.is_compiling()` was added in torch 2.3; the verified host has
  torch 2.2.0 CPU (aarch64), where unpatched `Stats.normalize/unnormalize` raises
  `AttributeError`.  Using `torch._dynamo.is_compiling()` on torch 2.2 preserves the
  upstream compile-time cache guard inside `torch.compile` instead of falling back to
  `False` and re-enabling the eager cache branch there (L-090).  Outside
  `torch.compile` both predicates return `False`, so eager numerical behaviour is
  bit-identical.

### 3.4 `kimodo/optional_deps.py` — new helper (no upstream counterpart)

- `motion_correction_available() -> bool`: returns whether the optional C++ extension
  (`motion_correction`) is importable.
- Reason: task deliverable `4.` requires a runtime guard so the pipeline keeps working
  without post-processing. `post_process_motion()` itself is untouched upstream code and
  raises a clear `RuntimeError` when the extension is missing; the bridge layer (T7) uses
  this helper to branch.

### 3.5 `python/pyproject.toml` — new packaging (no upstream file)

- `name = "kimodo-plus"`, `version = "1.0.0"`, `requires-python = ">=3.10"`,
  build backend `setuptools>=77.0.0` with `[tool.setuptools] license-files =
  ["LICENSE", "NOTICE"]` (H-08; `python/LICENSE` and `python/NOTICE` are copies
  of the repository root files and ship under `<dist-info>/licenses/` in the
  wheel); `pip install -e python/` verified; package discovery includes
  `kimodo`, `kimodo.*`, `kimodo_plus`, `kimodo_plus.*` (the T7 bridge package,
  when added, is picked up automatically).
- Dependencies: `numpy>=1.24,<2`, `scipy>=1.14`, `einops>=0.7`, `torch>=2.0`; optional `bvhio`;
  console scripts `kimodo_convert = kimodo.scripts.motion_convert:main`,
  `kimodo-plus-generate = kimodo_plus.generate:main`, and
  `kimodo-plus-convert = kimodo_plus.convert:main`.
- **numpy<2 is mandatory**: host torch 2.2.0 (CPU aarch64 wheel) is built against numpy 1.x;
  with numpy 2.2 installed, `torch.from_numpy(np.zeros(...))` fails with
  `TypeError: expected np.ndarray (got numpy.ndarray)`. The upper bound prevents an editable
  install from upgrading it.
- **scipy>=1.14**: upstream `kimodo/exports/mujoco.py:181` calls
  `scipy.spatial.transform.Rotation.from_quat(..., scalar_first=True)` (scipy>=1.14 API);
  upstream's own `pyproject.toml` lists only `scipy>=1.10`, which under-specifies it.

### 3.6 `MotionCorrection/src/cpp/Math/SIMD.h:9` — aarch64 / MSVC ARM64 SIMD portability shim

- Upstream: `#include <immintrin.h>` (x86 SSE intrinsics).
- Vendored: on `__aarch64__`/`__arm64__`/`__ARM_NEON`/`_M_ARM64` (L-091 adds the
  MSVC ARM64 predefined macro) includes the vendored `sse2neon.h` and defines
  `_mm_permutevar_ps` (sse2neon has no AVX 128-bit lane-permute; the single call site is
  `Vector::Shuffle` with runtime indices: `dst[i] = a[idx[i] & 3]`). Other x86 builds
  keep the upstream `#include <immintrin.h>` path unchanged.
- Reason: the upstream math library is a DirectXMath-style SSE implementation; it cannot
  compile on aarch64. sse2neon translates each supported SSE intrinsic onto NEON, but the
  mapping is not guaranteed bit-identical to x86 SSE for every operation: `rcp`/`rsqrt`
  estimates and NaN handling in `min`/`max` can differ. For the MotionCorrection path the
  upstream `run_test.py` passes within its tolerances, so results are numerically
  equivalent rather than proven bit-identical across architectures (L-092).
- Provenance of the shim: `sse2neon.h` vendored from
  `https://github.com/DLTcollab/sse2neon` release **v1.9.1**
  (commit `92f6de174717aef09033ad21568d5bb9e5470404`, fetched via
  `https://cdn.jsdelivr.net/gh/DLTcollab/sse2neon@1.9.1/sse2neon.h`),
  SHA-256 `78632498a57bf7e080e84cb8d74c47ce93b204cece77eab79de2908eb8bc92ed`,
  484176 bytes, MIT license text retained at the top of the header.

### 3.7 `MotionCorrection/CMakeLists.txt:11-21` — pip-pybind11 auto-discovery

- Upstream: `find_package(pybind11 CONFIG QUIET)` else `FetchContent` from GitHub.
- Vendored: before the FetchContent fallback, ask the active interpreter:
  `execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir ...)` and
  `find_package(pybind11 CONFIG QUIET PATHS "${KIMODO_PYBIND11_CMAKE_DIR}" NO_DEFAULT_PATH)`.
- Reason: a pip-installed pybind11 (3.1.0 here) does not register in the system CMake
  prefix; this avoids a network fetch and makes `pip install -e python/MotionCorrection`
  work out of the box. When pybind11 is already discoverable, upstream behaviour is unchanged.

### 3.8 `MotionCorrection/CMakeLists.txt:73-80` — aarch64 compile flags

- Upstream non-MSVC branch: `target_compile_options(... -Wall -Wextra -msse4.1 -mavx)`.
- Vendored: the processor check now runs first: non-MSVC `aarch64|arm64|ARM64` gets
  `-Wall -Wextra -O3`, MSVC ARM64 gets `/W4` only (no illegal `/arch:AVX`, L-091),
  x86 MSVC keeps `/W4 /arch:AVX`, and other x86 GCC/Clang keeps
  `-Wall -Wextra -msse4.1 -mavx`.
- Reason: aarch64 GCC rejects `-msse4.1`/`-mavx` (`unrecognized command-line option`),
  and MSVC rejects `/arch:AVX` on ARM64; the SSE intrinsics are already mapped by
  sse2neon (§3.6).

### 3.9 `MotionCorrection/src/cpp/AnimProcessing/Utility.cpp:1118-1143` — zero/single-frame guard

- Upstream: `const uint32_t N = poses.size(); ... velocity_weights[0] = velocity_weights[1];`
  reads/writes out of bounds when `N == 1` or `N == 0` (H-03).
- Vendored: return early for `N == 0`, initialize `velocity_weights(0) = 1.0f`, and only
  copy `velocity_weights[1]` into index 0 when `N > 1`.
- Reason: public post-processing may receive zero- or single-frame outputs; the upstream
  code has undefined behaviour there. For `N >= 2` the arithmetic is unchanged.

### 3.10 `kimodo/postprocess.py` — multi-constraint target merge in post-processing

- Upstream: `extract_input_motion_from_constraints()` writes the complete joint pose of
  every `FullBodyConstraintSet` and `EndEffectorConstraintSet` into
  `rotations_input[frame_indices]`, writes the complete root row into
  `hip_translations_input[frame_indices]`, and only sorts `FullBodyConstraintSet` to the
  end. Every end-effector JSON object carries a full 77-joint pose, so when two
  end-effector constraints share keyframes, the later object overwrites the earlier
  object's modified limb with its own unmodified pose for that limb. With
  `left-hand` followed by `right-hand`, the left arm target is replaced by the
  unmodified left arm pose and only the right arm follows its constraint; swapping the
  list order swaps the failed limb. The C++ `MotionCorrection` stage evaluates the
  target end-effector transform with `JointLocalToGlobal()` over the target local
  rotations, so every ancestor joint of the constrained joints must keep the target
  chain's values.
- Vendored: each end-effector constraint writes rotations only for the constrained
  joints and their skeleton ancestors (plus the constrained positions), while
  `fullbody` keeps all joints. Constraints are processed in a deterministic total order
  independent of the JSON list order: rank end-effector `<` `root2d` `<` `fullbody`,
  with a stable name/joint-names/SHA-256 payload tie-break. `root2d` still writes only
  root x/z, end-effector/full-body constraints write the root row, and `fullbody`
  retains the final say on all joints and root coordinates.
- Shared ancestors and duplicate same-side constraints: when two end-effector
  constraints overlap, their shared ancestor joints (for example SOMA
  `Hips`/`Spine1`/`Spine2`/`Chest`, G1 pelvis/waist chain, SMPL-X pelvis/spine chain)
  and the root translation row are written by both constraints and therefore resolve
  to whichever constraint sorts last in the deterministic key `name`, `joint_names`,
  payload SHA-256 digest. For `left-hand` plus `right-hand`, `left-hand` sorts before
  `right-hand`, so the right-hand constraint supplies the shared ancestor and root
  values while each side keeps its own limb joints (the reverse order in the JSON list
  produces the same result). Two same-side constraints with the same name and joint
  names resolve by payload digest. Overlapping constraints that carry different
  source-motion targets for shared ancestors or the root are not solved
  simultaneously: deterministic priority selects one target.
- Output scope: final `post_process_motion` output is bit-identical for
  single-constraint, empty and non-conflicting inputs. For a single end-effector
  constraint the intermediate `rotations_input` leaves non-scope joints at the initial
  identity quaternion instead of copying the constraint's full pose (the C++ target
  path does not read those joints), so final post-processing output changes only when
  multiple constraints overlap on the same frames and channels.
- Reason: the upstream overwrite is a correctness defect for multi-end-effector and
  mixed constraints; keeping the merge scoped and order-independent fixes left/right
  hand and foot pairs without changing the C++ extension or the conditioning path.
- Tests: `python/tests/test_11_postprocess_constraints.py` (both-hand and both-foot
  targets preserved, order-swap equality, conflicting shared ancestor and same-side
  duplicate determinism, generic `end-effector`, root2d/fullbody precedence,
  single/empty constraint regressions; 10 tests) and
  `python/tests/test_09_postprocess.py`.

### 3.11 Python deserialization security and skeleton-asset integrity (audit P1-6)

Threat model: the new `kimodo-plus-convert` / bridge CLIs accept user-supplied
`.npz` motion files (for example downloaded AMASS archives). Upstream used
`np.load(..., allow_pickle=True)` in three places, which executes arbitrary
pickle payloads via `__reduce__`. Separately, `torch.load` was called without
`weights_only=True` on skeleton `.p` assets, and `KIMODO_ASSETS_DIR` (plus
`SkeletonBase(folder=...)`) could redirect those loads to an attacker-controlled
tree. All seven `.p` files are plain tensors and were verified to load cleanly
under `torch.load(weights_only=True)`.

Vendored changes (no numerical logic changed):

| File | Change | Reason |
|---|---|---|
| `kimodo/safe_io.py` (new) | Adds `open_safe_npz()`, `load_npy_array()`, `load_torch_weights()`, `UnsafeDeserializationError(ValueError)`, and `KIMODO_ALLOW_UNSAFE_PICKLE`. `open_safe_npz` inspects `.npy` headers inside the ZIP without unpickling and rejects **any** object-dtype member before returning; `load_npy_array` uses `allow_pickle=False`; `load_torch_weights` always calls `torch.load(..., weights_only=True)` with no unsafe fallback. | Central safe deserialization policy for all Python motion/asset loaders. Default is pickle-free; reading object arrays requires explicit `KIMODO_ALLOW_UNSAFE_PICKLE=1` (warns; documented as unsafe). |
| `kimodo/assets.py` | Adds pinned `SKELETON_ASSET_SHA256` for all 14 vendored skeleton files, `verify_skeleton_asset()` / `AssetIntegrityError`, explicit `KIMODO_ALLOW_UNVERIFIED_ASSETS` opt-out (default off), and path-component validation rejecting absolute/`..` parts in `skeleton_asset_path()`/`demo_asset_path()`. | Blocks tampered/replaced assets from `KIMODO_ASSETS_DIR` or a custom folder before deserialization; symlinks to the authentic vendored tree still verify. |
| `kimodo/skeleton/base.py` | All four `torch.load` calls replaced by `_load_skeleton_tensor()`: SHA-256 verification, then `torch.load(weights_only=True)`, then `torch.Tensor` type check. Declared class name is used for the manifest key even when a runtime `name` overrides `self.name`. | Removes pickle RCE from `.p` asset loading (`joints.p`, `bvh_joints.p`, `standard_t_pose_global_offsets_rots.p`, `rest_pose_local_rot.p`). |
| `kimodo/skeleton/definitions.py` | `relaxed_hands_rest_pose.npy` is hash-verified and loaded through `load_npy_array`. | Integrity + pickle-free `.npy` loading for a lazy skeleton asset. |
| `kimodo/exports/smplx.py` | `amass_npz_to_kimodo_motion()` uses `open_safe_npz`; `AMASSConverter` verifies+loads `smplx22/beta.npy` and `smplx22/mean_hands.npy` via `verify_skeleton_asset` + `load_npy_array`. | Removes `allow_pickle=True` on AMASS input and unpinned `.npy` asset loads; missing assets still fall back to zeros (existing behavior/test). |
| `kimodo/exports/motion_io.py` | `load_kimodo_npz()` and `_read_amass_source_fps()` use `open_safe_npz` (the latter previously used `allow_pickle=True`). | Safe Kimodo/AMASS NPZ loading in all conversion paths. |
| `kimodo/exports/motion_convert_lib.py` | AMASS `mocap_frame_rate` probe uses `open_safe_npz` (previously `allow_pickle=True`). | Closes the third `allow_pickle=True` site; unused `numpy` import removed. |
| `kimodo/exports/motion_formats.py` | `infer_npz_kind()` uses `open_safe_npz`. | Format inference rejects object-array NPZ before any loader reads it. |
| `kimodo/exports/mujoco.py` | G1 `g1.xml` is SHA-256 verified before `ElementTree.parse`. | Prevents XML asset substitution via the asset root. |
| `kimodo/motion_rep/stats.py` | `Stats.load()` reads `mean.npy`/`std.npy` through `load_npy_array`. | Pickle-free stats loading with clear object-array errors. |
| `tests/test_02_assets.py` | `.p` asset smoke loads use `torch.load(..., weights_only=True)`. | Test suite matches the production safe loader; all vendored `.p` files are tensor-only. |

Behaviour: valid vendored assets and normal numeric Kimodo/AMASS NPZ files are
unaffected (all existing round-trip tests and the full suite pass). Explicit
compatibility escape hatches: `KIMODO_ALLOW_UNSAFE_PICKLE=1` for trusted legacy
NPZ/NPY files containing object arrays, and `KIMODO_ALLOW_UNVERIFIED_ASSETS=1`
to disable only SHA-256 pinning for trusted custom skeleton trees (the safe
deserializers stay active in both cases).

Tests: `python/tests/test_12_security.py` (16 tests): malicious object-array
NPZ/NPY rejected without executing the payload across every loader; malicious
`.p` rejected by `weights_only=True` even when hash verification is opted out;
tampered valid skeleton tensor/`.npy` and `KIMODO_ASSETS_DIR` substitution
rejected by SHA-256; symlinked authentic env override still loads; traversal
path components rejected; explicit pickle opt-in warns; normal Kimodo/AMASS NPZ
loading preserved; AST check that production `np.load` never passes
`allow_pickle=True`, `torch.load` always passes `weights_only=True`, and no
`pickle.load(s)` calls exist.

### 3.12 `kimodo/constraints.py` + `kimodo/postprocess.py` — canonical v2 conflict payload digest

- Upstream: `postprocess._constraint_content_digest` hashes resolved state
  (`frame_indices`, `global_joints_rots`, `global_joints_positions`,
  `smooth_root_2d`, `root_y_pos`) using `numpy` shape/dtype strings.  Those FK
  arrays differ by ~1e-7 ulp between torch CPU and the C++ port, so a C++ SHA-256
  of resolved state can never match the Python digest and same-type overlap
  tie-breaks could select different winners.
- Vendored: `constraints.py` attaches `_kimodo_canonical_digest_payload` in
  `Root2DConstraintSet.from_dict`, `FullBodyConstraintSet.from_dict` and
  `EndEffectorConstraintSet.from_dict`: normalized f32/int64 tensors for
  `frame_indices` i64 `[K]`, raw `local_joints_rot` f32 `[K,J,3]`, raw
  `root_positions` f32 `[K,3]`, effective `smooth_root_2d` f32 `[K,2]`
  (post-quirk/broadcast/fallback), `root_y_pos` f32 `[K]`, and optional root2d
  `global_root_heading` f32 `[K,2]`; `crop_move` slices the same payload.
  `postprocess._constraint_content_digest` hashes those fields with the v2
  protocol (`kimodo-constraint-content-v2\n`, name, joint-names marker, then
  `field NUL dtype:comma_dims:le_bytes`) and falls back to the legacy resolved
  hash for programmatically constructed objects without raw input.  The C++
  implementation in `src/constraint/constraint_priority.cpp` computes the exact
  same bytes; JSON-loaded constraints therefore share rank/name/joint_names/
  digest ordering and winning targets even though FK outputs differ in the last
  ulp.  `post_process_motion`/`extract_input_motion_from_constraints` itself is
  unchanged (only the digest function changed); single/empty/non-conflicting
  post-processing output is unchanged.
- Reason: the user-requested unified conflict policy applies the Python total
  order in C++ conditioning behind `--constraint-conflict-policy priority`; it
  is only exact if both sides compute the same digest, and hashing raw inputs
  avoids platform/torch-version-dependent FK rounding.
- Tests: `python/tests/test_12_conflict_policy.py` (pinned digest vectors
  cross-matched with the C++ unit test, crop payload preservation, JSON-order
  winner selection for mixed/same-type/root2d/EE/feet conflicts and optional C++
  CLI order/digest cross-check); `tests/constraint/constraint_conflict_test.cpp`
  (same pinned vectors, full pair/permutation matrix); parity
  `verify_pipeline.py::section_conflict_policy` enumerates permutations and
  compares root/positions/rotations against Python target extraction;
  `verify_cpp_pipeline.py` checks real-model `--condition-out` policy/warnings.

## 4. Corruption repairs in the fetched upstream snapshot

The upstream reference snapshot (kept outside this repository) contains files that were replaced by a
download proxy's error text (`Package size exceeded the configured limit of 50 MB...`) or
truncated. Files that ended up in this vendored tree:

| Vendored file | Problem in snapshot | Repair | SHA-256 (final) |
|---|---|---|---|
| `MotionCorrection/src/cpp/Math/Quaternion.h` | 153 B placeholder text | replaced with upstream bytes from `raw.githubusercontent.com/nv-tlabs/kimodo/main/MotionCorrection/src/cpp/Math/Quaternion.h` (5522 B) | `bb904aeab94d40922ca0c67fcbe47e2bc3324e2605e4b3aba74c3eb215bb7bbf` |
| `MotionCorrection/src/cpp/AnimProcessing/TrajectoryCorrector.cpp` | truncated at 9021 B mid-statement | replaced with upstream bytes (14889 B) | `c5fbf06c4b5bfdf731a02cbc4f877e912d60a81d69faeeee9c8cdeab30df834d` |

Both repairs were cross-checked against an independent `jsDelivr` download (made by the
environment-prep agent) — byte-identical SHA-256, two different CDNs.

The snapshot also had 5 other corrupt files that are **not** part of this vendored tree:
`docs/source/api_reference/_generated/kimodo.demo.rst`, `docker_requirements.in`, and four
data assets. The data assets (`skeletons/smplx22/joints.p`,
`skeletons/somaskel77/standard_t_pose_global_offsets_rots.p`,
`demo/examples/kimodo-g1-rp/05_root_path/motion.npz`,
`demo/examples/kimodo-soma-rp/02_multi_text_prompt/motion.npz`) live in `repo/assets/` and were
repaired there by task T3's follow-up (see `repo/assets/README.md`, section
"Snapshot repairs"; full 56-file re-scan = 0 corrupt). Vendored Python always loads assets
from `repo/assets/` — never from `upstream-src`.

## 5. Verification

### 5.1 Byte-level verification of the vendored tree

Every vendored upstream file was compared by SHA-256 against the authoritative GitHub
content (`https://cdn.jsdelivr.net/gh/nv-tlabs/kimodo@main/...`, with raw.githubusercontent.com
used when the CDN rate-limited):

- `python/kimodo/**`: 24 of the 35 vendored upstream Python files are byte-identical
  to upstream commit `e1c219c` (32 at initial vendoring; later adaptations are
  `skeleton/base.py` for the M-21 strict asset helper + §3.11 safe loading,
  `postprocess.py` §3.10/§3.12, `constraints.py` §3.12, and the §3.11
  deserialization/asset-integrity changes).
  The package has 37 Python files total (35 from the upstream subset + the new
  `optional_deps.py` and `safe_io.py`).  Intentional differences: `assets.py`
  (§3.2/§3.11), `stats.py` (§3.3, including the L-090 `torch._dynamo` fallback,
  and §3.11), `__init__.py` rewritten (§3.1), `skeleton/base.py` (M-21/§3.11),
  `skeleton/definitions.py` (§3.11), `exports/{motion_io,motion_formats,
  motion_convert_lib,mujoco,smplx}.py` (§3.11), `postprocess.py` (§3.10/§3.12),
  `constraints.py` (§3.12),
  `optional_deps.py` new (§3.4), `safe_io.py` new (§3.11).
- `python/MotionCorrection/**`: 36 tracked files = 34 upstream files (32 source files +
  `CMakeLists.txt` + `README.md`) + 2 added (`AARCH64.md`, `sse2neon.h`).  Of the 34
  upstream files, 31 are byte-identical to upstream commit `e1c219c` after the two
  repairs (including `README.md`); intentional differences are `SIMD.h` (§3.6, including
  the `_M_ARM64` guard L-091), `CMakeLists.txt` (§3.7/§3.8, including the MSVC ARM64
  branch order L-091) and `Utility.cpp` (H-03 zero/single-frame guard §3.9), plus the
  new MIT `sse2neon.h` (§3.6).
- A manifest of the exact vendored state is checked in as `repo/python/VENDOR_MANIFEST.sha256`
  (regenerate with `python tools/gen_vendor_manifest.py`, verify with `--check`)
  (89 entries: vendored package + extension + tests + packaging).

### 5.2 Import / packaging verification

```bash
pip install --break-system-packages -i https://pypi.tuna.tsinghua.edu.cn/simple -e python/
python -c "import kimodo; from kimodo.skeleton import build_skeleton; print(build_skeleton(30).nbjoints)"  # -> 30
```

- editable install succeeds (`kimodo-plus-1.0.0`); `import kimodo` from outside the repo
  resolves to `repo/python/kimodo/__init__.py`; `kimodo.assets.ASSETS_ROOT` resolves to
  `<repo>/assets`; all vendored package modules import.
- `KIMODO_ASSETS_DIR` override verified in fresh interpreters.

### 5.3 MotionCorrection build verification (aarch64)

```bash
# prerequisites already present on the host: libeigen3-dev 3.4.0 (apt), pybind11 3.1.0 (pip)
pip install --break-system-packages -e python/MotionCorrection
python python/MotionCorrection/run_test.py     # upstream smoke test
python -c "import motion_correction; print(motion_correction.correct_motion)"
```

Result: **build succeeds**, extension importable, upstream `run_test.py` prints
`Test completed successfully`. Built artifact:
`python/MotionCorrection/python/motion_correction/_motion_correction.cpython-312-aarch64-linux-gnu.so`
(463,640 B; rebuilt 2026-12-17 after L-091/L-092 with the same compiler flags:
SHA-256 `3dac72e6a3a7492790f74ed7b22870a9e0d5fb5fd82e3f269dde1e455294e757`;
not checked in).  MSVC ARM64 cannot be compiled on this Linux/aarch64 host; the
`_M_ARM64` guard in `SIMD.h` and the processor-first flag selection in
`CMakeLists.txt` (no `/arch:AVX` on ARM64) were verified statically (L-091).
Baseline (unpatched) failure evidence: configure succeeded once pybind11/Eigen were located,
then the build failed with `c++: error: unrecognized command-line option '-msse4.1'` /
`'-mavx'` and the header `<immintrin.h>` is unavailable on aarch64 — which is exactly what
§3.6/§3.8 fix.

### 5.4 End-to-end smoke suite

```bash
python -m pytest python/tests -q      # or: python python/tests/run_all.py
```

Final result on the verified host (2026-12-23, torch 2.2.0 CPU, aarch64, Python
3.12 with dependencies): **285 passed, 6 skipped** (156.74 s), including the ten
multi-constraint merge regressions in `test_11_postprocess_constraints.py`, the
16 security regressions in `test_12_security.py` (§3.11), and six canonical
payload digest/order regressions in `test_12_conflict_policy.py` plus its
opt-in C++ CLI cross-check (§3.12).  The skips are: the extension-installed
degradation branch (`test_09_postprocess.py`), three real-binary tests needing
`KIMODO_PLUS_CPP`, the real-weights text-embedding E2E (`test_10_real_binary.py`)
and the opt-in `KMD_CONSTRAINT_DUMP` cross-check in `test_12_conflict_policy.py`.  Full command list + per-area results are in
`repo/python/SMOKE_TEST.md`. The suite covers: all 34 imports; asset integrity
(every skeleton/demo data file loadable); geometry/misc/sanitize/meta/tools/Stats; all four
skeletons + FK + SOMA 30↔77 expansion + BVH parser; **all 7 constraint types through
`constraints.py` → `create_conditions`** (mask cells and observed values verified against the
upstream formulas, incl. the "smooth root must be constrained" guard); motion-rep encode→inverse
round trips for KimodoMotionRep (unbatched/batched/normalized), ArdyMotionRep, TMRMotionRep, and
global↔local root conversion; exports round trips for Kimodo NPZ, AMASS/SMPL-X NPZ, SOMA BVH,
G1 MuJoCo CSV/qpos, `convert_motion_files`, `load_motion_file` and the `motion_convert` CLI;
and `post_process_motion` end-to-end with demo `constraints.json` files (SOMA30 EE/fullbody/
root2d and G1-34 EE).

## 6. Known upstream behaviours worth remembering for parity work

These are upstream semantics (not vendoring changes), confirmed by the smoke suite:

1. Upstream demo `motion.npz` files contain only `posed_joints`, `global_rot_mats`,
   `foot_contacts` (model outputs). `local_rot_mats` must be recovered with
   `SkeletonBase.global_rots_to_local_rots(...)` and `root_positions` from
   `posed_joints[:, root_idx]`; `load_motion_file` returns such NPZs verbatim.
2. `SkeletonBase.global_rots_to_local_rots` is an exact inverse of FK (verified <1e-6 on
   demo data); FK of the recovered locals matches the demo `posed_joints` to float32 noise.
3. `kinematics.fk`'s `rest_local_rots` branch is dead code upstream (`SkeletonBase` registers
   `rest_pose_local_rot`, never `rest_local_rots`), and `SkeletonBase.__init__`'s
   `"neutral_joints" in self.__dict__` assertions are dead for buffers. Confirmed by
   execution; do not assume these branches fire.
4. `smplx22` neutral joints have a non-zero root (pelvis) offset; `fk` recenters internally
   when `root_positions_is_global=True` (unchanged upstream behaviour).
5. `load_g1_csv` (and CSV→NPZ conversion) produces float64 tensors because `np.loadtxt`
   defaults to float64, whereas model Kimodo NPZ is float32; re-encoding float64 motion with
   `MujocoQposConverter` hits an upstream dtype error — cast to float32 first (the smoke
   tests do).
6. G1 CSV/qpos stores one DoF per hinge, so arbitrary 3D local rotations are projected: a
   qpos→motion→qpos round trip is stable to ~3e-3 rad while the root translation is exact.
7. `TMRMotionRep.inverse` is intentionally lossy/canonical (retrieval representation): only
   root trajectories round-trip; `KimodoMotionRep` and `ArdyMotionRep` are exact to float32.
8. `post_process_motion` raises `RuntimeError` when `motion_correction` is missing (upstream
   behaviour); with the extension installed it runs with or without constraints (no
   constraints still applies the foot-skate corrector).
9. Upstream `extract_input_motion_from_constraints` overwrites the complete joint pose per
   end-effector constraint, so multi-constraint files in upstream condition order can lose
   an earlier limb target; this repository intentionally diverges with the scoped,
   order-independent merge documented in §3.10 and the canonical v2 payload digest
   shared with C++ conditioning (§3.12).

## 7. How to re-verify this vendoring

```bash
cd /path/to/kimodo.cpp-plus/repo
pip install --break-system-packages -i https://pypi.tuna.tsinghua.edu.cn/simple -e python/
pip install --break-system-packages -e python/MotionCorrection   # optional, aarch64 OK
python python/tests/run_all.py
cd python && sha256sum -c VENDOR_MANIFEST.sha256   # from repo/python/
```

The upstream reference snapshot still contains the corrupt files listed in §4 — always load
data assets from `repo/assets/`, never from `upstream-src/kimodo/assets/`.
