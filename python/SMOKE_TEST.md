# Vendored Python stack — smoke test report

Tested artifact: `repo/python/` (vendored upstream `kimodo` post-processing/export stack +
`MotionCorrection` extension), verified on the target host on 2025-12-05.

## Environment (verified host)

| Component | Version |
|---|---|
| OS / CPU | Ubuntu 24.04, aarch64 (8 cores, no GPU) |
| Python | 3.12.3 |
| torch | 2.2.0 CPU (aarch64) |
| numpy | 1.26.4 — **numpy<2 is required** (torch 2.2.0 wheel is built against numpy 1.x) |
| scipy | 1.14.1 — required: `exports/mujoco.py` uses `Rotation.from_quat(..., scalar_first=True)` (scipy>=1.14) |
| einops | 0.8.2 |
| pybind11 | 3.1.0 |
| Eigen | 3.4.0 (`libeigen3-dev`) |
| g++ / CMake | 13.3.0 / 4.5.1 |
| bvhio | 1.5.4 + PyGLM 2.8.2 + SpatialTransform 1.3.3 (optional; installed for BVH tests) |

## Setup commands (verified)

```bash
cd /path/to/kimodo.cpp-plus/repo

# 1) vendored python package (assets are read from <repo>/assets)
pip install --break-system-packages -i https://pypi.tuna.tsinghua.edu.cn/simple -e python/

# 2) optional: C++ post-processing extension (required for post_process_motion)
pip install --break-system-packages -e python/MotionCorrection

# 3) optional: BVH export/import support
pip install --break-system-packages -i https://pypi.tuna.tsinghua.edu.cn/simple bvhio
```

`import kimodo` then resolves to `repo/python/kimodo` and assets to `<repo>/assets`.
Override the asset root with `KIMODO_ASSETS_DIR=/path/to/assets` if needed.

## Run the smoke suite

```bash
cd /path/to/kimodo.cpp-plus/repo
python -m pytest python/tests -q                    # 104 tests collected
# or without invoking pytest directly:
python python/tests/run_all.py

# numeric evidence report (not part of pytest):
python python/tests/evidence.py
```

### Final result

```
$ python -m pytest python/tests -q
103 passed, 1 skipped, 2 warnings in 117.05s (0:01:57)
```

The single skip is `test_09_postprocess.py::test_postprocess_requires_extension` — it only
runs on hosts **without** the `motion_correction` extension and verifies the documented
degradation path (`post_process_motion` raises a clear `RuntimeError`). Here the extension is
installed, so that case does not apply. The 2 warnings are benign: bvhio's PyGLM import
deprecation warning and the expected `UserWarning` when converting a 30-joint SOMA motion to
BVH (upstream expands to 77 joints).

### What each test file covers

| File | Tests | Coverage |
|---|---|---|
| `test_01_imports.py` | 38 | every vendored module imports (34 modules), no heavy model deps, asset-root resolution + `KIMODO_ASSETS_DIR` override in fresh interpreters |
| `test_02_assets.py` | 3 | asset integrity: every skeleton data file loads (torch/np/npz), all 4 skeletons build, all 16 demo `motion.npz` load with canonical keys, `meta.json`/`constraints.json` present |
| `test_03_geometry.py` | 6 | axis-angle/matrix/quaternion/cont6d round trips, orthonormality, known values |
| `test_04_misc.py` | 9 | sanitize (upstream examples), meta parsing, JSON I/O, `ensure_batched`, numpy<->torch, seeding, `Stats` normalize/unnormalize/save/load |
| `test_05_skeleton.py` | 9 | all skeletons, FK identity/consistency, root translation additivity, SOMA 30<->77 + `output_to_SOMASkeleton77` (incl. 4->6 foot-contact mapping), `expand_joint_names`, standard-T-pose round trip, BVH parser |
| `test_06_constraints.py` | 7 | **all 7 upstream constraint types** loaded from demo JSON and passed through `create_conditions`; exact mask-cell counts, masked frames and observed values (smooth root x/z/y, heading, cont6d, local positions); save/load round trip; SOMA30 constraints on SOMA77; crop; upstream guard for positions-without-smooth-root |
| `test_07_motion_rep.py` | 12 | `KimodoMotionRep` layout + encode->inverse (unbatched/batched/normalized), `global_root_to_local_root`<->`local_root_to_global_root`, rotate/translate/canonicalize, `ArdyMotionRep`, `TMRMotionRep`, `create_conditions(to_normalize=True)` |
| `test_08_exports.py` | 12 | Kimodo NPZ, AMASS/SMPL-X NPZ (z_up on/off), SOMA BVH (`standard_tpose` on/off), G1 CSV/qpos (incl. `mujoco_rest_zero`, batching, real-robot projection), `convert_motion_files` matrix, `load_motion_file`, `motion_convert` CLI, format inference |
| `test_09_postprocess.py` | 8 | extension availability, `post_process_motion` end-to-end on 4 demo cases (SOMA EE/fullbody/root2d, G1 EE), root2d trajectory correction, no-constraint path, FK consistency of corrected output, constraint-error improvement |

## Numeric evidence (from `python python/tests/evidence.py`)

Demo data: `assets/demo/examples/kimodo-soma-rp/04_ee_constraint/motion.npz` (151 frames,
30 joints) and `kimodo-g1-rp/04_ee_constraint/motion.npz` (149 frames, 34 joints) — real
upstream model outputs.

### Skeleton / motion representation

| Check | Result |
|---|---|
| FK(local, root) vs demo `posed_joints` | max abs diff `1.07e-06` |
| `global_rots_to_local_rots(global_rot_mats)` vs derived local | `0.0` |
| `KimodoMotionRep` features | `(151, 369)` = `9 + 12*30` |
| encode -> `inverse`: `posed_joints` | max abs diff `7.15e-07` |
| encode -> `inverse`: `local_rot_mats` | `2.80e-06` |
| encode -> `inverse`: `global_rot_mats` | `1.82e-06` |
| normalize -> unnormalize (synthetic split stats) | `1.79e-07` |
| `inverse(normalized)` vs `inverse(raw)` | `2.38e-07` |
| SOMA 30 -> 77 expansion | local `(151,77,3,3)`, posed `(151,77,3)`, foot contacts `(151,6)` |

### Constraints -> conditioning tensors

7/7 upstream types exercised: `root2d`, `fullbody`, `left-hand`, `right-hand`, `left-foot`,
`right-foot`, `end-effector` (base class with `joint_names`). Checks performed per type:

- exact mask cells per feature block (e.g. SOMA30 EE: 2 frames x 4 constraints =
  `smooth_root_pos` 6 cells, `global_root_heading` 4, `local_joints_positions` 48,
  `global_rot_data` 48 => 106 cells, frames `[28, 94]`),
- observed values: `smooth_root_pos` x/z = constraint `smooth_root_2d`, y = `root_y_pos`,
  heading = `[cos, sin]`, cont6d = `matrix_to_cont6d(global_joints_rots)`,
  local positions = `global_joints_positions - [smooth_x, 0, smooth_z]`,
- no rows outside constrained frames are masked,
- constraining global positions without the smooth root raises the upstream `ValueError`,
- `save_constraints_lst` -> `load_constraints_lst` round trip: max position diff `3.4e-06`
  (float32, SOMA 30-joint JSON expanded through 77 and back),
- 30-joint demo JSON loaded against `SOMASkeleton77`: mask 394 cells (formula verified).

### Export formats (all formats whose optional deps are present)

| Format | Optional dep | Round-trip result |
|---|---|---|
| Kimodo NPZ (`save_kimodo_npz`/`load_motion_file`) | none | local `max|d| = 0.0`; 7 canonical keys |
| AMASS / SMPL-X NPZ (`AMASSConverter`, z_up True/False) | none | local `1.91e-06`, root `1.49e-08` |
| SOMA BVH (`save_motion_bvh` -> `bvh_to_kimodo_motion`) | bvhio 1.5.4 | local `2.66e-05`, root `1.19e-07`, fps 30.0, 77 joints; both `standard_tpose=True/False` |
| G1 MuJoCo CSV/qpos (`MujocoQposConverter`, `load_g1_csv`) | none | qpos shape `(149, 36)`; re-encode `max|d| = 3.43e-03` (single-DoF hinge projection), root `0.0` |
| MuJoCo qpos variants | none | batched `(1,T,36)`, `mujoco_rest_zero`, `project_to_real_robot_rotations`, `apply_g1_real_robot_projection` all finite/expected shapes |
| `convert_motion_files` library + `python -m kimodo.scripts.motion_convert` CLI | bvhio for BVH legs | kimodo<->SOMA-BVH, kimodo<->AMASS, kimodo<->G1-CSV all produce files that reload |

### Post-processing (MotionCorrection extension)

Verdict: **extension builds and runs on aarch64; `post_process_motion` works end-to-end
with demo constraints.json files.**

Build/verification commands (from `repo/`):

```bash
pip install --break-system-packages -e python/MotionCorrection
python -c 'import motion_correction; print(motion_correction.correct_motion)'   # builtin OK
python python/MotionCorrection/run_test.py
# -> Test completed successfully
```

End-to-end results on demo data (`post_process_motion(local[B,T,J,3,3], root[B,T,3],
contacts[B,T,4], skeleton, constraints_lst)`):

| Demo | Constraints | Output | Constraint error (mean joint position, before -> after) |
|---|---|---|---|
| `kimodo-soma-rp/04_ee_constraint` | 4 EE | local max|d| `0.0145`, all finite | 0.0000 -> 0.0000 (motion already satisfies them) |
| `kimodo-soma-rp/03_full_body_keyframes` | fullbody | local max|d| `0.0939`, root `0.0045` | — (keyframes preserved) |
| `kimodo-soma-rp/05_root_path` | root2d | root xz error `0.1056 -> 0.0317` | corrected toward trajectory |
| `kimodo-g1-rp/04_ee_constraint` | 4 EE | local max|d| `0.8691` | right-hand `0.0292 -> 0.0000`, left-foot `0.0141 -> 0.0034`, right-foot `0.0170 -> 0.0016`, left-hand `0.0124 -> 0.0000` |

Also verified: corrected `local_rot_mats` are valid rotation matrices, FK of the corrected
motion reproduces returned `posed_joints` (<=1e-4), and `post_process_motion` works with
`constraint_lst=None` (upstream still applies the foot-skate corrector).

Without the extension (e.g. unsupported host), `kimodo.optional_deps.motion_correction_available()`
returns `False` and `post_process_motion()` raises the upstream `RuntimeError`; inverse +
exports keep working. The extension can also be run from its in-place build directory if a
global install is undesirable (see `MotionCorrection/AARCH64.md`).

## Asset integrity

- All skeleton data files load (`torch.load` / `numpy.load` / `np.load`): `somaskel30`, `somaskel77`,
  `g1skel34`, `smplx22` `joints.p` (+ `relaxed_hands_rest_pose.npy`, `bvh_joints.p`,
  `standard_t_pose_global_offsets_rots.p`, `g1.xml`, `rest_pose_local_rot.p`, beta/mean-hands, skin npz).
- All 16 demo `motion.npz` load with `posed_joints` / `global_rot_mats` / `foot_contacts`
  (`float32`, 30 or 34 joints); 16 `meta.json`; 10 `constraints.json` parse.
- Corruption check: no `Package size exceeded ...` placeholder content in any data file
  (the fetched upstream snapshot had 7 corrupt files; the 4 data-file copies in `repo/assets`
  were repaired during scaffolding and are documented in `repo/assets/README.md`).

## Notes / caveats

- Demo `motion.npz` contains model outputs only (`posed_joints`/`global_rot_mats`/`foot_contacts`).
  Tests derive `local_rot_mats` via `SkeletonBase.global_rots_to_local_rots` and
  `root_positions` from `posed_joints[:, root_idx]`; FK re-check matches `1.07e-06`.
- `load_g1_csv` returns float64 tensors (`np.loadtxt` default) while model Kimodo NPZ is
  float32; cast before re-encoding with `MujocoQposConverter` (upstream dtype behaviour).
- `TMRMotionRep.inverse` is a canonical/retrieval representation (lossy by design); only its
  root trajectory round-trips. `KimodoMotionRep`/`ArdyMotionRep` are exact to float32.
- BVH tests are skipped automatically when `bvhio` is not installed; all other formats need
  no optional dependency.
