# Constraint Input Specification (C++ port of upstream Kimodo constraints)

Status: **authoritative port spec** for kimodo.cpp-plus task T2. Audience: the
C++ constraint module (T4/T5), the sampling integration (T8), the vendored Python
sub-set (T6/T7) and the parity suite (T9). Every semantic statement below was
verified against the upstream code and/or measured on CPU with torch 2.2 +
numpy 1.26 (evidence is quoted inline). The independent reference oracle that
accompanies this document is docs/ref_conditioning.py.

Machine-readable companions:

- docs/ref_conditioning.py - independent pure-numpy reference implementation of
  load_constraints_lst() + create_conditions() with a golden self-test
  (python3 docs/ref_conditioning.py --selftest). T9 should adopt it as the
  reference oracle and cross-check it against the vendored upstream package.
- tools/skeleton_data.json - generated skeleton tables (T4); source of every
  joint name / parent / index in this document.
- tools/gen_skeleton_data.py - the only sanctioned way to regenerate those
  tables from the vendored assets.
- assets/demo/examples/** - upstream demo constraints JSON (parity fixtures).

Conventions in this document:

- f32 means IEEE-754 binary32. All upstream math that matters here is f32
  (torch default dtype); the upstream assets are stored in a mix of f32/f64 but
  are cast to f32 before entering any math.
- Row-major layout everywhere: a (T, D) tensor is T rows of D contiguous floats.
  A rotation matrix is 9 floats in row-major order (m00,m01,m02,m10,...).
- Frame indices are 0-based and refer to the generated clip.
- "EE" means end-effector.
- Upstream line references are kimodo/... relative to the upstream repo root
  (nv-tlabs/kimodo main; the local read-only mirror is upstream-src/).

---

# 1. Upstream source revision and data provenance

The C++ module must reproduce the upstream snapshot that the Python side
vendors. That snapshot is nv-tlabs/kimodo **main** as cloned for this project.
It was verified byte-identical to GitHub main for the path that matters:
kimodo/constraints.py has sha256
f438dd7114b04e000472eb319dc3ebb1c5b32a21515c43f7da6fc6325345100d both locally
and from raw.githubusercontent.com/nv-tlabs/kimodo/main/kimodo/constraints.py.
Regenerate the full hash list with:

~~~sh
sha256sum upstream-src/kimodo/constraints.py
curl -sSL https://raw.githubusercontent.com/nv-tlabs/kimodo/main/kimodo/constraints.py | sha256sum
~~~

## 1.1 Corrupt files in the initial snapshot (must be repaired)

The first download of upstream-src replaced ~7 large files with a GitHub
"Package size exceeded the configured limit of 50 MB" placeholder. They were
fetched again from raw.githubusercontent.com and are repaired in
repo/assets/**. Anyone re-creating the snapshot must check for placeholder
content:

~~~sh
grep -rl "Package size exceeded the configured limit" /path/to/upstream-src
~~~

Files affected and their state (sha256 of the repaired bytes):

| path (upstream layout) | repaired bytes | sha256 |
|---|---:|---|
| kimodo/assets/skeletons/smplx22/joints.p | 1431 | cb4a2fdb4f1a5b49314b3e13eb33bf35700f4a2aef09c7a1976123f9154976e9 |
| kimodo/assets/skeletons/somaskel77/standard_t_pose_global_offsets_rots.p | 4653 | 464a8a95159d5e26ad24a702107aec86698935deeb034e02c9fe51e55472d75b |
| MotionCorrection/src/cpp/Math/Quaternion.h | 5522 | (not needed by the constraint path; needed to build MotionCorrection in T6) |
| docker_requirements.in, docs/source/api_reference/_generated/kimodo.demo.rst, 2x demo motion.npz | n/a | not needed for constraints; demo npz replaced in repo/assets |

The smplx22 joints.p repair matters: without it smplx22 neutral joints cannot be
loaded. The standard_t_pose file matters only for BVH import/export
(to_standard_tpose / from_standard_tpose), not for constraints.

## 1.2 Asset provenance / hashes used by the generated C++ tables

Vendored under repo/assets/skeletons (Apache-2.0, see repo/assets/README.md).
Dtypes were measured with torch.load:

| file | shape | dtype | sha256 |
|---|---|---|---|
| smplx22/joints.p | (22,3) | **float32** | cb4a2fdb...976e9 |
| somaskel30/joints.p | (30,3) | **float64** | f8582822...e4e8a |
| somaskel77/joints.p | (77,3) | float64 | dc5fd8e3...97ce7 |
| somaskel77/bvh_joints.p | (77,3) | float64 | acea0ea0...d109 (BVH export only) |
| somaskel77/relaxed_hands_rest_pose.npy | (77,3,3) | float32 | 64a3828e...b64c (30->77 expansion) |
| somaskel77/standard_t_pose_global_offsets_rots.p | (77,3,3) | float32 | 464a8a95...d75b (BVH only) |
| g1skel34/joints.p | (34,3) | float64 | 16b6c234...d985e |
| g1skel34/rest_pose_local_rot.p | (34,3,3) | float32 | 23b36423...fa41 (**never applied by FK**, see 3.2) |

The generated tables in tools/skeleton_data.json are the normative numbers; the
C++ module is asset-free and compiles them in (src/constraint/skeleton_data_gen.inc).
Upstream loads neutral joints as follows (kimodo/skeleton/base.py:70-88):

~~~python
neutral_joints = torch.load(pfolder / "joints.p").squeeze()
global_rot_offsets = torch.load("standard_t_pose_global_offsets_rots.p").squeeze()
rest_pose_local_rot = torch.load("rest_pose_local_rot.p").squeeze()
~~~

---

# 2. Coordinate system, canonical frame, units

From upstream docs/source/user_guide/constraints.md and
docs/source/key_concepts/motion_representation.md:

- Right-handed, **Y up, +Z forward**. Ground plane is XZ.
- Units: meters, radians.
- The training data is canonicalized: at frame 0 the smoothed root starts at
  XZ = (0,0) and the body heading is randomized and passed as the explicit
  geneation input first_heading_angle. Constraint values are authored relative
  to that canonical origin.
- root_positions Y is the **absolute hip height above the ground** (standing
  ~0.9 m for SOMA/G1; SMPL-X's neutral pelvis y is about -0.372 m and the
  published model expects the same "hip above ground" convention).
- global_root_heading is a **[cos(theta), sin(theta)] pair**, not radians.
- heading definition (kimodo/motion_rep/feature_utils.py:110-125):

~~~python
r_hip, l_hip = skeleton.hip_joint_idx          # order: right, left
diff = posed_joints[:, :, r_hip] - posed_joints[:, :, l_hip]
heading_angle = torch.atan2(diff[..., 2], -diff[..., 0])
~~~

so theta = atan2(dz, -dx), where d = right_hip - left_hip in world space.
Measured neutral-pose headings (identity local rotations, root at origin):
smplx22 0.049178 rad, somaskel30 0.001228 rad, g1skel34 ~0 rad,
somaskel77 0.001228 rad (the 77 and 30 skeletons share the same hip vector).

---

# 3. Skeletons

Four skeletons, exactly the upstream classes (kimodo/skeleton/definitions.py):

| skeleton key (upstream name) | class | J | source |
|---|---|---:|---|
| smplx22 | SMPLXSkeleton22 | 22 | definitions.py:338 |
| somaskel30 | SOMASkeleton30 | 30 | definitions.py:182 |
| somaskel77 | SOMASkeleton77 | 77 | definitions.py:14 |
| g1skel34 | G1Skeleton34 | 34 | definitions.py:286 |

Model/session mapping used by kimodo.cpp: GGUF metadata key kimodo.skeleton is
one of smplx22 / soma30 / g1skel34 (src/skeleton.hpp:94-99) - the aliases soma30
and soma77 map to somaskel30 / somaskel77 in the new module
(tools/skeleton_data.json: aliases). The released models predict on the session
skeleton somaskel30 (SOMA), g1skel34 (G1), smplx22 (SMPL-X). Constraints JSON
may be authored on somaskel77 for SOMA; conversion happens inside
_load_constraints_ (3.4).

## 3.1 Skeleton tables

Full joint name / parent-index tables live at the end of this document
(Appendix A) and in tools/skeleton_data.json. Summary of the semantics that the
constraint path depends on:

~~~text
| skeleton | J | D = 9+12J | root dim | body dim D-5 | local root dim | D for 30->77 session (77) |
|---|---:|---:|---:|---:|---:|---:|
| smplx22 | 22 | 273 | 5 | 268 | 4 | 933 |
| somaskel30 | 30 | 369 | 5 | 364 | 4 | 933 |
| somaskel77 | 77 | 933 | 5 | 928 | 4 | 933 |
| g1skel34 | 34 | 417 | 5 | 412 | 4 | 933 |
~~~

Root is always joint 0 (verified for all four skeletons; upstream
SkeletonBase.__init__ asserts exactly one parent == -1, and
kinematics.compute_idx_levels assumes parents[i] < i).
Every parent index is smaller than the child index, so a simple ascending loop
is a valid FK order (but implement level order to preserve upstream float
operation order; see 5).

## 3.2 Neutral joints: source, format, and the rest-pose trap

- neutral_joints[j] = world-space joint position of the upstream rest pose
  (joints.p), J x 3. Stored f64 upstream for somaskel30/77/g1skel34 and f32 for
  smplx22, then **cast to the local-rotation dtype (f32) inside fk()**
  (kinematics.py:48, 34-35). C++ must store f32.
- The upstream assertion "neutral_joints[0] == 0" (base.py:112-113) is **dead
  code**: nn.Module buffers are not in self.__dict__, so the guard never runs.
  Measured: smplx22 neutral root is [0.0022525, -0.3722622, 0.0123290], NOT
  zero. This is harmless because fk() subtracts neutral_joints[root_idx] before
  composing (kinematics.py:50-54), so the numbers that enter the math are
  neutral - neutral[root] (root exactly zero). Generated C++ tables may
  therefore either store the raw asset values or the recentered values; T4's
  generator stores the RAW asset values (verified: smplx22
  neutral_joints[0] = [0.0022525, -0.3722622, 0.0123290] in
  skeleton_data_gen.inc). This is equivalent under fk(), which subtracts
  neutral_joints[root_idx] internally.
- Rest-pose trap (verified, contradicts a naive reading of the upstream code):
  kinematics.fk() begins with

~~~python
rest_local = getattr(skeleton, "rest_local_rots", None)
if rest_local is not None:
    local_joint_rots = einsum("jmn,...jno->...jmo", rest_local, local_joint_rots)
~~~

  but no skeleton class ever sets rest_local_rots. SkeletonBase registers the
  g1 asset as **rest_pose_local_rot** (base.py:84-87), not rest_local_rots, so
  the branch is dead for all four skeletons. Measured on all four:
  hasattr(sk, "rest_local_rots") is False; only g1skel34 has
  rest_pose_local_rot (used by kimodo/viz/scene.py:463 for the visual initial
  pose). Consequence: **FK never applies the baked rest pose**, and local
  rotations are in the same frame as the rest/neutral skeleton. The C++ port
  must not apply g1 rest_pose_local_rot either.
- Independence proof (measured): for all four skeletons,
  fk(identity local rots, root=0) == neutral - neutral[root] to <= 6e-8.
- SkeletonBase also loads standard_t_pose_global_offsets_rots.p when present
  (somaskel77) and bvh_joints.p (somaskel77). Those are used only by
  to_standard_tpose/from_standard_tpose and BVH import/export, never by
  constraints/FK.

## 3.3 End-effector expansion (SkeletonBase.expand_joint_names)

kimodo/skeleton/base.py:135-173. The five addressable names, **exactly these
case-sensitive strings** and in this fixed order:

~~~python
base_ee = ["LeftFoot", "RightFoot", "LeftHand", "RightHand", "Hips"]
~~~

Translation table (rot = joints whose global rotation is constrained; pos =
joints whose global position is constrained; both in canonical order):

~~~text
| skeleton | end-effector | rot_indices | pos_indices |
|---|---|---|---|
| smplx22 | LeftFoot | [7] | [7, 10] |
| smplx22 | RightFoot | [8] | [8, 11] |
| smplx22 | LeftHand | [20] | [20] |
| smplx22 | RightHand | [21] | [21] |
| smplx22 | Hips | [0] | [0] |
| somaskel30 | LeftFoot | [24] | [24, 25] |
| somaskel30 | RightFoot | [28] | [28, 29] |
| somaskel30 | LeftHand | [13] | [13, 15] |
| somaskel30 | RightHand | [19] | [19, 21] |
| somaskel30 | Hips | [0] | [0] |
| somaskel77 | LeftFoot | [69] | [69, 70, 71] |
| somaskel77 | RightFoot | [74] | [74, 75, 76] |
| somaskel77 | LeftHand | [14] | [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38] |
| somaskel77 | RightHand | [42] | [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66] |
| somaskel77 | Hips | [0] | [0] |
| g1skel34 | LeftFoot | [6] | [6, 7] |
| g1skel34 | RightFoot | [13] | [13, 14] |
| g1skel34 | LeftHand | [24] | [24, 25] |
| g1skel34 | RightHand | [32] | [32, 33] |
| g1skel34 | Hips | [0] | [0] |
~~~

Rules (base.py:147-173):

1. pelvis_name = bone_order_names[root_idx] (the skeleton root, always joint 0).
2. base_pos_names[i] = the whole chain for the i-th EE group
   (left_foot_joint_names / right_foot_joint_names / left_hand_joint_names /
   right_hand_joint_names / [pelvis_name]).
3. base_rot_names[i] = the **first** joint of the same chain
   (chain[:1]) / [pelvis_name].
4. For each requested joint name, append rot names then pos names; input order
   of joint_names is preserved. Duplicates are NOT deduplicated at this stage
   (they collapse later in get_unique_index_and_data, see 7.3).
5. An unknown name raises ValueError from list.index(); upstream docs showing
   snake_case ("left_hand") are wrong - only the five PascalCase strings work
   (measured: ValueError for "left_hand").

The resulting per-skeleton indices are in the table above. Note the SOMA-77
left/right hand chains contain 25 joints each (wrist + 4 per finger + End,
thumb has 4), so an EE hand constraint on a 77 session masks 25*3 position
columns and 6 rotation columns.

## 3.4 SOMA 30 <-> 77 conversion

Implemented in kimodo/skeleton/definitions.py:239-283 and used by
kimodo/constraints.py:17-35.

### 3.4.1 Index mapping

SOMASkeleton30.get_skel_slice(SOMASkeleton77)
(base.py:262-278) returns, for each 30-joint entry, its index in the 77 joint
order:

~~~python
skel_slice = [somaskel77.bone_index[name] for name in somaskel30.bone_order_names]
~~~

The exact 30-element list (also in tools/skeleton_data.json
soma_conversion.mapping):

~~~text
| i30 | somaskel30 name | i77 | somaskel77 name |
|---:|---|---:|---|
| 0 | Hips | 0 | Hips |
| 1 | Spine1 | 1 | Spine1 |
| 2 | Spine2 | 2 | Spine2 |
| 3 | Chest | 3 | Chest |
| 4 | Neck1 | 4 | Neck1 |
| 5 | Neck2 | 5 | Neck2 |
| 6 | Head | 6 | Head |
| 7 | Jaw | 8 | Jaw |
| 8 | LeftEye | 9 | LeftEye |
| 9 | RightEye | 10 | RightEye |
| 10 | LeftShoulder | 11 | LeftShoulder |
| 11 | LeftArm | 12 | LeftArm |
| 12 | LeftForeArm | 13 | LeftForeArm |
| 13 | LeftHand | 14 | LeftHand |
| 14 | LeftHandThumbEnd | 18 | LeftHandThumbEnd |
| 15 | LeftHandMiddleEnd | 28 | LeftHandMiddleEnd |
| 16 | RightShoulder | 39 | RightShoulder |
| 17 | RightArm | 40 | RightArm |
| 18 | RightForeArm | 41 | RightForeArm |
| 19 | RightHand | 42 | RightHand |
| 20 | RightHandThumbEnd | 46 | RightHandThumbEnd |
| 21 | RightHandMiddleEnd | 56 | RightHandMiddleEnd |
| 22 | LeftLeg | 67 | LeftLeg |
| 23 | LeftShin | 68 | LeftShin |
| 24 | LeftFoot | 69 | LeftFoot |
| 25 | LeftToeBase | 70 | LeftToeBase |
| 26 | RightLeg | 72 | RightLeg |
| 27 | RightShin | 73 | RightShin |
| 28 | RightFoot | 74 | RightFoot |
| 29 | RightToeBase | 75 | RightToeBase |
~~~

### 3.4.2 local rotations 30 -> 77 (SOMASkeleton30.to_SOMASkeleton77, definitions.py:246-256)

~~~python
local77 = relaxed_hands_rest_pose.clone().repeat(nF,1,1,1)   # [nF,77,3,3] f32
local77[:, skel_slice] = local30                              # overwrite the 30 joints
~~~

relaxed_hands_rest_pose is loaded lazily from
assets/skeletons/somaskel77/relaxed_hands_rest_pose.npy, shape (77,3,3) f32,
and is a full local-rotation matrix for all 77 joints. Non-identity entries are
only the finger joints (measured: joints 15-17,19-22,24-27,29-32,34-37 and the
right-hand mirror 43-45,47-50,52-56,58-61,63-66 deviate from identity by up to
0.56 rad; HeadEnd deviates by 1e-6; all other joints are exactly identity).

### 3.4.3 local rotations 77 -> 30 (SOMASkeleton30.from_SOMASkeleton77, definitions.py:258-262)

~~~python
local30 = local77[:, skel_slice]
~~~

### 3.4.4 Constraint conversion rule (constraints.py:17-35)

Given the local rotation matrices loaded from JSON and the session skeleton:

- if J_json == J_session: use as-is;
- if J_json == 77 and session is SOMASkeleton30: from_SOMASkeleton77;
- if J_json == 30 and session is SOMASkeleton77: SOMASkeleton30().to_SOMASkeleton77;
- otherwise raise ValueError with exactly:
  "Constraint joint count ({n}) does not match skeleton joint count ({m}). Only
  SOMA 30<->77 conversion is supported." (measured).

Important measured property: conversion preserves **local rotations only, not
global results**. The 30 and 77 skeletons are separate assets whose parent-local
offsets differ for the "end" joints (e.g. 30's LeftHandMiddleEnd is a direct
child of LeftHand, 77's is a 4-deep finger chain). Measured on a random 77-joint
constraint converted to a 30 session: global positions of the 30 FK differ from
the sliced 77 FK by up to 0.029 m. Tests must therefore compare local rotations
against the conversion, not global positions across skeletons.

### 3.4.5 Output conversion 30 -> 77 (output dict, definitions.py:264-283)

The upstream model returns 30-joint motion; Kimodo.output_to_SOMASkeleton77
converts the *output* before returning to users:

- local_rot_mats = to_SOMASkeleton77(local_rot_mats)
- global_rot_mats, posed_joints = re-run fk on the 77 skeleton with the same
  root_positions
- foot_contacts 4 -> 6 channels, order
  [L_heel, L_toe, L_toe_end, R_heel, R_toe, R_toe_end] = fc[:, [0,1,1,2,3,3]]
- every other key is copied unchanged.

This is a Python-side step in kimodo.cpp-plus (vendored), not a C++ step, but
the C++/Python contract must keep root_positions local rotations well-defined
(see 9).

---

# 4. Math primitives (exact formulas)

## 4.1 axis-angle -> rotation matrix (kimodo/geometry.py:53-77)

Input (...,3), output (...,3,3), f32.

~~~python
eps = 1e-6
angle = ||a||                       # (...,1)
axis  = a / (angle + eps)           # note: angle+eps, not clamp
x,y,z = axis[...,0], axis[...,1], axis[...,2]
K = [[ 0, -z,  y],
     [ z,  0, -x],
     [-y,  x,  0]]
R = I + sin(angle)*K + (1-cos(angle))*(K @ K)
~~~

Notes: the eps makes the zero vector map to exactly the identity (sin 0=0,
1-cos 0=0 regardless of axis value); do not special-case ||a||=0 differently.
The C++ implementation is src/constraint/math3d.hpp (T4).

## 4.2 matrix -> 6D continuous (kimodo/geometry.py:21-27)

cont6d = concat(matrix[..., 0], matrix[..., 1]) - i.e. the **first two columns**
(column 0: m00,m10,m20; column 1: m01,m11,m21), 6 floats. Not rows.

## 4.3 6D continuous -> matrix (kimodo/geometry.py:30-50)

needed for decode/inverse (Python side) and for the C++ decode path
(src/motion_decode.cpp already implements exactly this):

~~~python
x = normalize(cont6d[0:3])
z = normalize(cross(x, cont6d[3:6]))
y = cross(z, x)
R = [x y z]  # columns
~~~

## 4.4 heading (see section 2)

theta = atan2(dz, -dx) where d = posed(right_hip) - posed(left_hip) (world
coordinates, after FK). global_root_heading = [cos theta, sin theta].
f32 atan2/cos/sin; the C++ implementation must use the same argument order.

## 4.5 matrix <-> quaternion and matrix -> axis-angle (Python side, for exports/save)

kimodo/geometry.py:80-216 re-implements PyTorch3D conventions:

- quaternions are (w,x,y,z) real-first;
- quaternion_to_matrix: two_s = 2 / ||q||^2 standard formula;
- matrix_to_quaternion: q_abs = sqrt(max(0, 1 +/- m_ii +/- m_jk...)),
  quat_by_rijk candidates divided by 2*max(q_abs, 0.1), select argmax with
  one_hot (PyTorch3D algorithm);
- matrix_to_axis_angle goes through matrix_to_quaternion then
  quaternion_to_axis_angle, which canonicalizes sign (flip if w < -eps, or
  |w|<=eps and x<0 with eps=1e-6), angle = 2*atan2(||xyz||, w), and
  small-angle scale = 2 when ||xyz|| < eps else angle/||xyz||.

These are needed by save_constraints_lst (Python) and exports; the C++ module
only needs them if T5 adds a save path (it is not required for conditioning).
Parity note: JSON round-trip through get_save_info -> axis-angle -> JSON ->
axis_angle_to_matrix -> FK changes positions by ~3.2e-6 m (measured), so a
save/reload parity test must use an absolute tolerance >= 1e-5.

## 4.6 f32 accumulation and expected tolerances (measured)

- C++-style f32 FK vs upstream torch f32 FK: max abs diff 1.2e-7 .. 2.4e-7 over
  all four skeletons (rotations and positions).
- global_rots_to_local_rots round-trip: 6.6e-7.
- axis-angle JSON save/reload round-trip: position error up to 3.2e-6.
- numpy (docs/ref_conditioning.py) vs torch upstream create_conditions output:
  root2d-only files are bit-identical; fullbody/EE files differ by at most
  4.7e-7, mask identical (measured on all 10 demo files).
- Recommended parity thresholds: features conditioning atol=1e-5,
  rtol=1e-4 (handover suggestion; validated by the numbers above). Mask must be
  bit-identical. FK-specific test: atol=1e-5.
- FMA contraction is disabled for the whole constraint module on GCC/Clang
  (`-ffp-contract=off`) and MSVC (`/fp:precise`) in
  `src/constraint/CMakeLists.txt`: `kimodo_constraint`, `kmd-constraint-dump`
  and every constraint test target (which include the inline `math3d.hpp`
  helpers) compile with the flag. aarch64 GCC otherwise defaults to
  `-ffp-contract=fast` and fuses `a*b+c` in Rodrigues/FK/cont6d into
  `fmadd`/`fmla`, changing results by ulps relative to upstream torch separate
  operations. `tests/constraint/math3d_test.cpp` pins bit-exact results against
  separately-rounded (volatile) reference computations for
  `axis_angle_to_matrix`, `mat3_mul`, `mat3_vec3_mul` and `dot`, so removing
  the flag fails on aarch64.

---

# 5. Forward kinematics (the exact algorithm)

Upstream chain: SkeletonBase.fk (base.py:236-248) -> kinematics.fk
(kinematics.py:15-73) -> batch_rigid_transform -> forward_kinematics
(kinematics.py:98-184).

## 5.1 Algorithm (root_positions_is_global=True, the only mode used)

Inputs: local rotations R_local[K,J,3,3] f32, root positions p_root[K,3] f32.
Outputs: global rotations G[K,J,3,3], posed joints P[K,J,3] (world), and
posed_joints_norootpos P0 = P - p_root.

1. Optional rest-pose multiply: **NOT applied** (dead branch, see 3.2).
2. neutral = neutral_joints (f32). If root_positions_is_global:
   neutral = neutral - neutral[root_idx] (so neutral[root] == 0).
3. rel[j] = neutral[j] - neutral[parent(j)] for j != root; rel[root] = neutral[root] = 0.
4. T_j = [R_local[j] | rel[j]] (4x4 model matrix; the bottom row is 0 0 0 1).
   Root transform: T_root = T_root.
   Children, in increasing hierarchy level: T_j = T_parent @ T_j.
5. posed_joints_norootpos[j] = translation part of T_j.
6. posed_joints = posed_joints_norootpos + root_positions[K,1,3] (broadcast per frame).
7. global_joints_rots[j] = rotation part of T_j.

Implementation notes for C++ (src/constraint/fk.* is already on this model):

- Process joints in level order (compute_idx_levels, kinematics.py:76-95). Any
  parent-before-child order gives the same mathematical result; level order is
  the literal upstream order.
- Use f32. Upstream torch computes 3x3 @ 3x3 and level-wise 4x4 composition per
  frame; a naive f32 loop is within 2.4e-7 of torch (measured), so no f64
  staging is needed.
- Do not use src/skeleton.hpp's existing offsets for FK semantics other than as
  a cross-check: offsets[j] = neutral[j]-neutral[parent] equals what is used here
  for all non-root joints (verified diff <= 5e-10 for somaskel30 and g1skel34;
  smplx22 baseline offsets also match except the root row, which is 0 in the
  baseline and equivalent after recentering).

## 5.2 What FK is used for in the constraint path

Every fullbody / left-hand / right-hand / left-foot / right-foot / end-effector
JSON entry is converted with:

~~~python
local_rot_mats = axis_angle_to_matrix(local_joints_rot)       # [K,J,3,3]
local_rot_mats = _convert_constraint_local_rots_to_skeleton(...)  # 30<->77
global_rots, global_pos, _ = skeleton.fk(local_rot_mats, root_positions)
~~~

The six derived constraint values then are (constraints.py:182-386):

- global_joints_positions (K,J,3) = FK posed joints (world);
- global_joints_rots (K,J,3,3) = FK global rotations;
- smooth_root_2d (K,2): from JSON if present (see 6.5 quirk), else
  global_joints_positions[:, root_idx, [0,2]];
- root_y_pos (K,) = global_joints_positions[:, root_idx, 1];
- global_root_heading (K,2) = [cos, sin](heading(FK positions));
- EE sets additionally compute pos_indices / rot_indices from joint_names (3.3).

root2d constraints perform no FK at all - they only carry the 2D path (and an
optional heading pair) from JSON.

## 5.3 Rest heading and first_heading_angle

At identity local rotations, the heading is the neutral heading listed in
section 2 (nonzero but tiny for SOMA/SMPL-X). first_heading_angle is a
*generation* input (radians, default 0.0 = "facing +Z"), not part of the
constraints JSON; it is fed to the denoiser as [cos, sin] through a linear layer
(model/backbone.py:188-208) when the model config has
input_first_heading_angle=True. See 8.4.

---

# 6. constraints.json: schema, parsing, and internal state

Reference: kimodo/constraints.py. The file is a **JSON array of objects**. Each
object is one constraint set; the order of objects matters (see 7.3). Upstream
docs: docs/source/user_guide/constraints.md.

## 6.1 The seven constraint types

kimodo/constraints.py:555-563:

| JSON "type" | Python class | joint_names semantics |
|---|---|---|
| root2d | Root2DConstraintSet | n/a (no FK, no joints) |
| fullbody | FullBodyConstraintSet | all J joints positions (+ heading/root) |
| left-hand | LeftHandConstraintSet | EE with joint_names = ["LeftHand"] |
| right-hand | RightHandConstraintSet | EE with joint_names = ["RightHand"] |
| left-foot | LeftFootConstraintSet | EE with joint_names = ["LeftFoot"] |
| right-foot | RightFootConstraintSet | EE with joint_names = ["RightFoot"] |
| end-effector | EndEffectorConstraintSet | joint_names REQUIRED in JSON |

## 6.2 Fields

Let K = len(frame_indices), J = number of joints in local_joints_rot (which may
be 30 or 77 even when the session skeleton is 30/77 respectively; see 3.4).

| field | JSON shape | f32 tensor after load | required | used by |
|---|---|---|---|---|
| type | string | - | always | dispatch |
| frame_indices | [K] ints | int64 (torch.tensor(list)) | always | all types |
| local_joints_rot | [K,J,3] floats (axis-angle) | f32, from torch.tensor | fullbody + all EE | FK |
| root_positions | [K,3] floats | f32 | fullbody + all EE | FK input |
| smooth_root_2d | [K,2] floats (or [K,3], see 6.5) | f32 | root2d; optional fullbody/EE | 2D root / local reference |
| joint_names | [str] | list[str] | **only** base "end-effector" | EE expansion |
| global_root_heading | [K,2] floats [cos,sin] | f32 | optional, **root2d only** | heading block |

Measured demo inventory: the 10 demo files under assets/demo/examples use only
root2d (with smooth_root_2d [K,2]), fullbody and the four shorthand EE types;
they always carry local_joints_rot + root_positions + smooth_root_2d for
fullbody/EE; none uses the base "end-effector" type, joint_names, or
global_root_heading. Do not infer that the optional fields are unimportant -
T5/T9 must cover them synthetically (docs/ref_conditioning.py golden exercises
end-effector + joint_names; see 7.5).

JSON parsing details (constraints.py:164-179, 303-325, 485-512):

- from_dict does torch.tensor(dico[...]) for every array -> dtype float32 for
  float JSON (Python floats); integer-valued JSON arrays become int64 tensors
  (harmless: assignment into the f32 observed buffer casts; measured). For
  frame_indices the C++ parser accepts finite JSON floats with an integral
  value (np.asarray(..., dtype=int64) semantics) and rejects non-integral
  floats, booleans, strings and out-of-range integers.
- Missing required keys raise KeyError in Python (e.g. base end-effector without
  joint_names raises KeyError: 'joint_names'; measured). The C++ parser should
  return a structured error instead; the parity tests only compare successful
  cases.
- No bounds validation: frame indices are stored as given. Negative indices are
  silently accepted and Python-style wrap in the write step (measured: frame -1
  writes the last frame). Indices >= T raise IndexError at conditioning time
  ("index N is out of bounds for dimension 0 with size T"). The C++ port SHOULD
  reject negative/out-of-range frames with a clear error (documented divergence:
  upstream silently wraps negatives; parity tests will not use them).
- No finiteness validation upstream: a legal JSON number such as `1e39` (or a
  JSON value parsed as a float) overflows binary32 to `inf` in
  `torch.tensor(...)`, FK/conditioning then produce NaN and still write it into
  `observed` with `mask=1`. The C++ parser resolves arrays to f32 and rejects
  every non-finite value (including post-conversion overflow) with a structured
  error naming the constraint index, field and frame index; resolved/FK outputs
  and conditioning arithmetic are also checked (section 9.5). Strict JSON
  `NaN`/`Infinity` tokens fail JSON parsing as malformed input.

## 6.3 from_dict flow per type

### root2d (constraints.py:164-179)

1. global_root_heading = tensor(dico["global_root_heading"]) if present, else None.
2. Root2DConstraintSet(frame_indices=tensor(dico["frame_indices"]),
   smooth_root_2d=tensor(dico["smooth_root_2d"]), global_root_heading=...).
3. Constructor: if smooth_root_2d.shape[-1] == 3 -> columns [0,1] quirk (6.5);
   assert len(smooth_root_2d) == len(frame_indices) and same for heading.
   No FK, no root_y_pos.

### fullbody (constraints.py:303-325)

1. frame_indices = tensor(dico["frame_indices"]).
2. local_rots = tensor(dico["local_joints_rot"]); local_mats =
   axis_angle_to_matrix(local_rots); local_mats =
   _convert_constraint_local_rots_to_skeleton(local_mats, session).
3. global_joints_rots, global_joints_pos, _ = session.fk(
       local_mats, tensor(dico["root_positions"])).
4. smooth_root_2d = tensor(dico["smooth_root_2d"]) if present else None.
5. Constructor:
   - 3-component quirk if applicable;
   - assert lengths equal (positions, rots, optional smooth root);
   - if smooth_root_2d is None: smooth_root_2d =
     global_joints_positions[:, root_idx, [0,2]];
   - root_y_pos = global_joints_positions[:, root_idx, 1];
   - global_root_heading = compute_global_heading(global_joints_positions).

### left/right-hand, left/right-foot, end-effector (constraints.py:485-512 + subclasses)

1-4 exactly as fullbody.
5. base end-effector: joint_names = dico["joint_names"] (KeyError if absent).
   Subclasses pass their class-level joint_names and **ignore any joint_names
   present in the JSON** (get_save_info only writes joint_names for the base
   class, constraints.py:462-466).
6. Constructor: self.joint_names = joint_names; (rot_joint_names,
   pos_joint_names) = skeleton.expand_joint_names(joint_names);
   rot_indices/pos_indices = tensor([bone_index[name] ...]); then the same
   3-component quirk / asserts / smooth-root fallback / root_y / heading as
   fullbody.

### Conversions and derived quantities summary

- All fullbody/EE types derive positions/rotations from **FK of the JSON local
  rotations**, not from JSON positions. A JSON fullbody entry therefore only
  constrains positions of the resulting FK pose (docs explicitly say the local
  rotations themselves are not constrained; the rotations block is only written
  by EE constraints).
- root_y_pos is the FK root y, i.e. the JSON root_positions y (for fullbody/EE).
- global_root_heading is derived from the FK hip vector, not from JSON.

## 6.4 Internal state of a constraint set (what update_constraints consumes)

| type | fields after construction |
|---|---|
| root2d | frame_indices [K] int64; smooth_root_2d [K,2] f32; global_root_heading [K,2] f32 or None |
| fullbody | frame_indices; global_joints_positions [K,J,3]; global_joints_rots [K,J,3,3]; smooth_root_2d [K,2]; root_y_pos [K]; global_root_heading [K,2] |
| EE | frame_indices; joint_names; pos_indices [P]; rot_indices [R]; global_joints_positions [K,J,3]; global_joints_rots [K,J,3,3]; smooth_root_2d [K,2]; root_y_pos [K]; global_root_heading [K,2] |

Rotation and position arrays are the FK outputs for **all** J joints; only
selected indices are written during conditioning. A C++ implementation may store
the full FK outputs (memory: K*J*12 floats, e.g. 300 frames * 30 * 12 * 4 B =
432 KB per fullbody constraint) or restrict to what update_constraints needs
(fullbody: positions only; EE: positions[pos_indices], rots[rot_indices],
root y, heading). To be safe for future save/export features keep the full
arrays.

## 6.5 The 3-component smooth_root_2d quirk (verified upstream bug; reproduce it)

All three constraint classes contain the same code (constraints.py:92-93
root2d, 200-201 fullbody, 355-356 EE):

~~~python
# if we pass the full smooth root 3D as input
if smooth_root_2d is not None and smooth_root_2d.shape[-1] == 3:
    smooth_root_2d = smooth_root_2d[..., [0, 1]]
~~~

So a 3-component input is sliced with columns **(x, y)**, not (x, z). This
contradicts the fallback path, which uses the root's (x, z)
(global_joints_positions[:, root_idx, [0,2]]). Measured: passing
[[10,20,30],[11,21,31]] yields stored [[10,20],[11,21]] for all three classes.
The JSON never legitimately needs a 3-component smooth_root_2d (the field is
defined as [x,z]); the C++ port must nonetheless implement exactly this slice
for parity, and may additionally emit a warning. Do not "fix" it silently.

## 6.6 update_constraints: exact write sets and flattening

conditioning.build_condition_dicts (kimodo/motion_rep/conditioning.py:10-29)
calls constraint.update_constraints(data_dict, index_dict) in list order. Each
appends numpy/torch tensors to per-feature lists. The five feature names are:

~~~text
smooth_root_2d, root_y_pos, global_root_heading,
global_joints_positions, global_joints_rots
~~~

### root2d (constraints.py:112-121)

| data_dict[fname].append | index_dict[fname].append |
|---|---|
| smooth_root_2d [K,2] f32 | frame_indices [K] int64 |
| global_root_heading [K,2] (only if JSON had it) | frame_indices |

### fullbody (constraints.py:233-259)

| data_dict[fname].append | index_dict[fname].append |
|---|---|
| global_joints_positions.reshape(-1,3) -> [K*J,3] | create_pairs(frame_indices, arange(J)) -> [K*J,2] |
| smooth_root_2d [K,2] | frame_indices [K] |
| root_y_pos [K] | frame_indices [K] |
| global_root_heading [K,2] | frame_indices [K] |

create_pairs(A,B) (constraints.py:38-47) is column-major in A: all pairs with
A[0] first (A-major / row-major over (len(A),len(B))), i.e. pair index
n = a*len(B)+b with (A[n//len(B)], B[n%len(B)]). The data flatten is
frame-major then joint (positions.reshape(-1,3) = for frame in K: for joint in
J). So pair row n and data row n agree.

### EE (constraints.py:387-427)

Let P = len(pos_indices), R = len(rot_indices) (R == number of selected EE groups,
P == sum of chain lengths).

| data_dict[fname].append | index_dict[fname].append |
|---|---|
| global_joints_positions[tuple(create_pairs(arange(K), pos_indices).T)] -> [K*P,3] | create_pairs(frame_indices, pos_indices) -> [K*P,2] |
| global_joints_rots[tuple(create_pairs(arange(K), rot_indices).T)] -> [K*R,3,3] | create_pairs(frame_indices, rot_indices) -> [K*R,2] |
| smooth_root_2d [K,2] | frame_indices |
| root_y_pos [K] | frame_indices |
| global_root_heading [K,2] | frame_indices |

Measured EE write shapes for somaskel30 + joint_names ["Hips","LeftFoot"]:
positions [K*3,3] (1 root + 2 chain joints), rotations [K*2,3,3] (root + 1 chain
head). For g1 left-hand: pos chain [24,25], rot [24].

### Per-type write-set summary (what a condition can mask)

| type | smooth_root_pos x/z | smooth_root_pos y | heading | local positions | global rot 6D |
|---|---|---|---|---|---|
| root2d | yes (all K) | no | only if JSON heading | no | no |
| fullbody | yes | yes | yes | all J | no |
| every EE | yes | yes | yes | pos chain + Hips | first joints + Hips |

velocities and foot_contacts are never written by any of the 7 types; their
columns remain at normalize(0) (see 7.4).

## 6.7 crop_move / to_crop and get_save_info (Python-side helpers)

- ConstraintSet.crop_move(start, end) (constraints.py:123-137, 261-270,
  429-445) keeps entries whose frame_indices lie in [start, end), rebases them
  by -start, and returns a new constraint of the same type (2D smooth root and
  heading are carried; fullbody/EE keep their global positions/rotations and
  headings). Upstream _multiprompt uses this on every segment (8.6). A C++ port
  used for multiprompt-with-user-constraints (T8) must implement it exactly;
  it is not needed for the single-shot JSON path.
- to_crop is a constructor flag of the Python API (index arrays by
  frame_indices to crop a full-sequence constraint). It is never set to True
  anywhere in upstream; the C++ module does not need it.
- get_save_info (constraints.py:139-149, 272-286, 447-466) serializes back to
  JSON; fullbody/EE convert their global rotations to local (FK inverse:
  global_rots_to_local_rots), then if the session is SOMASkeleton30 expand
  30->77, then matrix_to_axis_angle; root_positions = global positions at
  root_idx; smooth_root_2d is kept. base end-effector also writes joint_names.
  This is Python-only (constraints.json authoring/saving), not part of the C++
  conditioning path.

---

# 7. Conditioning: create_conditions (observed / mask)

Reference: kimodo/motion_rep/reps/kimodo_motionrep.py:267-327,
kimodo/motion_rep/reps/base.py:540-588 and 37-120 (FeatureLayout),
kimodo/motion_rep/conditioning.py.

The C++ module must reproduce this function exactly.

## 7.1 Feature layout and dimensions

FeatureLayout(size_dict, last_root_feature="global_root_heading") from
kimodo_motionrep.py:51-66:

~~~text
| block | slice start..stop (J-dependent) | width | written by constraint types |
|---|---|---:|---|
| smooth_root_pos | [0, 3) | 3 | root2d, fullbody, EE (x/z from smooth_root_2d, y from root_y_pos) |
| global_root_heading | [3, 5) | 2 | root2d(optional JSON field), fullbody, EE |
| local_joints_positions | [5, 95) | 90 | fullbody (all joints), EE (pos chain + Hips) |
| global_rot_data | [95, 275) | 180 | EE only (first joint of each selected chain + Hips) |
| velocities | [275, 365) | 90 | never constrained (left as normalize(0)) |
| foot_contacts | [365, 369) | 4 | never constrained (left as normalize(0)) |
~~~

- D = 9 + 12*J (3 smooth root + 2 heading + 3J local positions + 6J cont6d +
  3J velocities + 4 foot contacts).
- global_root_dim = 5 (root slice [0,5)), body_dim = D-5.
- local_root_dim = 4 (local_root_rot_vel, local_root_vel[2], global_root_y) -
  not part of the stored feature vector; used only by
  global_root_to_local_root inside the denoiser (8.3).
- D values (marker below): smplx22 273, somaskel30 369, g1skel34 417,
  somaskel77 933.

~~~text
| skeleton | J | D = 9+12J | root dim | body dim D-5 | local root dim | D for 30->77 session (77) |
|---|---:|---:|---:|---:|---:|---:|
| smplx22 | 22 | 273 | 5 | 268 | 4 | 933 |
| somaskel30 | 30 | 369 | 5 | 364 | 4 | 933 |
| somaskel77 | 77 | 933 | 5 | 928 | 4 | 933 |
| g1skel34 | 34 | 417 | 5 | 412 | 4 | 933 |
~~~

## 7.2 Algorithm (exact order)

Inputs: index_dict (feature name -> list of index tensors), data_dict (feature
name -> list of value tensors), length T, to_normalize flag.

~~~python
observed_motion = zeros(T, D, f32)          # default dtype f32
motion_mask     = zeros(T, D, bool)

writers = ConditionWriters(observed, mask, slice_dict, index_dict, data_dict,
                           joints_per_block = lambda fname: J)

# 1. 2D smooth root -> smooth_root_pos components [0,2]
g = gather("smooth_root_2d")   # None if feature absent/empty
if g: write_frames("smooth_root_pos", idx, values, components=[0,2])
# 2. root y -> smooth_root_pos component [1]
g = gather("root_y_pos"); if g: write_frames("smooth_root_pos", idx, values, components=[1])
# 3. heading -> full global_root_heading block (2 columns)
g = gather("global_root_heading"); if g: write_frames("global_root_heading", idx, values)
# 4. EE global rotations -> global_rot_data (cont6d)
g = gather("global_joints_rots"); if g: write_joints("global_rot_data", pairs, matrix_to_cont6d(rots))
# 5. global positions -> local_joints_positions
g = gather("global_joints_positions")
if g:
    pairs, global_positions = g
    T_indices = pairs[:,0]
    root_mask = motion_mask[T_indices, slice(smooth_root_pos)]   # [N,3]
    if not root_mask[:, [0,2]].all():
        raise ValueError("For constraining global positions, the smooth root should also be constrained.")
    local_reference = observed_motion[T_indices, slice(smooth_root_pos)].clone()
    local_reference[...,1] = 0
    write_joints("local_joints_positions", pairs, global_positions - local_reference)
# 6. normalize the WHOLE buffer (including never-written columns)
if to_normalize:
    observed_motion = normalize(observed_motion)
return observed_motion, motion_mask
~~~

## 7.3 gather: torch.unique + scatter (CRITICAL semantics)

kimodo/motion_rep/conditioning.py:52-59, 79-103:

~~~python
indices = torch.cat(index_dict[fname]).to(device, dtype=torch.long)
data    = torch.cat(data_dict[fname])
indices_unique, inverse = torch.unique(indices, dim=0, return_inverse=True)
first_idx = torch.zeros(len(indices_unique), dtype=long)
first_idx.scatter_(0, inverse, torch.arange(len(inverse)))   # <-- LAST write wins on CPU
data_unique = data[first_idx]
~~~

To be precise, the implementation is:

- torch.unique(idx, dim=0) returns the unique rows in **lexicographically sorted
  order** (frame ascending, then joint ascending for pair indices). For 1-D
  frame indices it is simply sorted ascending.
- The scatter has no uniqueness guard on the destination. Where a target index
  appears several times, the **last occurrence in the concatenated input list
  wins on CPU** (PyTorch documents the winner as unspecified; measured torch 2.2
  CPU: always last). Do not implement "first occurrence" - the initial handover
  described it wrongly. Evidence (measured):
  indices [5,1],[2,3],[5,1],[5,1],[2,3],[0,0] with data 0..5 ->
  unique [[0,0],[2,3],[5,1]], data [5.0,4.0,3.0]; and two fullbody constraints
  on the same frame with different values -> the second constraint's value is
  observed.
- Consequence: the constraint list order matters when several constraints touch
  the same feature cell; later entries override earlier ones after all
  constraints have been converted. Within one constraint, positions are written
  in K x J order and duplicates collapse the same way.

C++ reference implementation: sort the concatenated index list, stable-dedupe
keeping the last source row per key, and emit in ascending key order. For pair
indices, sort by (frame, joint) lexicographically.

**Conflict resolution policies and diagnostics (C++).** Upstream
last-occurrence-wins (`constraint_conflict_policy::upstream_last_wins`) is the
default and preserves the numerical semantics above byte-for-byte. The
explicit `constraint_conflict_policy::deterministic_priority` policy applies
the same total order as vendored Python post-processing target extraction:

```
rank:   end-effector (0) < root2d (1) < fullbody (2)
key:    (rank, name, joint_names_tuple, canonical_payload_sha256)
order:  stable sort ascending; exact key ties keep JSON list order
```

`name` is the upstream type string (`root2d`, `fullbody`, `left-hand`,
`right-hand`, `left-foot`, `right-foot`, `end-effector`); `joint_names` is
absent (empty tuple) for `root2d`/`fullbody`, the class list for the four
end-effector subclasses, and the JSON list for the base `end-effector` type.
The payload digest is canonical v2, shared byte-for-byte with
`python/kimodo/constraints.py`/`postprocess.py`:
`sha256("kimodo-constraint-content-v2\n" + name + "\0" + joint-names marker +
for each field: field_name "\0" dtype ":" comma_dims ":" raw_le_bytes)`.
JSON-loaded constraints hash the canonical input payload in this field order:
`frame_indices` i64 `[K]`, `local_joints_rot` f32 `[K,J,3]`,
`root_positions` f32 `[K,3]`, `smooth_root_2d` f32 `[K,2]` (post-quirk /
broadcast / fallback), `root_y_pos` f32 `[K]`, and for `root2d` an optional
`global_root_heading` f32 `[K,2]`.  Raw input values are used (not FK outputs)
so C++ and Python produce identical digests despite ~1e-7 FK ulp differences;
`crop_move` preserves the raw payload on both sides.  Programmatically built
constraints without raw input use a deterministic resolved-state fallback
digest (order-independent; not byte-compatible with Python's legacy digest).

Processing writes in the deterministic order makes gather's last-occurrence
winner equal the Python winner for every shared feature cell, and every
permutation of a conflicting list yields bit-identical observed/mask.  The
conditioning mask is unchanged from upstream.  Rotation write scope differs
between the two implementations upstream (`fullbody` writes no rotations in
conditioning; Python post-processing writes fullbody rotations for all joints
and end-effector rotations over limb ancestors plus seeds), so in
deterministic mode every rotation cell on the upstream mask (end-effector
`rot_indices`) is filled with the Python rotation-scope winner's resolved
global rotation; cells whose upstream writer is already the Python winner keep
their exact value.  Position rows whose winning smooth root comes from a
different constraint than the winning position writer (`root2d` +
end-effector) are aligned to the Python hip target
(`world = (G_writer - R_writer) + H_target`) before the local-reference
subtraction, keeping the upstream mask and matching Python FK world positions.
This makes, for example, `[{fullbody, hand:A}, {left_hand, hand:B}]` condition
on and post-process to the same fullbody A target in both JSON orders.
Residual representation limits are documented in section 9.4.

Warnings are structured `constraint_warning` values on
`condition_tensors::warnings`, `condition_batch::warnings`,
`motion_condition::warnings`, `motion_features::constraint_warnings` and the C
API (`kimodo_motion_features_constraint_warning*`).  In `upstream_last_wins`
mode every conflicting target group produces
`code = "overlapping_constraint_targets"` with the feature/field/frame/joints,
participating constraint indices, conditioning winner (last JSON entry),
`conflict_policy`, and a message naming the winner, the conflicting
constraints, the Python priority rule and how to enable the unified policy;
the same warning is printed to stderr.  In `deterministic_priority` mode
cleanly resolved overlaps emit no warning; only residual ambiguity (two
conflicting constraints with identical priority keys, where stable JSON order
still decides) warns with `code = "ambiguous_constraint_priority_tie"`,
`ambiguous = true`.  Structured diagnostics are always available
programmatically regardless of stderr visibility.  See section 9.4 for
authoring guidance and the Python relationship.

## 7.4 write_frames / write_joints (conditioning.py:61-76)

~~~python
def write_frames(fname, frame_idx, values, components=None):
    s = slice_dict[fname]
    cols = components if components is not None else range(s.stop - s.start)
    cols = tensor([s.start + c for c in cols])
    observed[frame_idx[:,None], cols] = values.reshape(len(frame_idx), -1)
    mask[frame_idx[:,None], cols] = True

def write_joints(fname, pair_indices, values):
    s = slice_dict[fname]
    stride = (s.stop - s.start) // J        # 3 for positions, 6 for cont6d
    rows = pair_indices[:,0,None].expand(-1, stride)
    cols = s.start + pair_indices[:,1,None]*stride + arange(stride)
    observed[rows, cols] = values.reshape(-1, stride)
    mask[rows, cols] = True
~~~

The component list is applied in order: [0,2] with values [K,2] writes
value[:,0] to column start+0 (x) and value[:,1] to start+2 (z).

**Normalization of never-written cells**: step 6 normalizes the entire buffer,
so unmasked cells of observed_motion are NOT zero but
normalize(0) = (0 - mean) / sqrt(std^2 + 1e-5) = -mean/std_eps. The denoiser
later blends x*(1-mask)+observed*mask, so those cells are ignored at sampling
time, but parity comparisons must reproduce them exactly. Measured true.

## 7.5 Normalization (kimodo/motion_rep/stats.py:14-101)

~~~python
eps = 1e-5
std_eps = sqrt(std**2 + eps)       # f32
normalize(x)   = (x - mean) / std_eps
unnormalize(x) = x * std_eps + mean
~~~

mean/std are f32 vectors of length D and are the concatenation
[global_root(5) | body(D-5)] loaded from the model checkpoint stats
(motion_rep/reps/base.py:122-163 supports split subfolders
global_root/ local_root/ body/ or a flat mean.npy/std.npy that is sliced).
The local_root stats (4) are separate and used only inside the denoiser's
global_root_to_local_root. GGUF equivalent: stats.global_root.mean/std (5),
stats.body.mean/std (D-5), stats.local_root.mean/std (4) - the key names the
existing kimodo.cpp code already reads (src/model.cpp:97-102,
src/denoiser.cpp:427-431).

Measured: normalize(0) for mean [1,2], std [0.5,3] is
[-1.999959945678711, -0.6666662693023682]; round-trip error 1.2e-7.
Normalized heading channels are not unit-norm (they are affine-transform of
cos/sin; e.g. golden frame1 heading becomes [1.8868, -0.0348]).

## 7.6 Batched wrapper (base.py:551-588)

~~~python
def create_conditions_from_constraints_batched(constraints_lst, lengths,
                                               to_normalize, device):
    num_samples = len(lengths)
    if not constraints_lst or not isinstance(constraints_lst[0], list):
        obs, mask = create_conditions_from_constraints(
            constraints_lst, int(lengths.max()), to_normalize, device)
        return repeat(obs, "t d -> b t d", b=num_samples), repeat(mask, ...)
    length = int(lengths.max())
    obs_l, mask_l = [], []
    for constraints in constraints_lst:            # per-sample list of lists
        obs, mask = create_conditions_from_constraints(constraints, length, ...)
        obs_l.append(obs); mask_l.append(mask)
    return stack(obs_l), stack(mask_l)
~~~

Semantics the upstream wrapper defines. The current C++ port implements the
shared-constraint form only (`create_conditions_batched_shared`); the
per-sample list-of-lists form is not implemented (see §9.2 as-built delta and
FEATURE_PARITY K15). The remaining list items document the upstream contract
that the shared form reproduces:

1. Shared constraints (plain list, or empty list): build ONE condition tensor of
   T = max(lengths) and broadcast/repeat it to len(lengths) samples.
2. Per-sample constraints (list of lists): build each sample with T = max(lengths)
   (NOT that sample's length), then stack. There is no per-sample clipping: a
   constraint with frame >= max(lengths) raises IndexError. There is also no
   check that len(constraints_lst) == len(lengths); the returned batch size is
   len(constraints_lst) (measured: per-sample list of 2 with lengths of 3
   produces batch 2 - an upstream quirk; callers always pass equal sizes).
3. Empty constraints: observed is all normalize(0) (if to_normalize) or zeros,
   mask all false. The upstream single-shot path skips conditioning entirely
   when constraint_lst is empty (passes None to the denoiser), and the denoiser
   substitutes zeros when motion_mask/observed are None; both are equivalent
   because mask=0 everywhere.
4. Mismatched lengths: the condition tensor is built at max(lengths); frames
   beyond a sample's own length are present but the denoiser's x_pad_mask
   should mask them out (see 8.5 for the baseline gap).

The typical single-shot call is to_normalize=True. The multiprompt path calls
with to_normalize=False, translates the observed buffer, and normalizes
afterwards (8.6).

## 7.7 Golden numbers (independent oracle self-test)

docs/ref_conditioning.py GOLDEN (somaskel30, J=30, D=369, T=4, canonical stats
recipe mean[d]=0.02*((d%7)-3), std[d]=0.5+0.01*(d%11)):

~~~text
constraints = [
  {type: fullbody, frame_indices:[1], local_joints_rot: 30x identity aa-zeros,
   root_positions:[[0.1,0.9,0.2]], smooth_root_2d:[[0.1,0.2]]},
  {type: end-effector, frame_indices:[2], local_joints_rot: 30x identity,
   root_positions:[[0.1,0.9,0.2]], smooth_root_2d:[[0.1,0.2]],
   joint_names:["LeftHand","Hips"]}]

raw (to_normalize=False):
  frame1 mask_true = 95          # 3 (root xyz) + 2 (heading) + 90 (3*J local pos)
  frame1 smooth_root_pos = [0.10000000149011612, 0.8999999761581421, 0.20000000298023224]
  frame1 heading         = [0.9999992251396179, 0.0012275902554392815]
  frame1 local_j0        = [0.0, 0.8999999761581421, 0.0]        # posed root - (0.1,0,0.2)
  frame2 mask_true = 26          # 3 + 2 + 9 (Hips+LeftHand chain x3) + 12 (2 joints x6)
  frame2 local_j13 (LeftHand) = [0.7236105799674988, 1.329162836074829, -0.012884140014648438]
  frame2 rot_j13 (cont6d)     = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]

normalized (canonical stats):
  frame1 smooth_root_pos = [0.3199935853481293, 1.843101978302002, 0.4230690896511078]
  frame1 heading         = [1.8867573738098145, -0.03476312384009361]
  frame1 local_j0        = [-0.0727260634303093, 1.4999760389328003, 0.10526152700185776]
  frame2 local_j13       = [1.4871913194656372, 2.606151819229126, -0.06323755532503128]
~~~

These values were produced by the upstream torch implementation and reproduced
by the numpy oracle within 1e-6 (selftest PASS). They give T4/T5 a dependency-free
unit test: feed the two JSON entries through from_dict + create_conditions and
compare.

## 7.8 Demo fixture manifest (measured with the vendored upstream code, CPU)

Stats recipe for every row: the canonical synthetic stats of 7.7 (per-skeleton D).
T is max frame index in the file + 1 (so the largest index is valid). mask_true
counts masked cells of the boolean mask after create_conditions(to_normalize=True).
Hashes are sha256 of the f32 observed buffer / mask bytes from the upstream torch
run; they will differ in the last bits if computed by a different implementation -
use them for regression comparisons between two upstream runs, and use
docs/ref_conditioning.py as the cross-implementation oracle (root2d-only files
are bit-identical between numpy and torch; fullbody/EE differ <= 4.7e-7).

~~~text
| example dir (under assets/demo/examples) | skeleton | constraint types | frames in file | T for conditioning (max frame+1) | mask true count (norm) | JSON bytes | JSON sha256 (first 16) |
|---|---|---|---:|---:|---:|---:|---|
| kimodo-soma-rp/03_full_body_keyframes | somaskel30 | fullbody | up to 134 (1 entries) | 135 | 190 | 7456 | 552eaa729e9fc93b |
| kimodo-soma-rp/04_ee_constraint | somaskel30 | right-foot, left-foot, left-hand, right-hand | up to 94 (4 entries) | 95 | 106 | 29877 | b2f367f6205903bc |
| kimodo-soma-rp/05_root_path | somaskel30 | root2d | up to 299 (1 entries) | 300 | 600 | 24807 | 7fb7531a35aed7c4 |
| kimodo-soma-rp/06_root_waypoints | somaskel30 | root2d | up to 180 (1 entries) | 181 | 6 | 326 | ed2c53cb20ed27d6 |
| kimodo-soma-rp/07_mixed_constraints | somaskel30 | fullbody, root2d | up to 151 (2 entries) | 152 | 397 | 16785 | 64c7362ad6188bd8 |
| kimodo-g1-rp/02_multi_text_ee_constraint | g1skel34 | left-hand, right-hand | up to 155 (2 entries) | 156 | 58 | 17038 | 6a2834a29064bb81 |
| kimodo-g1-rp/03_full_body_keyframes | g1skel34 | fullbody | up to 148 (1 entries) | 149 | 321 | 12702 | f2ae919071f184ab |
| kimodo-g1-rp/04_ee_constraint | g1skel34 | right-hand, left-foot, right-foot, left-hand | up to 129 (4 entries) | 130 | 99 | 29831 | d698c338be5d0f96 |
| kimodo-g1-rp/05_root_path | g1skel34 | root2d | up to 180 (1 entries) | 181 | 362 | 15065 | 58041fd2c97f34f1 |
| kimodo-g1-rp/06_root_waypoints | g1skel34 | root2d | up to 240 (1 entries) | 241 | 8 | 426 | e93181f29c89a13c |
~~~

Coverage of the seven types by the demo corpus:

~~~text
| constraint type | demo JSON files that use it | covered by synthetic tests in this spec |
|---|---|---|
| root2d | 05_root_path, 06_root_waypoints, 07_mixed_constraints | yes (root2d + global_root_heading synthetic) |
| fullbody | 03_full_body_keyframes, 07_mixed_constraints | yes (golden_ref: all 7 types) |
| left-hand | 02_multi_text_ee_constraint, 04_ee_constraint | yes (golden_ref: all 7 types) |
| right-hand | 02_multi_text_ee_constraint, 04_ee_constraint | yes (golden_ref: all 7 types) |
| left-foot | 04_ee_constraint | yes (golden_ref: all 7 types) |
| right-foot | 04_ee_constraint | yes (golden_ref: all 7 types) |
| end-effector | none | yes (golden_ref: all 7 types) |
~~~

---

# 8. Sampling, CFG, denoiser, DDIM, multiprompt

Reference: kimodo/model/kimodo_model.py, cfg.py, twostage_denoiser.py,
diffusion.py, backbone.py, and kimodo/motion_rep/reps/base.py
(global_root_to_local_root).

## 8.1 Generation entry points

Kimodo.__call__ (kimodo_model.py:380-560) and Kimodo._multiprompt
(kimodo_model.py:123-378) are the two top-level flows. Kimodo._generate
(line 562-633) is the shared sampling loop:

~~~python
shape = (batch, max_frames, D)
cur_mot = torch.randn(shape)                        # initial noise, normalized space
for i in reversed(range(num_denoising_steps)):       # i = steps-1 .. 0
    t = tensor([i]*batch)
    cur_mot = denoising_step(cur_mot, pad_mask, text_feat, text_pad_mask, t,
                             first_heading_angle, motion_mask, observed_motion,
                             num_denoising_steps, cfg_weight, cfg_type=...)
~~~

denoising_step (line 75-121):

1. use_timesteps, map_tensor = diffusion.space_timesteps(num_denoising_steps).
2. diffusion.calc_diffusion_vars(use_timesteps).
3. t_map = map_tensor[t]  (base-schedule timestep for the transformers).
4. pred_clean = CFG_wrapped_denoiser(cfg_weight, motion, pad_mask, text_feat,
   text_pad_mask, t_map, first_heading_angle, motion_mask, observed_motion).
5. x_{t-1} = DDIMSampler(use_timesteps, motion, pred_clean, t).

The returned features are in NORMALIZED space. Kimodo.__call__ then calls
motion_rep.inverse(motion, is_normalized=True) (single-shot) or, in the
multiprompt loop, passes normalized features around and unnormalizes before
inverse. In kimodo.cpp-plus the C++ side returns UNNORMALIZED features and the
Python side calls inverse(is_normalized=False) (section 9).

## 8.2 Classifier-free guidance (kimodo/model/cfg.py)

CFG_TYPES = ["nocfg", "regular", "separated"] (cfg.py:10). The wrapper is
constructed in Kimodo.__init__ with cfg_type from the model config
(default "separated"; if cfg_type is None -> "nocfg", kimodo_model.py:40-44);
__call__(cfg_type=...) overrides.

Let:
- x = current noisy feature [B,T,D];
- text_feat = [B,1,4096] (single LLM2Vec token; see 8.5),
  text_feat_pad_mask = [B,1] bool;
- motion_mask = observed_feature_mask [B,T,D] (bool or 0/1 float; the denoiser
  converts bool to float), observed_motion = [B,T,D] normalized;
- first_heading_angle = [B] radians (or None; always not None from Kimodo).

### separated (default; cfg.py:94-129)

~~~python
text_feat = cat([text, 0*text, 0*text], dim=0)                    # [3B,1,4096]
text_feat_pad_mask = cat([mask, False*mask, False*mask], dim=0)   # [3B,1]
motion_mask = cat([0*mask, mask, 0*mask], dim=0)                   # [3B,T,D]
observed_motion = cat([obs, obs, obs], dim=0)                      # [3B,T,D]
first_heading_angle = cat([h, h, h], dim=0)                        # [3B]
out = model(cat([x,x,x]), cat([pad,pad,pad]), text_feat,
            text_feat_pad_mask, cat([t,t,t]), first_heading_angle=...,
            motion_mask=motion_mask, observed_motion=observed_motion)
out_text, out_constraint, out_uncond = chunk(out, 3)
out = out_uncond + w_text*(out_text - out_uncond)
                 + w_constraint*(out_constraint - out_uncond)
~~~

- Batch order is exactly [text, constraint, unconditional].
- The text branch has the real text token(s) + text pad mask; the other two
  branches get a zero embedding AND an all-False text pad mask.
- Only the constraint branch has motion_mask = the real feature mask; the text
  and unconditional branches have mask 0 (so their observed values are ignored;
  upstream nevertheless passes the same observed tensor to all three).
- cfg_weight must be a 2-tuple/list; assert len(cfg_weight)==2.
- Defaults: Kimodo.__call__ signature cfg_weight=[2.0,2.0], cfg_type=None
  (uses the model config default separated). The CLI meta examples use
  text 1.0/2.0 and constraint 1.0/2.0.

Measured with a mock denoiser (torch 2.2 CPU): all shapes/order/masks as above;
text branches 1..2 are exactly zero embeddings with all-False masks; observed is
literally the same tensor repeated 3x; heading repeated 3x; the formula check is
exact.

### regular (cfg.py:70-93)

~~~python
text_feat = cat([text, 0*text]); text_feat_pad_mask = cat([mask, False*mask])
motion_mask = cat([mask, 0*mask]) if not None
observed_motion = cat([obs, obs]) if not None
first_heading_angle = cat([h, h]) if not None
out_cond, out_uncond = chunk(model(cat([x,x]), cat([pad,pad]), ...), 2)
out = out_uncond + w*(out_cond - out_uncond)
~~~

cfg_weight must be a single float ("out_uncond + w*(out_cond-out_uncond)";
the cond branch is text+constraint together). Measured true.

### nocfg (cfg.py:59-69)

A single forward pass with the supplied text/mask/observed/heading; no batch
duplication, no weights. If constraints are provided the pass is still
conditioned (observed/mask are passed through).

### CLI/meta CFG resolution (kimodo/scripts/generate.py:177-236)

- explicit --cfg_type and/or --cfg_weight override meta.json;
- nocfg forbids weights;
- regular requires exactly one float, separated exactly two;
- if only weights are given: 1 float -> regular, 2 -> separated;
- if no CLI CFG and meta has cfg: {enabled:false} -> nocfg, else separated with
  text_weight/constraint_weight (defaults 2.0/2.0);
- if nothing: model defaults (separated [2.0,2.0]).

## 8.3 Two-stage denoiser (kimodo/model/twostage_denoiser.py)

motion_mask_mode is a model config field; the released models use "concat"
(handover and C++ baseline both assume it; the code supports any other value by
skipping the concat).

Let D = 9+12J, R = 5 (global root dim), L = 4 (local root dim), M = D-5.

### concat mode forward (lines 98-153)

~~~python
x = x*(1 - motion_mask) + observed_motion*motion_mask       # feature blend
x_ext = cat([x, motion_mask], dim=-1)                       # [B,T,2D] f32 mask
root_pred = root_model(x_ext, x_pad_mask, text_feat,
                       text_feat_pad_mask, timesteps, first_heading_angle)  # [B,T,5]
lengths = x_pad_mask.sum(-1)                                # per-sample valid frames
root_local = motion_rep.global_root_to_local_root(root_pred, normalized=True,
                                                  lengths=lengths)          # [B,T,4]
body_x = x[..., body_slice]                                 # [B,T,D-5]
x_new = cat([root_local, body_x], dim=-1)                   # [B,T,D-1]
x_new_ext = cat([x_new, motion_mask], dim=-1)               # [B,T,2D-1]
body_pred = body_model(x_new_ext, ...)                      # [B,T,D-5]
output = cat([root_pred, body_pred], dim=-1)                # [B,T,D]
~~~

Dims (verified by instantiating the real TwostageDenoiser on somaskel30:
D=369): root_model.input_dim = 2D = 738, output_dim = 5;
body_model.input_dim = (D-5+4)+D = 2D-1 = 737, output_dim = D-5 = 364.
Body-stage input composition verified exactly: max abs diff 0.0 against
cat([local_root(4), blended_x[...,5:](D-5), motion_mask(D)]). Note the body
stage sees the *blended* x (x*(1-mask)+obs*mask), including the observed values
at constrained frames, and the same motion_mask again.
If motion_mask_mode != "concat": stage1 input D, body input D-1, no mask concat.
If motion_mask or observed_motion are None, the denoiser substitutes
torch.zeros_like(x) for both (lines 99-101) - equivalent to no conditioning.

### global_root_to_local_root (kimodo/motion_rep/reps/base.py:242-286)

Input root_features [B,T,5] normalized global-root block, normalized flag,
lengths [B]. Output [B,T,4] = concat(local_root_rot_vel, local_root_vel[x,z],
global_root_y), normalized with stats.local_root.

~~~python
root = unnormalize(root_features)              # mean/std are [global_root(5)]
heading = atan2(root[...,4], root[...,3])     # sin, cos -> angle
rot_vel  = compute_vel_angle(heading, fps, lengths)     # fps*wrap_diff, f32
xz_vel   = compute_vel_xyz(root[...,None,:], fps, lengths)[...,0,[0,2]]
global_root_y = root[...,1]
local_root = cat([rot_vel[...,None], xz_vel, global_root_y[...,None]], -1)
local_root = normalize(local_root)             # stats.local_root mean/std (4)
~~~

compute_vel_angle / compute_vel_xyz (kimodo/motion_rep/feature_utils.py:13-107):
- diff_angles: cos/sin difference + atan2 + multiply by fps;
- velocity[t] = fps*(p[t+1]-p[t]) for t < length-1, last valid frame repeats the
  previous velocity (not zero!), padded frames are zero;
- velocity[length-1] = velocity[length-2] (or 0 if length==1); implemented with
  a static-shape torch.where on is_last_valid = (t == lengths-1).
The C++ baseline src/motion_rep.cpp already implements this formula; note its
mask parameter is the per-frame validity mask (x_pad_mask), not the feature
condition mask.

## 8.4 first_heading_angle

- Generation parameter (radians), shape [B] or scalar; scalar is repeated to
  batch (kimodo_model.py:257-263, 501-507).
- Default 0.0 (facing +Z).
- Passed to the denoisers as a per-sample value and encoded inside
  TransformerEncoderBlock only when the config flag input_first_heading_angle is
  True (backbone.py:188-208):

~~~python
feats = cat([cos(angle), sin(angle)], -1)          # [B,2]
feats = linear_first_heading_angle(feats)          # [B,latent]
prefix_feats = cat([text_tokens, time_token, heading_token, motion_tokens])
~~~

so the heading token is appended after text and time tokens, with an all-True
mask. Measured/verified against the baseline C++ run_motion_transformer, which
implements exactly this token order (src/denoiser.cpp:351-372: te, ti, he, m).
- In multiprompt, first_heading_angle is recomputed for each following segment
  from the previous segment's first transition frame heading (8.6).

## 8.5 Text conditioning

- Upstream text encoder: LLM2VecEncoder.__call__ returns encoded_text[:, None]
  i.e. shape [B, 1, 4096] and lengths all ones
  (kimodo/model/llm2vec/llm2vec_wrapper.py:87-97). So the model sees ONE text
  token per prompt (a pooled embedding), not a token sequence.
- _generate (kimodo_model.py:585-599): empty/whitespace prompt -> the whole
  embedding row is zeroed and its text length set to 0; text_pad_mask = arange
  < length. Because length is 1 for every non-empty prompt, the mask is
  [B,1] mostly True.
- TransformerEncoderBlock pads text_feat/text mask to num_text_tokens =
  llm_shape[0] with zeros/False (backbone.py:159-166) and, if use_text_mask is
  False, replaces the text mask by all-True (backbone.py:178-184). The released
  configs use llm_shape[0] = 50 (the C++ baseline hardcodes text_tokens=50).
- Translation to kimodo.cpp: the native text bundle produces exactly one
  4096-vector per prompt (the C++ baseline hardcodes text_tokens=50 with only
  token 0 = embedding and the rest zero-padded; src/denoiser.cpp:22, 299-312).
  For CFG regular/separated branches, zero embeddings (as upstream) are
  equivalent to baseline's zero-padded buffers.
- sanitize_text / sanitize_texts (kimodo/sanitize.py) is applied to prompts in
  Kimodo.__call__ and _multiprompt before encoding. It strips, collapses
  whitespace, removes leading non-alphanumerics, capitalizes, trims trailing
  non-alphanumerics except .!?\"])', appends "." if missing, and (paragraph=True)
  normalizes sentence breaks. The C++ CLI does not receive raw prompts in the
  plus flow; the Python generate layer must apply sanitize for parity.

## 8.6 Multiprompt generation (_multiprompt, kimodo_model.py:123-378)

Used by the CLI (always multi_prompt=True) and the demo. Inputs: prompts list
(one per segment), num_frames (int repeated or per-segment list, one entry per
segment), num_samples (samples per segment, must be given by callers; the CLI
passes its --num_samples), constraint_lst (user constraints in absolute frame
coordinates over the full sequence), cfg_weight, cfg_type, num_transition_frames
(default 5), post_processing, root_margin (default 0.04), first_heading_angle
(optional input for the first segment).

Per segment index idx with prompt text and segment length num_frame:

1. texts_bs = [text]*num_samples; lengths = [num_frame]*num_samples (all equal
   for a segment).
2. constraint_lst_base = [c.crop_move(current_frame, current_frame+num_frame)
   for c in constraint_lst] (constraints are authored on the full sequence;
   crop_move keeps frames inside the segment, rebases to 0; entries with no
   frames inside are kept as empty constraints and still run through
   create_conditions with K=0).  Executed note: a zero-frame entry is harmless
   only while another entry of the same write kind still contributes frames;
   when a gathered write list becomes empty, upstream write_frames raises
   `RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1]`
   (observed by the parity harness section 1b on 17 of 46 cropped segments
   that contain a zero-frame entry).  The C++ module keeps its documented
   behaviour and treats zero-frame entries as no-ops (9.5 divergence table).
3. observed_motion, motion_mask = create_conditions_from_constraints_batched(
       constraint_lst_base, lengths, to_normalize=False, device)
   -> [B, num_frame, D] (T = max(lengths) = num_frame).
4. If not the first segment (num_transition_frames = nb >= 1):
   a. latest = generated_motions.pop(); latest_frames = latest[:, -nb:];
      re-append latest[:, :-nb].
   b. last_output = inverse(latest_frames, is_normalized=False); used:
      posed_joints, global_rot_mats, smooth_root_pos.
   c. For every sample b in range(bs) build transition constraints:
        FullBodyConstraintSet(skeleton, arange(nb),
            last_output.posed_joints[b,:nb], last_output.global_rot_mats[b,:nb],
            smooth_root_2d = last_output.smooth_root_pos[b,:nb,[0,2]])
        EndEffectorConstraintSet(skeleton, arange(nb),
            last_output.posed_joints[b,:nb], last_output.global_rot_mats[b,:nb],
            smooth_root_2d = same, joint_names=["LeftHand","RightHand",
                                                "LeftFoot","RightFoot"])
      -> constraint_lst_transition = per-sample list of lists.
   d. observed_transition, mask_transition =
      create_conditions_from_constraints_batched(constraint_lst_transition,
          transition_lengths=[nb]*num_samples, to_normalize=False)
   e. observed_motion = cat([observed_transition, observed_motion], dim=1);
      mask likewise. T_new = nb + num_frame.
   f. last_smooth_root_2d = smooth_root_2d[:,0]  (frame 0 of the transition
      window, i.e. the first reused frame).
      observed_motion = translate_2d(observed_motion, -last_smooth_root_2d)
      (moves only smooth_root_pos x/z channels by -ax,-az; equivalent to
      translate_2d_to_zero). This re-bases the whole condition so it starts at
      the origin like the first segment.
   g. observed_motion = observed_motion * motion_mask (clear the translated
      dummy values outside the mask - needed because the translation was applied
      to unwritten cells too).
   h. lengths = lengths + nb; first_heading_angle =
      compute_heading_angle(last_output.posed_joints, skeleton)[:,0]
      (heading at the first transition frame = last segment's frame -nb).
5. Else (first segment): first_heading_angle = given input or zeros[bs].
6. observed_motion = normalize(observed_motion) (to_normalize=True equivalent).
7. max_frames = max(lengths); motion_pad_mask = length_to_mask(lengths)
   (bool [B,max_frames], True for t < length).
8. motion = _generate(texts_bs, max_frames, steps, pad_mask, first_heading,
   mask, observed, cfg_weight, cfg_type) and motion = unnormalize(motion).
9. If not first segment:
   - motion_with_transition = translate_2d(motion, last_smooth_root_2d);
   - if post_processing: inverse -> post_process_motion on the full
     transition+segment with per-sample constraints [transition constraints +
     cropped user constraints over [current_frame-nb, current_frame+num_frame])
     -> re-encode with motion_rep(local_rots, root_pos, to_normalize=False,
     lengths=lengths) -> motion is the re-encoded segment; (result includes the
     transition prefix).
   - else: motion = motion_with_transition[:, nb:]; transition_frames =
     motion_with_transition[:, :nb];
     alpha = linspace(1, 0, nb)[:,None];
     new_transition = latest_frames[:, :nb]*alpha + (1-alpha)*transition_frames;
     append new_transition then motion to generated_motions.
10. First segment with post_processing: inverse -> post_process_motion with
    constraint_lst_base -> re-encode.
11. current_frame += num_frame.
12. Final: cat all segments along time, inverse(is_normalized=False), then if
    session skeleton is SOMASkeleton30 -> output_to_SOMASkeleton77 (3.4.5).

Measured/derived consequences to reproduce:

- Segment lengths follow the single-prompt bound (2..10000 frames per segment,
  stitched total <=10000); `--num-transition-frames` is 0..60 for a single
  segment and 1..60 (shorter than every segment, including the first) for
  multi-segment runs.  After `translate_2d` the upstream path unconditionally
  applies `observed *= motion_mask`, clearing every mask=0 cell before
  normalization (L-054).
- The transition constraints are constructed from the previous segment's own
  generated output, not from user constraints.
- The FullBody transition constraint writes all-joint local positions +
  smooth root xz + root y + heading; the EE constraint additionally writes EE
  positions (subset) and EE global rotations (first joint of each of the 4
  chains). The resulting mask covers smooth_root_pos(3) + heading(2) +
  local positions (3J) + 4*6 rotation columns for the four chain heads.
- Blending alpha = 1 at frame 0 of the overlap, 0 at frame nb-1 (upstream
  linspace(1,0,nb)). The C++ baseline used a 0.5/0.5 blend when nb == 1
  (src/sequence.cpp:69); **T8b fixed this**: `sequence_transition_alpha`
  implements linspace(1,0,nb) exactly (nb==1 keeps the previous frames). Pinned
  by `tests/integration/sequence_test.cpp` and the `--num-transition-frames 1`
  E2E run.
- post_processing for G1 is disabled by the upstream CLI (see 8.8).

## 8.7 num_samples, per-sample lengths, output squeezing (single-shot __call__)

kimodo_model.py:473-538:

- If prompts is a list AND num_frames is a list: assert equal lengths,
  num_samples = len(prompts) (explicit num_samples argument is ignored).
- elif prompts is list: num_samples = len(prompts), num_frames repeated.
- elif num_frames is list: num_samples = len(num_frames), prompt repeated.
- else: if num_samples is None -> tosqueeze=True, num_samples=1; prompts and
  num_frames repeated num_samples times.
- lengths = tensor(num_frames) [B]; max_frames = max(lengths);
  motion_pad_mask = length_to_mask(lengths) [B,T].
- first_heading_angle: None -> zeros[B]; scalar -> repeat(B); tensor used as-is.
- observed/mask: only built if constraint_lst is truthy; shared list (a flat
  list, not list-of-lists) is built once at T=max(lengths) and repeated to B.
- After sampling: if tosqueeze -> motion = motion[0]; inverse(...); optional
  post_process_motion(local, root, contacts, skeleton, constraint_lst,
  root_margin); if SOMASkeleton30 -> output_to_SOMASkeleton77.
- So a single prompt + num_samples=N (N>1) returns a batch of N motions;
  a single prompt without num_samples returns unbatched [T,...] tensors after
  inverse (outputs have no batch dim). The C++/Python contract (section 9)
  should always carry a batch dimension to avoid this ambiguity; the Python
  CLI layer squeezes like upstream.

Multi-prompt with num_samples=None is a latent upstream bug: _multiprompt
captures bs = num_samples before defaulting it to 1, so a second segment does
range(None) (kimodo_model.py:144, 152, 207). The CLI always passes an explicit
num_samples, so this path is never exercised; the C++/Python port should require
num_samples (T7 CLI default 1).

## 8.8 Diffusion schedule and DDIM (kimodo/model/diffusion.py)

Cosine beta schedule (get_beta_schedule, lines 12-26), num_base_steps = 1000
for the released models (the C++ baseline hardcodes 1000):

~~~python
alpha_bar(t) = cos((t+0.008)/1.008 * pi/2)**2
beta_i = min(1 - alpha_bar((i+1)/N) / alpha_bar(i/N), 0.999)
alphas_cumprod_base = cumprod(1-beta)
~~~

Subsampling (Diffusion.space_timesteps, lines 50-58):

~~~python
stride = (N-1) / max(1, steps-1)
use_timesteps = clamp(round(arange(N) * stride), max=N-1).long()   # length N
map_tensor = arange(N)[use_timesteps]                              # == use_timesteps
~~~

then calc_diffusion_vars(use_timesteps) (lines 60-94):

~~~python
alphas_cumprod_selected = alphas_cumprod_base[use_timesteps]  # length N
betas  = 1 - alphas_cumprod_selected[i]/alphas_cumprod_selected[i-1]  ([0]=1)
alphas = 1 - betas ; alphas_cumprod = clamp(cumprod(alphas), min=1e-9)
alphas_cumprod_prev = [1, alphas_cumprod[:-1]]
sqrt_recip_alphas_cumprod = rsqrt(alphas_cumprod)
sqrt_recipm1_alphas_cumprod = rsqrt(alphas_cumprod/(1-alphas_cumprod))
~~~

Algebraically alphas_cumprod == alphas_cumprod_base[use_timesteps] (measured
max diff 1.2e-7 f32). Only the first 'steps' entries are used by the DDIM loop
(index t = i from steps-1 down to 0).

DDIM step (DDIMSampler.__call__, lines 120-133; deterministic, eta=0):

~~~python
eps = (sqrt_recip_alphas_cumprod[t] * x_t - pred_xstart) / sqrt_recipm1_alphas_cumprod[t]
alpha_prev = alphas_cumprod_prev[t]
x = pred_xstart*sqrt(alpha_prev) + sqrt(1-alpha_prev)*eps
~~~

Measured with upstream torch: x_t=0.5, pred=0.7, t=10, 100 steps ->
x=0.5189809203147888; manual formula identical. t=0 has
alphas_cumprod_prev=1.0 (last step returns the clean prediction).

Rounding quirk: upstream uses torch.round (round-half-to-even), while the
baseline C++ make_cosine_schedule uses floor(i*stride+0.5) (round-half-up).
For 88 of the first 400 step counts a mismatch exists (e.g. steps=7:
round(166.5)=166 but floor(167)=167; steps=13/19/25 at i*stride=166.5,
steps=27/47 at 499.5). Default steps=100 and 50 have no exact .5 cases and are
unaffected. T8 should either use round-half-to-even for exact parity at all step
counts or restrict/validate steps (recommended: implement round-half-even; it is
one helper function).

## 8.9 Features intentionally absent / out of scope

- Foot-contact constraints: upstream docs (key_concepts/constraints.md:30) say
  the model was trained to support toe/heel contact patterns but "it is not
  currently implemented in the demo UI or Python API". There is no constraint
  class for it and no JSON type; foot_contacts are an output feature only.
  Do not invent an 8th type.
- A separate "relative/absolute translation" constraint, gravity/terrain
  constraints, object constraints do not exist; 07_text_terrain / 08_text_object
  demos are text-only.
- ArdyRep models (kimodo-soma-rp-ardyrep-v1.2, model/registry.py:19) use
  ArdyMotionRep with a different feature layout (root_pos instead of
  smooth_root_pos, no velocities). They are out of scope unless explicitly
  added; a model with representation "ardy" must be rejected by the plus
  constraint pipeline (or handled by a separate layout). The C++ GGUF metadata
  does not currently expose representation kind; the Python registry should
  gate it.
- TMR (kimodo/model/tmr.py) is a retrieval/embedding model, not a generator;
  its metrics are optional (FEATURE_PARITY).

## 8.10 Baseline kimodo.cpp parity gaps for T8 (must fix when wiring constraints)

These are gaps in the pre-existing kimodo.cpp code relative to upstream, found
while reading src/ and cross-checking against upstream semantics. Fixes belong
to T8 (integration), not T4/T5.

### 8.10a No attention padding mask / variable-length batches

Baseline run_motion_transformer (src/denoiser.cpp:269-415) builds a plain
TransformerEncoder over the full sequence and never passes a
src_key_padding_mask built from x_pad_mask; its layer() applies softmax over all
frames. Upstream passes x_pad_mask (kimodo_model.py:605-633 -> cfg.py batches ->
backbone.py:217 src_key_padding_mask = ~cat(prefix_mask, x_pad_mask)) into
torch's TransformerEncoder. In addition, baseline run_two_stage_denoiser calls
global_root_to_local_root with the mask span it receives, and
run_separated_cfg_denoiser_conditioned passes a vector of all ones of length
batch*frames, so the local-root velocity length is always the padded T instead
of lengths = x_pad_mask.sum(-1) (upstream twostage_denoiser.py:118).
Impact: for batches whose samples have different num_frames (upstream
__call__ with a num_frames list), attention and local-root velocities include
padding frames -> mismatch. For multiprompt every segment has a uniform length
(all samples share num_frame + transition) so there is no padding and the
existing path is faithful.
Recommended fix: extend run_motion_transformer with an optional
per-frame pad mask [B,T] and implement the additive/-inf mask before softmax
(pad key positions and pad query behaviour exactly as torch: torch's
TransformerEncoder does not mask queries, only keys); set
src_key_padding_mask = ~([prefix ones] + pad_mask) and pass
lengths = pad_mask.sum(-1) into global_root_to_local_root. If variable lengths
are not needed for v1, explicitly reject num_frames lists in the plus CLI
instead of silently mismatching.

### 8.10b make_cosine_schedule rounding

See 8.8: floor(x+0.5) vs torch.round half-even; also baseline builds
sample_steps entries directly (fine for the DDIM loop but assumes only the first
steps entries are used - true). Fix: implement round-half-to-even
(std::nearbyint with FE_TONEAREST or explicit half-even logic) and keep
num_base_steps=1000 validated against model metadata (add a GGUF/config guard if
a non-1000 base is ever released).

### 8.10c CFG observed concatenation

Baseline run_separated_cfg_denoiser_conditioned (src/denoiser.cpp:456-483) fills
the text/uncond branches with observed=0 and mask=0 (it leaves the x buffer and
zero mask), whereas upstream concatenates the same observed into all three
branches and zeroes only the mask. Mathematically identical (mask=0 kills the
term) as long as observed contains no NaN/Inf. If observed can contain
non-finite values, upstream would still be finite because the blend multiplies
by mask=0; the baseline path is safe. Fix when touching the code for regular
CFG: implement the exact upstream concatenation (copy observed into all branches,
mask into constraint branch only) to remove the last room for divergence.

### 8.10d Batch = 1 assumptions / missing generation parameters

Baseline model API (include/kimodo/kimodo.hpp) exposes single-sample
generate_embedding/text/sequence with no num_samples, no per-sample prompts,
no cfg_type (only separated), no explicit first_heading_angle, no constraints.
T8 must add:
- cfg_type nocfg/regular/separated (batch order as 8.2; nocfg = single pass,
  regular = 2-branch);
- num_samples batch (repeat prompt, B x noise, per-sample heading/lengths) and
  per-sample num_frames support (or an explicit error until 8.10a is fixed);
- first_heading_angle parameter (default 0) plumbed into the heading token;
- constraint observed/mask/heading plumbing into sample_motion_from_noise_conditioned;
- output of unnormalized features [T,D] + meta.json (section 9).
C API: add new structs/functions with size fields, keep ABI v1 old signatures
(section 9.4).

---

# 9. C++ module design and C++ <-> Python contract

## 9.1 Module files, dependency rule

The constraint module is pure C++23, no GGML, no third-party JSON beyond the
vendored nlohmann/json single header (third_party/nlohmann). Proposed layout
(consistent with the T3 scaffolding and T4 work already landed):

| file | responsibility | owner |
|---|---|---|
| src/constraint/math3d.hpp | mat3/quat/axis-angle/cont6d/heading primitives, f32 | T4 (landed) |
| src/constraint/finite_check.hpp | shared finiteness validation with field/frame/joint error locations | post-audit (landed) |
| src/constraint/skeleton_data.hpp/.cpp + skeleton_data_gen.inc | 4 skeletons, names/parents/neutral indices/EE chains/SOMA mapping/relaxed hands | T4 (landed) |
| src/constraint/fk.hpp/.cpp | exact upstream FK, global_rots_to_local_rots, heading helpers | T4 (landed) |
| src/constraint/constraints_json.hpp/.cpp | parse + validate constraints JSON, from_dict equivalents (FK, conversions, fallbacks, 3D quirk), update_constraints write sets, crop_move | T5 |
| src/constraint/conditioning.hpp/.cpp | gather (unique last-wins), write_frames/write_joints, create_conditions(+batched), normalize | T5 |
| src/constraint/constraint_dump.cpp | CLI kmd-constraint-dump (parity tool, no GGML) | T5 |
| src/constraint/CMakeLists.txt | static lib kimodo_constraint + CLI + tests; unconditional add_subdirectory | T3/T5 |
| tests/constraint/*.cpp | unit tests (math, FK goldens, JSON, conditioning goldens) | T4/T5 |
| tests/parity/* | cross-language parity (C++ dump vs vendored Python / ref oracle) | T9 |
| src/denoiser.cpp, model.cpp, diffusion.cpp, generate.cpp, capi.cpp | T8 integration |

Rules:

- The constraint module never includes GGML headers and builds with an empty
  ggml/ submodule. kmd-constraint-dump must run in CI without weights.
- Everything the module needs is compiled in (skeleton tables). It reads no
  assets at runtime.
- It must not modify include/kimodo/kimodo_capi.h existing signatures (ABI v1);
  new API surface is additive (9.4).

## 9.2 Proposed C++ API (T5 contract)

As-built note: the sketch below is the original T5 contract. The shipped API
implements it with two deviations: (a) the batched wrapper is
`create_conditions_batched_shared` (one shared constraint list with per-sample
lengths) rather than the per-sample list-of-lists `create_conditions_batched`;
(b) struct/field names follow the implementation and are listed in §F.2.

~~~cpp
namespace kimodo::detail {

// ---- skeleton + FK (T4, already landed; names indicative) ----
const skeleton_data* find_skeleton_data(std::string_view key);
struct fk_result {
    std::vector<float> global_rots;   // [K*J*9] row-major 3x3 per joint
    std::vector<float> posed;         // [K*J*3] world
    std::vector<float> posed_noroot;  // [K*J*3] root at origin
};
std::expected<fk_result, std::string> fk(std::span<const float> local_rots,
    std::span<const float> root_positions, const skeleton_data&,
    std::size_t frames);
std::expected<std::vector<float>, std::string> global_rots_to_local_rots(
    std::span<const float> global_rots, const skeleton_data&, std::size_t frames);
float heading_angle(std::span<const float> posed, const skeleton_data&, std::size_t frame);
float rest_heading_angle(const skeleton_data&);  // for tests/first_heading docs

// ---- constraints JSON (T5) ----
enum class constraint_type { root2d, fullbody, left_hand, right_hand,
                             left_foot, right_foot, end_effector };
struct constraint_set {
    constraint_type type;
    std::vector<std::int64_t> frame_indices;   // K
    bool has_local_joints_rot = false;
    std::vector<float> local_joints_rot;       // K*J*3 axis-angle
    bool has_root_positions = false;
    std::vector<float> root_positions;         // K*3
    bool has_smooth_root_2d = false;
    std::vector<float> smooth_root_2d;         // K*2
    bool has_global_root_heading = false;
    std::vector<float> global_root_heading;    // K*2
    std::vector<std::string> joint_names;      // base end-effector only
    // derived state after resolve():
    std::vector<float> global_joints_positions; // K*J*3 (fullbody/EE)
    std::vector<float> global_joints_rots;      // K*J*9 (fullbody/EE)
    std::vector<float> smooth_root_2d_resolved; // K*2
    std::vector<float> root_y_pos;              // K
    std::vector<float> heading_resolved;        // K*2
    std::vector<std::int64_t> pos_indices;      // EE pos chain + root
    std::vector<std::int64_t> rot_indices;      // EE chain heads + root
};
std::expected<std::vector<constraint_set>, std::string> parse_constraints_json(
    std::string_view json);
std::expected<void, std::string> resolve_constraint(const skeleton_data&,
    constraint_set&);   // axis-angle->mat, 30<->77, fk, fallbacks, heading
std::expected<constraint_set, std::string> crop_move(const skeleton_data&,
    const constraint_set&, std::int64_t start, std::int64_t end); // 6.7

// ---- conditioning (T5) ----
struct condition_tensors {
    std::uint32_t frames = 0;
    std::uint32_t motion_dim = 0;
    std::vector<float> observed;  // [frames*motion_dim] raw OR normalized
    std::vector<float> mask;      // [frames*motion_dim] 0/1 f32
};
std::expected<condition_tensors, std::string> create_conditions(
    const skeleton_data&, std::span<const constraint_set> constraints,
    std::uint32_t frames, bool to_normalize,
    std::span<const float> mean, std::span<const float> std);
// batched: shared vs per-sample list-of-lists semantics (7.6)
std::expected<std::vector<condition_tensors>, std::string>
create_conditions_batched(const skeleton_data&, bool shared,
    std::span<const std::vector<constraint_set>> per_sample_or_shared,
    std::span<const std::uint32_t> lengths, bool to_normalize,
    std::span<const float> mean, std::span<const float> std);

// ---- end-to-end convenience used by kmd-constraint-dump and T8 ----
// skeleton_key: GGUF kimodo.skeleton or a session skeleton name;
// constraints_json: file content; frames: T; mean/std: [D] = [global_root 5 | body D-5]
std::expected<condition_tensors, std::string> build_constraint_condition(
    std::string_view skeleton_key, std::string_view constraints_json,
    std::uint32_t frames, std::span<const float> mean, std::span<const float> std,
    bool normalize);
} // namespace kimodo::detail
~~~

Semantics: parse_constraints_json must accept the 7 types, all optional fields,
and the exact error cases of section 6.2/6.3; resolve_constraint performs the
FK and 30<->77 conversion; create_conditions implements section 7 exactly
(including normalize(0) for unwritten cells when to_normalize).

## 9.3 kmd-constraint-dump (parity tool, T5)

~~~text
kmd-constraint-dump --skeleton somaskel30 --constraints C.json --frames 135 \
    --stats stats.json --out DIR [--normalize] [--fk-dump] [--batch lengths.txt]
~~~

- --skeleton accepts GGUF-style keys and aliases (soma30/soma77/g1).
- --stats optional; without it the canonical synthetic stats recipe of 7.7 may
  be used (define and document this; it makes fixtures dependency-free).
- outputs (binary little-endian f32, row-major):
  - DIR/observed.f32  [frames*motion_dim] raw or normalized per flag
  - DIR/mask.f32      [frames*motion_dim] 0/1
  - DIR/meta.json     see schema below
  - with --fk-dump, per resolved constraint set i (zero-padded prefix):
    DIR/fk/{i}/frame_indices.i32 [K], global_joints_rots.f32 [K*J*9],
    global_joints_positions.f32 [K*J*3], smooth_root_2d.f32 [K*2],
    root_y_pos.f32 [K], global_root_heading.f32 [K*2]. smooth_root_2d.f32 is
    written for every constraint type (the JSON-provided value when present,
    otherwise the FK root (x, z) fallback); fk/meta.json records
    smooth_root_2d_provided alongside smooth_root_2d_was_3d.
- --batch: file with one integer per line; runs the batched variant with shared
  constraints (single T=max) and writes observed.f32/mask.f32 as
  [B*T*motion_dim] with a meta.json batch field. (Optional; the single-sample
  path is the primary parity target.)

meta.json schema (constraint condition):

~~~json
{
  "format": "kimodo-constraint-condition-v1",
  "skeleton": "somaskel30",
  "joints": 30,
  "motion_dim": 369,
  "frames": 135,
  "normalized": true,
  "mask_true": 190,
  "first_heading_angles": [0.0, ...],
  "stats": {"global_root": {"mean": [5], "std": [5]},
            "body": {"mean": [364], "std": [364]}},
  "constraints_sha256": "...",
  "observed_sha256": "...",
  "mask_sha256": "..."
}
~~~
`first_heading_angles` records the effective per-sample heading (condition
`--headings-file` values when present, otherwise the scalar CLI angle).  The
CLI `--condition-out` path requires an observed/mask-producing source
(`--constraints` or `--observed`/`--mask`); `--stats-out` also applies to
condition-only runs and creates parent directories.

stats.json input schema (same object as the "stats" key above; local_root
optional and ignored by the constraint path but used by the denoiser):

~~~json
{"global_root": {"mean": [5 floats], "std": [5 floats]},
 "body": {"mean": [D-5 floats], "std": [D-5 floats]},
 "local_root": {"mean": [4 floats], "std": [4 floats]}}
~~~

## 9.4 C++ <-> Python interface (motion features contract)

Design decision (handover 3.4, confirmed sound): C++ returns UNNORMALIZED
motion-representation features; Python does inverse/postprocess/expansion/export
with the vendored upstream code. This keeps the inverse matrix/quaternion math
in Python where it is already vendored and parity-tested, and keeps the C++
denoiser output as close to the model tensors as possible.

C++ generation CLI/API additions (T8):

- CLI src/generate.cpp gains: --constraints PATH; --features-out DIR (writes
  DIR/features.f32 + DIR/meta.json); --observed PATH / --mask PATH with
  --observed-normalized/--observed-raw for orchestrators that build conditions
  externally; --first_heading_angle RAD (default 0); --cfg_type;
  --cfg-weight (1 or 2 values); --num_samples; --num-frames (comma-separated
  per-sample lengths); keep the existing root_positions.f32 /
  local_rotations_xyzw.f32 output as an optional fast path.
- API (C++): model::generate_embedding_with_constraints(embedding, frames,
  steps, seed, text_cfg, constraint_cfg, cfg_type, first_heading_angle,
  constraints_json_or_observed, ...) returning a feature struct; the text
  variant encodes then delegates.
- C API (keep ABI v1): add structs with a leading size field, e.g.
  kimodo_motion_features { uint32_t size; uint32_t frames; uint32_t motion_dim;
  const float* data; } and a new function
  kimodo_generate_embedding_with_constraints(...). Do not change existing
  function signatures/struct layouts.

features.f32: row-major [T, D] little-endian f32, UNNORMALIZED (raw feature
space). meta.json (mandatory):

~~~json
{
  "format": "kimodo-motion-features-v1",
  "frames": 150, "motion_dim": 369, "joints": 30,
  "skeleton": "somaskel30", "fps": 30.0, "is_normalized": false,
  "prompt": "A person walks forward.", "seed": 42, "diffusion_steps": 100,
  "cfg": {"type": "separated", "text_weight": 2.0, "constraint_weight": 2.0},
  "first_heading_angle": 0.0, "num_samples": 1,
  "stats": {"global_root": {"mean": [5], "std": [5]},
            "body": {"mean": [D-5], "std": [D-5]},
            "local_root": {"mean": [4], "std": [4]}},
  "constraints": {"path": "...", "sha256": "..."}
}
~~~

- fps is required because postprocess/exports/BVH and foot-contact derivations
  need it; write 30.0 for the released models (verify from GGUF if a metadata
  key exists; otherwise 30).
- stats are informational (Python inverse with is_normalized=False ignores
  them); keeping them makes fixtures self-describing and lets the Python layer
  reproduce upstream feature encoding if it ever needs to.
- If num_samples > 1 write one features_XX.f32 + meta_XX.json per sample (or a
  single batch file with a samples field - pick one and document; one file per
  sample mirrors upstream's per-sample NPZ output and is simpler).

Python side (vendored upstream code, T6/T7) then performs exactly:

~~~python
import numpy as np, json, torch
from kimodo.skeleton import build_skeleton
from kimodo.motion_rep.reps.kimodo_motionrep import KimodoMotionRep

meta = json.load(open(dir/"meta.json"))
features = np.fromfile(dir/"features.f32", dtype="<f4").reshape(
    meta["frames"], meta["motion_dim"])
assert not meta["is_normalized"]
sk = build_skeleton(meta["joints"])          # 30 -> SOMASkeleton30, etc.
rep = KimodoMotionRep(sk, fps=meta["fps"])
out = rep.inverse(torch.from_numpy(features), is_normalized=False)
# out: local_rot_mats [T,J,3,3], global_rot_mats, posed_joints, root_positions,
#      smooth_root_pos, foot_contacts (bool [T,4]), global_root_heading
if postprocess:                              # upstream CLI default ON except G1
    corrected = post_process_motion(out["local_rot_mats"], out["root_positions"],
        out["foot_contacts"], sk, load_constraints_lst(path, sk),
        root_margin=0.04)                    # needs MotionCorrection extension
    out.update(corrected)
if isinstance(sk, SOMASkeleton30):
    out = sk.output_to_SOMASkeleton77(out)   # local rot 30->77; FK 77; foot 4->6
# then exports as upstream: save_kimodo_npz / AMASSConverter (SMPLX only) /
# MujocoQposConverter (G1 only) / save_motion_bvh (SOMA only), motion_convert CLI
~~~

Constraints JSON for postprocess must be loaded with the SESSION skeleton
(30/34/22) - exactly like the model path - and postprocess is Python-only
(MotionCorrection C++ extension). G1 postprocess should be disabled by default
to match the upstream CLI.

Post-processing target merge rule (vendored fix, PARITY_VENDOR_LOG §3.10):
`extract_input_motion_from_constraints()` does not rely on JSON list order for
the target buffers. Each end-effector constraint writes local rotations only for
its constrained joints (`rot_indices`/`pos_indices`) plus their skeleton
ancestors needed by `JointLocalToGlobal`, and writes only its root/position
targets; `fullbody` writes all joints. Constraints are applied in deterministic
order `end-effector` < `root2d` < `fullbody` with a name/joint-names/SHA-256
payload tie-break, so the result is independent of the order in the JSON array.
`root2d` writes only root x/z (root y from an end-effector constraint is kept),
while `fullbody` has final say on all joints and root x/y/z.

When two overlapping end-effector constraints share ancestor joints (for example
SOMA `Hips`/`Spine1`/`Spine2`/`Chest`, G1 pelvis/waist chain, SMPL-X pelvis/spine
chain) and the root row, the constraint that sorts last by `name` -> `joint_names`
-> payload SHA-256 digest supplies those shared values; with `left-hand` plus
`right-hand`, `right-hand` supplies shared ancestors and root while each side
keeps its own limb joints. Same-side duplicate constraints with the same name and
joint names are ordered by payload digest. Constraints with conflicting targets
for shared ancestors/root from different source motions are not solved
simultaneously; deterministic priority picks one.

Relationship to C++ conditioning and authoring guidance. Changing default
C++ conditioning would break upstream conditioning parity (7.3), so the
default `constraint_conflict_policy::upstream_last_wins` keeps last-JSON-entry
semantics and reports structured warnings for every conflicting target group.
The opt-in `deterministic_priority` policy (C++ API / C API / CLI
`--constraint-conflict-policy priority` / env
`KIMODO_CONSTRAINT_CONFLICT_POLICY=priority`) applies the same rank + name +
joint_names + canonical payload digest order as Python, selects the same
winning target for every shared cell (including the rotation-scope winner on
the upstream rotation mask), is independent of JSON entry order, and keeps the
upstream mask bit-identical.  Non-conflicting inputs and default/upstream mode
remain bit-exact.  Structured conflict warnings are carried on
`condition_tensors`/`condition_batch`, `motion_condition`, `motion_features`
and the C API so services/GUIs can inspect conflicts without stderr; in
unified mode only residual ambiguities (`ambiguous_constraint_priority_tie`)
or scope-limited cases warn.

To keep both paths consistent:

- prefer `--constraint-conflict-policy priority` / `deterministic_priority`
  whenever conflicting constraints may be present and post-processing will run;
- prefer disjoint frame indices or disjoint limb chains;
- if constraints must overlap on the same frame, make every shared target cell
  agree: identical `smooth_root_2d`, root y, heading, and overlapping joint
  positions/rotations are not reported as conflicts;
- for intentionally different overlap, author a single merged constraint
  (e.g. one `fullbody`, or one base `end-effector` whose `joint_names` cover the
  desired limbs) rather than multiple constraints on the same frame;
- two end-effector constraints on the same frame derived from the same root pose
  and targeting disjoint chains (e.g. `left-hand` + `right-hand`) do not warn
  when their shared root/heading/smooth-root values match; different source
  poses conflict on those shared cells and warn when post-processing would mix
  ancestor rotations.

Position alignment in deterministic mode: when the winning smooth root comes
from a different constraint than the winning position writer (the `root2d` +
end-effector case), the writer's root-relative pose is placed at the merged
hip/smooth-root target (`world = (G_writer - R_writer) + H_target`) before the
usual local-reference subtraction, so decoded world positions match Python FK
and the mask stays upstream-identical.  Rows where the position writer is also
the smooth-root winner (single-constraint, `fullbody` winner, etc.) keep the
exact upstream value.

Residual limitations (unified mode, documented honestly):
- two end-effector constraints with different shared-ancestor/root poses
  cannot both be satisfied by Python target extraction (it keeps the
  higher-priority ancestor rotations with the lower-priority limb local
  rotations); deterministic mode still chooses the same winner per shared cell;
- fullbody rotations are not added to the conditioning mask (that would change
  upstream conditioning semantics); on the end-effector rotation cells the
  conditioning does expose, deterministic mode writes the Python winner's
  global rotation.

Final post-processing output is bit-identical for single-constraint, empty and
non-overlapping inputs; for a single end-effector constraint, non-scope joints in
the intermediate `rotations_input` remain identity quaternions instead of copying
the full constraint pose (those joints are unused by the C++ target path).

Note on multiprompt: upstream always calls multi_prompt=True in the CLI; a
single prompt is one segment and therefore a plain single-shot generation with
user constraints. For multiple prompts + constraints the segment transition
condition requires crop_move (6.7) and the transition constraint construction
(8.6). Two options were considered:

**(a) Fully implemented (T8b).** C++ runs the whole upstream `_multiprompt`
loop incl. user constraints: `model.generate_embedding_features_sequence` /
`generate_text_features_sequence` + the detail sequence sampler add per-segment
`crop_move` + condition build + translate/blend, with repeatable
`--text`/`--prompt`, `--prompts-file`, `--multi-prompt`, per-segment
`--num-frames` and `--num-transition-frames` in the flag-mode CLI. Parity-
tested end to end (`kimodo-integration-multiprompt-e2e`, real SOMA weights) and
one process call per generation. Per-segment post_processing remains Python-only
because `MotionCorrection` is a Python extension.

**(b) Optionally available.** Python may orchestrate segments: per segment call
C++ with the cropped user constraints (JSON), build the transition condition
from the previous segment's decoded motion and pass externally built
observed/mask buffers via `--observed/--mask` (`--observed-raw` /
`--observed-normalized`). This remains the documented route for per-segment
post-processing; the Python bridge does not automatically assemble transition
conditions.

## 9.5 Validation and error-handling rules for the C++ module

| condition | upstream behaviour | C++ requirement |
|---|---|---|
| unknown "type" | KeyError | error with type string |
| missing frame_indices | KeyError | error |
| missing local_joints_rot/root_positions for fullbody/EE | KeyError | error |
| missing smooth_root_2d for root2d | KeyError | error |
| missing joint_names for base end-effector | KeyError | error naming the field |
| unknown joint_names entry | ValueError from list.index | error listing allowed names |
| J mismatch not SOMA 30<->77 | ValueError (exact message in 3.4.4) | same message |
| len(smooth_root_2d) != len(frame_indices) | AssertionError | error |
| frame < 0 | silently wraps in Python indexing | REJECT (documented divergence) |
| frame >= T | IndexError during write | error with frame/T |
| duplicate indices | last occurrence wins (7.3) | same in default upstream mode; conflicting values across constraints add a structured warning without changing observed/mask; deterministic_priority applies the Python total order |
| non-finite numeric payload (e.g. JSON `1e39` -> f32 `inf`; `NaN`/`Infinity` tokens) | f32 tensor keeps inf/NaN, FK yields NaN, observed written with mask=1; non-standard JSON tokens fail parse | REJECT: structured error `constraint[<i>] (<type>): field '<field>' frame <f> [joint <j>] [component <c>] is not finite (...)` for every raw JSON field and programmatic `constraint_set` payload; NaN/Inf literals are rejected as invalid JSON. Resolved/FK outputs, conditioning writes, local-position subtraction and normalization are also checked so no non-finite value or mask=1 invalid observation can be produced |
| overlapping constraints with different values for the same feature cell | conditioning last JSON entry wins (7.3); Python post-processing priority `end-effector < root2d < fullbody` (PARITY_VENDOR_LOG §3.10) | default `upstream_last_wins`: bit-exact upstream tensors + structured warning in result `warnings` and stderr; opt-in `deterministic_priority`: Python rank+digest order (order-independent, mask unchanged, rotation cells aligned to Python scope winner and root2d+EE positions aligned to the Python hip target), warnings only for residual ambiguity (see 9.4) |
| global positions without smooth root for those frames | ValueError "For constraining global positions, the smooth root should also be constrained." | same |
| constraints JSON not an array / entry not object | TypeError | error |
| empty constraints array | zeros / normalize(0) observed, false mask | same |
| normalize with mean/std size != D | torch broadcast error | error |
| stats std negative/zero | upstream does not validate | reject non-finite; allow zero (std_eps=sqrt(eps)) |
| frames beyond per-sample length in batched variant (7.6) | IndexError | error naming sample/frame |
| empty-frame fullbody/EE JSON (`frame_indices` `[]`) | from_dict crashes (empty rotation block / FK fails) | REJECT in the JSON parser; crop_move can still produce a resolved K=0 no-op |
| empty-frame root2d JSON (`smooth_root_2d` `[]`) | load succeeds, conditioning write_frames crashes on reshape(0,-1) | accepted as a resolved K=0 no-op |
| non-integral / non-numeric `frame_indices` entry | float tensor fails as an index later | REJECT; integral finite floats convert to int64 |
| width-1 `smooth_root_2d` / `global_root_heading` column | broadcasts to both columns at write time | broadcast to both columns |
| `joint_names: []` on base end-effector | accepted, masks only the smooth root | REJECT (require at least one name) |
| resolve_constraint on an already-resolved set | n/a (Python objects hold their skeleton) | same skeleton succeeds; different skeleton is rejected |
| resolve_constraints failure partway | n/a | all-or-nothing: earlier constraints stay unresolved |

Notes: conditioning must be robust to K=0 entries (an empty constraint object is
a no-op; upstream crop_move can produce them). The JSON parser rejects K=0
fullbody/EE documents because upstream from_dict fails on them, while K=0
root2d and crop_move-produced K=0 sets remain valid no-ops. Upstream asserts are
disabled under python -O but the reference runs with assertions on; the C++
port should treat them as hard errors.

## 9.6 Where the normalisation statistics come from

- C++ (GGUF): f32 tensors stats.global_root.mean/std (5), stats.body.mean/std
  (D-5), stats.local_root.mean/std (4). Existing baseline code reads exactly
  these (src/model.cpp:97-102, src/denoiser.cpp:427-431,
  src/motion_rep.cpp:6-37).
- Python (vendored): Stats objects or a split stats folder
  (<stats>/global_root/mean.npy|std.npy, local_root/, body/); base.py also
  supports a flat mean.npy/std.npy of length 5+4+(D-5) that is sliced. The
  released checkpoints use the split layout.
- Conditioning normalisation uses concat([global_root(5), body(D-5)]) only; the
  denoiser's local-root conversion uses local_root(4) inside
  global_root_to_local_root (already implemented in src/motion_rep.cpp).
- eps = 1e-5, std_eps = sqrt(std^2 + eps), f32.

---

# 10. Function-level parity table

Legend: C++ target files are relative to repo/. "ref" is docs/ref_conditioning.py.
"fixtures" refers to tests/parity + T4's tests/constraint/data goldens.

| upstream function (file:line) | semantics | C++ target | test plan |
|---|---|---|---|
| geometry.axis_angle_to_matrix (geometry.py:53) | axis-angle -> R, eps 1e-6 | constraint/math3d.hpp | unit vs ref; zero + pi cases |
| geometry.matrix_to_cont6d (geometry.py:21) | first two columns | math3d.hpp | unit: 6 values match |
| geometry.cont6d_to_matrix (geometry.py:30) | Gram-Schmidt | decode path (existing) | Python inverse parity |
| geometry.matrix_to_quaternion (geometry.py:144) | PyTorch3D algorithm | Python vendor + existing decode | Python inverse parity |
| geometry.quaternion_to_matrix (geometry.py:190) | (w,x,y,z) | Python vendor + existing decode | Python inverse parity |
| geometry.matrix_to_axis_angle (geometry.py:80) | via quat, canonical sign | Python vendor only | save/reload test |
| feature_utils.compute_heading_angle (feature_utils.py:110) | atan2(dz,-dx) hips | math3d/fk heading | unit: all 4 rest headings |
| skeleton.base.SkeletonBase.__init__ (base.py:38) | hierarchy, indices | skeleton_data.cpp | data vs tools/skeleton_data.json |
| skeleton.base.expand_joint_names (base.py:135) | 5 EE names -> chains | skeleton_data.cpp | Appendix B table (T4) |
| skeleton.base.get_skel_slice (base.py:262) | 30->77 index map | skeleton_data.cpp | Appendix C vs JSON |
| kinematics.fk (kinematics.py:15) | recenter + rel + level FK | fk.hpp/.cpp | T4 goldens: rot exact, posed <= 1.3e-7 |
| kinematics.compute_idx_levels/forward_kinematics (76/133) | level order | fk.cpp internal | FK goldens |
| kinematics.joints_from_global_rots (200) | pos from global rots | Python inverse vendor | Python inverse parity |
| transforms.global_rots_to_local_rots (transforms.py:12) | parent^-1 * global | fk.cpp helper | round-trip 6.6e-7 |
| transforms.to/from_standard_tpose (43/76) | BVH rest conversion | Python vendor (BVH only) | export round-trip |
| definitions.SOMASkeleton30.to_SOMASkeleton77 (246) | relaxed hands + overwrite | constraints_json.cpp + Python vendor | exact 30->77 |
| definitions.SOMASkeleton30.from_SOMASkeleton77 (258) | subset | constraints_json.cpp + Python vendor | exact 77->30 |
| definitions.SOMASkeleton30.output_to_SOMASkeleton77 (264) | output dict, foot 4->6 | Python vendor | synthetic output dict |
| constraints._convert_constraint_local_rots_to_skeleton (constraints.py:17) | J dispatch 30/77 | constraints_json.cpp | 30/77/error cases |
| constraints.create_pairs (constraints.py:38) | A-major pairs | conditioning/constraints | pair order unit |
| constraints.compute_global_heading (constraints.py:50) | cos/sin heading | constraints_json.cpp | golden |
| constraints.Root2DConstraintSet (75) | 2D path + opt heading | constraints_json.cpp | from_dict/update tests |
| constraints.FullBodyConstraintSet (182) | FK-derived full pose | constraints_json.cpp | demo files parity |
| constraints.EndEffectorConstraintSet + subclasses (328-553) | chain expansion | constraints_json.cpp | EE table + demo parity |
| constraints.load_constraints_lst (566) | JSON -> objects | parse_constraints_json | all demo files |
| constraints.crop_move (123/261/429) | segment cropping | crop_move() | T8 multiprompt tests |
| constraints.get_save_info (139/272/447) | save-back JSON | Python vendor only | optional round-trip |
| conditioning.build_condition_dicts (conditioning.py:10) | per-feature lists | conditioning.cpp | write-set tests |
| conditioning.ConditionWriters.gather (52) | concat + unique | conditioning.cpp | last-wins unit |
| conditioning.get_unique_index_and_data (79) | unique sorted + last | conditioning.cpp | golden indices/data |
| conditioning.ConditionWriters.write_frames (61) | component columns | conditioning.cpp | slice layout test |
| conditioning.ConditionWriters.write_joints (69) | stride j*W | conditioning.cpp | stride test |
| reps.kimodo_motionrep.KimodoMotionRep.create_conditions (267) | full 7.2 | conditioning.cpp | golden + all demos |
| reps.base.MotionRepBase.create_conditions_from_constraints (540) | dict -> buffer | conditioning.cpp | - |
| reps.base.create_conditions_from_constraints_batched (551) | shared/per-sample | conditioning.cpp | T=max + batch quirks |
| reps.base.MotionRepBase.__init__ FeatureLayout (79-120) | slices, dims | conditioning.hpp constants | D/slices unit |
| stats.Stats.normalize/unnormalize (stats.py:93) | (x-m)/sqrt(s^2+1e-5) | math3d/conditioning | golden normalize(0) |
| feet.foot_detect_from_pos_and_vel (feet.py:11) | 4 contacts, 0.15/0.10 | Python vendor (feature build) | synthetic |
| smooth_root.get_smooth_root_pos (smooth_root.py:202) | ADMM multigrid 0.06 | Python vendor (feature build) | synthetic |
| model.cfg.ClassifierFreeGuidedModel (cfg.py:13) | 3 CFG modes | T8 denoiser.cpp | mock-model formula tests (8.2) |
| model.twostage_denoiser.TwostageDenoiser (twostage_denoiser.py:15) | dims + body composition | existing denoiser.cpp | dims/golden fixtures |
| reps.base.global_root_to_local_root (base.py:242) | 4 local-root features | existing motion_rep.cpp | numeric vs upstream |
| model.diffusion.get_beta_schedule/space_timesteps/calc (diffusion.py:12-94) | cosine schedule | existing diffusion.cpp | schedule values; rounding fix |
| model.diffusion.DDIMSampler (113) | eta=0 step | existing diffusion.cpp | numeric vs upstream |
| model.kimodo_model.Kimodo.denoising_step/_generate (75/562) | loop | T8 denoiser/model | 1-step fixture |
| model.kimodo_model.Kimodo.__call__ (380) | batch/length/pad/squeeze | T8 + Python CLI | parameter tests |
| model.kimodo_model.Kimodo._multiprompt (123) | transitions/constraints | implemented (T8b, option a) in model.cpp generate_*_features_sequence + sequence.cpp; per-segment postprocess remains Python | kimodo-integration-multiprompt-e2e (real SOMA) + sequence_test |
| model.backbone.TransformerEncoderBlock (136) | text/time/heading prefix | existing denoiser.cpp | token order fixture |
| model.llm2vec.llm2vec_wrapper.LLM2VecEncoder (65) | 1x4096 embedding | existing C++ text engine (not vendored) | text vector parity if bundle |
| sanitize.sanitize_text(s) (6/65) | prompt cleanup | Python vendor | unit cases |
| meta.load_prompts_from_meta/parse_prompts_from_meta (13/32) | meta.json -> prompts/frames | Python vendor | demo meta tests |
| model.registry resolve/load_model/loading (registry.py:369, load_model.py:108) | model name -> ckpt | Python bridge own registry | CLI model-name tests |
| postprocess.post_process_motion (postprocess.py:186) | foot skate + constraints | Python vendor + MotionCorrection | synthetic motion tests |
| postprocess.extract_input_motion_from_constraints (27) | masks/targets | Python vendor (scoped multi-constraint merge fix, §9.4) | python/tests/test_11_postprocess_constraints.py |
| postprocess.create_working_rig_from_skeleton (117) | rig + offsets | Python vendor | - |
| MotionCorrection correct_motion (motion_postprocess.py:13) | C++ IK/trajectory correction | build upstream extension | run_test.py / synthetic |
| exports.motion_io.* (motion_io.py) | Kimodo/AMASS/G1 dicts, fps resample | Python vendor | round-trip tests |
| exports.bvh.* (bvh.py) | SOMA BVH read/write | Python vendor (+bvhio deps) | round-trip |
| exports.mujoco.* (mujoco.py) | G1 qpos converter, projection | Python vendor | round-trip qpos<->motion |
| exports.smplx.* (smplx.py) | AMASS converters | Python vendor | round-trip trans/pose_body |
| exports.motion_convert_lib/formats (motion_convert_lib.py:28, motion_formats.py:17) | conversion hub | Python vendor | CLI conversion tests |
| scripts.motion_convert (motion_convert.py:40) | kimodo_convert CLI | Python bridge CLI | --help/params + fixture conversion |
| scripts.generate (generate.py:20) | kimodo_gen CLI + cfg resolution | Python bridge CLI | parameter matrix tests |
| scripts.run_text_encoder_server / lock_requirements / mujoco_load / gradio_theme | dev utilities | not applicable / optional | - |
| model.tmr.TMR, metrics/**, benchmark/**, viz/**, demo/**, llm2vec internals | retrieval/metrics/demo/UI | not applicable (inventory in FEATURE_PARITY) | - |

---

# 11. Demo fixtures

## 11.1 Inventory

Files are under repo/assets/demo/examples (repaired copies of upstream
kimodo/assets/demo/examples; byte-identical constraint JSON). Every directory
also has meta.json with text(s)/duration(s)/num_samples/seed/diffusion_steps/cfg.

~~~text
| example dir (under assets/demo/examples) | skeleton | constraint types | frames in file | T for conditioning (max frame+1) | mask true count (norm) | JSON bytes | JSON sha256 (first 16) |
|---|---|---|---:|---:|---:|---:|---|
| kimodo-soma-rp/03_full_body_keyframes | somaskel30 | fullbody | up to 134 (1 entries) | 135 | 190 | 7456 | 552eaa729e9fc93b |
| kimodo-soma-rp/04_ee_constraint | somaskel30 | right-foot, left-foot, left-hand, right-hand | up to 94 (4 entries) | 95 | 106 | 29877 | b2f367f6205903bc |
| kimodo-soma-rp/05_root_path | somaskel30 | root2d | up to 299 (1 entries) | 300 | 600 | 24807 | 7fb7531a35aed7c4 |
| kimodo-soma-rp/06_root_waypoints | somaskel30 | root2d | up to 180 (1 entries) | 181 | 6 | 326 | ed2c53cb20ed27d6 |
| kimodo-soma-rp/07_mixed_constraints | somaskel30 | fullbody, root2d | up to 151 (2 entries) | 152 | 397 | 16785 | 64c7362ad6188bd8 |
| kimodo-g1-rp/02_multi_text_ee_constraint | g1skel34 | left-hand, right-hand | up to 155 (2 entries) | 156 | 58 | 17038 | 6a2834a29064bb81 |
| kimodo-g1-rp/03_full_body_keyframes | g1skel34 | fullbody | up to 148 (1 entries) | 149 | 321 | 12702 | f2ae919071f184ab |
| kimodo-g1-rp/04_ee_constraint | g1skel34 | right-hand, left-foot, right-foot, left-hand | up to 129 (4 entries) | 130 | 99 | 29831 | d698c338be5d0f96 |
| kimodo-g1-rp/05_root_path | g1skel34 | root2d | up to 180 (1 entries) | 181 | 362 | 15065 | 58041fd2c97f34f1 |
| kimodo-g1-rp/06_root_waypoints | g1skel34 | root2d | up to 240 (1 entries) | 241 | 8 | 426 | e93181f29c89a13c |
~~~

## 11.2 Representative JSON snippets (verbatim; trimmed only where noted)

root2d waypoints, kimodo-soma-rp/06_root_waypoints/constraints.json (complete
file, 326 bytes):

~~~json
[
  {
    "type": "root2d",
    "frame_indices": [0, 90, 180],
    "smooth_root_2d": [
      [0.0, -0.013232914730906487],
      [-1.1690130233764648, 1.5332785844802856],
      [0.738669753074646, 1.4469488859176636]
    ]
  }
]
~~~

root2d waypoints, kimodo-g1-rp/06_root_waypoints/constraints.json (complete):

~~~json
[
  {
    "type": "root2d",
    "frame_indices": [0, 87, 169, 240],
    "smooth_root_2d": [
      [0.037946805357933044, -0.036908961832523346],
      [2.2506563663482666, 0.06945009529590607],
      [2.23332142829895, -2.0749685764312744],
      [4.0815324783325195, -2.273184061050415]
    ]
  }
]
~~~

Dense root2d path: kimodo-g1-rp/05_root_path/constraints.json has frame_indices
[0, 1, 2, ...] (181 entries); smooth_root_2d starts
[[-0.024789854884147644, 0.01764228567481041], [-0.019911596551537514,
0.03666473180055618], ...]. The soma 05_root_path file has 300 entries.

fullbody, kimodo-soma-rp/07_mixed_constraints/constraints.json entry 0 (one
frame; local_joints_rot trimmed here to 3 of 30 joints):

~~~json
{
  "type": "fullbody",
  "frame_indices": [108],
  "local_joints_rot": [
    [[-0.035888, -0.027766, -0.005372],
     [0.06516, -0.010785, 0.006556],
     [-0.062924, -0.051568, -0.009085]]
  ],
  "root_positions": [[-0.094708, 0.994772, -3.980208]],
  "smooth_root_2d": [[-0.094708, -3.980208]]
}
~~~

EE shorthand, kimodo-soma-rp/04_ee_constraint left-foot entry: frames [28, 94],
local_joints_rot [2,30,3], root_positions[0] = [0.006224, 1.009957, 0.000412],
smooth_root_2d = [[0.006224, 0.000412], [0.025674, 0.000217]].
The g1 02_multi_text_ee_constraint file has two entries (left-hand, right-hand),
2 frames each, J=34.

Notes for fixture use:

- SOMA demo constraints are authored on the 30-joint skeleton (J=30) even though
  the demo displays 77; G1 on 34. There are no demo files with 77-joint data,
  no base end-effector entry, no joint_names and no global_root_heading. Those
  paths must be covered by synthetic fixtures (ref oracle + T4/T5 unit tests).
- All demo smooth_root_2d are [K,2], so the 3-component quirk is never exercised
  by demos.
- demo motion.npz files are old-format: only posed_joints [T,J,3],
  global_rot_mats [T,J,3,3], foot_contacts [T,4]; SOMA ones are J=30 (not 77).
  Useful as sanity references for generation, not as bit-exact parity targets.

## 11.3 Suggested parity matrix (for T9)

| skeleton session | fixture source | what it proves |
|---|---|---|
| somaskel30 | 5 soma demo constraint files | JSON+FK+conditioning end to end |
| g1skel34 | 5 g1 demo constraint files | same, 34 joints |
| somaskel77 | load soma demo files with the 77 session (30->77 path) | conversion branch |
| somaskel30 | synthetic 77-joint fullbody (77->30 path) | conversion branch |
| smplx22 | synthetic root2d/fullbody/EE from ref oracle | skeleton path |
| any | synthetic 3-component smooth_root_2d | quirk parity |
| any | synthetic base end-effector with several joint_names | expansion + rot writes |
| any | duplicate-frame constraints | last-wins dedupe |
| any | root2d JSON with global_root_heading | heading-only root2d |
| any | batch: shared constraints lengths [T1,T2]; per-sample lists | batched wrapper |

---

# 12. Corrections to the handover document (verified against code)

The project handover document is broadly accurate,
but the following points are wrong or incomplete. Where they disagree, this
document wins (it is based on reading the actual code and on measurements).

1. ConditionWriters dedupe keeps the LAST occurrence, not the first. Handover
   4.2 says each unique index keeps the first appearing data row. The actual
   scatter (conditioning.py:98) is last-write-wins on CPU; measured with
   duplicate pairs and with two fullbody constraints on the same frame (the
   later constraint in the JSON list wins). See 7.3.

2. 3-component smooth_root_2d is sliced as columns [0,1] (x,y) in all three
   constraint classes (constraints.py:92-93 root2d, 200-201 fullbody, 355-356
   EE), while the fallback path uses (x,z). Handover 4.1 only says "[K,2 or 3]"
   without semantics. This is an upstream inconsistency/bug; reproduce it. See
   6.5.

3. rest_local_rots is a dead attribute. Confirmed for all four skeletons: no
   skeleton class sets rest_local_rots; the g1 asset is registered as
   rest_pose_local_rot and is never applied by FK (only by viz/scene.py:463).
   Handover 4.4 already suspected this; this spec confirms it with measurements
   and states that the C++ port must not apply the g1 rest pose. See 3.2.

4. smplx22 neutral root is NOT zero ([0.0022525,-0.3722622,0.0123290]) and the
   "neutral_joints[0]==0" assert is dead code (nn.Module buffers are not in
   __dict__). Handover 4.4 says neutral_joints root 为 0. Harmless because FK
   subtracts neutral[root], but data generation must not assume joint 0 is zero
   for smplx22. See 3.2.

5. Upstream CLI post-processing default is ON for SOMA/SMPLX and forced OFF for
   G1 (generate.py:326). Handover 4.7 only mentions the Kimodo.__call__ default
   post_processing=False. The plus CLI should mirror generate.py. See 8.6/9.4.

6. end-effector joint_names are exact PascalCase ["LeftFoot","RightFoot",
   "LeftHand","RightHand","Hips"]; the upstream docs example uses snake_case
   which would raise ValueError. The base "end-effector" type requires the
   field; the shorthand types ignore any joint_names in JSON. See 3.3/6.3.

7. create_conditions_from_constraints_batched builds per-sample lists with
   T = max(lengths) and stacks len(constraints_lst) samples without validating
   against lengths. Handover 4.6 does not mention this. See 7.6.

8. SOMA 30<->77 conversion preserves LOCAL ROTATIONS ONLY. It is not a
   lossless conversion of global motion; FK positions of the "end" joints differ
   by up to 2.9 cm (measured) because the two skeletons' rest offsets differ.
   Handover 4.4 presents it as a pure subset/fill. See 3.4.4.

9. Baseline kimodo.cpp has parity gaps not listed in the handover:
   (a) no attention padding mask, so per-sample num_frames lists would diverge;
   (b) global_root_to_local_root is called with an all-ones length mask instead
       of x_pad_mask.sum(-1);
   (c) DDIM schedule rounding: floor(x+0.5) vs torch.round (half-even);
   (d) model API is single-sample only (no num_samples / per-sample prompts /
       cfg_type / first_heading_angle / constraints).
   Handover 4.5/4.6 describes the baseline two-stage/CFG as exact; that is true
   for uniform full-length batches only. See 8.10.

10. DDIM schedule: upstream torch.round is round-half-to-even, the baseline C++
    floor(x+0.5) differs for 88 of the first 400 step counts (100/50 are safe).
    See 8.8/8.10b.

11. Upstream Python needs torch >= 2.3 for stats.py (torch.compiler.
    is_compiling). The host has torch 2.2.0, so the vendored package must
    either bump torch or carry a one-line documented shim
    (if not hasattr(torch.compiler, "is_compiling"): torch.compiler.is_compiling
    = lambda: False). This is not in the handover. See FEATURE_PARITY.md (T6
    vendoring constraints) and PARITY.md.

12. Demo motion.npz are 30-joint (SOMA) with only three keys, not 77-joint full
    Kimodo NPZ. Handover 4.8 correctly describes the generated Kimodo NPZ keys,
    but the demo assets are older/simplified. See 11.2.

13. Constraint JSON frame_indices are int64 and not bounds-checked; negative
    indices silently wrap in Python indexing and out-of-range indices raise only
    at conditioning time. Handover does not mention it. C++ should reject both
    (documented divergence for negatives). See 6.2/9.5.

14. root2d requires smooth_root_2d (there is no fallback); global_root_heading is
    an optional root2d-only JSON field and, when present, is the only source of
    heading for that constraint. fullbody/EE derive heading from FK. Handover
    is roughly right but lists global_root_heading as a generic optional field
    without noting it is root2d-only at parse time. See 6.2/6.3.

15. first_heading_angle is per-sample (shape B or scalar, repeated), encoded as
    a dedicated [cos,sin] token after the text/time tokens only when the model
    config flag input_first_heading_angle is True; the existing C++ graph
    always includes that token. Model config must be treated as authoritative
    for the presence of the token. See 8.4/8.10d.

16. Text conditioning is a single pooled 1x4096 LLM2Vec token (not a token
    sequence), padded to llm_shape[0]=50 tokens and masked per config; the
    C++ baseline hardcodes 50 text tokens with only token 0 populated. Handover
    does not describe this; it matters for regular/separated CFG text branches
    and for empty prompts. See 8.5.

---

# 13. Risks, open questions, and assumptions to verify with real weights

1. GGUF metadata: stats.global_root/local_root/body and kimodo.skeleton /
   motion_dim / body_dim, all hardcoded constant keys (hidden_size, layers,
   heads, feed_forward_size, num_text_tokens, base_diffusion_steps,
   global_root_dim, local_root_dim, format_version, text_embedding_width) and
   the complete 414-tensor shape whitelist are validated at load time; missing
   or mismatched keys/shapes are rejected with a structured error instead of a
   later GGML matmul assertion. `scripts/convert_motion_to_gguf.py` writes the
   structural switches `kimodo.activation`, `kimodo.norm_order`,
   `kimodo.motion_mask_mode` and `kimodo.use_text_mask` (derived from
   config.yaml; defaults gelu/post/concat/false match the released configs).
   Legacy GGUFs without those structural keys keep loading with a warning and
   the legacy defaults; an explicitly unsupported value is rejected.

2. Model config constants not visible in the upstream source tree: num_base_steps
   (assumed 1000), llm_shape (assumed [50,4096]; text token count 50),
   use_text_mask, input_first_heading_angle (assumed True), cfg_type default
   (assumed separated), motion_mask_mode (assumed concat). The converter now
   records activation/norm_order/motion_mask_mode/use_text_mask in GGUF
   metadata. The runtime supports only the released values and rejects
   `use_text_mask=true` at load time (the C++ graph has no text-key mask
   path); the converter records the switch without silently enabling it. If
   input_first_heading_angle were False, the existing C++ graph (which always
   adds the heading token) would not match - add a hard metadata/checksum check
   in T8.

3. fps = 30 for all released checkpoints (docs plus demo durations: 5 s = 150
   frames; constraints frame indices up to 300 for a 10 s clip). If GGUF lacks
   an fps key, assume 30 and write it into features meta.json.

4. Rounding determinism: upstream benchmark tooling disables TF32; CPU torch is
   full f32. Parity fixtures should be generated on CPU with
   torch.set_float32_matmul_precision("highest") and deterministic seeds.

5. Python/package availability for T6/T7: torch 2.2 needs the stats.py shim;
   scipy is required by smooth_root (ADMM); bvhio + PyGLM + SpatialTransform are
   required by BVH export (if unavailable, plan a pure-Python BVH writer
   fallback documented as a vendored deviation - export only, not
   conditioning); MotionCorrection must build on aarch64 for postprocess.

6. NumPy vs torch f32 ordering: numpy FK/conditioning differs from torch by
   <= 4.7e-7 on fullbody/EE demo files (bit-identical on root2d). C++ f32
   accumulation will differ by a similar magnitude; absolute tolerance 1e-5 is
   appropriate and sufficient for conditioning parity, mask must be exact.

7. Negative frame indices are silently wrapped by upstream Python indexing. The
   C++ port should reject them; parity fixtures must not contain them.

8. ArdyRep model variant (kimodo-soma-rp-ardyrep-v1.2, model/registry.py:19) uses
   a different motion representation (ArdyMotionRep). The constraint pipeline as
   specified here targets KimodoMotionRep models only; the Python model registry
   must gate Ardy out of the plus pipeline until a layout abstraction exists.

9. Interaction with the existing C++ decode path: src/motion_decode.cpp already
   decodes normalized features to local quats/root positions with the upstream
   formulas. The new features output must be consistent with it (same stats,
   same cont6d convention) so both paths can be cross-checked in T8/T9.

10. Memory: observed/mask are T*D f32/f32 (T=300, D=369: 443 KB + 443 KB;
    T=300, D=933 for a 77-joint representation: 1.1 MB each). Fullbody FK for
    every constraint is K*J*12 floats; trivial. The denoiser dominates memory.

---

# Appendix A. Skeleton tables (generated source of truth)

These tables are mirrored in tools/skeleton_data.json (fields: names, parents,
neutral_joints, hip_indices, chain indices, SOMA mapping). Do not hand-edit:
regenerate with tools/gen_skeleton_data.py (T4). The C++ compiled tables are
src/constraint/skeleton_data_gen.inc.

~~~text
### SMPLXSkeleton22 (smplx22, J=22)

| idx | joint name | parent idx |
|---:|---|---:|
| 0 | pelvis | -1 |
| 1 | left_hip | 0 |
| 2 | right_hip | 0 |
| 3 | spine1 | 0 |
| 4 | left_knee | 1 |
| 5 | right_knee | 2 |
| 6 | spine2 | 3 |
| 7 | left_ankle | 4 |
| 8 | right_ankle | 5 |
| 9 | spine3 | 6 |
| 10 | left_foot | 7 |
| 11 | right_foot | 8 |
| 12 | neck | 9 |
| 13 | left_collar | 9 |
| 14 | right_collar | 9 |
| 15 | head | 12 |
| 16 | left_shoulder | 13 |
| 17 | right_shoulder | 14 |
| 18 | left_elbow | 16 |
| 19 | right_elbow | 17 |
| 20 | left_wrist | 18 |
| 21 | right_wrist | 19 |

- root_idx = 0 (pelvis), nbjoints = 22
- hip_joint_names = ['right_hip', 'left_hip'], hip_joint_idx = [2, 1] (order right, left)
- left_foot_pos_indices = [7, 10]  rot = [7]
- right_foot_pos_indices = [8, 11]  rot = [8]
- left_hand_pos_indices = [20]  rot = [20]
- right_hand_pos_indices = [21]  rot = [21]
- left_foot_names = ['left_ankle', 'left_foot'] ; right_foot_names = ['right_ankle', 'right_foot']
- left_hand_names = ['left_wrist'] ; right_hand_names = ['right_wrist']
- rest_pose_local_rots present: False; applied by FK: False

### SOMASkeleton30 (somaskel30, J=30)

| idx | joint name | parent idx |
|---:|---|---:|
| 0 | Hips | -1 |
| 1 | Spine1 | 0 |
| 2 | Spine2 | 1 |
| 3 | Chest | 2 |
| 4 | Neck1 | 3 |
| 5 | Neck2 | 4 |
| 6 | Head | 5 |
| 7 | Jaw | 6 |
| 8 | LeftEye | 6 |
| 9 | RightEye | 6 |
| 10 | LeftShoulder | 3 |
| 11 | LeftArm | 10 |
| 12 | LeftForeArm | 11 |
| 13 | LeftHand | 12 |
| 14 | LeftHandThumbEnd | 13 |
| 15 | LeftHandMiddleEnd | 13 |
| 16 | RightShoulder | 3 |
| 17 | RightArm | 16 |
| 18 | RightForeArm | 17 |
| 19 | RightHand | 18 |
| 20 | RightHandThumbEnd | 19 |
| 21 | RightHandMiddleEnd | 19 |
| 22 | LeftLeg | 0 |
| 23 | LeftShin | 22 |
| 24 | LeftFoot | 23 |
| 25 | LeftToeBase | 24 |
| 26 | RightLeg | 0 |
| 27 | RightShin | 26 |
| 28 | RightFoot | 27 |
| 29 | RightToeBase | 28 |

- root_idx = 0 (Hips), nbjoints = 30
- hip_joint_names = ['RightLeg', 'LeftLeg'], hip_joint_idx = [26, 22] (order right, left)
- left_foot_pos_indices = [24, 25]  rot = [24]
- right_foot_pos_indices = [28, 29]  rot = [28]
- left_hand_pos_indices = [13, 15]  rot = [13]
- right_hand_pos_indices = [19, 21]  rot = [19]
- left_foot_names = ['LeftFoot', 'LeftToeBase'] ; right_foot_names = ['RightFoot', 'RightToeBase']
- left_hand_names = ['LeftHand', 'LeftHandMiddleEnd'] ; right_hand_names = ['RightHand', 'RightHandMiddleEnd']
- rest_pose_local_rots present: False; applied by FK: False

### SOMASkeleton77 (somaskel77, J=77)

| idx | joint name | parent idx |
|---:|---|---:|
| 0 | Hips | -1 |
| 1 | Spine1 | 0 |
| 2 | Spine2 | 1 |
| 3 | Chest | 2 |
| 4 | Neck1 | 3 |
| 5 | Neck2 | 4 |
| 6 | Head | 5 |
| 7 | HeadEnd | 6 |
| 8 | Jaw | 6 |
| 9 | LeftEye | 6 |
| 10 | RightEye | 6 |
| 11 | LeftShoulder | 3 |
| 12 | LeftArm | 11 |
| 13 | LeftForeArm | 12 |
| 14 | LeftHand | 13 |
| 15 | LeftHandThumb1 | 14 |
| 16 | LeftHandThumb2 | 15 |
| 17 | LeftHandThumb3 | 16 |
| 18 | LeftHandThumbEnd | 17 |
| 19 | LeftHandIndex1 | 14 |
| 20 | LeftHandIndex2 | 19 |
| 21 | LeftHandIndex3 | 20 |
| 22 | LeftHandIndex4 | 21 |
| 23 | LeftHandIndexEnd | 22 |
| 24 | LeftHandMiddle1 | 14 |
| 25 | LeftHandMiddle2 | 24 |
| 26 | LeftHandMiddle3 | 25 |
| 27 | LeftHandMiddle4 | 26 |
| 28 | LeftHandMiddleEnd | 27 |
| 29 | LeftHandRing1 | 14 |
| 30 | LeftHandRing2 | 29 |
| 31 | LeftHandRing3 | 30 |
| 32 | LeftHandRing4 | 31 |
| 33 | LeftHandRingEnd | 32 |
| 34 | LeftHandPinky1 | 14 |
| 35 | LeftHandPinky2 | 34 |
| 36 | LeftHandPinky3 | 35 |
| 37 | LeftHandPinky4 | 36 |
| 38 | LeftHandPinkyEnd | 37 |
| 39 | RightShoulder | 3 |
| 40 | RightArm | 39 |
| 41 | RightForeArm | 40 |
| 42 | RightHand | 41 |
| 43 | RightHandThumb1 | 42 |
| 44 | RightHandThumb2 | 43 |
| 45 | RightHandThumb3 | 44 |
| 46 | RightHandThumbEnd | 45 |
| 47 | RightHandIndex1 | 42 |
| 48 | RightHandIndex2 | 47 |
| 49 | RightHandIndex3 | 48 |
| 50 | RightHandIndex4 | 49 |
| 51 | RightHandIndexEnd | 50 |
| 52 | RightHandMiddle1 | 42 |
| 53 | RightHandMiddle2 | 52 |
| 54 | RightHandMiddle3 | 53 |
| 55 | RightHandMiddle4 | 54 |
| 56 | RightHandMiddleEnd | 55 |
| 57 | RightHandRing1 | 42 |
| 58 | RightHandRing2 | 57 |
| 59 | RightHandRing3 | 58 |
| 60 | RightHandRing4 | 59 |
| 61 | RightHandRingEnd | 60 |
| 62 | RightHandPinky1 | 42 |
| 63 | RightHandPinky2 | 62 |
| 64 | RightHandPinky3 | 63 |
| 65 | RightHandPinky4 | 64 |
| 66 | RightHandPinkyEnd | 65 |
| 67 | LeftLeg | 0 |
| 68 | LeftShin | 67 |
| 69 | LeftFoot | 68 |
| 70 | LeftToeBase | 69 |
| 71 | LeftToeEnd | 70 |
| 72 | RightLeg | 0 |
| 73 | RightShin | 72 |
| 74 | RightFoot | 73 |
| 75 | RightToeBase | 74 |
| 76 | RightToeEnd | 75 |

- root_idx = 0 (Hips), nbjoints = 77
- hip_joint_names = ['RightLeg', 'LeftLeg'], hip_joint_idx = [72, 67] (order right, left)
- left_foot_pos_indices = [69, 70, 71]  rot = [69]
- right_foot_pos_indices = [74, 75, 76]  rot = [74]
- left_hand_pos_indices = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38]  rot = [14]
- right_hand_pos_indices = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66]  rot = [42]
- left_foot_names = ['LeftFoot', 'LeftToeBase', 'LeftToeEnd'] ; right_foot_names = ['RightFoot', 'RightToeBase', 'RightToeEnd']
- left_hand_names = ['LeftHand', 'LeftHandThumb1', 'LeftHandThumb2', 'LeftHandThumb3', 'LeftHandThumbEnd', 'LeftHandIndex1', 'LeftHandIndex2', 'LeftHandIndex3', 'LeftHandIndex4', 'LeftHandIndexEnd', 'LeftHandMiddle1', 'LeftHandMiddle2', 'LeftHandMiddle3', 'LeftHandMiddle4', 'LeftHandMiddleEnd', 'LeftHandRing1', 'LeftHandRing2', 'LeftHandRing3', 'LeftHandRing4', 'LeftHandRingEnd', 'LeftHandPinky1', 'LeftHandPinky2', 'LeftHandPinky3', 'LeftHandPinky4', 'LeftHandPinkyEnd'] ; right_hand_names = ['RightHand', 'RightHandThumb1', 'RightHandThumb2', 'RightHandThumb3', 'RightHandThumbEnd', 'RightHandIndex1', 'RightHandIndex2', 'RightHandIndex3', 'RightHandIndex4', 'RightHandIndexEnd', 'RightHandMiddle1', 'RightHandMiddle2', 'RightHandMiddle3', 'RightHandMiddle4', 'RightHandMiddleEnd', 'RightHandRing1', 'RightHandRing2', 'RightHandRing3', 'RightHandRing4', 'RightHandRingEnd', 'RightHandPinky1', 'RightHandPinky2', 'RightHandPinky3', 'RightHandPinky4', 'RightHandPinkyEnd']
- rest_pose_local_rots present: False; applied by FK: False

### G1Skeleton34 (g1skel34, J=34)

| idx | joint name | parent idx |
|---:|---|---:|
| 0 | pelvis_skel | -1 |
| 1 | left_hip_pitch_skel | 0 |
| 2 | left_hip_roll_skel | 1 |
| 3 | left_hip_yaw_skel | 2 |
| 4 | left_knee_skel | 3 |
| 5 | left_ankle_pitch_skel | 4 |
| 6 | left_ankle_roll_skel | 5 |
| 7 | left_toe_base | 6 |
| 8 | right_hip_pitch_skel | 0 |
| 9 | right_hip_roll_skel | 8 |
| 10 | right_hip_yaw_skel | 9 |
| 11 | right_knee_skel | 10 |
| 12 | right_ankle_pitch_skel | 11 |
| 13 | right_ankle_roll_skel | 12 |
| 14 | right_toe_base | 13 |
| 15 | waist_yaw_skel | 0 |
| 16 | waist_roll_skel | 15 |
| 17 | waist_pitch_skel | 16 |
| 18 | left_shoulder_pitch_skel | 17 |
| 19 | left_shoulder_roll_skel | 18 |
| 20 | left_shoulder_yaw_skel | 19 |
| 21 | left_elbow_skel | 20 |
| 22 | left_wrist_roll_skel | 21 |
| 23 | left_wrist_pitch_skel | 22 |
| 24 | left_wrist_yaw_skel | 23 |
| 25 | left_hand_roll_skel | 24 |
| 26 | right_shoulder_pitch_skel | 17 |
| 27 | right_shoulder_roll_skel | 26 |
| 28 | right_shoulder_yaw_skel | 27 |
| 29 | right_elbow_skel | 28 |
| 30 | right_wrist_roll_skel | 29 |
| 31 | right_wrist_pitch_skel | 30 |
| 32 | right_wrist_yaw_skel | 31 |
| 33 | right_hand_roll_skel | 32 |

- root_idx = 0 (pelvis_skel), nbjoints = 34
- hip_joint_names = ['right_hip_pitch_skel', 'left_hip_pitch_skel'], hip_joint_idx = [8, 1] (order right, left)
- left_foot_pos_indices = [6, 7]  rot = [6]
- right_foot_pos_indices = [13, 14]  rot = [13]
- left_hand_pos_indices = [24, 25]  rot = [24]
- right_hand_pos_indices = [32, 33]  rot = [32]
- left_foot_names = ['left_ankle_roll_skel', 'left_toe_base'] ; right_foot_names = ['right_ankle_roll_skel', 'right_toe_base']
- left_hand_names = ['left_wrist_yaw_skel', 'left_hand_roll_skel'] ; right_hand_names = ['right_wrist_yaw_skel', 'right_hand_roll_skel']
- rest_pose_local_rots present: True; applied by FK: False

~~~

---

# Appendix B. End-effector expansion table

Rot = joints whose global rotation is constrained (first joint of each chain,
plus the root for Hips). Pos = joints whose global position is constrained
(whole chain, plus the root for Hips). Indices are canonical joint indices.

~~~text
| skeleton | end-effector | rot_indices | pos_indices |
|---|---|---|---|
| smplx22 | LeftFoot | [7] | [7, 10] |
| smplx22 | RightFoot | [8] | [8, 11] |
| smplx22 | LeftHand | [20] | [20] |
| smplx22 | RightHand | [21] | [21] |
| smplx22 | Hips | [0] | [0] |
| somaskel30 | LeftFoot | [24] | [24, 25] |
| somaskel30 | RightFoot | [28] | [28, 29] |
| somaskel30 | LeftHand | [13] | [13, 15] |
| somaskel30 | RightHand | [19] | [19, 21] |
| somaskel30 | Hips | [0] | [0] |
| somaskel77 | LeftFoot | [69] | [69, 70, 71] |
| somaskel77 | RightFoot | [74] | [74, 75, 76] |
| somaskel77 | LeftHand | [14] | [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38] |
| somaskel77 | RightHand | [42] | [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66] |
| somaskel77 | Hips | [0] | [0] |
| g1skel34 | LeftFoot | [6] | [6, 7] |
| g1skel34 | RightFoot | [13] | [13, 14] |
| g1skel34 | LeftHand | [24] | [24, 25] |
| g1skel34 | RightHand | [32] | [32, 33] |
| g1skel34 | Hips | [0] | [0] |
~~~

---

# Appendix C. SOMA 30 <-> 77 mapping (skel_slice / to_SOMASkeleton77)

For joint i of somaskel30, i77 = skel_slice[i] is its index in somaskel77.
to_SOMASkeleton77: start from relaxed_hands_rest_pose (77,3,3), then
local77[:, skel_slice] = local30. from_SOMASkeleton77: local30 =
local77[:, skel_slice].

~~~text
| i30 | somaskel30 name | i77 | somaskel77 name |
|---:|---|---:|---|
| 0 | Hips | 0 | Hips |
| 1 | Spine1 | 1 | Spine1 |
| 2 | Spine2 | 2 | Spine2 |
| 3 | Chest | 3 | Chest |
| 4 | Neck1 | 4 | Neck1 |
| 5 | Neck2 | 5 | Neck2 |
| 6 | Head | 6 | Head |
| 7 | Jaw | 8 | Jaw |
| 8 | LeftEye | 9 | LeftEye |
| 9 | RightEye | 10 | RightEye |
| 10 | LeftShoulder | 11 | LeftShoulder |
| 11 | LeftArm | 12 | LeftArm |
| 12 | LeftForeArm | 13 | LeftForeArm |
| 13 | LeftHand | 14 | LeftHand |
| 14 | LeftHandThumbEnd | 18 | LeftHandThumbEnd |
| 15 | LeftHandMiddleEnd | 28 | LeftHandMiddleEnd |
| 16 | RightShoulder | 39 | RightShoulder |
| 17 | RightArm | 40 | RightArm |
| 18 | RightForeArm | 41 | RightForeArm |
| 19 | RightHand | 42 | RightHand |
| 20 | RightHandThumbEnd | 46 | RightHandThumbEnd |
| 21 | RightHandMiddleEnd | 56 | RightHandMiddleEnd |
| 22 | LeftLeg | 67 | LeftLeg |
| 23 | LeftShin | 68 | LeftShin |
| 24 | LeftFoot | 69 | LeftFoot |
| 25 | LeftToeBase | 70 | LeftToeBase |
| 26 | RightLeg | 72 | RightLeg |
| 27 | RightShin | 73 | RightShin |
| 28 | RightFoot | 74 | RightFoot |
| 29 | RightToeBase | 75 | RightToeBase |
~~~

---

# Appendix D. Verified measured values (quick reference)

- FK numpy (docs/ref_conditioning.py) vs T4 upstream goldens
  (tests/constraint/data/fk_<key>_*.f32, 8 frames, all four skeletons):
  global rotations max abs diff 0.0 (bit-identical), posed positions max abs
  diff 1.19e-7.
- FK upstream torch f32 vs an independent C++-style f32 implementation:
  rotations <= 1.8e-7, positions <= 2.4e-7 across all four skeletons.
- identity-local FK equals neutral minus neutral[root] within 6e-8.
- relaxed_hands_rest_pose: 40 finger joints non-identity (up to 0.56 rad
  magnitude); HeadEnd differs by 1e-6; all other joints exactly identity.
- 77->30 conversion preserves local rotations exactly; FK positions across
  skeletons differ up to 2.9e-2 m.
- unique/scatter last-wins evidence: indices [[5,1],[2,3],[5,1],[5,1],[2,3],
  [0,0]], data 0..5 -> unique [[0,0],[2,3],[5,1]], data [5,4,3].
- 3-component smooth_root_2d [[10,20,30],[11,21,31]] -> stored [[10,20],[11,21]]
  for root2d/fullbody/EE.
- normalize(0) with mean [1,2] std [0.5,3] -> [-1.9999599,-0.6666663];
  round-trip 1.2e-7; std_eps = sqrt(std^2+1e-5) reproduced exactly.
- two-stage dims for somaskel30: root in 738 out 5, body in 737 out 364,
  output 369; body input equals cat([local_root(4), blended_x[...,5:](364),
  mask(369)]) to max abs diff 0.0.
- CFG separated batch order/masks/text exactly as 8.2 (mock denoiser, torch
  2.2 CPU).
- DDIM 100-step use_timesteps first ten: [0,10,20,30,40,50,61,71,81,91];
  one DDIM step example: x_t=0.5, pred=0.7, t=10 -> 0.5189809203147888.
- text encoder output shape [B,1,4096] (llm2vec_wrapper.py:87).
- demo conditioning manifest and mask counts: see 7.8.
- Cross-implementation validation matrix (T2 run on torch 2.2 CPU): 32 cases =
  10 demo constraint files x {raw, normalized} + the soma demo on a somaskel77
  session (30->77) + a synthetic 77-joint fullbody on somaskel30 (77->30) +
  all-7-types synthetic fixtures on smplx22/somaskel30/somaskel77/g1skel34 x
  {raw, normalized} + the 3-component smooth_root_2d quirk + duplicate-frame
  constraints. Result: mask identical in all 32 cases; observed max abs diff
  4.7e-7 (root2d-only cases bit-identical). This is the evidence baseline for
  the T9 parity thresholds.

---

# Appendix E. Asset hashes (for reproducibility)

~~~text
| asset (relative to repo/assets/skeletons) | bytes | sha256 |
|---|---:|---|
| smplx22/beta.npy | 1328 | abfc1cc9e819d017580739e4a65b39458ae840808f01819ad54260283575fa11 |
| smplx22/joints.p | 1431 | cb4a2fdb4f1a5b49314b3e13eb33bf35700f4a2aef09c7a1976123f9154976e9 |
| smplx22/mean_hands.npy | 848 | eff97ce9d98bfb1495501d8f00a883c08bfdfc05079037e9832f5d64b58d0e39 |
| somaskel30/joints.p | 1879 | f8582822d4f7cdd7c9cbb5ee8003f07d3116155fc49be11ed125d373d13e4e8a |
| somaskel30/soma_base_fit_mhr_params.npz | 1877 | 61f0b96c8386a19d44823faf4399816642b7e20691ed5b398c7402921090096e |
| somaskel77/bvh_joints.p | 3390 | acea0ea0902e5a0215f0e2bc6ba75d05f2e73a62dc820017d233dce2202ed109 |
| somaskel77/joints.p | 2967 | dc5fd8e39e0ff312f5d0f536a87ac22ac58445e13443fcb8ab54e6817cb97ce7 |
| somaskel77/relaxed_hands_rest_pose.npy | 2900 | 64a3828e0d1ef1f1de8228c74eba8040c0810d898169f1892d8997a213b2b64c |
| somaskel77/skin_standard.npz | 531434 | 90ee2cdf50f168382a7dd7e9c88b118298aba0aca4b72022080c89c4bab0ceb2 |
| somaskel77/somaskel77_standard_tpose.bvh | 15702 | 3e8cdaf72d2b12a25450ff1af7da261175a830e186c1e07ff094f99ef604d85b |
| somaskel77/standard_t_pose_global_offsets_rots.p | 4653 | 464a8a95159d5e26ad24a702107aec86698935deeb034e02c9fe51e55472d75b |
| g1skel34/joints.p | 1943 | 16b6c234face0b93143a45db7677f02da4a62835300da5401b6acf89dc7d985e |
| g1skel34/rest_pose_local_rot.p | 2877 | 23b364230e55d67bd6400a4618a2e22c4b99924f1f86fccb19b725766990fa41 |
| g1skel34/xml/g1.xml | 31881 | 5d76cf92f00dd49d6eb9fae38d7d38e46886848b602ac691051e886c3bcccfb1 |
~~~

# Appendix F. Implementation status (T10 final)

This appendix is the only post-T2 change to this document. It records how the
normative spec above maps to the shipped implementation, the actual command/API
surface (where it is a superset of or differs from the draft sketches in §9),
and the test evidence. **The sections above remain normative**; where they
sketch a contract loosely (e.g. "proposed C++ API"), this appendix is the
as-built record. The authoritative user guide is [USAGE.md](USAGE.md).

## F.1 Spec section → implementation map

| Spec area | Implementation | Status | Test evidence |
|---|---|---|---|
| §3 skeletons, 30↔77 | `src/constraint/skeleton_data.{hpp,cpp}` + generated `skeleton_data_gen.inc` (`tools/gen_skeleton_data.py`); Python `kimodo/skeleton/definitions.py` | implemented | `kimodo-constraint-skeleton-test`; `python/tests/test_05_skeleton.py` |
| §4 math primitives | `src/constraint/math3d.hpp` (axis-angle↔matrix, cont6d, quaternion, heading helpers) | implemented | `kimodo-constraint-math-test` vs upstream goldens (`tools/gen_fk_golden.py`) |
| §5 FK | `src/constraint/fk.{hpp,cpp}` (`forward_kinematics`, `forward_kinematics_from_axis_angle`, `global_rots_to_local_rots`, `compute_heading_angle(s)`) | implemented | `kimodo-constraint-fk-test`; parity FK intermediates |
| §6 constraints.json + `from_dict` + `crop_move` | `src/constraint/constraints_json.{hpp,cpp}` (`parse_constraints_json`, `resolve_constraint(s)`, `load_constraints_lst`, `crop_move`) | implemented | `kimodo-constraint-json-test`; parity 30 cases + error paths |
| §7 conditioning (`observed`/`mask`) | `src/constraint/conditioning.{hpp,cpp}` (`create_conditions`, `create_conditions_batched_shared`, `build_constraint_condition[_detailed]`, normalization, gather/dedup) | implemented | `kimodo-constraint-conditioning-test/-golden-test`; parity mask bit-identical |
| §8.2 CFG `nocfg`/`regular`/`separated` | `src/diffusion.cpp` (`make_cfg_batch`, `reduce_cfg`) + `src/denoiser.cpp` (`run_cfg_denoiser_conditioned`) | implemented | `kimodo-integration-cfg-test`; CLI rule tests |
| §8.3 two-stage denoiser + concat mask | `src/denoiser.cpp` (retained baseline, batched/pad-mask) | implemented | `kimodo-integration-padding-test`; weight-dependent runtime tests |
| §8.4 `first_heading_angle` | `feature_options`, model APIs, C API, CLI/Python CLI | implemented | `kimodo-integration-features-json-test`, `kimodo-integration-capi-features-test` |
| §8.6 multiprompt | legacy sequence path retained (`src/sequence.cpp`); user-constraint multiprompt not wired | partial (documented) | `kimodo-multiprompt-fixture-parity` (weight fixture); see FEATURE_PARITY T5/C6/F3/P7 |
| §8.7 `num_samples`, per-sample lengths | `src/model.cpp` `generate_*_features`, C API, CLI `--num-samples/--num-frames` | implemented | `kimodo-integration-*-features-test` |
| §9.3 `kmd-constraint-dump` | `src/constraint/constraint_dump.cpp` | implemented | `kimodo-constraint-dump-test`; parity harness runs the CLI |
| §9.4 feature contract | C++ `motion_features`/`motion_features_meta_json`; CLI `--features-out/--condition-out/--stats-out`; Python `kimodo_plus.backend` + `motion` | implemented | `kimodo-integration-features-json-test`; Python bridge tests; real-GGUF host runs |
| §9.5 validation rules | structured `std::expected` errors in the constraint module; negative/out-of-range frames rejected | implemented | parity CLI error/edge-path section (`tests/parity/compare.py` §3) |
| §9.4 Python pipeline | vendored `KimodoMotionRep.inverse` → `post_process_motion` → `output_to_SOMASkeleton77` → exports, orchestrated by `kimodo_plus` | implemented | `python/tests/test_10_*.py`; `tests/parity/verify_pipeline.py`; `python/SMOKE_TEST.md` |

## F.2 As-built deltas from the §9 draft sketches

These are intentional, documented refinements of loose drafts — not semantic
changes to §§3–8:

| Item | §9 draft | As built |
|---|---|---|
| C API for constraints | Sketch proposed `kimodo_generate_embedding_with_constraints(...)` and a `kimodo_motion_features` struct | Additive ABI v1 API: `kimodo_feature_options` (size-tagged), `kimodo_motion_features`, `kimodo_generate_features`, `kimodo_generate_text_features`, `kimodo_generate_constraints`, `kimodo_motion_from_features`, plus metadata getters. Existing v1 symbols/structs unchanged. |
| C++ API | Sketch proposed `generate_embedding_with_constraints(...)` | Implemented as drafted plus `generate_text_with_constraints(...)`, batched `generate_*_features(...)`, `build_constraint_condition(...)`, `decode_features(...)` (`include/kimodo/kimodo.hpp`). As-built delta: the sketched per-sample list-of-lists `create_conditions_batched` API does NOT exist; only `create_conditions_batched_shared` (one shared constraint list, per-sample lengths) is implemented. See FEATURE_PARITY K15 (PARTIAL) and §7.6. |
| CLI flag spelling | Draft says `--first_heading_angle` | Implemented as `--first-heading-angle` (plus `--cfg-type`, `--cfg-weight`, `--observed-raw`, `--observed-normalized`, `--noise-file`, `--headings-file`, `--condition-out`, `--stats-out`, `--out`); `kmd-generate --help` is authoritative. |
| `kmd-constraint-dump` meta.json | Draft lists `constraints_sha256`/`observed_sha256`/`mask_sha256` | Actual: `constraints: {path, sha256}`, `constraints_count`, `masked_cells`, `mask_true`, `observed_sha256`, `mask_sha256`, `fk_dump`, `batch`, `stats.{global_root,body}` with `recipe`/`source`, `tool`. `local_root` statistics are intentionally NOT echoed here: the conditioning module never reads them (they belong to the denoiser's global-root conversion). Superset of the draft otherwise; parity harness consumes the actual keys. |
| Multi-sample features | Draft suggested "one file per sample" | Implemented exactly: `features.f32`+`meta.json` for one sample, `features_XX.f32`+`meta_XX.json` for several. |
| `features.f32` meta | Draft schema | Implemented `format: kimodo-motion-features-v1`, `frames`, `motion_dim`, `joints`, `skeleton`, `fps`, `is_normalized: false`, `prompt`, `seed`, `diffusion_steps`, `cfg{type,text_weight,constraint_weight}`, `first_heading_angle`, `num_samples`, `frames_per_sample` (multi), `stats`, `constraints{path,sha256}`. |
| Normalization statistics source | §9.6 says GGUF `stats.*` | Implemented; `kmd-generate --stats-out` writes exactly the JSON shape `kmd-constraint-dump --stats` accepts (`global_root`/`local_root`/`body`), so checkpoint-exact fixtures need no manual conversion. |
| Multiprompt with constraints | §9.4 recommended option (a) (C++ full loop) | **Implemented (T8b)**: full upstream `_multiprompt` loop incl. per-segment `crop_move`, transition conditions, translate/mask-clear/blend (nb==1 fixed), repeatable prompt flags, per-segment `--num-frames`, `--num-transition-frames`, multi-prompt meta, and `generate_*_features_sequence` C++ API. Option-(b) `--observed/--mask` plumbing retained for Python-orchestrated segments; per-segment postprocess is Python-only. Verified end-to-end with real SOMA weights (`kimodo-integration-multiprompt-e2e`, T11 text and embedding runs). |
| Negative frame indices | §9.5: C++ should reject | Implemented and covered by the parity error-path tests (documented divergence from upstream's silent Python wrap). |
| 3-component `smooth_root_2d` | §6.5 says reproduce + may warn | Implemented exactly (columns [0,1] kept, never "fixed"); `kmd-constraint-dump` prints a stderr warning when the 3-component form is used, and a dedicated parity case pins the quirk. |
| Duplicate target indices | §7.3 last occurrence wins | Implemented exactly (sort + stable dedupe keeping the last source row, emit ascending); dedicated duplicate-frames parity case. |
| FMA contraction in the constraint module | §4.6/audit P1-2: aarch64 GCC default `-ffp-contract=fast` diverges by ulps from torch | Implemented: `src/constraint/CMakeLists.txt` compiles `kimodo_constraint`, `kmd-constraint-dump` and every constraint test target with `-ffp-contract=off` (MSVC `/fp:precise`); `kimodo-constraint-math-test` adds bit-exact separately-rounded checks for `axis_angle_to_matrix`, `mat3_mul`, `mat3_vec3_mul` and `dot` (fail under contraction on aarch64). |
| Non-finite numeric payloads | audit P1-4: legal JSON `1e39` overflows f32 to inf and FK/conditioning writes NaN with mask=1 | Implemented: `finite_check.hpp` validates all raw JSON fields (`local_joints_rot`, `root_positions`, `smooth_root_2d` including the dropped 3rd column, `global_root_heading`), programmatic `constraint_set` fields in `resolve_constraint`/`crop_move`, axis-angle conversion/FK outputs, conditioning resolved payloads, local-position subtraction and normalization. Structured errors include constraint index (when available), field, frame, joint/component; `constraints_json_test`/`conditioning_test` cover 1e39, NaN/Inf literals, corrupted public API fields and legitimate near-FLT_MAX values. |
| Overlapping conflicting constraint targets | audit P1-3 follow-up: warning only left the two paths with different winners; C++ list-order last-wins vs Python priority+digest | Fully unified behind an explicit policy: `constraint_conflict_policy::upstream_last_wins` (default, bit-exact upstream last-JSON-entry) and `deterministic_priority` (same rank + name + joint_names + canonical v2 payload SHA-256 order as Python, order-independent, mask unchanged, rotation cells aligned to Python scope winner). Shared canonical payload digest implemented in C++ and vendored Python (`constraints.py`/`postprocess.py`, `crop_move` preserves it). Policy/warnings propagated through C++ conditioning/model feature API, C API (prefix-compatible options + warning getters), `kmd-constraint-dump`, `kmd-generate`, batch/multi-prompt/crop_move. Tests: `constraint_conflict_test`, `constraint_dump_test`, `cli_options_test`, `cli_constraint_test`, `constraint_features_test`, `capi_features_test`, Python `test_12_conflict_policy.py`, parity `verify_pipeline.py` conflict section and `verify_cpp_pipeline.py` real-model condition-out check. |

## F.3 Verification snapshot (for this appendix)

Latest committed audit-fix tree verification (2026-12-20; see
`docs/ACCEPTANCE.md` §14 for commands, host and full context):

- `ctest -R 'constraint|integration'` on the full real-weight Release build:
  **45/45 tests pass** (7 constraint-module tests, 38 integration tests
  including new cfg-dedup, text-embedding-sparse, backend-environment,
  masked-cache, CLI-hardening and all-7-type/overlap/finiteness regressions).
  Constraint-only (no GGML) build: **22 passed, 1 skipped of 23** (skip:
  `kimodo-capi-test` with no model); default-config build:
  **50 passed, 0 failed, 18 skipped of 68** (the 18 are designed SKIP-77
  artifact tests).
- `tests/parity/run_parity.sh`: 30/30 deterministic conditioning cases agree
  with the vendored upstream stack and the independent numpy oracle (raw ≤
  4.77e-07, normalized ≤ 7.75e-07, FK ≤ 4.77e-07, CLI-vs-oracle ≤ 5.96e-07,
  mask mismatches 0); 120 `crop_move` segments + 4 rejections; 21 T5 fixtures
  recomputed at 0.0 vs committed; 30 CLI error/edge paths; pipeline 83/83;
  phase-2 static 31/31; real-GGUF phase-2 85/85 across SOMA/SMPLX/G1. Overall
  **86/86 top-level checks PASS, 0 failed, 0 skipped, 1410 assertions**;
  `check_report.py` PASS with the v2 source-tree fingerprint on the
  committed audit-fix tree. Latest report: `tests/parity/REPORT.md`.
- A documented `kmd-constraint-dump --skeleton somaskel30 --constraints
  assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json
  --frames 95 --normalize --fk-dump --out DIR` run reproduces the T9 reference
  (`mask_true=106`, `observed_sha256=27de7532…`).
- Real-model host evidence (all three released F32 checkpoints): a C++
  `--constraints --condition-out` run produced observed/mask buffers
  **bit-identical** (`cmp`) to `kmd-constraint-dump` for the same model
  statistics — SOMA demo `04_ee_constraint` 151 frames, SMPLX root2d 60 frames,
  G1 demo `04_ee_constraint` 130 frames; parity section 6 additionally runs
  full features → inverse → post-process → exports for all three models.
  Overlap warnings and finiteness rejection (`1e39`, `1e400`, NaN/Inf,
  programmatic non-finite fields) are covered by
  `kimodo-constraint-json-test` and `kimodo-constraint-conditioning-test`.

## F.4 Residual risks

- Real-weight **text-conditioned** end-to-end (8B text bundle + SOMA/G1 +
  constraints + post-processing) is the T11 acceptance step; the embedding
  path and every post-sampling stage are verified independently.
- Text-encoder (LLM2Vec 8B) reference parity cannot be generated on the
  CPU-only 11 GB development host (needs ≥16 GB RAM / GPU CI).
- Multi-prompt with user constraints remains a documented PARTIAL gap.
- Upstream behaviours not verified: `python -O` (asserts disabled) execution
  and the upstream remote text-encoder API (intentionally not ported).

