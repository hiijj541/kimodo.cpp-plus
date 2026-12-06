# Vendored assets

This directory contains data assets copied **verbatim** from NVIDIA's upstream
[Kimodo](https://github.com/nv-tlabs/kimodo) repository (the `kimodo/assets/`
tree as mirrored for this project). They are the reference inputs for the
constraint-conditioning port and its parity tests, so they must not be edited,
reformatted or regenerated in place.

## Provenance and licence

- Upstream project: [nv-tlabs/kimodo](https://github.com/nv-tlabs/kimodo)
  (NVIDIA), licensed **Apache-2.0** — see the top-level [`LICENSE`](../LICENSE)
  and [`NOTICE`](../NOTICE) of this repository.
- These are data files shipped inside that Apache-2.0 repository; they are
  redistributed here unmodified.
- Third-party attribution notices that upstream attaches to this codebase are
  retained in this repository's `ATTRIBUTIONS.md` (LLM2Vec, MIT licence;
  Unitree `mujoco`, BSD-3-Clause, for the G1 MuJoCo XML lineage) and in
  `skeletons/g1skel34/ATTRIBUTIONS.md` next to the vendored model file.
  **Do not delete or alter licence/attribution notices** when these files, or
  data derived from them, are redistributed.
- Model checkpoints and training data are licensed separately by NVIDIA
  ([NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/);
  the SMPL-X checkpoint uses the NVIDIA R&D Model License). No model weights
  are redistributed in this repository.
- File formats: `.p` files are PyTorch-pickled tensors (`torch.load`),
  `.npy`/`.npz` are NumPy arrays, `.bvh` is a plain-text BVH template and
  `.xml` is a MuJoCo model.

## Layout and file list summary

Total: **56 vendored data files, 4,430,245 bytes (~4.2 MiB)** —
14 skeleton files (599,360 B) + 42 demo files (3,830,885 B).

```text
assets/
├── README.md                          this file
├── skeletons/                         per-skeleton static data
│   ├── smplx22/         3 files,    2,327 B
│   │   ├── joints.p                    neutral joints (torch pickle)
│   │   ├── beta.npy                    SMPL-X shape betas (export/viz)
│   │   └── mean_hands.npy              mean hand pose (export/viz)
│   ├── somaskel30/      2 files,    3,756 B
│   │   ├── joints.p                    neutral joints, 30-joint control skeleton
│   │   └── soma_base_fit_mhr_params.npz  SOMA base-fit MHR parameters (viz only)
│   ├── somaskel77/      6 files,  556,576 B
│   │   ├── joints.p                    neutral joints, 77-joint presentation skeleton
│   │   ├── bvh_joints.p                BVH-aligned neutral joints
│   │   ├── relaxed_hands_rest_pose.npy relaxed-hand rest pose used by 30 -> 77 expansion
│   │   ├── skin_standard.npz           standard skinning data (viz only)
│   │   ├── somaskel77_standard_tpose.bvh  T-pose BVH template
│   │   └── standard_t_pose_global_offsets_rots.p  T-pose global offsets/rotations (skeleton factory)
│   └── g1skel34/        3 files,   36,701 B
│       ├── joints.p                    neutral joints, Unitree G1 34-joint skeleton
│       ├── rest_pose_local_rot.p       baked local rest rotations (skeleton factory)
│       └── xml/g1.xml                  Unitree G1 MuJoCo model (XML export lineage)
└── demo/examples/                      upstream demo cases (constraints + outputs)
    ├── kimodo-g1-rp/    8 cases, 2,003,655 B
    │   ├── 01_single_text_prompt/        meta.json, motion.npz
    │   ├── 02_multi_text_ee_constraint/  constraints.json, meta.json, motion.npz
    │   ├── 03_full_body_keyframes/       constraints.json, meta.json, motion.npz
    │   ├── 04_ee_constraint/             constraints.json, meta.json, motion.npz
    │   ├── 05_root_path/                 constraints.json, meta.json, motion.npz
    │   ├── 06_root_waypoints/            constraints.json, meta.json, motion.npz
    │   ├── 07_text_terrain/              meta.json, motion.npz
    │   └── 08_text_object/               meta.json, motion.npz
    └── kimodo-soma-rp/  8 cases, 1,827,230 B
        ├── 01_single_text_prompt/        meta.json, motion.npz
        ├── 02_multi_text_prompt/         meta.json, motion.npz
        ├── 03_full_body_keyframes/       constraints.json, meta.json, motion.npz
        ├── 04_ee_constraint/             constraints.json, meta.json, motion.npz
        ├── 05_root_path/                 constraints.json, meta.json, motion.npz
        ├── 06_root_waypoints/            constraints.json, meta.json, motion.npz
        ├── 07_mixed_constraints/         constraints.json, meta.json, motion.npz
        └── 08_stylized_text/             meta.json, motion.npz
```

Constraint types exercised by the 10 `constraints.json` files: `root2d`
(5 constraints), `fullbody` (3) and the named end-effector variants
`left-hand`/`right-hand`/`left-foot`/`right-foot` (10 constraints across
3 files). The generic `end-effector` type with an explicit `joint_names` list
is not present in the demo set and must be covered by synthetic parity
fixtures.

## Consumed by

- `assets/skeletons/` — the vendored Python skeleton factory
  (`python/kimodo/skeleton/`, task T6) loads these by default; the C++ side
  derives `src/constraint/skeleton_data.*` from `joints.p` via
  `tools/gen_skeleton_data.py` (task T4). The 77-joint data is also needed for
  the 30 <-> 77 constraint conversion.
- `assets/demo/examples/` — `constraints.json` are golden inputs for constraint
  parsing / conditioning parity tests (tasks T5, T9); `meta.json` records the
  generating prompt, duration, seed, diffusion steps and CFG weights;
  `motion.npz` are upstream demo outputs and are useful for end-to-end sanity
  checks only — they are **not** bit-exact parity ground truth.

## Snapshot repairs (2026-12-05, task board T4)

The initial upstream snapshot shipped four **placeholder** files instead of the
real assets: each was a short text file containing GitHub's download error
message (`Package size exceeded the configured limit of 50 MB. ...`), a
download-tool artifact rather than upstream data. All four were replaced with
the real bytes fetched from the project's jsDelivr mirror
(`https://cdn.jsdelivr.net/gh/nv-tlabs/kimodo@main/kimodo/assets/...`) and
independently cross-checked against a second source (raw.githubusercontent.com,
identical SHA-256). Every replacement was validated with the loader each file
is consumed by. No other vendored asset is affected: all 56 data files were
scanned (`.p` via `torch.load`, `.npy`/`.npz` via `numpy.load`, `.bvh`/`.xml`
by text/XML parse) and the scan now reports zero corrupt files.

| file | placeholder size | repaired size | SHA-256 of repaired file | verification |
|---|---|---|---|---|
| `skeletons/smplx22/joints.p` | 151 B | 1,431 B | `cb4a2fdb4f1a5b49314b3e13eb33bf35700f4a2aef09c7a1976123f9154976e9` | `torch.load` -> f32 [22,3]; parent-local offsets equal `src/skeleton.hpp` smplx22_offsets to 1.5e-8 |
| `skeletons/somaskel77/standard_t_pose_global_offsets_rots.p` | 183 B | 4,653 B | `464a8a95159d5e26ad24a702107aec86698935deeb034e02c9fe51e55472d75b` | `torch.load` -> f32 [77,3,3] |
| `demo/examples/kimodo-g1-rp/05_root_path/motion.npz` | 175 B | 296,914 B | `f0eaf2efd5d4120048ef56045c961af932ceb4f72f50034827182f310162164b` | `numpy.load` -> posed_joints [181,34,3], global_rot_mats [181,34,3,3], foot_contacts [181,4] |
| `demo/examples/kimodo-soma-rp/02_multi_text_prompt/motion.npz` | 185 B | 328,586 B | `7c7731d7e84fb0944fb23a71bff2086e766f2f7884bd26e1b1ce36710ff84537` | `numpy.load` -> posed_joints [227,30,3], global_rot_mats [227,30,3,3], foot_contacts [227,4] |

This supersedes the byte totals stated above: the corrected vendored data set is
**56 files, 5,061,135 B** (631,584 B of real data replaced 694 B of
placeholders). The repairs restore the upstream data verbatim; they are not
local modifications. Tool-side copies of the two skeleton fallbacks remain in
`tools/asset_fallbacks/` so generators can also run against an unrepaired
snapshot.
