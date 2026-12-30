# User guide (kimodo.cpp-plus)

This guide covers the user-facing plus features: the constraints JSON input,
the `kmd-constraint-dump` inspection tool, the raw-feature file contract, the
C++/C APIs, and the Python pipeline that turns sampler features into exportable
motion. It assumes the project is already built (see
[docs/BUILD.md](BUILD.md)).

Contents:

1. [Pipeline overview](#1-pipeline-overview)
2. [Constraints JSON schema](#2-constraintsjson-schema)
3. [Skeleton keys and joint counts](#3-skeleton-keys-and-joint-counts)
4. [kmd-constraint-dump](#4-kmd-constraint-dump)
5. [Raw feature file format](#5-raw-feature-file-format)
6. [C++ API example](#6-c-api-example)
7. [C API example](#7-c-api-example)
8. [Python pipeline and CLI](#8-python-pipeline-and-cli)
9. [Generation via the C++ CLI](#9-generation-via-the-c-cli)
10. [Motion conversion](#10-motion-conversion)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Pipeline overview

```text
prompt / embedding ──► C++ sampler ──► unnormalized features [T, 9+12J]
   + constraints.json     (GGML)          features.f32 + meta.json
                                                   │
                                                   ▼
                        vendored upstream Python stack (repo/python)
                        KimodoMotionRep.inverse → motion dict
                        post_process_motion (optional, MotionCorrection ext.)
                        output_to_SOMASkeleton77 (SOMA only)
                        exports: Kimodo NPZ / AMASS NPZ / SOMA BVH / G1 CSV
```

The C++ side never re-implements the inverse, post-processing or exporters: it
emits **unnormalized** motion-representation features plus a `meta.json`, and
the Python side consumes exactly that. This is also the interface you can use
to plug your own sampler or to inspect the model output.

The constraint path inside C++ is:

```text
constraints.json
  → parse + from_dict resolution (FK, headings, end-effector expansion)
  → SOMA 30↔77 conversion if the JSON joint count differs from the session skeleton
  → create_conditions(): observed_motion [T,D], motion_mask [T,D] (normalized)
  → two-stage denoiser (CFG: nocfg / regular / separated), DDIM sampling
```

`D = 9 + 12J`; feature blocks are `smooth_root_pos(3) | global_root_heading(2) |
local_joints_positions(3J) | global_rot_data(6J) | velocities(3J) |
foot_contacts(4)`.

## 2. constraints.json schema

The file is a **JSON array of constraint objects**. Object order matters for the
C++ conditioning path when two constraints address the same frame/joint: the
later write wins (upstream `torch.unique` + scatter semantics; see
[docs/CONSTRAINT_INPUT_SPEC.md](CONSTRAINT_INPUT_SPEC.md) §7.3). The Python
post-processing target merge (used when `post_process_motion` runs) is
**order-independent** instead: each end-effector constraint writes only its own
limb ancestor chain, `root2d` writes root x/z, and deterministic precedence is
`fullbody` > `root2d` > end-effector (see CONSTRAINT_INPUT_SPEC §9.4 and
[docs/PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md) §3.10). An empty array is
valid and means "no constraints".

### 2.1 Fields

| field | JSON shape | required | used by |
|---|---|---|---|
| `type` | string | always | dispatch (one of the 7 types below) |
| `frame_indices` | `[K]` integers | always | all types; `0 <= frame < T` |
| `local_joints_rot` | `[K][J][3]` floats (axis-angle, radians) | `fullbody` and all EE types | forward kinematics |
| `root_positions` | `[K][3]` floats (world-space root translation, y-up metres) | `fullbody` and all EE types | forward kinematics |
| `smooth_root_2d` | `[K][2]` floats (`[x, z]` trajectory) | `root2d`; optional for `fullbody`/EE | root x/z conditioning; local-position reference for fullbody/EE |
| `joint_names` | `[str]` subset of `["LeftFoot","RightFoot","LeftHand","RightHand","Hips"]` | **only** base `end-effector` | end-effector expansion |
| `global_root_heading` | `[K][2]` floats `[cos, sin]` | optional, `root2d` only | fixes the heading (otherwise derived from FK hips) |

Notes:

- `local_joints_rot` is the **local** rotation of each joint as an axis-angle
  vector. Fullbody/EE positions/rotations written into the conditioning tensors
  are **derived by FK** from these local rotations plus `root_positions`; the
  JSON does not directly provide global joint positions.
- `J` is the JSON joint count (22, 30, 34, or 77). When it differs from the
  session skeleton, only SOMA 30↔77 conversion is supported; any other mismatch
  is an error.
- `smooth_root_2d` with **3** components is accepted for upstream parity but is
  deliberately sliced with columns `[0, 1]` (i.e. `(x, y)`) exactly like the
  upstream code; pass 2 components `(x, z)` unless you are reproducing the
  upstream quirk on purpose.
- Negative frame indices are **rejected** by the C++ parser (a documented,
  intentional divergence: upstream Python silently wraps them with negative
  indexing). Out-of-range frame indices are rejected too.
- Constraining global positions without the smooth root for those frames raises
  the upstream error `For constraining global positions, the smooth root should
  also be constrained.` All JSON constraint types write the smooth root
  together with the positions, so this is normally not reachable from JSON.

### 2.2 The seven types

Complete, working examples are the upstream demo cases under
[`assets/demo/examples/`](../assets/demo/examples) (10 `constraints.json`
files; `04_ee_constraint`, `03_full_body_keyframes`, `05_root_path`,
`06_root_waypoints`, `07_mixed_constraints`). The snippets below are abridged
(`...` stands for omitted array elements); see the demo files for full inputs.

`root2d` — constrain the root trajectory on the ground plane (optionally the
heading). This is the only type with no joint rotations:

```json
[
  {
    "type": "root2d",
    "frame_indices": [0, 30, 60],
    "smooth_root_2d": [[0.0, 0.0], [0.4, 0.1], [0.9, 0.2]],
    "global_root_heading": [[1.0, 0.0], [0.98, 0.2], [0.94, 0.34]]
  }
]
```

`fullbody` — a full-body keyframe: FK is evaluated from the local axis-angle
poses and root positions; all joint positions, the root xz/y and the heading are
conditioned. `smooth_root_2d` is optional (defaults to the FK root x/z):

```json
[
  {
    "type": "fullbody",
    "frame_indices": [0, 45],
    "local_joints_rot": [[[0.0, 0.0, 0.0], ["... 30 joints ..."]],
                          [[0.1, -0.2, 0.0], ["... 30 joints ..."]]],
    "root_positions": [[0.0, 0.95, 0.0], [0.1, 0.95, -0.2]]
  }
]
```

`left-hand`, `right-hand`, `left-foot`, `right-foot` — end-effector shorthands.
Same fields as `fullbody`; the affected end-effector chain is implied by the
type. Positions of the whole chain and the orientation of the chain-head joint
are constrained:

```json
[
  {
    "type": "left-hand",
    "frame_indices": [40],
    "local_joints_rot": [[[0.0, 0.0, 0.0], ["... J joints ..."]]],
    "root_positions": [[0.0, 0.95, 0.0]]
  }
]
```

`end-effector` (base type) — arbitrary subset of the five EE groups, **requires**
`joint_names`:

```json
[
  {
    "type": "end-effector",
    "frame_indices": [10, 20],
    "joint_names": ["LeftHand", "RightFoot"],
    "local_joints_rot": [[[0.0, 0.0, 0.0], ["... J joints ..."]],
                          [[0.0, 0.0, 0.0], ["... J joints ..."]]],
    "root_positions": [[0.0, 0.95, 0.0], [0.05, 0.95, -0.1]]
  }
]
```

The shorthand types ignore a JSON `joint_names` field (upstream behaviour; only
the base type writes it). Joint names are matched exactly (PascalCase); an
unknown name is an error listing the allowed names.

### 2.3 What gets conditioned

| JSON type | conditioned feature cells |
|---|---|
| `root2d` | `smooth_root_pos` x/z; `global_root_heading` only if `global_root_heading` was provided |
| `fullbody` | `smooth_root_pos` (x/z from JSON or FK; y root), `global_root_heading`, `local_joints_positions` **all joints** |
| all EE types | `smooth_root_pos`, `global_root_heading`, `local_joints_positions` (whole EE chains + Hips root), `global_rot_data` (chain-head joints + Hips, continuous-6D) |

`velocities` and `foot_contacts` feature blocks are never constrained by the
JSON types (upstream has no API for them; foot contacts are handled by
post-processing instead).

## 3. Skeleton keys and joint counts

| key (C++ / GGUF) | aliases | J | D = 9+12J | root joint | used by models |
|---|---|---:|---:|---|---|
| `smplx22` | — | 22 | 273 | `pelvis` | Kimodo-SMPLX-RP-v1 |
| `somaskel30` | `soma30` | 30 | 369 | `Hips` | Kimodo-SOMA-RP/SEED v1.1 (model predicts 30 joints) |
| `somaskel77` | `soma77` | 77 | 933 | `Hips` | output/presentation skeleton; constraint JSON may address it |
| `g1skel34` | `g1` | 34 | 417 | `pelvis_skel` | Kimodo-G1-RP/SEED v1 |

C++ APIs accept the canonical keys and the `soma30`/`soma77`/`g1` aliases
(`kimodo::detail::find_skeleton_data`). The Python bridge accepts these plus the
upstream model names (`kimodo-soma-rp`, `kimodo-g1-rp`, `kimodo-smplx-rp`, …)
and infers the skeleton from the model family. SOMA model output is 30 joints in
C++/features and is expanded to 77 joints by the Python pipeline before export.

## 4. kmd-constraint-dump

`kmd-constraint-dump` is the weight-free parity/inspection CLI for the
conditioning path. It builds `observed_motion` / `motion_mask` exactly like the
sampler (via the same C++ module) and writes raw little-endian buffers.

```sh
build-constraint/src/constraint/kmd-constraint-dump --help
```

```text
Usage: kmd-constraint-dump --skeleton KEY --constraints FILE --frames N --out DIR [options]

Required:
  --skeleton KEY        smplx22 | somaskel30 | somaskel77 | g1skel34 (aliases: soma30, soma77, g1)
  --constraints FILE    constraints JSON (upstream schema, array of objects)
  --frames N            number of frames T of the condition tensor
  --out DIR             output directory (created if missing)

Options:
  --stats FILE          stats.json: {global_root:{mean[5],std[5]}, body:{mean[D-5],std[D-5]}}
  --stats-recipe NAME   canonical (default when --stats is absent)
  --to-normalize 0|1    normalize observed with the stats (default 0 = raw features)
  --normalize           same as --to-normalize 1
  --fk-dump             also write per-constraint from_dict FK intermediates to DIR/fk/
  --constraint-conflict-policy upstream|priority
                        overlapping constraint target policy (default upstream = upstream
                        last-JSON-entry wins; priority = Python post-processing order
                        end-effector < root2d < fullbody + name/joint_names/payload
                        SHA-256 digest, independent of JSON list order; env
                        KIMODO_CONSTRAINT_CONFLICT_POLICY overrides the default)
  --batch FILE          shared-constraint batch lengths (one integer per line)
  -h, --help            print this help
```

Example (no weights; synthetic canonical statistics):

```sh
build-constraint/src/constraint/kmd-constraint-dump \
  --skeleton somaskel30 \
  --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
  --frames 95 --normalize --fk-dump --out out/dump
```

Example with real checkpoint statistics (write them once from the model with
`kmd-generate --stats-out`, see §9):

```sh
build-constraint/src/constraint/kmd-constraint-dump \
  --skeleton smplx22 --constraints my-constraints.json --frames 150 \
  --stats out/stats.json --normalize --out out/dump
```

Outputs:

| path | content |
|---|---|
| `observed.f32` | `[T * D]` row-major little-endian f32; raw feature space by default, normalized with `--normalize` |
| `mask.f32` | `[T * D]` f32 `0.0`/`1.0`; bit-identical to upstream |
| `meta.json` | `format` (`kimodo-constraint-condition-v1`), skeleton/joints/motion_dim/frames/batch, `normalized`, `mask_true`, stats, input/observed/mask sha256, `conflict_policy`, `conflict_warnings` (structured list), and in `priority` mode `constraint_order` (index, rank, name, joint_names, payload digest) |
| `fk/<i>/...` | with `--fk-dump`: `frame_indices.i32`, `global_joints_rots.f32` `[K*J*9]`, `global_joints_positions.f32` `[K*J*3]`, `smooth_root_2d.f32` `[K*2]`, `root_y_pos.f32` `[K]`, `global_root_heading.f32` `[K*2]`, `heading.f32` `[K]` |

The canonical default statistics recipe (used when `--stats` is omitted) is
`mean[d] = 0.02*((d%7)-3)`, `std[d] = 0.5 + 0.01*(d%11)`. It exists so that
conditioning fixtures are reproducible without model weights; use `--stats`
with the real `stats.global_root` + `stats.body` tensors for
checkpoint-exact numbers.

The same conditioning code is exercised by the C++ unit tests and by
`tests/parity/gen_reference.py` / `tests/parity/compare.py`.

## 5. Raw feature file format

The C++ sampler (CLI `--features-out`, C API `kimodo_motion_features`, C++
`kimodo::motion_features`) emits **unnormalized** motion-representation
features:

### 5.1 `features.f32`

- Row-major `[T, D]`, little-endian `float32`, exactly `T * D * 4` bytes.
- `D = 9 + 12J` (see §3); `T` = frames of this sample.
- Values are in the **raw feature space** (`meta.json` has
  `"is_normalized": false`); the Python `KimodoMotionRep.inverse` consumes them
  with `is_normalized=False`.
- For `--num-samples N > 1` (or `--num-frames a,b,...`), the CLI writes one
  pair per sample: `features_00.f32` + `meta_00.json`, `features_01.f32` +
  `meta_01.json`, … For a single sample the names are `features.f32` +
  `meta.json`.

### 5.2 `meta.json`

```json
{
  "format": "kimodo-motion-features-v1",
  "frames": 150,
  "motion_dim": 369,
  "joints": 30,
  "skeleton": "somaskel30",
  "fps": 30.0,
  "is_normalized": false,
  "prompt": "A person walks forward.",
  "seed": 42,
  "diffusion_steps": 100,
  "cfg": {"type": "separated", "text_weight": 2.0, "constraint_weight": 2.0},
  "first_heading_angle": 0.0,
  "num_samples": 1,
  "stats": {
    "global_root": {"mean": [5 values], "std": [5 values]},
    "local_root":  {"mean": [4 values], "std": [4 values]},
    "body":        {"mean": [D-5 values], "std": [D-5 values]}
  },
  "constraints": {"path": "constraints.json", "sha256": "..."}
}
```

- `skeleton` is the session skeleton key (aliases accepted); `joints` alone is
  enough for the Python loader.
- `frames_per_sample` is added when `num_samples > 1`; `constraints` is present
  only when a constraints file or externally built condition was used.
- Multi-prompt (segment) runs additionally carry `"multi_prompt": true`,
  `"prompts": ["segment 1", "segment 2", ...]` (empty array for the embedding
  path), `"segment_frames": [N1, N2, ...]` and `"num_transition_frames": N`,
  with `frames` = `sum(segment_frames)`. Single-prompt `meta.json` is unchanged
  (the keys are omitted entirely), so single-prompt readers stay byte-compatible.
- `stats` is informational for the unnormalized path (it lets a consumer
  re-normalize/re-encode); it is included by the CLI.
- The Python bridge reconstructs a missing `meta.json` from the model skeleton
  and file size with a `UserWarning` as a safety net — always prefer a run that
  writes the meta file.

The Python loader is `kimodo_plus.backend.load_features_dir(dir)`, and the
pipeline entry point is `kimodo_plus.motion.process_samples(...)` (see
[python/README_BRIDGE.md](../python/README_BRIDGE.md)).

## 6. C++ API example

Public header: [include/kimodo/kimodo.hpp](../include/kimodo/kimodo.hpp).
A constraint-conditioned run with raw-feature output:

```cpp
#include <kimodo/kimodo.hpp>

#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

int main() {
    auto loaded = kimodo::model::load("models/kimodo-soma-rp-v1.1-f32.gguf",
                                      "models/Llama-3-Kimodo-Q8_0.gguf");
    if (!loaded) {
        std::cerr << "load failed: " << loaded.error() << "\n";
        return 1;
    }
    kimodo::model &model = **loaded;

    std::ifstream input("assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json");
    const std::string constraints{std::istreambuf_iterator<char>(input), {}};

    auto features = model.generate_text_with_constraints(
        "A person picks up an object in front of them.", /*frames=*/150,
        /*steps=*/100, /*seed=*/42,
        /*text_cfg=*/2.0f, /*constraint_cfg=*/2.0f,
        kimodo::cfg_type::separated, constraints, /*first_heading_angle=*/0.0f);
    if (!features) {
        std::cerr << "generation failed: " << features.error() << "\n";
        return 1;
    }
    std::cout << features->num_samples << " sample(s), " << features->frames[0]
              << " frames, motion_dim " << features->motion_dim
              << ", skeleton " << features->skeleton << "\n";
    // features->data: [num_samples, max_frames, motion_dim] row-major, UNNORMALIZED.

    // Optional: decode sample 0 into the legacy local-quaternion/root output.
    if (auto decoded = model.decode_features(*features, 0)) {
        std::cout << "decoded " << decoded->frames << " frames x "
                  << decoded->joints << " joints\n";
    }
    return 0;
}
```

Other useful entry points:

- `model.build_constraint_condition(json, frames, num_samples)` →
  `std::expected<kimodo::motion_condition, ...>` (normalized observed/mask that
  you can inspect or pass to the batched feature API).
- `model.generate_embedding_features(embeddings, feature_options, condition)`
  and `model.generate_text_features(prompts, feature_options, condition)` for
  full control over `cfg_type`, per-sample frames, deterministic noise,
  `first_heading_angle`, and externally built conditions.
- `model.generate_embedding_features_sequence(embeddings, segment_frames,
  transition_frames, feature_options, constraints_json)` and
  `model.generate_text_features_sequence(segments, transition_frames,
  feature_options, constraints_json)` for upstream `_multiprompt` semantics
  (one embedding/prompt per segment, per-segment `crop_move` of a full-sequence
  constraint document, stitched `[num_samples, sum(segment_frames), D]` raw
  features). `feature_options.initial_noise`, per-sample frame lists and
  per-sample headings are rejected/ignored for sequences.
- `kimodo::motion_features_sample(features, i)` and
  `kimodo::motion_features_meta_json(sample, meta)` for writing the
  `features_XX.f32` / `meta_XX.json` contract yourself.

## 7. C API example

Public header: [include/kimodo/kimodo_capi.h](../include/kimodo/kimodo_capi.h).
The existing ABI v1 functions are unchanged; the plus additions are purely
additive. All structs with a `size` field must have it set by the caller.

```c
#include <kimodo/kimodo_capi.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    char err[512] = {0};
    kimodo_model *model = kimodo_model_load("models/kimodo-soma-rp-v1.1-f32.gguf",
                                            "models/Llama-3-Kimodo-Q8_0.gguf",
                                            NULL, NULL, err, sizeof err);
    if (!model) { fprintf(stderr, "load: %s\n", err); return 1; }

    const char *constraints =
        "[{\"type\": \"root2d\", \"frame_indices\": [0, 30],"
        "  \"smooth_root_2d\": [[0.0, 0.0], [0.4, 0.1]]}]";

    kimodo_feature_options options;
    memset(&options, 0, sizeof options);
    options.size = sizeof options;
    options.seed = 42;
    options.frames = 150;
    options.diffusion_steps = 100;
    options.num_samples = 1;
    options.cfg_type = KIMODO_CFG_SEPARATED;
    options.text_cfg_weight = 2.0f;
    options.constraint_cfg_weight = 2.0f;
    options.constraints_json = constraints;

    kimodo_motion_features *features =
        kimodo_generate_text_features(model, "A person walks forward.", &options,
                                      err, sizeof err);
    if (!features) { fprintf(stderr, "generate: %s\n", err); goto done; }

    printf("%d sample(s), %d frames, %d joints, dim %d\n",
           kimodo_motion_features_num_samples(features),
           kimodo_motion_features_frames(features),
           kimodo_model_joints(model),
           kimodo_motion_features_motion_dim(features));
    const float *data = kimodo_motion_features_data(features);  /* [B,T,D] raw */
    (void)data;

    /* Optional: decode sample 0 into the legacy motion object. */
    kimodo_motion *motion = kimodo_motion_from_features(model, features, 0, err, sizeof err);
    if (motion) {
        const float *rot = kimodo_motion_local_rotations_xyzw(motion);
        const float *root = kimodo_motion_root_positions(motion);
        (void)rot; (void)root;
        kimodo_motion_free(motion);
    }
    kimodo_motion_features_free(features);

done:
    kimodo_model_free(model);
    return 0;
}
```

Notes:

- `kimodo_generate_constraints(model, embedding, options, ...)` is the
  embedding-input variant and requires `options.constraints_json`.
- `kimodo_model_load`'s third argument is the optional LLM2Vec adapter GGUF
  (`NULL` for the monolithic text bundle).
- `kimodo_model_skeleton(model)`, `kimodo_model_joints(model)`,
  `kimodo_model_motion_dim(model)`, `kimodo_cfg_type_parse(name)` and
  `kimodo_cfg_type_name(type)` are the new metadata helpers.
- `kimodo_runtime_options` currently accepts only its default values
  (`threads == 0`, `device == KIMODO_DEVICE_AUTO`, `backend_dir == NULL`).
  Non-default values are reported as structured `not implemented` errors rather
  than silently ignored; configure the runtime through the `KIMODO_THREADS` and
  `KIMODO_BACKEND` environment variables or the build configuration instead.
- `kimodo_model_load` takes a merged native text bundle as `text_gguf`; the
  separate `text_adapter_gguf` argument is reserved in ABI v1 and must be NULL or
  empty (a non-empty value returns an explicit unsupported error).
- Struct `size` fields accept `size >= sizeof(struct)` (prefix-compatible
  extension); anything smaller is rejected as an invalid options struct.
- `kimodo_model_last_error` returns a thread-local borrowed copy valid until the
  next call on the same thread; handles returned by the C API are owning and must
  be released with their matching `*_free` function.

## 8. Python pipeline and CLI

Install (see [docs/BUILD.md](BUILD.md) §5):

```sh
pip install -e python/
pip install -e python/MotionCorrection   # optional post-processing
pip install bvhio                        # optional BVH
```

### 8.1 Library API

```python
from kimodo_plus import backend, motion

samples = backend.load_features_dir("out/pickup/features")   # C++ features.f32 + meta.json
outputs = motion.process_samples(
    samples,
    session_skeleton="soma30",                # or None -> inferred from meta.json
    constraints_path="constraints.json",      # optional; used by post-processing
    postprocess=True,                         # needs motion_correction extension
    root_margin=0.04,
)
result = motion.save_outputs(
    outputs, "out/pickup/replay",
    model_name="kimodo-soma-rp", bvh=True, save_example_dir=True,
)
print(result.kimodo_npz, result.bvh, result.example_dirs)
```

The pipeline is: `KimodoMotionRep.inverse(is_normalized=False)` →
`post_process_motion` (optional) → `output_to_SOMASkeleton77` (SOMA only) →
export writers. All numeric work is vendored upstream code (with the documented
multi-constraint post-processing merge fix in
[docs/PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md) §3.10); `kimodo_plus` only
orchestrates and selects formats. See
[python/README_BRIDGE.md](../python/README_BRIDGE.md) for the module map.

### 8.2 Generate CLI

```sh
python -m kimodo_plus.generate --help          # or: kimodo-plus-generate --help
```

Text generation with a constraints file (requires downloaded GGUFs; the C++ CLI
is discovered automatically, or pass `--binary`/`$KIMODO_PLUS_CPP`):

```sh
python -m kimodo_plus.generate "A person picks up an object in front of them." \
  --model kimodo-soma-rp \
  --model-path path/to/kimodo-soma-rp-v1.1-f32.gguf \
  --text-bundle path/to/Llama-3-Kimodo-Q8_0.gguf \
  --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
  --duration 5 --seed 42 \
  --output out/pickup --bvh --save_example_dir
```

Parameter surface mirrors upstream `kimodo/scripts/generate.py` (C1–C15):
`prompt`, `--model`, `--duration`, `--num_samples`, `--diffusion_steps`,
`--num_transition_frames`, `--constraints`, `--output`,
`--save_example_dir`, `--bvh`, `--bvh_standard_tpose`, `--no-postprocess`,
`--seed`, `--input_folder`, `--cfg_type`, `--cfg_weight`. Plus extensions:
`--features DIR` (replay precomputed features, no weights),
`--binary`, `--command-template`, `--backend`,
`--model-path`, `--text-bundle`, `--embedding`, `--first_heading_angle`,
`--format` (repeatable: `kimodo`, `amass`, `bvh`, `g1-csv`), `--fps`,
`--root-margin`, `--contact-threshold`, `--cpp-output-dir`,
`--keep-cpp-output`, `--timeout`, `--no-sanitize`, `--dry-run`, `-v`.

Feature replay (no GGUF weights, exercises the real vendored pipeline):

```sh
python -m kimodo_plus.generate "A person picks up an object." \
  --features out/pickup/features \
  --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
  --output out/pickup/replay --bvh --save_example_dir
```

Defaults: post-processing ON for every non-G1 model, always OFF for G1
(upstream rule); prompts are sanitized with the upstream sanitizer
(`--no-sanitize` disables); a random seed is drawn and printed when `--seed`
is omitted. Multi-sample output follows upstream naming
(`<output>_00.npz`, … inside a folder). Multi-prompt (period-separated
prompts / `--duration "3 2"`) is forwarded to the C++ T8b surface (repeated
prompts + per-segment frame counts + `--multi-prompt`); with `--features` the
same request is replay-decoded without the C++ sampler. The C++ flag-mode CLI
also accepts repeated `--text`/`--prompt` directly (see §8.4).

### 8.3 Direct C++ CLI invocation (no Python bridge)

```sh
build/kmd-generate MODEL.gguf TEXT_BUNDLE \
  --text "A person walks forward." --frames 150 --steps 100 --seed 42 \
  --constraints constraints.json --features-out out/features
```

The Python bridge builds exactly this command (verified with `--dry-run`); it
is documented further in §9.

## 9. Generation via the C++ CLI

```sh
build/kmd-generate --help
```

```text
usage: kmd-generate MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR
   or: kmd-generate --server MOTION.gguf TEXT_BUNDLE
   or: kmd-generate MOTION.gguf TEXT_BUNDLE --sequence TRANSITION STEPS SEED OUTPUT_DIR FRAME PROMPT.txt [...]
   or: kmd-generate MOTION.gguf TEXT_BUNDLE --prompt PROMPT.txt --frames N [options]
   or: kmd-generate MOTION.gguf TEXT_BUNDLE --text T1 --text T2 --num-frames N1,N2 \
          [--num-transition-frames 5] [--constraints C.json] ... --features-out DIR
       (TEXT_BUNDLE may be - for the precomputed-embedding path)

feature generation options:
  --prompt FILE        prompt file; repeatable, one segment prompt per occurrence
  --text STRING        inline prompt; repeatable, one segment prompt per occurrence
  --prompts-file FILE  multi-prompt segments, one prompt per line
  --embedding FILE     4096-value F32 embedding (multi-prompt: same for every segment)
  --multi-prompt       force multi-prompt/segment mode (implied by >1 prompt source)
  --num-transition-frames N   segment blend length, default 5
  --frames N | --num-frames N[,N...]                 single mode: per-sample frame counts;
                                                     multi mode: per-SEGMENT frame counts
  --num-samples N --steps N --seed N
  --cfg-type nocfg|regular|separated
  --cfg-weight W[,W]   --text-cfg W   --constraint-cfg W
  --first-heading-angle RAD
  --constraints FILE   constraints JSON (constraint-conditioned generation)
  --constraint-conflict-policy upstream|priority
                         overlapping constraint target policy (default upstream; env
                         KIMODO_CONSTRAINT_CONFLICT_POLICY overrides the default; priority
                         applies the same order as Python post-processing)
  --observed FILE --mask FILE [--observed-normalized|--observed-raw]
  --headings-file FILE   per-sample F32 first-heading angles
  --noise-file FILE      deterministic [num_samples,max_frames,motion_dim] F32 noise
  --condition-out DIR    write the normalized observed.f32/mask.f32/meta.json
  --features-out DIR     write features_XX.f32 + meta_XX.json
  --stats-out FILE       write normalization statistics JSON
  --out DIR              write legacy root_positions/local_rotations_xyzw
  --progress[=auto|on|off]  real-time DDIM denoising progress on stderr
  --no-progress          disable the progress display
                         (default auto: on for a TTY stderr; KIMODO_PROGRESS=auto|on|off
                          env is overridden by --progress/--no-progress)
```

Flag notes:

- `MOTION.gguf` and `TEXT_BUNDLE` are always positional (the first two
  arguments). Use `-` as `TEXT_BUNDLE` with `--embedding` for the
  no-text-encoder path.
- `--constraints` in single-prompt mode requires a single shared frame count
  for the whole batch (use `--frames N` with `--num-samples K`);
  `--num-frames a,b` gives per-sample lengths and cannot be combined with
  `--constraints`. **In multi-prompt mode `--constraints` is the
  full-sequence document (absolute frames over `sum(--num-frames)`); it is
  cropped per segment with upstream `crop_move` (see §9.1).**
- `--condition-out DIR`, `--observed`/`--mask`, `--headings-file` and
  `--noise-file` are single-prompt only; multi-prompt mode rejects them with
  an explicit error (external conditions are built for one segment at a time;
  multi-prompt noise is drawn per segment).
- `--first-heading-angle RAD` applies to the first segment only; every sample
  of a multi-prompt batch shares the same scalar heading (upstream per-sample
  `first_heading_angle` tensors are not exposed by the C++ segment API).
- Empty prompts are rejected by the C++ API/CLI (upstream zeroes the embedding
  instead); this is an intentional, documented divergence.
- `--condition-out DIR` writes the normalized `observed.f32`/`mask.f32` +
  `meta.json` that the sampler uses (useful to diff against
  `kmd-constraint-dump`; they are bit-identical for the same stats/input).
  It requires `--constraints` or `--observed`/`--mask` (a lone
  `--headings-file` does not define observed/mask); `meta.json` records the
  effective per-sample `first_heading_angles`. `--stats-out` also works in
  condition-only runs, creates missing parent directories, and serializes
  non-finite statistics as JSON `null`.
- `--observed FILE --mask FILE` accepts externally built normalized conditioning
  buffers (add `--observed-raw` if the observed file is in raw feature space, or
  `--observed-normalized` to state it explicitly).
- `--cfg-weight` with one value implies `regular` if `--cfg-type` is not
  given; two values imply `separated`. `nocfg` forbids CFG weights; an empty
  or >2-value list, an explicit `regular`/`separated` type without the
  required weight count, and combining `--cfg-weight` with
  `--text-cfg`/`--constraint-cfg` are rejected before model loading. The flag
  may be specified only once (`--cfg-weight 2 --cfg-weight 3` is rejected
  instead of silently merging into a two-value `separated` list); pass a
  single `W` or `TEXT,CONSTRAINT` value. These resolution rules mirror the
  upstream Python CLI.
- All numeric limits and float finiteness are validated while parsing flags,
  before any motion/text model or weight file is opened: `--frames` and
  `--num-frames` values are in `1..10000` (segments are `2..10000` with a
  stitched total of at most `10000`), `--num-samples` is `1..256`, `--steps`
  is `1..1000`, `--num-transition-frames` is `0..60` (`1..60` for
  multi-segment runs), and `--cfg-weight`, `--text-cfg`, `--constraint-cfg`
  and `--first-heading-angle` must be finite. An explicitly supplied
  `--frames 0` is rejected as out of range rather than treated as an omitted
  flag; omitting both `--frames` and `--num-frames` still reports that one is
  required. Multi-prompt conflicts (observed/mask, condition-out,
  headings-file, noise-file, prompt/embedding combinations, total length) and
  unreadable pre-read inputs (prompt/embedding/constraints/observed/mask/
  headings/noise files), `--embedding` size, and the `--constraints` shared
  frame-count rule are also rejected before model loading.
- Output path conflicts are rejected before any model load or file write.
  Distinct output directories (`--condition-out`, `--features-out`, `--out`)
  must not be equal or nested; `--stats-out` must be outside every output
  directory and must not equal any input file (or its own temp path); an input
  file directly inside an output directory whose name matches a managed output
  or temp-file name is rejected; existing directories at output file targets
  are rejected. Equivalent path spellings (`.`, `..`, symlinks) are compared
  after canonicalization.
- Outputs are written atomically: each file is staged as `<target>.tmp` in the
  target directory, fsynced, and renamed over the destination (POSIX temp
  creation uses `O_NOFOLLOW`). `--condition-out` builds `observed.f32`,
  `mask.f32` and `meta.json` (hashes computed from the exact staged bytes)
  completely before committing them, so a failure leaves the previous valid
  directory contents untouched. `--features-out` stages every
  `features*.f32`/`meta*.json` pair first, commits them, and only then removes
  stale contract-named files that are not part of the new run; unrelated
  files are preserved. `--out` uses the same stage-then-commit handling for
  `root_positions*.f32`/`local_rotations_xyzw*.f32` and removes stale
  contract-named motion files. `--stats-out` is staged and renamed as a single
  file. Staged temp files are cleaned up on failure. Commit is a short sequence
  of same-directory renames after all bytes are staged and fsynced; a hard
  process crash exactly between those renames is the only window where a
  mixed old/new set can remain (normal write errors fail during staging with
  the previous outputs untouched).
- `--stats-out` writes the checkpoint's `global_root`/`local_root`/`body`
  mean/std JSON (the prefix expected by `kmd-constraint-dump --stats`).
- `--constraint-conflict-policy upstream|priority` (and
  `KIMODO_CONSTRAINT_CONFLICT_POLICY`) selects how overlapping constraints that
  write different values to the same conditioning cell are resolved; see §9.3.
  The flag is validated before model loading and is propagated through
  `--condition-out`, feature generation and multi-prompt segment cropping.
- `--progress[=auto|on|off]` / `--no-progress` control the real-time DDIM
  denoising display on **stderr** (default `auto`: on when stderr is a TTY, off
  for pipes/CI/server; `KIMODO_PROGRESS=auto|on|off` provides the same setting
  and is overridden by an explicit CLI flag). Progress is display-only: stdout
  and every generated file stay byte-identical. See §9.2.
- LLM2Vec prompt embeddings use a bit-exact bounded cache: in-memory by
  default, optional persistent disk cache via `KIMODO_TEXT_EMBEDDING_CACHE=disk`
  and `KIMODO_TEXT_EMBEDDING_CACHE_DIR`; see §9.4 for keying/invalidation rules.
- `--server MOTION.gguf TEXT_BUNDLE` reads one tab-separated request per line
  (`TRANSITION STEPS SEED OUTPUT_DIR [FRAMES PROMPT.txt ...]`) and replies with
  `OK\t...` or `ERR\t...` (`TEXT_BUNDLE` may be `-` for a motion-only server,
  e.g. for plumbing/path tests; text generation then reports a missing text
  bundle per request). Client-supplied paths are untrusted: by default they
  must resolve inside the server process working directory; setting
  `KIMODO_SERVER_ALLOWED_ROOT` replaces that allowed root with one directory
  (relative values are resolved against the working directory). Paths with a
  `..` component are rejected, existing symlinks are resolved before the root
  check (symlink escapes are rejected), each output directory must resolve to
  the root or a descendant (the root itself is allowed), and each prompt path
  must be a regular file inside the root (at most 1 MiB, and not the
  motion/text model input path). Request
  numbers are range-checked before prompt reading/generation (transition
  `1..60`, steps `1..1000`, `1..16` segments, each segment `2..300` frames,
  and the transition shorter than every following segment). The
  demo uses paths under its working directory, so its normal invocation
  (`demo-output/<id>`) keeps working; if its `-output` directory is elsewhere,
  launch it with `KIMODO_SERVER_ALLOWED_ROOT` set to a common parent. Motion
  outputs are written with the same staged/atomic rename path as `--out`.
  Path validation is done before prompt reading and before the atomic temp
  creation (`O_NOFOLLOW` on POSIX); a local attacker able to modify directories
  inside the allowed root concurrently with a request still has a TOCTOU
  window between validation and file open/write, so the allowed root should be
  writable only by the server account and trusted operators.

### 9.1 Multi-prompt (segment) generation

The flag mode implements upstream `Kimodo._multiprompt`
(`kimodo/model/kimodo_model.py:123-378`): one prompt (or one embedding) per
segment, per-segment frame counts, and C++-side transition blending. The
stitched feature block has exactly `sum(segment_frames)` frames — transition
frames are blended into the overlap, never appended.

```sh
# text segments (needs a text bundle; TEXT_BUNDLE "-" is the embedding path)
build/kmd-generate MODEL.gguf TEXT_BUNDLE \
  --text "A person walks forward." --text "A person jumps over an obstacle." \
  --num-frames 60,45 --num-transition-frames 5 \
  --steps 100 --seed 42 --constraints constraints.json \
  --features-out out/features --out out/decoded

# embedding path (one 4096-F32 embedding is reused for every segment)
build/kmd-generate MODEL.gguf - \
  --embedding embedding.f32 --multi-prompt --num-frames 60,45 \
  --num-transition-frames 5 --features-out out/features
```

Rules:

- Prompt sources: `--text STRING` / `--prompt FILE` are repeatable and ordered
  (one segment per occurrence; mixing the two is allowed). `--prompts-file
  FILE` reads one prompt per line (trailing CR stripped, blank lines skipped)
  and cannot be mixed with the repeatable flags. More than one prompt source
  automatically enables multi-prompt mode; `--multi-prompt` forces it (needed
  for a 1-segment sequence or the embedding path).
- `--embedding FILE` + `--num-frames` is the multi-prompt embedding path: the
  same 4096-F32 embedding is used for every segment (convenience for
  mechanical tests; per-segment embeddings are available through the C++ API).
- `--num-frames N1,N2,...` is **per segment** in multi-prompt mode (in
  single-prompt mode it stays a per-sample list); one entry per segment is
  required. `--frames N` is accepted as a fallback and repeated for all
  segments. Segment lengths are 2..10000 (the stitched total is at most
  10000), at most 16 segments, `--num-transition-frames` defaults to 5, is in
  0..60 for a single segment and 1..60 for multi-segment runs, and must be
  shorter than every segment (including the first).
- `--num-samples N` generates N independent sequences (same prompts and
  conditions, independently seeded noise); output files follow the usual
  `features_XX.f32`/`meta_XX.json` convention.
- `--constraints FILE` is the full-sequence constraint document in absolute
  frames over `sum(segment_frames)`; each segment's condition is built from
  `crop_move(segment_start, segment_start + segment_frames)` exactly like
  upstream (segment starts are cumulative sums of the frame counts).
- Transition blending uses upstream `alpha = torch.linspace(1, 0, nb)`:
  nb == 5 gives `[1, .75, .5, .25, 0]`, and **nb == 1 keeps the previous
  frames** (`alpha = [1]`; the pre-T8b 0.5/0.5 special case was a parity bug).
- meta.json for multi-prompt adds
  `"multi_prompt": true`, `"prompts": [...]`, `"segment_frames": [...]`,
  `"num_transition_frames": N`; `frames` is the stitched total and `prompt`
  remains the first segment prompt (`""` for the embedding path, where
  `prompts` is `[]`).
- C++ has no `post_process_motion` (MotionCorrection is a Python extension):
  flag-mode multi-prompt is upstream `post_processing=False` semantics. The
  raw features are postprocessed as one whole sequence by the Python pipeline;
  per-segment postprocessing (upstream `post_processing=True`, spec §9.4
  option b) remains Python orchestration.
- Constraint compliance: conditioning guides the motion, but strict keyframe
  compliance comes from the Python postprocess pass. With the default
  `separated` CFG at 2 diffusion steps, sparse root2d keyframes are only
  pulled part-way (measured: target error 0.4-0.9 m); `nocfg` at 2 steps is
  already within 0.03-0.08 m. Do not treat raw C++ features as
  constraint-corrected output.

Verified on the aarch64 CPU host (T11 acceptance): a 2×30-frame SOMA run at
2 diffusion steps produced an 88,560-byte `features.f32` (60×369), the correct
multi-prompt meta fields, a smooth seam (root step 0.011 m vs 0.039 m median)
and bit-identical output for a 1-segment multi-prompt run vs the equivalent
single-prompt constrained run.

### 9.2 Denoising progress display

`kmd-generate` can display DDIM denoising progress while a generation is
running. Progress is written only to **stderr**; stdout and all output files
(`features*.f32`, `meta*.json`, legacy decoded motion, `--condition-out`
buffers, `--stats-out`) are unaffected and byte-identical with the display on
or off.

```sh
# Interactive terminal: live carriage-return progress bar by default.
build/kmd-generate MODEL.gguf - --embedding emb.f32 --frames 16 --steps 5 \
  --seed 42 --features-out out/features

# Force progress on for a piped/logged run (plain newline-terminated lines),
# or force it off regardless of TTY / environment.
build/kmd-generate MODEL.gguf - --embedding emb.f32 --frames 16 --steps 5 \
  --progress on --features-out out/features 2> progress.log
build/kmd-generate MODEL.gguf - --embedding emb.f32 --frames 16 --steps 5 \
  --no-progress --features-out out/features
KIMODO_PROGRESS=off build/kmd-generate MODEL.gguf - --embedding emb.f32 \
  --frames 16 --steps 5 --features-out out/features
```

Selection rules and behaviour:

| Setting | Effect |
|---|---|
| default / `auto` | Enabled only when stderr is a TTY; silent for pipes, CI logs and background/server processes. |
| `on` | Always enabled. On a TTY: live `\r` redraw bar. On a non-TTY (forced on, piped): simple `progress denoise ...` lines terminated by `\n`, never carriage-return spam. |
| `off` | Disabled; no progress formatting, allocation or writes. |

- **Controls and precedence:** CLI flag (`--progress`, `--progress=on`,
  `--progress auto`, `--no-progress`, …) > `KIMODO_PROGRESS=auto|on|off` >
  default `auto`. Unset, empty or unrecognised environment values fall back to
  `auto`; an invalid explicit `--progress=...` value is rejected during option
  parsing before any model load. The flag form applies to the flag-mode CLI
  (single prompt, batched `--num-samples`/`--num-frames`, and multi-prompt
  sequences). Legacy positional and `--sequence` invocations honour
  `KIMODO_PROGRESS` (and TTY auto-detection), since they do not parse feature
  flags.
- **Displayed fields:** global denoising step / total steps, percentage,
  elapsed time and ETA (unknown ETA shown as `--` until the first step
  completes). For sequential sequences the line also shows the current
  sample/segment index and the loop-local step, e.g.
  `progress denoise 3/8 (37%) elapsed=2.0s eta=3.4s sample=2/2 segment=1/2 step=1/2`.
  A batched single DDIM loop reports the batch size (`samples=N`).
- **Updates:** one O(1) update at each DDIM step boundary (after the step
  update succeeds; never inside tensor ops or per-frame/per-element loops),
  plus a 0% start frame/line and a final 100% line. On success the live line is
  replaced by the complete 100% line and a newline; on an error the live TTY
  line is cleared so the error message is readable, while forced-on non-TTY
  lines already end with newlines. `--steps 1` draws the 0/1 start line and the
  1/1 100% line.
- **Terminal widths:** the width is queried once with `TIOCGWINSZ` (fallback
  80 columns when unknown, capped at 120 columns). Wide terminals keep the bar
  bounded; narrow terminals shrink the bar and then drop the label/context,
  falling back to a compact/truncated single line that does not wrap. Frames
  are space-padded when a later frame is shorter than the previous one.
- **Scope:** progress is a CLI generation feature. The library/C++/C APIs do
  not emit progress by default (the internal thread-local hook is null). The
  `--server` protocol writes no progress to stderr in its default `auto` mode
  (server `auto` maps to off) and its stdout `OK`/`ERR` protocol is unchanged;
  setting `KIMODO_PROGRESS=on` explicitly opts the server into stderr progress
  lines for its generation requests.
- **Bit-exactness and overhead:** the reporter is called only after the DDIM
  state swap; it does not touch GGML graphs, threading, RNG, or numerical code.
  Synthetic-model tests compare all outputs and stdout byte-for-byte with
  progress off vs forced on (single, batched, multi-sample, multi-prompt,
  steps=1, constrained `--condition-out`); real-weight runs against the
  pre-change binary are byte-identical on SMPLX/SOMA/G1 (see
  [docs/PROFILING.md](PROFILING.md) for exact commands, hashes, and the
  measured progress-on/off overhead).

## 10. Motion conversion

All conversion logic is vendored upstream `kimodo.exports.motion_convert_lib`.
Formats: `kimodo` (Kimodo NPZ), `amass` (AMASS/SMPL-X NPZ), `soma-bvh`
(SOMA BVH), `g1-csv` (G1 MuJoCo CSV/qpos).

```sh
# plus entry point (same option surface as upstream motion_convert)
python -m kimodo_plus.convert input.npz output.bvh
python -m kimodo_plus.convert motion.npz motion_amass.npz --from kimodo --to amass
python -m kimodo_plus.convert motion.csv motion.npz --from g1-csv --to kimodo
python -m kimodo_plus.convert out.bvh out.npz --source-fps 120

# installed console scripts
kimodo-plus-convert motion.npz motion.bvh
kimodo_convert motion.npz motion.bvh

# vendored upstream CLI is also available directly
python -m kimodo.scripts.motion_convert --help
```

Options: `--from`/`--to` (default: infer), `--source-fps`/`--fps`,
`--no-z-up` (AMASS), `--mujoco-rest-zero` (G1 CSV),
`--bvh_standard_tpose`/`--bvh-standard-tpose`. Kimodo NPZ output is always
resampled to 30 Hz (upstream behaviour). BVH paths need `bvhio`.

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `TypeError: expected np.ndarray (got numpy.ndarray)` | numpy ≥ 2 with torch 2.2. `pip install 'numpy<2'`. |
| scipy `Rotation.from_quat(..., scalar_first=True)` error | scipy < 1.14; upgrade scipy. |
| `RuntimeError` from `post_process_motion` | `motion_correction` extension not built. `pip install -e python/MotionCorrection` or `--no-postprocess`. |
| BVH export error | install `bvhio`; or use NPZ/AMASS/CSV. |
| C++ CLI cannot open the GGUF / text bundle | paths are the first two positional arguments; `-` is only valid as TEXT_BUNDLE with `--embedding`. Download weights per [docs/BUILD.md](BUILD.md) §7. |
| `--constraints` rejected for variable frame counts | use a single `--frames` value for constraint-conditioned batches. |
| multi-prompt rejected for an older C++ binary | rebuild the C++ CLI with the T8b multi-prompt surface (`--multi-prompt` + repeatable prompts + per-segment `--num-frames`), or replay `--features`.
| `kmd-constraint-dump: unknown skeleton` | use `smplx22`, `somaskel30`, `somaskel77`, `g1skel34` (or `soma30`, `soma77`, `g1`). |
| conditioning mismatch vs upstream | pass the real `stats.json`; without it a synthetic canonical recipe is used by design. Check `mask.f32` first (must be bit-identical), then `observed.f32` (f32-level tolerance ~1e-5). |

For build/environment issues (GGML submodule, Vulkan, aarch64 MotionCorrection,
numpy/torch pins) see [docs/BUILD.md](BUILD.md).


### 9.3 Constraint conflict policy and diagnostics

When two or more constraints write different values to the same conditioning
feature cell on the same frame (for example a `fullbody` constraint and a
`left-hand` constraint at frame 10), upstream `ConditionWriters.gather()`
keeps the last JSON list entry.  The vendored Python post-processing target
merge instead applies a deterministic total order independent of JSON order:
priority rank `end-effector` (0) < `root2d` (1) < `fullbody` (2), then
constraint `name`, `joint_names`, and a canonical SHA-256 payload digest
(stable sort retains JSON order only when every key component ties).

Two policies are exposed, consistently across the C++ library, C ABI, CLIs and
model feature API:

| policy | behaviour |
|---|---|
| `upstream_last_wins` (**default**) | Bit-exact upstream conditioning semantics: the last JSON list entry wins for every conflicting cell. Conflicting target groups emit structured warnings and stderr messages naming the chosen winner, the conflicting constraints, the Python priority rule and how to opt into the unified policy. |
| `deterministic_priority` | Processes writes in the Python total order, so root/smooth-root/heading/position winners are identical to Python post-processing and independent of JSON list order (every permutation yields bit-identical `observed`/`mask`). The conditioning mask stays identical to upstream. For every rotation cell upstream conditioning exposes (end-effector `rot_indices`), the winner selected by Python's rotation scope (fullbody writes all joints; end-effector writes its chain plus skeleton ancestors) supplies the target global rotation, so the `fullbody` vs `end-effector` example conditions the model on the same fullbody target that post-processing enforces. When the winning smooth root belongs to a different constraint than the winning position writer (`root2d` + end-effector), the writer's root-relative pose is placed at the merged Python hip target, so local positions decode to the same world positions as Python FK. Cleanly resolved overlaps emit no warning; only residual ambiguities (identical priority keys where stable JSON order still matters) warn with code `ambiguous_constraint_priority_tie`. |

Selection surfaces:

* CLI: `--constraint-conflict-policy upstream|priority` on `kmd-generate` and
  `kmd-constraint-dump`; aliases `upstream_last_wins`,
  `upstream-last-wins`, `last-wins`, `deterministic`,
  `deterministic_priority`, `deterministic-priority` are accepted by the C/C++
  parsers. The flag overrides `KIMODO_CONSTRAINT_CONFLICT_POLICY`; an invalid
  flag or environment value fails before any model load.
* C++ API: `kimodo::constraint_conflict_policy`,
  `constraint_conflict_policy_name`, `parse_constraint_conflict_policy`;
  trailing policy parameters on the constraint-module `create_conditions*` /
  `build_constraint_condition*` functions and `model::build_constraint_condition`;
  `feature_options::conflict_policy`; `motion_condition`/`motion_features`
  carry `conflict_policy` and `warnings`/`constraint_warnings`.
* C ABI: `kimodo_constraint_conflict_policy` values
  `KIMODO_CONSTRAINT_CONFLICT_UPSTREAM_LAST_WINS` /
  `KIMODO_CONSTRAINT_CONFLICT_DETERMINISTIC_PRIORITY`,
  `kimodo_constraint_conflict_policy_name` / `_parse`, and the prefix-compatible
  `conflict_policy` field appended to `kimodo_feature_options` (old-size
  callers are accepted and use the default).  Warnings are read from a
  `kimodo_motion_features` handle with
  `kimodo_motion_features_constraint_warning_count`,
  `kimodo_motion_features_constraint_warning` (fills a size-tagged
  `kimodo_constraint_warning` struct with code/feature/field/frame/joints/
  constraint indices/winner/Python winner/policy/flags/message) and
  `kimodo_motion_features_conflict_policy`.
* Metadata: `kmd-constraint-dump` and `kmd-generate --condition-out` write
  `conflict_policy`, `conflict_warnings` (structured array) in `meta.json`;
  `kmd-constraint-dump` in priority mode also writes `constraint_order` with
  each constraint's rank, name, joint names and payload digest.  Constrained
  feature `meta.json` records `constraint_conflict_policy` when constraints
  or an explicit policy flag are used.

Digest v2 protocol (shared byte-for-byte with
`python/kimodo/constraints.py`/`postprocess.py`): JSON-loaded constraints hash
a canonical header (`kimodo-constraint-content-v2\n`, name, joint_names marker)
followed by fields in order `frame_indices` (int64), `local_joints_rot` f32
`[K,J,3]`, `root_positions` f32 `[K,3]`, `smooth_root_2d` f32 `[K,2]`
(post-quirk/broadcast/fallback), `root_y_pos` f32 `[K]`, and for `root2d` an
optional `global_root_heading` f32 `[K,2]`.  Each field is encoded as
`field_name NUL dtype ":" comma_dims ":" raw_little_endian_bytes`.  The raw
input payload is used so both implementations agree regardless of FK
floating-point ulp differences.  Programmatically constructed objects without
the canonical payload keep a deterministic resolved-state fallback digest
(ordering is still order-independent, but the fallback hash is intentionally
not byte-compatible with the Python legacy hash for programmatic objects).

In deterministic mode position targets are also aligned with the Python target
pose when the winning smooth root belongs to a different constraint than the
winning position writer (`root2d` + end-effector): the writer's
root-relative pose is placed at the merged hip/smooth-root target, matching
Python FK world positions (single-constraint and fullbody-winner rows keep the
exact upstream local-position value).  Residual limitation: two end-effector
constraints with different shared-ancestor/root poses are not solved
simultaneously by Python post-processing (mirroring the existing
`PARITY_VENDOR_LOG` §3.10 note); the deterministic order still selects the
same winner for each shared cell.

### 9.4 Text embedding cache

LLM2Vec prompt embeddings (`4096` F32 values) can be cached so identical
prompt bytes do not run the 8B text encoder again. A cache hit is bit-exact:
it returns the exact IEEE-754 bytes a fresh encode produced, and only skips
the embedding-table read, the 32 transformer layers and the final
norm/pooling step. Prompt tokenization and token-count validation still run
before every cache lookup. The default is a bounded **in-memory** cache, so
normal runs create no files; persistent disk caching is opt-in.

| Variable | Values / default | Effect |
|---|---|---|
| `KIMODO_TEXT_EMBEDDING_CACHE` | `off`, `memory`, `disk`; case-insensitive; unset/empty = `memory`, upgraded to `disk` when `KIMODO_TEXT_EMBEDDING_CACHE_DIR` is set | `off`/`0`/`false`/`no` disables all caching; `memory`/`on`/`1`/`true` enables only the process-wide cache; `disk`/`persistent` enables both memory and the persistent cache. Invalid values fail encoder load with an explicit error. |
| `KIMODO_TEXT_EMBEDDING_CACHE_DIR` | path; default `${XDG_CACHE_HOME:-$HOME/.cache}/kimodo/text-embeddings` (Linux/macOS), `%LOCALAPPDATA%\kimodo\text-embeddings` (Windows), or a per-UID temp directory when neither is set | Disk cache directory. Setting it without `KIMODO_TEXT_EMBEDDING_CACHE` enables `disk`; an explicit `memory` or `off` setting wins and ignores the directory. Relative paths are relative to the current working directory. |
| `KIMODO_TEXT_EMBEDDING_CACHE_MAX_ENTRIES` | integer `1..1000000`; default `1024` (about 16 MiB) | Bound on persistent entries. After a write, the oldest entries by modification time are removed until the bound holds; unrelated files in the directory are ignored. |
| `KIMODO_TEXT_EMBEDDING_CACHE_MEMORY_ENTRIES` | integer `1..1000000`; default `64` (about 1 MiB) | Bound on the process-wide in-memory LRU cache. |

Examples:

```sh
# Default in-memory cache: repeated segments / server requests / the optional
# kmd-encode repetition count hit memory and skip the encoder.
build/kmd-encode generated/llm2vec-text-q4_k prompt.txt out.f32 2

# Persistent cache shared by separate CLI/server processes (operator-controlled
# directory). The first process misses; later processes report cache_hit=disk.
KIMODO_BACKEND=cpu KIMODO_PROFILE=1 \
KIMODO_TEXT_EMBEDDING_CACHE=disk \
KIMODO_TEXT_EMBEDDING_CACHE_DIR=/var/cache/kimodo/text-embeddings \
  build/kmd-encode /models/Llama-3-Kimodo-Q4_K.gguf prompt.txt out.f32

# Disable caching entirely (neither memory nor disk).
KIMODO_TEXT_EMBEDDING_CACHE=off build/kmd-generate model.gguf text-bundle \
  --text "A person walks forward." --frames 16 --steps 5 --features-out out
```

What is cached and how invalidations work:

* **Key:** SHA-256 over a versioned, length-delimited encoding of the exact
  prompt bytes (arbitrary UTF-8/binary bytes, embedded NULs and newlines
  included) plus the encoder identity. Prompt reuse is therefore exact-byte
  reuse; trailing whitespace or a newline difference is a miss.
* **Model/tokenizer identity:** canonical absolute path(s) (monolithic model
  file or every expected component `.gguf`, plus `tokenizer.gguf`), file size,
  mtime, ctime, device/inode on POSIX, a full SHA-256 of the tokenizer file,
  and a content fingerprint of the GGUF weights: files up to 1 MiB are hashed
  in full; multi-GiB monoliths hash the 256 KiB metadata prefix plus 64 KiB
  midpoint and suffix windows. The full multi-GB payload is deliberately not
  hashed on every run (it would read ~4.4 GB before a cache hit); ctime/inode
  changes catch in-place writes and replacements even when size and mtime are
  restored. Metadata changes that alter ctime (for example creating a hardlink
  to the model) also cause a conservative miss.
* **Runtime identity:** the actual backend (`cpu` or `vulkan`) and the
  requested `KIMODO_BACKEND` selection, Vulkan device description and
  F32-parity environment switches when applicable, CPU
  architecture/feature flags for the CPU backend, GGML version/commit,
  `KIMODO_TEXT_LAYER_CHUNK` and `KIMODO_TEXT_RESIDENT_LIMIT_MIB` (resolved
  at load), `KIMODO_TEXT_PACKED_LORA`, cache key/entry format versions, and an
  encoder numerics version constant. `KIMODO_THREADS` is not keyed because
  per-output arithmetic is thread-count independent. Changing a keyed switch
  (even one such as layer chunking whose output is expected to stay
  bit-identical) conservatively misses and writes a separate entry. Changing
  the model/tokenizer path, content or any of these factors can never return a
  stale embedding.
* **Mid-process changes:** before each encode the file metadata is re-checked
  cheaply; if a model/tokenizer file changed after the encoder was loaded, the
  cache is bypassed for that call and no entry is written (`cache=stale` in the
  profile output).

Load/error behavior:

* `llm_text_encoder::load` still validates the model path, tokenizer file,
  GGUF catalog/required tensors and cache configuration before any lookup.
  Missing or malformed models/tokenizers still fail with the same errors even
  when a warm cache exists; a hit never bypasses encoder initialization.
* On a hit the layer weight tensors are not read and no transformer graph is
  executed. With resident mode (`KIMODO_TEXT_LAYER_CHUNK=32` and a bundle under
  `KIMODO_TEXT_RESIDENT_LIMIT_MIB`) weights are still loaded during `load`
  before `encode`, so a hit saves compute but not that initial resident upload.
  Because weight payload bytes are deliberately not read on a hit, a bundle
  whose header/catalog is valid but whose tensor data was truncated after the
  entry was created could still return the cached embedding; a fresh encode of
  that bundle would fail.
* Encoder failures are returned and never cached; non-finite encoder outputs
  are returned unchanged but are never stored (entries also reject NaN/Inf on
  read). Disk I/O failures (`ENOSPC`, read-only directory, etc.) are
  best-effort: encoding still succeeds and the failed store is silently
  skipped.

Persistent format, safety and bounds:

* One entry per key: `<64-hex-key>.kmdemb`, exactly 16464 bytes, little-endian:
  8-byte magic `KMDEMB01`, `u32` entry version (`1`), `u32` dimensions
  (`4096`), 32-byte key digest, 32-byte SHA-256 of the payload, and 4096
  IEEE-754 F32 values. No prompt text is stored.
* Writes create a unique same-directory temporary file
  (`.<hex>.<pid>.<counter>.tmp`, mode `0600`, `O_EXCL|O_NOFOLLOW` on POSIX),
  write all bytes, close, and atomically rename over the destination. Newly
  created cache directories use mode `0700` (existing directory permissions
  are left untouched). Concurrent readers see either a complete old entry or a
  complete new entry, never a partial file.
* Readers validate exact size, magic, version, dimensions, key digest, payload
  checksum and finiteness of all 4096 values. Corrupt, truncated, wrong-key,
  wrong-checksum or non-finite entries are treated as misses and removed only
  if the path still refers to the same inode/size/mtime that was read (so a
  concurrent good replacement is not deleted); the subsequent encode repairs
  the entry. Symlinks are never followed for entries (`O_NOFOLLOW`), and a
  planted symlink is removed without touching its target. A hit touches the
  entry mtime, making the oldest-first eviction pass approximate LRU.
* Cache entries are keyed and validated per backend/CPU/GPU/GGML build, so a
  shared directory is safe across processes of the same build; it should still
  be writable only by the owning account (treat it like any other per-user
  cache). Server path confinement is unchanged: the cache directory comes only
  from the server operator's environment, prompt bytes are hashed, and client
  paths never enter cache filenames.

Profiling: with `KIMODO_PROFILE=1`, load prints
`profile text.cache_identity files=N ms=...`; a miss appends `cache=miss` or
`cache=stale` to the existing `profile text.encode` line; a hit prints the same
fields with zero encode phases plus `cache_hit=memory` or `cache_hit=disk`.
`kmd-encode`'s per-iteration `profile text.encode_ms` consequently drops from
seconds to about a millisecond on repeats. Measured hit/miss timings and the
identity-fingerprinting load overhead are recorded in
[docs/PROFILING.md](PROFILING.md).

### 9.5 Diffusion perturbation and snapshot export (opt-in)

The DDIM sampling loop can optionally inject user-controlled perturbations at
any step and export the intermediate state at selected steps. The feature is
**disabled by default**: without a plan (or with a plan whose `perturbations`
array is empty and no `snapshots` section), every existing CLI, library and
C-API path executes the original sampling code and produces byte-for-byte
identical output. An empty *plan string* means disabled; plan text supplied to
the API/CLI must be a valid JSON object (`{"version":1}` is the empty plan; an
empty/malformed plan file is rejected). Snapshot export never modifies the sampled
state, so enabling it does not change the final output (verified bit-for-bit
by tests).

#### Step index convention

The `step` field is the DDIM schedule index `i` exactly as used by the
sampling loop (`src/denoiser.cpp`), the `index` argument of `ddim_step()`, the
`schedule.use_timesteps[i]` lookup, and the `profile motion.diffusion_step
index=i` profile line. Valid values are integers `0..steps-1`. The loop
executes them in **descending order** `steps-1, steps-2, ..., 0`: the first
executed DDIM step is `steps-1` and the last executed step is `0`. For example
with `--steps 4`, entries for `step` 3/2/1/0 apply to the 1st/2nd/3rd/4th
executed steps respectively. In multi-prompt/sequence mode each segment runs
its own full DDIM loop, so the plan applies to every segment with the same
step indexing.

#### Plan JSON schema

The plan is a JSON object (UTF-8, maximum nesting depth 256, unknown fields
and duplicate object fields rejected). Hard limits (all rejected with a
structured error): plan JSON at most 16 MiB, at most 100,000 perturbation
entries, at most 10,000 snapshot steps, each `noise_file` at most 64 MiB, and
the aggregate `noise_file` payload across all operations at most 128 MiB. File
sizes are inspected against the per-file and aggregate budgets before any
payload is allocated/read.

```json
{
  "version": 1,
  "perturbations": [
    {
      "step": 99,
      "target": "state",
      "kind": "bias",
      "bias": [0.1, 0.0, 0.0, 0.0]
    }
  ],
  "snapshots": {
    "steps": [99, 50, 0],
    "stage": ["state", "state_after"],
    "dir": "out/snapshots",
    "prefix": "run"
  }
}
```

* `version` (required): integer `1`.
* `perturbations` (optional): array of operations. Each operation requires:
  * `step`: integer in `0..steps-1` (see above).
  * `target`: `"state"`, `"clean"` or `"state_after"`:
    * `state` — the normalized state `x_t` immediately before the denoiser
      call (after any earlier `state` entries for this step).
    * `clean` — the CFG-reduced clean prediction `pred_xstart` after the
      denoiser call and immediately before `ddim_step()`.
    * `state_after` — the updated state `x_{t-1}` produced by `ddim_step()`
      (before the state swap; it becomes `x_t` of the next step and the final
      normalized output after the last executed step `0`).
  * `kind`: one of `noise_file`, `gaussian`, `bias`, `scale`, `affine`.
* `snapshots` (optional): see below.

Multiple entries for the same `(step, target)` are applied in JSON array
order. Entries for different targets within one step always run in the fixed
phase order `state` -> denoiser -> `clean` -> `ddim_step` -> `state_after`,
regardless of their array positions. All parameter numbers must be finite
F32 values (`1e39` is rejected); non-finite results are rejected with a
structured error instead of corrupting the state.

#### Perturbation kinds and exact arithmetic

All tensor values are normalized motion-representation F32 values in row-major
`[batch, frames, motion_dim]` order (`k = 0 .. batch*frames*motion_dim-1`;
feature index `d = k % motion_dim`). A parameter (`bias`, `scale`, a noise
file, or an array) may have length `1` (scalar, broadcast to all elements),
`motion_dim` (per-feature vector broadcast over every batch/frame), or exactly
`batch*frames*motion_dim` (full tensor); any other length is a structured
error at bind time. All arithmetic uses IEEE-754 binary32 with each operation
separately rounded (the implementation is compiled with `-ffp-contract=off`,
so no FMA contraction occurs):

| kind | required/optional fields | exact operation for element `k` |
|---|---|---|
| `bias` | `bias` required; `scale`/`file`/`seed` forbidden | `x'[k] = x[k] + bias[k]` |
| `scale` | `scale` required; `bias`/`file`/`seed` forbidden | `x'[k] = scale[k] * x[k]` |
| `affine` | at least one of `scale`, `bias`; `file`/`seed` forbidden | `t = (scale present) ? scale[k] * x[k] : x[k]`; `x'[k] = (bias present) ? t + bias[k] : t` |
| `noise_file` | `file` required; optional `scale`, `bias` | `n[k]` = broadcast file value; `t = (scale present) ? scale[k] * n[k] : n[k]`; `u = x[k] + t`; `x'[k] = (bias present) ? u + bias[k] : u` |
| `gaussian` | `seed` required; optional `scale`, `bias`; `file` forbidden | `n[k]` = deterministic Gaussian sample (below); same formula as `noise_file` |

`noise_file` loads a raw F32 file (native/little-endian IEEE-754 binary32
values, exactly like `features.f32`; byte size must be a positive multiple of
4, at most 64 MiB, and every value must be finite). Paths are resolved
relative to the current working directory (absolute paths are used as-is).
All referenced files are size-inspected against the per-file and aggregate
(128 MiB) budgets before any payload is read, then read and finite-validated
while parsing the plan. The CLI validates the plan early (including noise
files) before loading the model and generation parses it again, so referenced
files are read twice in a CLI run; both reads are capped by these limits.
**Trust boundary:** plan-supplied paths are not sandboxed. `noise_file` reads
any readable file and `snapshots.dir` writes to any writable directory; treat
plans from untrusted sources as unsafe. (The `--server` invocation form does
not accept perturbation/snapshot flags or plans.) A scalar or `motion_dim` file is
broadcast; a full-size file must equal `batch*frames*motion_dim`. In
multi-prompt sequence mode the same plan is bound to each segment's own shape,
so scalar/`motion_dim` payloads work for every segment while a full-size file
must match each segment's extent.

`gaussian` draws `n[0..N-1]` in row-major element order with
`std::mt19937_64(seed)` and `std::normal_distribution<float>(0, 1)` (the same
generator convention as the model's seeded initial noise). A fresh engine is
seeded from `seed` each time the entry is applied, so the noise sequence is a
deterministic function of `(seed, N)` and is identical if the entry is applied
on multiple steps; use distinct entries with different seeds for distinct
per-step noise. Values are reproducible run-to-run on the same standard
library/toolchain (the C++ standard does not guarantee cross-implementation
identical normal-distribution samples).

The schema is intentionally flat: `bias`/`scale` are numbers or numeric
arrays, and full-tensor payloads come from `noise_file`. Compose operations on
the same `(step, target)` to build arbitrary maps, e.g.:

```json
{
  "version": 1,
  "perturbations": [
    {"step": 50, "target": "state", "kind": "affine",
     "scale": [0.98, 1.0, 1.02]},
    {"step": 50, "target": "state", "kind": "noise_file",
     "file": "noise.f32", "scale": 0.5, "bias": 0.01},
    {"step": 49, "target": "clean", "kind": "gaussian",
     "seed": 7, "scale": 0.01},
    {"step": 0, "target": "state_after", "kind": "scale", "scale": 0.999}
  ]
}
```

#### Snapshot / intermediate-state export

Snapshots are configured either by the plan's `snapshots` object or by the
CLI/C++ convenience fields; both are mutually exclusive.

`snapshots` object fields:

* `steps` (required): non-empty array of distinct integers in `0..steps-1`
  (DDIM schedule indices as above; may include the first executed step
  `steps-1` and the last `0`).
* `dir` (required): output directory (non-empty). Created recursively if
  missing; relative paths are resolved against the current working directory
  (absolute paths are used as-is), like `noise_file` paths.
* `stage` (optional): one stage string or a non-empty array of distinct stage
  strings from `state`, `clean`, `state_after` (default `state_after`). The
  stage names match the perturbation targets and define exactly what is
  captured:
  * `state` — `x_t` after all `state`-target perturbations for this step and
    immediately before the denoiser call.
  * `clean` — the clean prediction after all `clean`-target perturbations and
    immediately before `ddim_step()`.
  * `state_after` — `x_{t-1}` after all `state_after`-target perturbations for
    this step (the final state of the step; for the last executed step `0`
    this is the normalized final sampler output).
* `prefix` (optional): filename prefix containing only letters, digits, `_`,
  `-` or `.` (not `.`/`..`); an explicit empty string is treated as no prefix.

Each selected `(step, stage)` is written as a raw F32 file (native IEEE-754
binary32, little-endian on the supported platforms, matching `features.f32`)
containing `batch * frames * motion_dim` values in row-major
`[batch, frames, motion_dim]` order, in the sampler's internal **normalized**
motion-representation space
(not unnormalized/decoded; padded frames in a variable-length batch are
included as-is). For a single/batched feature run, `batch` is `num_samples` and
`frames` is `max_frames`. For multi-prompt/sequence runs, each segment is a
separate `[1, sampled_frames, motion_dim]` snapshot, where `sampled_frames` is
the segment's frame count plus `num_transition_frames` for continuation
segments. Continuation-segment snapshots are captured before the cross-segment
root translation and overlap blend in `src/sequence.cpp` that produce the
final joined output, so only segment 0 maps directly (via unnormalization) to
the first frames of the joined result; segment `g > 0` files are normalized
pre-translation/pre-blend buffers.

File names (step is the decimal schedule index):

* Single/batched: `<dir>/[<prefix>_]<stage>_step_<i>.f32`
  (default prefix empty, e.g. `state_after_step_0.f32`; with `"prefix": "run"`
  -> `run_state_after_step_0.f32`).
* Multi-prompt/sequence: `<dir>/[<prefix>_]<stage>_sample<s>_segment<g>_step_<i>.f32`
  (the direct `sample_motion_sequence_from_noise` API uses
  `_segment<g>_step_<i>` when no snapshot label is supplied).

Writes are atomic on POSIX: the payload is written to a unique
`<target>.tmp.<pid>.<counter>` file opened with `O_CREAT|O_EXCL`, `fsync`ed,
closed, then renamed over the target; any failure removes the temporary file
and returns a structured error. Concurrent writers to the same target are not
coordinated beyond each writer's unique temporary name (last rename wins), the
directory entry itself is not fsynced, and replacement semantics on Windows
differ from POSIX. Snapshots are captured without modifying the running state;
the final output is bit-identical with export enabled or disabled. The
internal binding borrows immutable payloads from the parsed plan (no per-bind
payload copy); transactional application still stages one full-tensor copy per
target that has perturbations.

#### CLI (`kmd-generate`, flag mode)

```sh
kmd-generate MODEL.gguf - --embedding emb.f32 --frames 16 --steps 4 \
  --perturbation-plan plan.json \
  --snapshot-steps 3,1,0 --snapshot-stage state_after \
  --snapshot-out out/snapshots \
  --features-out out/features
```

* `--perturbation-plan FILE`: read and validate the plan JSON before loading
  the model (malformed JSON, duplicate/unknown fields, out-of-range step,
  oversized JSON/noise payloads, missing/non-finite noise files, output-path
  conflicts and invalid snapshot target names/directories fail early). The
  plan may contain both `perturbations` and `snapshots`. Filesystem failures
  only detectable at write time (permissions, disk full, races) still return a
  structured error during sampling.
* `--snapshot-steps LIST`: comma-separated distinct step indices `0..steps-1`;
  requires `--snapshot-out`. May be combined with a perturbation plan that has
  no `snapshots` section.
* `--snapshot-stage STAGE`: `state`, `clean` or `state_after` (default
  `state_after`); requires `--snapshot-steps`/`--snapshot-out`.
* `--snapshot-out DIR` (or a plan's `snapshots.dir`): snapshot output
  directory; requires `--snapshot-steps` (for the CLI flag form). Both forms
  must not overlap `--features-out`, `--out`, `--condition-out`, any other
  snapshot directory, or input paths (including plan `noise_file` paths).
  `--stats-out` must not be inside any snapshot directory (including its
  `.tmp` temporary path), and generated snapshot target names must not
  collide with input files (temporary files are opened `O_EXCL` and never
  overwrite an existing path). Existing directories at target names are
  rejected before model load; targets are checked against selected
  steps/stages/prefix and multi-prompt `sample<s>_segment<g>` labels.
* A plan whose JSON already has `snapshots` conflicts with any of
  `--snapshot-steps`/`--snapshot-stage`/`--snapshot-out` and is rejected before
  model load.
* The plan and snapshot flags are rejected in `--condition-out`-only mode (no
  generation) and are supported in multi-prompt flag mode (applied per segment,
  with `_sample<s>_segment<g>` file names). Legacy positional, `--sequence`
  and `--server` invocation forms do not accept these flags.

#### C++ and C APIs

* `kimodo::feature_options` (C++): `perturbation_plan_json` (plan text;
  empty = disabled), plus `snapshot_steps`, `snapshot_stage` (empty =
  `state_after`), `snapshot_dir` convenience fields.
* `kimodo::validate_diffusion_perturbation_plan(plan_json, diffusion_steps)`
  parses/validates a plan without loading a model and returns a
  `diffusion_plan_summary` (`has_perturbations`, counts, `has_snapshots`,
  `snapshot_dir`, `snapshot_prefix`, `snapshot_steps`, `snapshot_stages`,
  `noise_files`). `snapshot_count` counts selected DDIM steps, not files
  (files = steps x selected stages, and x samples x segments for multi-prompt);
  `snapshot_stages` uses canonical order `state`, `clean`, `state_after`.
* Direct sampler `snapshot_label` values must contain only letters, digits,
  `_`, `-` or `.` (rejected at bind otherwise).
* Direct sampler overloads in `src/denoiser.hpp` accept an optional
  `const diffusion_perturbation_plan *` (null preserves the existing
  signatures and byte-exact behavior) plus an optional snapshot label; the
  existing overloads are unchanged.
* C ABI: `kimodo_feature_options.perturbation_plan_json` is appended after
  `conflict_policy` as an ABI v1 prefix extension. Callers whose `size` does
  not cover the field (old-size structs) are accepted and leave the feature
  disabled; new callers set `size = sizeof(kimodo_feature_options)` and a
  NUL-terminated plan JSON (16 MiB safety limit). Snapshot convenience fields
  are C++-only; C callers configure snapshots through the plan JSON
  `snapshots` object.
* C++ layout note: the new `feature_options` fields are appended, so the C++
  struct size/layout changed (source-compatible; recompile C++ clients linking
  a shared library). The C ABI is handled through the size-tagged prefix above.
  `meta.json` does not record the perturbation/snapshot plan, so retain the
  plan file alongside perturbed outputs for provenance.

#### Bit-exactness guarantee when disabled

With no plan (or a plan with empty `perturbations` and no `snapshots`), the
public entry points call the original sampler overload: no perturbation
arithmetic, file I/O or RNG calls occur in the sampling loop, and existing
outputs/parity hashes are unchanged. A plan whose `perturbations` array is
empty (or absent) and that only configures `snapshots` also leaves the
sampling arithmetic untouched. Enabling snapshot export alone therefore leaves
the final output byte-identical because snapshots only copy state bytes to
disk after the corresponding phase.
