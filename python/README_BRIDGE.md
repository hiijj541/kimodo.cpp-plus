# kimodo.cpp-plus Python bridge (`python/kimodo_plus/`)

This package turns the C++ sampler's raw motion-representation features into the exact
motion the upstream [nv-tlabs/kimodo](https://github.com/nv-tlabs/kimodo) Python stack
produces, and provides user-facing CLIs that mirror the upstream ones.

Nothing here re-implements upstream math. All numeric work is delegated to the
**vendored upstream modules** under [`python/kimodo/`](kimodo) (verbatim copies, see
[`../docs/PARITY_VENDOR_LOG.md`](../docs/PARITY_VENDOR_LOG.md)):

| stage | vendored upstream code used |
|---|---|
| feature inverse | `kimodo.motion_rep.KimodoMotionRep.inverse(is_normalized=False)` |
| SOMA 30 -> 77 expansion | `SOMASkeleton30.output_to_SOMASkeleton77` |
| foot-skate / constraint correction | `kimodo.postprocess.post_process_motion` + `MotionCorrection` extension |
| exports | `kimodo.exports.{motion_io,smplx,mujoco,bvh}` |
| prompt normalization | `kimodo.sanitize.sanitize_texts` |
| constraints JSON | `kimodo.constraints.load_constraints_lst` |
| prompt/duration meta | `kimodo.meta.load_prompts_from_meta` |
| conversion CLI | `kimodo.exports.motion_convert_lib.convert_motion_files` |

`kimodo_plus` itself only does four things: subprocess bridge to the C++ CLI
(`backend.py`), skeleton/statistics plumbing (`skeleton.py`), pipeline orchestration
(`motion.py`), and the two CLIs (`generate.py`, `convert.py`).

---

## 1. Architecture

```text
                     C++ (kimodo.cpp-plus)                          Python (this package)
┌──────────────────────────────────────────────┐   subprocess   ┌─────────────────────────────────┐
│ kmd-generate / --features-out                │ ─────────────> │ kimodo_plus.backend.CppBackend  │
│  text/embedding + constraints + CFG + DDIM   │  features.f32  │  - --help capability probe      │
│  -> unnormalized features [T, D] f32 + meta  │  + meta.json   │  - flag/positional/template     │
└──────────────────────────────────────────────┘                │  - load + validate features     │
                                                                └───────────────┬─────────────────┘
                                                                                ▼
                                                    kimodo_plus.motion.process_sample()
                                                      KimodoMotionRep.inverse(is_normalized=False)
                                                      -> post_process_motion()  (optional)
                                                      -> output_to_SOMASkeleton77()  (SOMA only)
                                                                                ▼
                                                    kimodo_plus.motion.save_outputs()
                                                      Kimodo NPZ / AMASS NPZ / SOMA BVH / G1 CSV
                                                      + demo-style example dirs
```

D = 9 + 12*J. Session skeletons: SOMA models use `somaskel30` (J=30, D=369),
G1 models `g1skel34` (J=34, D=417), SMPL-X `smplx22` (J=22, D=273). SOMA output is
expanded to 77 joints (public upstream contract) before export.

---

## 2. Install

The vendored package + bridge are installed together from `python/`:

```bash
cd <repo>
pip install -e python/                       # editable: kimodo (vendored) + kimodo_plus (bridge)
# or a self-contained wheel (bundles the upstream assets into the package):
pip wheel --no-deps python/ -w dist/
pip install dist/kimodo_plus-1.0.0-py3-none-any.whl
# optional but strongly recommended (default post-processing for non-G1 models):
pip install -e python/MotionCorrection       # C++ pybind11 foot-skate corrector
# optional (SOMA BVH write/read):
pip install bvhio
```

Asset resolution is handled by `kimodo.assets`. `setup.py` copies `<repo>/assets` into
`kimodo/assets` inside the wheel, so the canonical upstream layout is present; editable
installs resolve `<repo>/assets` directly. Both can be overridden with
`$KIMODO_ASSETS_DIR`. A wheel built from an unpacked source archive (no top-level
`assets/`) fails during the build with an actionable error instead of producing a
silently unusable wheel.

Distribution/package names: the **distribution is `kimodo-plus`** while the Python
package keeps the upstream name `kimodo` (every vendored module imports it). Do not
install this distribution alongside the upstream `kimodo` distribution in the same
environment: both provide the `kimodo` package, so whichever is installed last wins.
The distinct distribution name keeps pip dependency resolution honest.

Console scripts installed by the package: `kimodo-plus-generate`, `kimodo-plus-convert`
(plus the vendored `kimodo_convert`).

### 2.1 Safe deserialization and einops startup

User-supplied motion files are deserialized safely by default (audit P1-6,
`kimodo.safe_io`):

- `.npz`/`.npy` inputs use `allow_pickle=False`; any object-dtype member is
  rejected with `UnsafeDeserializationError` before pickle data can execute.
  `KIMODO_ALLOW_UNSAFE_PICKLE=1` is an explicit, warning-emitting opt-in for
  trusted legacy files containing object arrays (never use it for downloads).
- `.p` skeleton assets use `torch.load(..., weights_only=True)` and are verified
  against the pinned SHA-256 manifest in `kimodo.assets`, even when
  `KIMODO_ASSETS_DIR` overrides the asset root. `KIMODO_ALLOW_UNVERIFIED_ASSETS=1`
  disables only the hash check for trusted custom skeleton trees.

`kimodo_plus` also installs a lazy stand-in for `einops._torch_specific` on
torch 2.0–2.7 to avoid importing `torch._dynamo`/`torch.onnx` on the first
eager einops operation (audit P1-16). It provides a behaviour-compatible,
TorchScript-scriptable `apply_for_scriptable_torch`, so
`einops.layers.torch.Rearrange`/`Reduce` keep working in the same process.
Set `KIMODO_DISABLE_EINOPS_TORCH_STUB=1` to disable the stand-in and let the
real einops module load normally.

---

## 3. Quick start

### 3.1 Generate with the real C++ backend

```bash
# SOMA, 5 s prompt, constraints, post-processing (default ON for non-G1), BVH export
kimodo-plus-generate "A person picks up an object in front of them." \
    --constraints assets/demo/examples/kimodo-soma-rp/04_ee_constraint/constraints.json \
    --output demo/out \
    --bvh --save_example_dir

# G1 (post-processing is always OFF for G1, mirroring upstream generate.py:326)
kimodo-plus-generate "A person walks forward." --model kimodo-g1-rp \
    --model-path /path/to/kimodo-g1-rp-v1-f32.gguf --text-bundle /path/to/Llama-3-Kimodo-Q8_0.gguf \
    --output demo/g1

# CFG modes (upstream --cfg_type / --cfg_weight)
kimodo-plus-generate "A person jumps." --cfg_type regular --cfg_weight 2.0
kimodo-plus-generate "A person jumps." --cfg_type separated --cfg_weight 2.0 3.0
kimodo-plus-generate "A person jumps." --cfg_type nocfg

# multi-prompt (period-separated) with per-prompt durations in seconds
kimodo-plus-generate "walk. jump." --duration "3 2"

# settings from a demo-style folder (meta.json + optional constraints.json)
kimodo-plus-generate --input_folder assets/demo/examples/kimodo-soma-rp/04_ee_constraint
```

The C++ executable is auto-discovered (see section 6); override with `--binary` or
`$KIMODO_PLUS_CPP`. Model GGUFs are auto-discovered by `--model` name (see section 8) or
passed explicitly with `--model-path` / `--text-bundle`.

### 3.2 Run the pipeline without weights / without the C++ binary

`--features DIR` replays a directory containing `features.f32` + `meta.json`
(or `features_XX.f32` + `meta_XX.json` for several samples) and runs the **real**
vendored inverse -> postprocess -> expansion -> export pipeline:

```bash
kimodo-plus-generate "A person walks." --features /path/to/features_dir --output out/demo \
    --bvh --save_example_dir
```

This is also how the test-suite exercises the full CLI path without GGUF models.

### 3.3 Convert between motion formats (delegates 100% to upstream)

```bash
kimodo-plus-convert motion.npz motion.bvh                 # infer formats
kimodo-plus-convert motion.npz motion_amass.npz --from kimodo --to amass
kimodo-plus-convert motion.csv motion.npz --from g1-csv --to kimodo
kimodo-plus-convert out.bvh out.npz --source-fps 120
```

Same options/behaviour as `python -m kimodo.scripts.motion_convert` (vendored).

---

## 4. `kimodo-plus-generate` parameter coverage

Upstream reference: `kimodo/scripts/generate.py` (see also
[`../docs/FEATURE_PARITY.md`](../docs/FEATURE_PARITY.md) section 3, ids C1-C15).
"Coverage" shows how the C++-backend bridge implements each upstream parameter.

| # | upstream parameter | default | plus CLI | coverage / behaviour |
|---|---|---|---|---|
| C1 | `prompt` (positional) | None | same | split on "." into prompts; sanitized with vendored `sanitize_texts` before sampling (upstream `Kimodo.__call__` does the same); `--no-sanitize` disables; multi-prompt maps to the T8b repeated-`--text` + per-segment-`--num-frames` surface (verified end-to-end with real weights) |
| C2 | `--model` | `kimodo-soma-rp` | same | full upstream registry (short keys/aliases/display names); also accepts a `.gguf` path directly |
| C3 | `--duration` | `"5.0"` | same | seconds; space-separated per prompt; frames = `int(duration * fps)` (upstream rule) |
| C4 | `--num_samples` | 1 | same | forwarded to C++ `--num-samples`; multi-sample NPZ/CSV/BVH naming mirrors upstream |
| C5 | `--diffusion_steps` | 100 | same | forwarded as `--steps` |
| C6 | `--num_transition_frames` | 5 | same | forwarded to C++ sequence/multi-prompt mode |
| C7 | `--constraints` | None | same | constraints.json loaded with the session skeleton; used both for C++ conditioning and Python post-processing |
| C8 | `--output` | `"output"` | same | same single-file vs multi-sample-folder naming as upstream |
| C9 | `--save_example_dir` | off | same | demo-compatible dir: `motion.npz` + `constraints.json` + `meta.json` (same meta payload as upstream) |
| C10 | `--bvh`, `--bvh_standard_tpose` | off | same | SOMA only (prints the upstream skip message otherwise); uses vendored `save_motion_bvh` (needs `bvhio`) |
| C11 | `--no-postprocess` | off | same | post-processing default ON for non-G1, always OFF for G1 (upstream generate.py:326) |
| C12 | `--seed` | None | same | `seed_everything` like upstream; forwarded to C++ `--seed` (a random seed is drawn and printed if omitted) |
| C13 | `--input_folder` | None | same | loads prompts/durations/num_samples/diffusion_steps/seed from `meta.json`, default `constraints.json` (upstream generate.py:239-273) |
| C14 | `--cfg_type`, `--cfg_weight` | argparse.SUPPRESS | same | `nocfg`/`regular`/`separated`; weight resolution identical to upstream `resolve_cfg_kwargs` (explicit CLI > meta.json `cfg`) |
| C15 | meta.json cfg fallback | — | same | `{"enabled": false}` -> nocfg, else separated with text/constraint weights |

Plus-only extensions (not upstream flags; clearly grouped in `--help`):

| option | meaning |
|---|---|
| `--binary PATH` | C++ generation executable (default: `$KIMODO_PLUS_CPP`, `PATH`, build dirs) |
| `--command-template TPL` | bind an arbitrary C++ CLI via `{placeholder}` template (section 6.4) |
| `--backend {auto,cpp,mock,features}` | force a backend (default: auto) |
| `--features DIR` | replay precomputed features instead of running C++ |
| `--model-path PATH` / `--text-bundle PATH` | explicit motion GGUF / text bundle |
| `--embedding FILE` | precomputed LLM2Vec embedding instead of a text prompt |
| `--first_heading_angle RAD` | upstream `first_heading_angle` model parameter (default 0) |
| `--format FMT` (repeatable) | explicit output formats: `kimodo`, `amass`, `bvh`, `g1-csv` |
| `--fps` | override feature/output frame rate (default: meta.json fps, else 30) |
| `--device` | accepted for symmetry, **ignored** (bridge always CPU) |
| `--root-margin` / `--contact-threshold` | upstream post-processing parameters (0.04 / 0.5) |
| `--cpp-output-dir`, `--keep-cpp-output`, `--timeout` | C++ scratch dir / keep temp output / timeout |
| `--no-sanitize` | send prompts verbatim (default: upstream sanitization) |
| `--backend-arg ARG` | repeatable: extra token(s) forwarded verbatim to the C++ command; use the equals form for flags starting with `--`, e.g. `--backend-arg='--num-frames 8,10'` (`--noise-file`, `--headings-file`, per-sample frame lists) |
| `--dry-run` | print the resolved C++ command without sampling |
| `-v/--verbose` | backend capabilities, command, per-sample shapes |

Default output formats mirror upstream exactly: Kimodo NPZ always; AMASS NPZ only for
`kimodo-smplx-rp`; G1 CSV only for `kimodo-g1-rp`; BVH with `--bvh` for SOMA.
Use `--format` to override (validated against the output skeleton).

---

## 5. Python library API

```python
import numpy as np
from kimodo_plus import skeleton, motion, backend

# 1. load [T, D] f32 features + meta produced by the C++ CLI (or any origin)
samples = backend.load_features_dir("/path/to/cpp_out")    # list[SampleFeatures]

# 2. decode -> postprocess -> SOMA-77 expansion  (vendored upstream math)
outputs = motion.process_samples(
    samples,
    session_skeleton="soma30",                              # or None -> from meta
    constraints_path="constraints.json",                    # optional
    postprocess=True,                                       # needs motion_correction ext
    root_margin=0.04,
)

# 3. exports with the upstream naming/format rules
result = motion.save_outputs(outputs, "out/demo", model_name="kimodo-soma-rp", bvh=True,
                             save_example_dir=True)
print(result.kimodo_npz, result.bvh, result.example_dirs)
```

Key modules:

- `kimodo_plus.backend`: `CppBackend`, `MockBackend`, `GenerationRequest`,
  `load_features_dir`, `save_features_fixture`, binary discovery, `--help` capability probe.
- `kimodo_plus.skeleton`: `build_skeleton_for`, `get_motion_rep`, `stats_from_spec`,
  `load_stats`, `encode_features`, skeleton aliases (`soma30`/`somaskel30`/`g1`/...).
- `kimodo_plus.motion`: `decode_features`, `postprocess_output`, `expand_output`,
  `process_sample(s)`, `postprocess_default`, `resolve_formats`, `save_outputs` and the
  per-format `save_kimodo_npz`/`save_amass_npz`/`save_g1_csv`/`save_bvh`.
- `kimodo_plus.models`: upstream model-name registry + best-effort local GGUF discovery.
- `kimodo_plus.errors`: `BridgeError` hierarchy (all CLI failures are reported as one line).

---

## 6. C++ CLI contract (bound to the real kimodo.cpp-plus `kmd-generate`, T8)

**Status: bound and verified on this host.** The adapter parses `<binary> --help` and
adapts to the advertised surface; it never guesses. The real kimodo.cpp-plus `kmd-generate`
(T8) exposes the **hybrid style C** below and has been exercised end-to-end through this
bridge with a real checkpoint (SMPL-X f32 GGUF + embedding input): C++ sampling ->
`features.f32` -> vendored `KimodoMotionRep.inverse` -> `post_process_motion` -> Kimodo
NPZ + AMASS NPZ exports (see section 10 and `python/tests/test_10_real_binary.py`).

Missing required capability => clear `BackendContractError` instead of a wrong invocation.

### 6.1 Required feature output (all styles)

`features.f32`: row-major `[T, D]`, little-endian `float32`, **unnormalized** (raw feature
space), D = 9 + 12*J. File size must be exactly `frames * motion_dim * 4` bytes.

`meta.json` (mandatory; exact schema emitted by `src/model.cpp::motion_features_meta_json`):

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
  "stats": {"global_root": {"mean": [5], "std": [5]},
            "local_root": {"mean": [4], "std": [4]},
            "body": {"mean": [D-5], "std": [D-5]}},
  "constraints": {"path": "...", "sha256": "..."}
}
```

- `format` is exactly the string the C++ writer emits (`"kimodo-motion-features-v1"`); the
  loader treats it as informational and never rejects on it.
- `skeleton` accepts the upstream names/aliases (`somaskel30`/`soma30`, `g1skel34`/`g1`,
  `smplx22`, `somaskel77`); `joints` alone is enough.
- `is_normalized` must be `false` (the bridge uses `inverse(is_normalized=False)`).
- One sample: `features.f32` + `meta.json`; `num_samples > 1`: `features_00.f32` +
  `meta_00.json`, `features_01.f32` + `meta_01.json`, ... (verified convention with the T8
  writer: suffix only in multi-sample mode).
- `stats` is informational for the bridge (raw-feature inverse does not need it); it is used
  only if normalized features ever appear.
- **Degradation**: if `meta.json` is missing, the adapter reconstructs it from the requested
  model skeleton + file size and emits a `UserWarning` (safety net only).

### 6.2 Style C — PRIMARY: hybrid positional prefix + flags (real kimodo.cpp-plus, T8)

```text
usage: kmd-generate MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR          # legacy form
   or: kmd-generate MOTION.gguf TEXT_BUNDLE --prompt PROMPT.txt --frames N [options]         # flag mode
   or: kmd-generate MOTION.gguf TEXT_BUNDLE --sequence TRANSITION STEPS SEED OUTPUT_DIR FRAME PROMPT.txt [...]
       (TEXT_BUNDLE may be '-' for the precomputed-embedding path)
```

The bridge uses the **flag mode**: `MOTION.gguf TEXT_BUNDLE` stay positional, every
parameter is a flag. `TEXT_BUNDLE` is passed as `-` when `--embedding FILE` is used.
A real command produced by the adapter (verified, model load + sampling succeeded):

```text
kmd-generate /models/kimodo-smplx-rp-v1-f32.gguf - \
  --embedding /path/to/embedding.f32 --frames 32 --steps 2 --seed 7 \
  --features-out /path/to/feature-out --first-heading-angle 0
```

| capability | T8 flag | bridge behaviour |
|---|---|---|
| motion GGUF (positional) | `MOTION.gguf` | required; `--model-path` / `--model *.gguf` / discovery |
| text bundle (positional) | `TEXT_BUNDLE` | `--text-bundle` / discovery; `-` when `--embedding` is used |
| prompt | `--text STRING` (preferred) or `--prompt FILE` | inline text is passed via `--text`; falls back to a written prompt file + `--prompt` |
| embedding | `--embedding FILE` | precomputed 4096-float f32 embedding; no text encoder needed |
| frames | `--frames N` / `--num-frames N[,N...]` | `--frames` for one shared length; when `extra_args` already contains a frames flag (e.g. `--backend-arg='--num-frames 8,10'`) the bridge omits its own `--frames` |
| samples | `--num-samples N` | forwarded for `num_samples > 1` |
| steps / seed | `--steps N` / `--seed N` | forwarded (a random seed is drawn and printed when `--seed` is omitted) |
| CFG type | `--cfg-type nocfg\|regular\|separated` | forwarded |
| CFG weights | `--text-cfg W` + `--constraint-cfg W` (preferred) or `--cfg-weight W[,W]` | separated -> text/constraint pair (verified); regular -> one weight (via `--cfg-weight` when available, else matching `--text-cfg`/`--constraint-cfg` pair); a `--cfg-weight` documented as a space-separated list gets two separate tokens |
| constraints | `--constraints FILE` | forwarded (C++ builds the normalized observed/mask internally) |
| first heading | `--first-heading-angle RAD` | forwarded (always, including 0) |
| feature output | `--features-out DIR` | required; writes `features.f32` / `features_XX.f32` + `meta*.json` |
| stats dump | `--stats-out FILE` | optional, not needed by the bridge (stats are embedded in `meta`) |
| legacy decode | `--out DIR` | not used by the bridge (avoids the extra decode) |
| external conditions | `--observed/--mask [--observed-raw\|--observed-normalized]`, `--condition-out`, `--noise-file`, `--headings-file` | not used by the high-level CLI; available via `--command-template` / `GenerationRequest.extra_args` for parity harnesses (T9/T11) |

Multi-prompt (T8b surface, supported since 2026-12-06): when `--help` advertises
`--multi-prompt` and a per-segment `--num-frames` list, the bridge maps a multi-prompt
request (`"a. b."` + `--duration "3 2"`) to:

```text
... --multi-prompt --text "a." --text "b." --num-frames 90,60 --num-transition-frames 5 \
    [--constraints C.json] --features-out DIR
```

which the C++ side turns into `generate_text_features_sequence` (upstream
`_multiprompt` transitions) with per-segment constraint cropping (`crop_move`, spec 9.4b).
The stitched sequence is written as one `[sum(segment_frames), D]` feature block (upstream
`_multiprompt` semantics: transition frames are blended into the segments, so the total is
the sum of the requested per-segment durations -- verified: 12+12 with
`--num-transition-frames 3` -> 24 frames); the bridge decodes/saves it exactly like a
single-prompt run. If the C++ surface is absent the bridge raises a clear
`BackendContractError`.

Still C++-side semantics: multi-prompt + constraints runs with `post_processing=False`
inside the C++ sampler; the Python bridge applies its (whole-sequence) post-processing
afterwards, i.e. per-segment post-processing as upstream does remains a T8/T11 item.

### 6.3 Style A — flag-only CLI (preferred if a future interface drops the positional prefix)

Same flags as style C but the CLI also advertises `--gguf`/`--model` (motion GGUF) and,
optionally, `--text-bundle`; the bridge then passes everything as flags. Also accepts
`--meta-out FILE`. An alias table (`kimodo_plus.backend.OPTION_ALIASES`) covers common
spellings (`--features_out`, `--num_frames`, `--cfg_type`, `--first_heading_angle`, ...).

### 6.4 Style B — legacy positional CLI (rejected)

```text
kmd-generate MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR \
  [--sequence TRANSITION STEPS SEED OUTPUT_DIR FRAME PROMPT.txt ...]
```

The legacy positional form cannot emit `--features-out`: on the real `kmd-generate` any
`--` flag switches the parser into flag mode, so positional arguments mixed with
`--features-out` are not usable. The bridge still recognizes the help shape but rejects
it with a `BackendContractError`; use the hybrid style above, a flag-style CLI, or
`--command-template`.

### 6.5 Custom CLI via command template

```bash
kimodo-plus-generate "walk" --command-template \
  "/path/to/my-cli --motion {model_path} --prompt {prompt} --n {frames} --out-feats {features_out}"
```

Placeholders: `{binary} {model} {model_path} {gguf} {text_bundle} {prompt} {texts_joined}
{prompt_file} {frames} {frames_csv} {steps} {seed} {effective_seed} {constraints} {cfg_type}
{cfg_weight} {text_cfg} {constraint_cfg} {first_heading_angle} {num_samples}
{num_transition_frames} {embedding} {features_out} {meta_out} {output_dir}`.

When a template references `{binary}`, the binary is discovered through the normal
`--binary` / `$KIMODO_PLUS_CPP` / `$KIMODO_PLUS_CPP_DIR` / `PATH` / build-dir order.
`$KIMODO_PLUS_CPP_TEMPLATE` supplies a default template when `--command-template` is not
given. A template that expands to an empty argv or to a first token starting with `-` is
rejected before execution (including in `--dry-run`).

### 6.6 T11 binding checklist (real binary + weights)

Verified on 2026-12-05/06 with the T8 build (`<build-dir>/kmd-generate`, Vulkan OFF) and
the `kimodo-smplx-rp-v1-f32.gguf` checkpoint:

- [x] `--help` probe detects `style=positional_flags`, `--features-out`, and all required flags.
- [x] Embedding path: `kmd-generate MODEL.gguf - --embedding E.f32 --frames 32 --steps 2 ...`
      -> `features.f32` 34944 bytes = 32*273*4, `meta.json` with `is_normalized=false`,
      `skeleton=smplx22`, stats + cfg + seed (18.4 s CPU).
- [x] Python pipeline on that output: inverse -> postprocess -> 8 canonical upstream output keys, all
      finite -> Kimodo NPZ + AMASS NPZ (SMPLX auto-format) reload OK.
- [x] `kimodo-plus-generate` CLI end-to-end with the real binary/checkpoint
      (`--embedding`, `--model kimodo-smplx-rp`, `--model-path`, `--binary`): exit 0,
      NPZ+AMASS+example dir written, `kimodo-plus-convert` on the result OK.
- [x] Real text path (`--text` + text bundle): verified 2026-12-06 on SOMA / SMPL-X / G1
      (see section 11); pass `--text-bundle` explicitly or set `KIMODO_LLM_TEXT_BUNDLE`, with
      the bundle's `tokenizer.gguf` in the same directory.
- [ ] SOMA (30->77 expansion + BVH + constraints-conditioned real run) and G1 (CSV) real
      checkpoints end-to-end; the Python side is covered by the synthetic/demo fixture tests.
- [x] `--num-samples > 1` real run + per-sample frame-count vector: verified 2026-12-06
      (2 samples, 8/10 frames; `features_00/01.f32` = 8x369 / 10x369, per-file meta frames,
      `motion_00/01.npz` 8/10 frames; see section 11.2).
- [x] Multi-prompt real run: T8b surface verified 2026-12-06 (repeated `--text` +
      `--num-frames 12,12` + `--num-transition-frames 3` -> 24-frame stitched features,
      77-joint output; see section 11.3). Residual: per-segment post-processing.
- [ ] If the built binary needs shared libs, export `LD_LIBRARY_PATH=<build-dir>` before
      running the CLI/pytest (shared-library builds link `libkimodo.so`).

### 6.7 Contract assumptions for real SOMA / G1 / SMPL-X checkpoints

The Python side never re-derives the skeleton from the model name when `meta.json` is
present; these are the assumptions that could break on new real models (all raise a clear
`FeatureFormatError`/`BackendContractError` instead of silently mis-decoding):

- `meta.joints` / `meta.skeleton` describe the **session skeleton** (SOMA 30, G1 34,
  SMPL-X 22) -- never the 77-joint SOMA output. The 30 -> 77 expansion is Python-side and
  happens after post-processing; foot contacts are expanded 4 -> 6 at the same point.
- Accepted skeleton spellings (GGUF `kimodo.skeleton` passed through verbatim): SOMA
  `somaskel30` / `soma30` / `soma`; G1 `g1skel34` / `g1` / `g1skel`; SMPL-X
  `smplx22` / `smplx` (case-insensitive). An unrecognized spelling with a valid
  `joints` field falls back to the joint count with a `UserWarning`; a spelling that
  disagrees with `joints` is an error.
- `kimodo-plus-generate` cross-checks `meta` against the skeleton implied by `--model` /
  `--model-path`; a mismatch is a hard error (prevents decoding a G1 run as SOMA, etc.).
- `fps` comes from `meta.json` (30.0 for the released models) and is used for post-processing
  contact detection and for BVH/AMASS/CSV metadata.
- Post-processing default is decided by the resolved model name (G1 OFF always, SOMA/SMPL-X
  ON unless `--no-postprocess`), matching upstream `generate.py:326`.
- Constraints JSON is loaded with the **session** skeleton (SOMA 30, G1 34, SMPL-X 22); the
  vendored loader already handles SOMA 30 <-> 77 constraint rotations. Constraint files for
  G1 must use 34 joints.
- `num_samples > 1` uses per-sample `features_XX.f32` + `meta_XX.json`; per-sample frame
  counts produce max-frame-padded arrays (upstream `Kimodo.__call__` semantics).
- `meta.stats` is informational for the raw inverse path; it is consumed only when
  `is_normalized` is true (then the bridge reconstructs a `Stats` from
  `global_root`+`body`).
- Automatic AMASS/G1-CSV export mirrors upstream's exact model-name rule
  (`kimodo-smplx-rp` / `kimodo-g1-rp`); use `--format amass|g1-csv` for e.g. SEED variants.

---


## 7. Post-processing behaviour, degradation

- Default rule (upstream `generate.py:326`): **ON for every non-G1 model**, always OFF
  for G1 (`"g1" in resolved_model`), `--no-postprocess` disables it elsewhere.
- Multi-constraint target merge in `kimodo.postprocess.extract_input_motion_from_constraints`
  is scoped and order-independent: an end-effector constraint writes only its limb
  ancestor chain plus constrained joints, `root2d` writes root x/z, `fullbody` keeps
  final say on all joints and root x/y/z, and equal-rank constraints use a stable
  name/joint-names/payload tie-break. Deterministic precedence is `end-effector` <
  `root2d` < `fullbody`; single/empty/non-conflicting runs are bit-identical to the
  upstream behavior. See `docs/PARITY_VENDOR_LOG.md` §3.10.
- `post_process_motion` needs the optional `motion_correction` C++ extension. If it is
  missing and post-processing is requested, the CLI fails early with an actionable
  message (`install 'pip install -e python/MotionCorrection'` or pass `--no-postprocess`).
  Library code can check `kimodo_plus.motion.postprocess_available()`.
- If post-processing is skipped/failed, the inverse + exports still work (the
  documented degradation path is tested).
- BVH export needs `bvhio`; without it the CLI raises a clear error unless BVH is not
  requested (NPZ/AMASS/CSV still work).
- G1 output: session skeleton stays 34 joints (no SOMA expansion); MuJoCo CSV
  (`(T, 36)` qpos) is written for `--model kimodo-g1-rp`, AMASS NPZ for
  `--model kimodo-smplx-rp` — the upstream automatic format rule.
- SOMA output: local rotations expanded 30 -> 77, FK re-run on 77, foot contacts
  4 -> 6 (`[L_heel, L_toe, L_toe_end, R_heel, R_toe, R_toe_end]`), exactly upstream.

---

## 8. Model registry & local GGUF discovery

`kimodo_plus.models` reproduces upstream's model-name registry (`KIMODO_REPO_IDS`,
short keys such as `kimodo-soma-rp`, `kimodo-soma-rp-v1.1`, `kimodo-soma-rp-ardyrep`,
`kimodo-smplx-rp`, `kimodo-g1-rp`, SEED variants, versionless aliases pointing at the
latest version) and the skeleton implied by the family:

| model family | session skeleton | D |
|---|---|---|
| `Kimodo-SOMA-*` | `somaskel30` (30) | 369 |
| `Kimodo-SMPLX-*` | `smplx22` (22) | 273 |
| `Kimodo-G1-*` | `g1skel34` (34) | 417 |

If `--model-path` / `--text-bundle` are not given, `.gguf` files are searched in
(order matters):

1. `$KIMODO_PLUS_MODEL_DIRS` / `$KIMODO_MODEL_DIRS` (`:`-separated directories),
2. `$KIMODO_GGUF_DIR`, `$KIMODO_MODELS_DIR`, `$KIMODO_DATA_DIR` (+ `$KIMODO_DATA_DIR/models`),
3. `<repo>/models`, `<repo>`, `<cwd>/models`, `<cwd>`.

Motion GGUFs are matched by family token (`soma`/`g1`/`smplx`), then by exact
requested version and variant: non-ArdyRep requests never select `-ardyrep`
checkpoints, an explicitly versioned model name raises `ArtifactDiscoveryError`
when the requested version is absent (for example `kimodo-soma-rp-v1.1` will not
silently load v1.2), and a versionless alias falls back to another version with a
warning. Remaining ties prefer `f32` and the newest version. The text bundle is a
non-motion GGUF with `llama`/`llm`/`text` in its name (preferring a packed bundle
with `q8_0`/`q4_k_m`). Explicit paths always win.

For the integration harnesses the bridge also honours `$KIMODO_LLM_TEXT_BUNDLE` (and
`$KIMODO_PLUS_TEXT_BUNDLE`) as an explicit text-bundle path when `--text-bundle` is not
given (the C++ CLI itself always takes the bundle as its second positional argument; the
bundle's `tokenizer.gguf` must live next to it). Low-RAM hosts can set
`KIMODO_TEXT_LAYER_CHUNK=2..8` / `KIMODO_TEXT_RESIDENT_LIMIT_MIB=...` / `KIMODO_BACKEND=cpu`
for the C++ text encoder.

---

## 9. Known limitations / upstream quirks (intentional parity)

- **Multi-prompt** (`"a. b."` / `--duration "3 2"`) is supported through the T8b surface
  (repeated `--text`/`--prompt` + per-segment `--num-frames` + `--multi-prompt`,
  `generate_text_features_sequence`, per-segment constraint cropping in C++). The bridge
  forwards the request; it does **not** re-implement upstream transition assembly in
  Python. Residual gap: per-segment post-processing (upstream post-processes each segment
  during multi-prompt) is not reproduced -- the bridge post-processes the stitched
  sequence once and emits a `UserWarning` about that limitation. The legacy positional
  shape is detected but rejected because it cannot write `--features-out`.
- `--num_samples` is forwarded for multi-prompt runs: upstream passes it to
  `_multiprompt`, where it is the independent sample batch size (one stitched sequence
  per sample; only the single-prompt branch replaces it with `len(prompts)`). The bridge
  forwards `--num-samples` unchanged and the C++ sequence API generates that many
  sequences.
- Automatic AMASS/CSV export follows upstream's exact resolved-model-name rule
  (`kimodo-smplx-rp` / `kimodo-g1-rp`), so e.g. a G1 SEED model would only write NPZ by
  default (upstream quirk). Use `--format g1-csv` to force it.
- `--device` is accepted and ignored; the bridge is CPU-only (the C++ sampler is the
  performance-critical part).
- Prompts are sanitized with the vendored upstream `sanitize_texts` before being sent to
  the sampler (upstream `Kimodo.__call__` does the same); `--no-sanitize` disables this.
- Sampling RNG differs (C++ `mt19937_64` vs torch Philox), so equal seeds do not give
  bit-identical motions; only the post-sampling math is expected to match exactly.
- A missing `meta.json` is reconstructed from the selected model + file size (warning)
  as a safety net; this is a documented degradation, T11 should fix the C++ CLI instead.
- `stats` are not needed for the standard `is_normalized=false` inverse path; they are
  only used for fixture encoding / normalized-feature inputs.
- Multi-sample runs with **different per-sample frame counts** (`--num-frames N,N`) yield
  batches padded to the max frame count, exactly like upstream `Kimodo.__call__`; the
  bridge does not trim the padding (upstream `generate.py` saves it too).

---

## 10. Tests

```bash
cd <repo>
python -m pytest python/tests -q          # vendored smoke tests + bridge tests

# T7 bridge tests only (fast, no real binary needed)
python -m pytest python/tests/test_10_backend.py python/tests/test_10_pipeline.py \
    python/tests/test_10_generate_cli.py python/tests/test_10_convert_cli.py \
    python/tests/test_10_models.py -q

# real C++ binary binding (auto-skipped when the binary is not discoverable)
KIMODO_PLUS_CPP=<build>/kmd-generate python -m pytest python/tests/test_10_real_binary.py -q

# optional real-weights end-to-end (SMPL-X checkpoint + 4096-float embedding)
KIMODO_PLUS_CPP=<build>/kmd-generate \
KIMODO_PLUS_REAL_MODEL=/path/to/kimodo-smplx-rp-v1-f32.gguf \
KIMODO_PLUS_REAL_EMBEDDING=/path/to/embedding.f32 \
LD_LIBRARY_PATH=<build> python -m pytest python/tests/test_10_real_binary.py -q -s
```

Observed on this host (aarch64 CPU, no GPU; last run 2026-12-06):
- full suite: **192 passed, 5 skipped** (103 vendored + 89 selected bridge cases; skips are
  the documented no-extension degradation case and the opt-in real-binary/real-weights tests
  when their environment variables are not set).
- real-binary module (`KIMODO_PLUS_CPP=<build-dir>/kmd-generate`): **2 passed, 2 skipped**
  without weights env (help/contract detection + command shape); **3 passed, 1 skipped**
  with the real text-encoder env (real text-prompt E2E: 6-frame generation -> features
  -> 77-joint output -> NPZ).
- real text-prompt CLI E2E on SOMA / SMPL-X / G1, plus `--num_samples 2` with
  per-sample frames 8/10 and a two-prompt multi-prompt run: see section 11 (all exit 0,
  NPZ/BVH/AMASS/CSV outputs reload and are finite; G1 prints `Post-processing: disabled`).

Current suite after the multi-constraint post-processing merge fix (2026-12-19, same
aarch64 CPU host): `python -m pytest python/tests -q` -> **263 passed, 5 skipped**
(84.57 s); the ten new cases live in `test_11_postprocess_constraints.py`.

After the P1-6 deserialization/asset-integrity fix and P1-16 einops-stub fix
(2026-12-20, same host): `python -m pytest python/tests -q` -> **279 passed,
5 skipped** (123.61 s); the 16 new security/einops regressions live in
`test_12_security.py`.

Bridge tests (this task):

| file | coverage |
|---|---|
| `python/tests/test_10_backend.py` | features/meta IO + validation, binary discovery (explicit/env/dir/PATH), `--help` capability probing (incl. the real T8 hybrid help), fake C++ binaries end-to-end (flag style, hybrid positional+flags incl. embedding/`-` sentinel and multi-sample, command template), legacy positional rejection, failure/no-output/missing-flag paths, MockBackend, request validation |
| `python/tests/test_10_pipeline.py` | encode->inverse round-trip on real demo motions (unnormalized + normalized), stats loading, SOMA EE/fullbody post-processing, G1 post-processing, 30->77 expansion (incl. 4->6 foot contacts), NPZ reload equality, BVH parse-back, G1 CSV round-trip, AMASS round-trip, format/naming rules, MockBackend end-to-end |
| `python/tests/test_11_postprocess_constraints.py` | multi-constraint post-processing merge: both hands and both feet targets preserved, order-swap equality, conflicting shared ancestor and same-side duplicate determinism, generic `end-effector` scope, root2d/end-effector and fullbody precedence, single-constraint and empty-list regressions (10 tests) |
| `python/tests/test_12_security.py` | P1-6/P1-16 security regressions: malicious object-array NPZ/NPY rejected without payload execution; `torch.load(weights_only=True)` enforced; tampered skeleton `.p`/`.npy` and `KIMODO_ASSETS_DIR` substitution rejected via SHA-256; normal Kimodo/AMASS loading; `einops.layers.torch` Rearrange/Reduce eager+TorchScript without `torch._dynamo` when stubbed (16 tests) |
| `python/tests/test_10_generate_cli.py` | upstream parameter surface/defaults (C1-C15), CFG resolution matrix, postprocess default rule, meta/input_folder handling, full CLI runs via `--features` (SOMA/G1/multi-prompt/multi-sample), dry-run, error paths |
| `python/tests/test_10_convert_cli.py` | argparse surface identical to upstream `motion_convert`, delegation kwargs, NPZ->BVH->NPZ end-to-end, error return code |
| `python/tests/test_10_models.py` | upstream model-name registry (versioned keys/aliases, display names, repo ids), skeleton inference, local GGUF artifact discovery (explicit/env/search dirs, scoring, error messages) |
| `python/tests/test_10_real_binary.py` | runs the **real built C++ binary**: `--help` contract detection (incl. T8b multi-prompt surface), command-shape check, opt-in real-weights embedding E2E (`KIMODO_PLUS_REAL_MODEL`+`KIMODO_PLUS_REAL_EMBEDDING`), and opt-in **real text-encoder E2E** (`KIMODO_PLUS_REAL_MODEL`+`KIMODO_PLUS_REAL_TEXT_BUNDLE`) |

---

## 11. Real text-prompt E2E verified — real-model end-to-end log (2026-12-06)

Environment (verified on an ARM64 8-core CPU-only host; paths below are placeholders):

| item | value |
|---|---|
| C++ sampler binary | `<build-dir>/kmd-generate` (T8 build, Vulkan OFF; set `LD_LIBRARY_PATH=<build-dir>` if it links a shared `libkimodo.so`) |
| text encoder | `$DATA/Llama-3-Kimodo-Q8_0.gguf` (8.1 GB Q8 monolithic; `tokenizer.gguf` in the same directory) |
| motion checkpoints | `$DATA/models/kimodo-soma-rp-v1.1-f32.gguf`, `kimodo-smplx-rp-v1-f32.gguf`, `kimodo-g1-rp-v1-f32.gguf` |
| low-RAM knobs | `KIMODO_TEXT_LAYER_CHUNK=4`, `KIMODO_TEXT_RESIDENT_LIMIT_MIB=3072`, `KIMODO_BACKEND=cpu` (peak RSS stayed within the ~4 GB available) |
| bridge env | `KIMODO_PLUS_CPP=<build-dir>/kmd-generate`, `LD_LIBRARY_PATH=<build-dir>`, `KIMODO_LLM_TEXT_BUNDLE=<text gguf>` (bridge convenience; the C++ CLI takes the bundle as its second positional argument) |

All runs use a real text prompt through the real LLM2Vec text encoder, the real C++ DDIM
sampler and the vendored upstream inverse -> post-process -> SOMA-77 -> export stack.
`--diffusion_steps 2` and ~12 frames keep the runs short; motion quality is therefore not
representative, but the *pipeline* (feature contract, post-processing, expansion, exports)
is the real one.

### 11.1 Per-model text-prompt runs

```bash
# Placeholders: DATA = directory holding the Llama text GGUF (+ tokenizer.gguf),
#               BIN  = the built kmd-generate, OUT = scratch output directory.
DATA=/path/to/kimodo-data
BIN=/path/to/build/kmd-generate
OUT=/path/to/e2e-out
TEXT="$DATA/Llama-3-Kimodo-Q8_0.gguf"
SOMA="$DATA/models/kimodo-soma-rp-v1.1-f32.gguf"
SMPLX="$DATA/models/kimodo-smplx-rp-v1-f32.gguf"
G1="$DATA/models/kimodo-g1-rp-v1-f32.gguf"

export KIMODO_PLUS_CPP="$BIN" LD_LIBRARY_PATH=/path/to/build
export KIMODO_TEXT_LAYER_CHUNK=4 KIMODO_TEXT_RESIDENT_LIMIT_MIB=3072 KIMODO_BACKEND=cpu

# SOMA (post-processing default ON, 30 -> 77 expansion + BVH)
python3 -m kimodo_plus.generate "a person walks forward" --model kimodo-soma-rp \
  --model-path "$SOMA" --text-bundle "$TEXT" --binary "$BIN" \
  --duration 0.4 --diffusion_steps 2 --seed 7 \
  --output "$OUT/soma/motion" --bvh --save_example_dir

# SMPL-X (post-processing default ON, AMASS export)
python3 -m kimodo_plus.generate "a person walks forward" --model kimodo-smplx-rp \
  --model-path "$SMPLX" --text-bundle "$TEXT" --binary "$BIN" \
  --duration 0.4 --diffusion_steps 2 --seed 7 \
  --output "$OUT/smplx/motion" --save_example_dir

# G1 (post-processing ALWAYS OFF, G1 CSV export)
python3 -m kimodo_plus.generate "a person walks forward" --model kimodo-g1-rp \
  --model-path "$G1" --text-bundle "$TEXT" --binary "$BIN" \
  --duration 0.4 --diffusion_steps 2 --seed 7 \
  --output "$OUT/g1/motion" --save_example_dir
```

| model | frames | post-processing | outputs | C++ time | result |
|---|---|---|---|---|---|
| SOMA v1.1 | 12 | **enabled** | NPZ + BVH + example dir | 46.16 s | `posed_joints (12,77,3)`, foot contacts `(12,6)`, all finite; BVH parse-back 77 joints @30 fps |
| SMPL-X v1 | 12 | **enabled** | NPZ + AMASS NPZ + example dir | 63.96 s | `posed_joints (12,22,3)`, AMASS reload OK; example `meta.json` has the prompt text |
| G1 v1 | 12 | **disabled** (upstream rule) | NPZ + G1 CSV + example dir | 102.28 s | `posed_joints (12,34,3)`; CSV `(12,36)` finite; bridge stdout: `Post-processing: disabled` |

### 11.2 `--num_samples > 1` + per-sample frame-count vector (single text encode)

```bash
python3 -m kimodo_plus.generate "a person walks forward" --model kimodo-soma-rp \
  --model-path "$SOMA" --text-bundle "$TEXT" --binary "$BIN" \
  --duration 0.27 --diffusion_steps 2 --seed 7 --num_samples 2 \
  --backend-arg='--num-frames 8,10' \
  --cpp-output-dir "$OUT/multi/cpp" --keep-cpp-output \
  --output "$OUT/multi/motion" --save_example_dir
```

- C++ output: `features_00.f32` = 11 808 B = 8 x 369 x 4, `meta_00.json frames=8`;
  `features_01.f32` = 14 760 B = 10 x 369 x 4, `meta_01.json frames=10`
  (`skeleton=somaskel30`, `is_normalized=false`, `motion_dim=369`).
- Python output: `motion_00.npz` (`posed_joints (8,77,3)`) and `motion_01.npz`
  (`(10,77,3)`), both finite; `motion_examples/motion_example_00|01/` written.
- Take-away: the per-sample feature-file naming (T8 `*_XX` suffix) and the
  per-file `meta.frames` are exactly what the bridge loader expects; multi-sample +
  heterogeneous frame counts work through `--backend-arg='--num-frames 8,10'`
  (the upstream CLI has no direct flag for this; the bridge forwards it verbatim).

### 11.3 Multi-prompt (T8b: repeated `--text` + per-segment `--num-frames`)

```bash
python3 -m kimodo_plus.generate "a person walks forward. a person jumps." --duration "0.4 0.4" \
  --model kimodo-soma-rp --model-path "$SOMA" --text-bundle "$TEXT" --binary "$BIN" \
  --diffusion_steps 2 --seed 7 --num_transition_frames 3 \
  --cpp-output-dir "$OUT/multiprompt/cpp" --keep-cpp-output \
  --output "$OUT/multiprompt/motion" --save_example_dir
```

- Adapter command (verified): `... --multi-prompt --text "A person walks forward." --text
  "A person jumps." --num-frames 12,12 --first-heading-angle 0 --num-transition-frames 3
  --features-out ...` (`--text` is repeatable in the T8b surface).
- C++ `meta.json`: `multi_prompt: true`, `prompts: ["A person walks forward.", "A person jumps."]`,
  `segment_frames: [12, 12]`, `num_transition_frames: 3`, `frames: 24`
  (upstream `_multiprompt` total length = sum of segment frames).
- Python output: NPZ `(24, 77, 3)` posed joints, foot contacts `(24, 6)`, all finite;
  example dir written; C++ time 81.81 s; exit 0.
- Residual gap (documented, not a regression): upstream post-processes
  transition+segment **per segment** during multi-prompt; the C++ sequence sampler runs
  with post-processing off and the bridge post-processes the stitched sequence once.
  Per-segment post-processing remains a T8/T11 follow-up (spec 9.4b).

### 11.4 Rerun these checks

```bash
# real binary contract tests (no weights needed)
KIMODO_PLUS_CPP=<build-dir>/kmd-generate LD_LIBRARY_PATH=<build-dir> \
  python3 -m pytest python/tests/test_10_real_binary.py -q

# opt-in real-weights embedding E2E (per checkpoint)
KIMODO_PLUS_CPP=<build-dir>/kmd-generate LD_LIBRARY_PATH=<build-dir> \
KIMODO_PLUS_REAL_MODEL=<path/to>/kimodo-soma-rp-v1.1-f32.gguf \
KIMODO_PLUS_REAL_EMBEDDING=/path/to/embedding.f32 \
  python3 -m pytest python/tests/test_10_real_binary.py -q -s

# opt-in real TEXT-ENCODER E2E (needs the Llama-3-Kimodo bundle; set the RAM knobs)
KIMODO_PLUS_CPP=<build-dir>/kmd-generate LD_LIBRARY_PATH=<build-dir> \
KIMODO_TEXT_LAYER_CHUNK=4 KIMODO_BACKEND=cpu \
KIMODO_PLUS_REAL_MODEL=<path/to>/kimodo-soma-rp-v1.1-f32.gguf \
KIMODO_PLUS_REAL_TEXT_BUNDLE=<path/to>/Llama-3-Kimodo-Q8_0.gguf \
  python3 -m pytest python/tests/test_10_real_binary.py -q -s
```

Notes: the text encoder is the slow part of each run (load + short-prompt encode is tens of
seconds on CPU; G1 took ~102 s total). `KIMODO_LLM_TEXT_BUNDLE` is a *bridge* convenience
only (the C++ CLI takes the bundle as its second positional argument); the bundle's
`tokenizer.gguf` must live beside it. Without the low-RAM knobs the 8.1 GB Q8 bundle can
exceed the host memory, so keep `KIMODO_TEXT_LAYER_CHUNK` small on 11 GB hosts.

Post-resume re-verification (2026-12-06): all stored artifacts re-checked (shapes / finite /
G1 postprocess-off log line / 24-frame multi-prompt meta); the rebuilt T8 binaries still
report the same `--help` contract; and the full suite is **192 passed, 5 skipped**
(host-specific build/data paths are kept outside the repository in the task state file).

A fresh post-resume confirmation run was also executed through the Python CLI after the
host suspend: SOMA, 6 frames / 1 diffusion step, real Llama text encoder -> exit 0 in
46.31 s, NPZ `(6,77,3)` posed joints + `(6,6)` foot contacts (finite), BVH parse-back
77 joints @30 fps, demo example dir written. The SMPL-X and G1 runs from the same day were
re-verified from their stored artifacts (shapes, finiteness, `Post-processing: disabled`
for G1).

