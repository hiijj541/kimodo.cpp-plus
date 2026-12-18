# kimodo.cpp-plus execution plan — final status

**Positioning.** kimodo.cpp-plus is a functional superset of
[kimodo.cpp](https://github.com/localai-org/kimodo.cpp): it adds the general
kinematic constraint input of upstream [nv-tlabs/kimodo](https://github.com/nv-tlabs/kimodo)
(root2d / fullbody / hands / feet / end-effector), the remaining CFG modes and
parameter-level features, and the complete upstream post-processing /
motion-representation / export stack. The engineering split is deliberate:
**C++ implements only "constraints → diffusion-model input"**; every
post-processing step (motion-representation inverse, motion correction,
SOMA 30 → 77 expansion, NPZ/BVH/CSV/MuJoCo/AMASS/SMPL-X export) is the
upstream Python code vendored as-is.

Status: **complete** — release-validated and pushed to `origin/main`: functional
snapshot `006da64`, the release-validation commit, the post-audit fix commits, and
the issue #1 audit-fix commits. Which validation result was measured on which tree
is listed in docs/ACCEPTANCE.md §13.1; results that were never re-run are marked as
such there instead of being announced.
This file records the final architecture, the task board outcome (T1–T11),
evidence pointers and the deviations from the original plan. Feature-level
status is in [docs/FEATURE_PARITY.md](FEATURE_PARITY.md); user docs in
[README.md](../README.md), [docs/USAGE.md](USAGE.md),
[docs/BUILD.md](BUILD.md); vendoring in [docs/PARITY.md](PARITY.md) and
[docs/PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md); normative constraint
semantics in [docs/CONSTRAINT_INPUT_SPEC.md](CONSTRAINT_INPUT_SPEC.md).

## Architecture overview

```text
text prompt / precomputed LLM2Vec embedding
        │
        ▼
kimodo.cpp sampler (ggml backend, existing code + T8 changes)
  ├─ src/constraint/                     [new, no ggml dependency]
  │    constraints.json ──> 7 constraint types (T5)
  │    skeleton data + exact upstream FK, 4 skeletons (T4)
  │    create_conditions(): observed/mask, normalized (T5)
  │    contract: observed[T,D], mask[T,D], D = 9 + 12*J
  ├─ CFG: nocfg / regular / separated (T8), DDIM sampling, pad mask
  └─ outputs: features.f32 [T,D] f32 LE + meta.json (unnormalized)
        │
        ▼
python/  (vendored upstream, unchanged math)
  kimodo/*            motion_rep inverse, skeleton 30→77, postprocess,
                      MotionCorrection extension, exports, sanitize, meta
  kimodo_plus/*       subprocess bridge, generate/convert CLIs, models,
                      inverse → postprocess → 77 expansion → exports
```

Key contracts (all implemented):

- C++ never implements the motion-representation inverse, post-processing or
  exporters. It emits raw (unnormalized) features `[T, D]` plus the decoded
  local rotations / root positions for the legacy path.
- `src/constraint/` is pure C++23 and builds without ggml; the root
  `CMakeLists.txt` adds it unconditionally.
- Parity is checked by `tests/parity/`: a torch-CPU reference generated from the
  vendored upstream modules plus an independent numpy oracle, versus
  `kmd-constraint-dump` output for the 4 skeletons × demo/synthetic constraints,
  observed/FK tolerances 1e-5, mask bit-identical; RNG state is never expected
  to match between C++ and PyTorch (deterministic noise is injectable).

## Final task status (T1–T11)

Task board ids are authoritative; role names below are the planned agents.

| Task | Agent | Outcome | Evidence pointer |
|---|---|---|---|
| T1 | `prep` | Toolchain verified on aarch64 (GCC 13.3, CMake 4.5.1, Ninja, Python 3.12, torch 2.2 CPU); ggml submodule pinned at `8c63e709…`; Release/Debug builds; MotionCorrection pybind11 builds on aarch64; all GGUFs downloaded and sha256-verified via hf-mirror (8B Q8_0 text bundle + tokenizer + SOMA + G1 + SMPLX motion GGUFs); upstream reference fixtures generated for the SMPLX-zero-embedding case. | docs/BUILD.md §2/§7, docs/PARITY_VENDOR_LOG.md §5.3 |
| T2 | `analyst` | Complete upstream constraint/FK/conditioning/CFG/denoiser/postprocess/export analysis; normative `CONSTRAINT_INPUT_SPEC.md`; initial `FEATURE_PARITY.md` (140 rows) and `PARITY.md` policy + independent numpy oracle `docs/ref_conditioning.py`. | docs/CONSTRAINT_INPUT_SPEC.md, docs/FEATURE_PARITY.md, docs/ref_conditioning.py |
| T3 | `scaffold` | Repo skeleton (dirs, assets/provenance, .gitignore, docs/PLAN.md); root CMake wiring with the constraint module added unconditionally; configure verified with empty `ggml/`. | assets/README.md, CMakeLists.txt, verified no-ggml build |
| T4 | `cxx-core-1` | `src/constraint/`: math3d, skeleton data for 4 skeletons (generated from vendored assets), exact FK port (incl. rest-pose trap), upstream golden FK tests; `tools/gen_skeleton_data.py`, `tools/gen_fk_golden.py`. | kimodo-constraint-{math,skeleton,fk}-test; tests/constraint/data |
| T5 | `cxx-core-2` | `src/constraint/`: constraints JSON for all 7 types, EE expansion, SOMA 30↔77, conditioning observed/mask with exact dedup/normalization semantics, `crop_move`, `kmd-constraint-dump`; conditioning goldens (`tools/gen_conditioning_golden.py`). | kimodo-constraint-{json,conditioning,conditioning-golden,dump}-test; verified parity CLI |
| T6 | `py-vendor` | Vendored upstream Python subset (36 files) + `MotionCorrection` extension (aarch64 sse2neon shim), SPDX preserved; `python/pyproject.toml`; smoke suite + numeric evidence; vendoring audit log. | python/README.md, python/SMOKE_TEST.md, docs/PARITY_VENDOR_LOG.md, python/VENDOR_MANIFEST.sha256 |
| T7 | `py-bridge` | `python/kimodo_plus/**`: C++ subprocess backend with CLI capability probing, inverse→postprocess→30→77→exports orchestration, upstream-parameter generate CLI + motion-convert CLI, model registry; bridge tests incl. feature-replay and real-binary fixtures. | python/README_BRIDGE.md; python/tests/test_10_*.py; `kimodo-plus-generate --help` |
| T8 | `cxx-integration` | Constraint-conditioned sampling wired into the existing sampler; CFG nocfg/regular/separated; per-sample frames + attention padding mask; first_heading_angle; batched feature API (C++ and ABI-additive C API); CLI `--constraints/--features-out/--condition-out/--stats-out`; weight-free integration tests. T8b adds the upstream `_multiprompt` flag mode: repeatable `--text`/`--prompt`, `--prompts-file`, `--multi-prompt`, per-segment `--num-frames`, `--num-transition-frames`, per-segment constraint cropping via T5 `crop_move`, `generate_*_features_sequence` C++ API, multi-prompt meta fields, and the nb==1 blend parity fix (`sequence_transition_alpha`). | src/{model,denoiser,diffusion,generate}.cpp, src/sequence.cpp, include/kimodo/*; kimodo-integration-* tests incl sequence/multiprompt; t8 CLI verified |
| T9 | `parity-tests` | Independent parity harness: `gen_reference.py` (30 deterministic cases vs vendored upstream + numpy oracle), `compare.py` (C++ CLI element-wise vs both references, T5 golden recomputation, CLI error/edge paths), `verify_pipeline.py` (Python pipeline parity), `run_parity.sh`, generated `REPORT.md`/`results.json`. | tests/parity/README.md, tests/parity/REPORT.md, tests/parity/out/results.json |
| T10 | `docs` | README rewritten for kimodo.cpp-plus; new docs/USAGE.md + docs/BUILD.md; FEATURE_PARITY finalized (summary counts, every row with implementation/status/evidence, limitations); PARITY finalized/merged with the vendor log; PLAN final status; Implementation-status section appended to the spec. | README.md, docs/{USAGE,BUILD,FEATURE_PARITY,PARITY,PLAN}.md |
| T11 | `integrator` / `integrator-2` | Final integration (completed): public-release hygiene (license/NOTICE, no internal paths/secrets/weights), clean Release + Debug builds, full Release **40/40** + Debug **40/40** ctests with real-weight fixtures (only the host-blocked llm-text-session fixture test excluded), parity harness 83/83, Python 192 passed / 5 skipped, real-GGUF text→motion end-to-end with constraints + multi-prompt + post-processing + exports (E1–E5 re-measured), no-GGML build 18/18, commit & push, acceptance report. Shipped as functional snapshot `006da64` + release-validation commit on `main` (no force-push). | [docs/ACCEPTANCE.md](ACCEPTANCE.md), tests/parity/REPORT.md, this file §Final verification |

## Integration order (as executed)

1. **Phase A (parallel):** T1 environment/models; T2 spec; T3 scaffolding.
2. **Phase B (parallel):** T4 (FK/data) and T6 (Python vendoring). Then T5
   (constraints + conditioning) after T4, and T7 (bridge/CLIs) after T6.
3. **Phase C:** T8 (sampling/CFG/API/CLI integration) once T4 + T5 headers and
   `kmd-constraint-dump` existed; T9 (parity suite) after T5, T6 and T8.
4. **Phase D:** T10 documentation; T11 final build, full test sweep, real-model
   end-to-end, commit & push.

Hand-off guardrails that were respected: constraint-module authors did not edit
existing `src/*.cpp`, `include/**` or the root `CMakeLists.txt`; Python authors
did not edit `src/`; no agent committed to git.

## Final verification snapshot

Full evidence and commands: [docs/ACCEPTANCE.md](ACCEPTANCE.md).

Release validation on the audit-fix tree `a651fbb` (before the issue #1 audit): clean
Release build (exit 0), `ctest -E 'llm-text-session'` **43/43 pass** (44 registered,
only the host-blocked `kimodo-llm-text-session-cpu` excluded), parity harness
**83/83 with zero skips** (strict skip policy), `python -m pytest python/tests -q`
**199 passed / 5 skipped** (99.1 s), no-GGML build **18/18** (skip-77 for the
model-dependent C API test). The Debug assert build was not re-run afterwards; see
docs/ACCEPTANCE.md §3.2. Re-validation of the issue #1 audit-fix tree (2026-12-18):
parity harness **86/86 top-level checks with zero skips** (committed report),
`ctest -R 'constraint|integration'` **38 passed / 1 skipped** of 39, no-GGML ctest
**20 passed / 1 skipped** of 21, Python **253 passed / 5 skipped** (91.3 s); the
full weight-fixture matrix, the Debug sweep and the real-model end-to-end runs were
not re-run on that tree (docs/ACCEPTANCE.md §13.1).

Model-free / always runnable (on the aarch64 development host):

- `ctest -R 'constraint|integration'`: **38 passed / 1 skipped** of 39 registered on
  the issue #1 audit-fix tree (constraint-module tests plus the
  sampler/CFG/padding/feature-contract/CLI/sequence tests, including the T8b
  `kimodo-integration-sequence-test`, the multi-prompt CLI argument tests and the
  audit regressions; the skip is the real-weight gated
  `kimodo-integration-multiprompt-e2e`).
- `tests/parity/run_parity.sh`: **86/86 top-level checks PASS**, exit 0, zero
  skipped (strict skip policy; 1410 individual assertions) — C++ vs vendored-
  upstream + numpy-oracle conditioning parity over 30 cases (observed raw
  ≤ 4.77e-07, normalized ≤ 8.64e-07, FK ≤ 4.77e-07, mask bit-identical), 120
  `crop_move` per-segment crops against upstream Python, T5 golden recomputation
  (21/21 exact), CLI error/edge paths (30/30), Python pipeline (83 sub-checks),
  phase-2 static parity (31 sub-checks: cosine schedule bit-identical to torch on
  all released step counts, DDIM ≤ 1.49e-08, CFG construction exact) and the
  real-GGUF feature pipeline (85 sub-checks). Committed report:
  `tests/parity/REPORT.md` + `tests/parity/results.json`.
- `python -m pytest python/tests -q`: **253 passed, 5 skipped in 91.3 s**
  (vendored stack + bridge suite; the skips are documented optional-dependency
  cases; report in python/SMOKE_TEST.md, final run recorded in
  docs/ACCEPTANCE.md).
- `kmd-constraint-dump`, `kmd-generate --help`, `python -m kimodo_plus.generate
  --help`, `python -m kimodo_plus.convert --help` verified.

Host-level real-model evidence (aarch64 CPU, local converted weights):

- real motion-GGUF → `features.f32` + `meta.json` (embedding path);
- real **text-prompt** path: 8B LLM2Vec Q8_0 monolith (chunked streamed layers)
  → generation with constraints; LLM2Vec encode + 151-frame/2-step run in 63 s;
- C++ `--constraints --condition-out` buffers bit-identical to
  `kmd-constraint-dump` for the same stats/input (SOMA/SMPLX/G1);
- features → inverse → `MotionCorrection` post-processing → SOMA 30→77 →
  Kimodo NPZ / AMASS NPZ / SOMA BVH / G1 CSV / demo example dirs, incl. a real
  binary through the Python bridge; constraint error after post-processing is
  mm-level (SOMA EE: 136 mm → 1.97 mm; SMPLX root2d: 284 mm → 36.5 mm);
- multi-prompt (segment) generation with user constraints, text and embedding
  paths: meta/segment bookkeeping correct, smooth seams, 1-segment multi-prompt
  bit-identical to the single-prompt constrained run.

Remaining (see docs/ACCEPTANCE.md §9):

- `kimodo-llm-text-session-cpu` / `kimodo-llm-*-parity` need a captured 8B
  LLM2Vec reference fixture (≥16 GB RAM / GPU capture) — not feasible on the
  11 GB CPU development host; the native text path is covered end-to-end instead.
- Per-segment post-processing of multi-prompt runs is Python-only (C++ cannot
  run the MotionCorrection extension); per-segment postprocess remains the
  Python orchestration option.

## Deviations from the original plan

| Planned | Actual | Reason |
|---|---|---|
| Optional `KIMODO_CONSTRAINT_ONLY` CMake option | Not added | Configure already succeeds with an empty `ggml/`; documented in docs/BUILD.md instead. |
| Multi-prompt with user constraints in C++ | Implemented in T8b: upstream `_multiprompt` loop with per-segment `crop_move`, transition conditions, translate/blend, repeatable prompt flags, multi-prompt meta and the nb==1 blend parity fix | Follow-up completed after the T8 hand-off; per-segment postprocess (upstream `post_processing=True`) remains Python-only |
| Exact upstream text-mask toggle | Retained baseline equivalent (text padded to the GGUF token count) | Released configs behave equivalently; no fixture exercises the toggle (FEATURE_PARITY D11). |
| Real-weight text E2E during development | Completed in T11 (all GGUFs downloaded and sha256-verified; text + multi-prompt E2E in docs/ACCEPTANCE.md) | The 8B text bundle download completed after the throttled-network period; text path is now part of the acceptance run. |
| Upstream demo/metrics/benchmark/TMR ported | Not ported (`N/A`) | Out of scope: the project targets runtime/post-processing parity; kimodo.cpp's own Go demo is retained. |
