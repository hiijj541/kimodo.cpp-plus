# Upstream feature parity (final status): nv-tlabs/kimodo vs kimodo.cpp-plus

Status: **finalized by T10**. This is the acceptance artifact for the plus project: the
T2 analyst inventory is kept row-for-row, and every row now records the final
implementation location, status and test evidence. No rows were deleted; new
upstream features discovered later must be appended to the matching section.

Columns:

- **ID / feature / upstream (file:line) / semantics** — unchanged from the T2 inventory.
- **baseline** — whether kimodo.cpp commit `75ed52d` already had the feature.
- **final status** — one of:
  - `IMPLEMENTED (C++)` — implemented in this repository's C++ code;
  - `PORTED (Python)` — vendored upstream Python (unchanged math) or the new
    `kimodo_plus` bridge built on it;
  - `RETAINED` — inherited from the kimodo.cpp baseline (possibly extended);
  - `PARTIAL` — implemented, with a documented remaining gap;
  - `N/A` — intentionally not ported (inventory only);
  - `EXTRA` — present in this repository but **not** an upstream feature (never
    claimed as upstream parity);
  plus the final implementation location and the test evidence. C++ test names are
  `ctest` names; Python tests live under `python/tests/`; the independent C++ vs
  upstream-Python parity harness is `tests/parity/`.

Verification conventions:

- C++ constraint-module tests: `kimodo-constraint-{math,skeleton,fk,json,conditioning,conditioning-golden,dump}-test`
  (model-free; `ctest -R constraint`).
- C++ sampler/feature tests: `kimodo-integration-*` (model-free; `ctest -R integration`).
- Python: `python/tests/test_*.py` (vendored stack + `kimodo_plus` bridge); numeric
  smoke/evidence in `python/SMOKE_TEST.md`.
- Independent C++ vs upstream-Python parity: `tests/parity/gen_reference.py`,
  `tests/parity/compare.py`, `tests/parity/verify_pipeline.py`, driven by
  `tests/parity/run_parity.sh`; generated evidence in `tests/parity/REPORT.md`.
- **Weight-dependent** tests (real GGUF/fixtures) are marked as such and are not
  runnable on a model-free checkout. The final real-weight end-to-end acceptance run
  is T11 (see §15).

## 0. Final status summary

| Area | Rows | implemented | ported (Python) | retained baseline | partial | N/A | extra |
|---|---:|---:|---:|---:|---:|---:|---:|
| Text and prompt conditioning | 8 | 3 | 3 | 1 | 0 | 1 | 0 |
| Generation parameters and batching | 12 | 7 | 2 | 2 | 1 | 0 | 0 |
| generate CLI parameters | 15 | 14 | 0 | 0 | 1 | 0 | 0 |
| Constraints (core plus feature) | 23 | 17 | 1 | 2 | 2 | 1 | 0 |
| Skeletons and kinematics | 12 | 5 | 3 | 4 | 0 | 0 | 0 |
| Motion representation | 12 | 0 | 9 | 2 | 0 | 1 | 0 |
| Diffusion / denoiser / CFG | 13 | 4 | 0 | 8 | 1 | 0 | 0 |
| Sampling flows | 6 | 3 | 1 | 2 | 0 | 0 | 0 |
| Post-processing | 10 | 1 | 8 | 0 | 1 | 0 | 0 |
| Exports and conversion | 15 | 0 | 12 | 1 | 0 | 1 | 1 |
| Tooling / utilities / assets | 14 | 0 | 2 | 3 | 1 | 8 | 0 |
| **Total** | **140** | **54** | **41** | **25** | **7** | **12** | **1** |

Reading the counts: the only intentional gaps are upstream features that are
demo/UI/metrics/training-only (`N/A`), the `PARTIAL` runtime areas documented in §15
(per-segment multi-prompt post-processing, the equivalent feature-space transition
reconstruction K17, exact `use_text_mask` handling D11, and two CLI/helper parameter
rows), and the `RETAINED` rows inherited from kimodo.cpp. All 23 constraint rows
(K1–K23), all conditioning/sampling/CFG rows (D/F), and all post-processing/export
rows carry named tests. The 23 constraint rows break down as 17 implemented, 1
ported (K18), 2 retained baseline (K22, K23), 2 partial by design (K15
shared-batch-only batched conditioning, K17 transition reconstruction) and 1 N/A
(K19). Multi-prompt with user constraints is
implemented in C++ since T8b (rows T5/F3/G8 updated).

---

## 1. Text and prompt conditioning

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| T1 | LLM2Vec text encoder | kimodo/model/llm2vec/llm2vec_wrapper.py:13-97; llm2vec/llm2vec.py | Meta-Llama-3-8B LLM2Vec + PEFT, bidirectional, returns [B,1,4096] pooled embedding + lengths=1 | YES: reimplemented natively in C++ (src/llm_text_encoder.cpp, 598 lines; llm_tokenizer.cpp; scripts/convert_llm2vec_*.py converts bundle; src/pack_text.cpp) | RETAINED (kimodo.cpp): native C++ LLM2Vec encoder src/llm_text_encoder.cpp + src/llm_tokenizer.cpp; weight-dependent parity tests kimodo-llm-{layer,final-norm,embedding,text-session}-parity exist but need captured 8B LLM2Vec reference fixtures (not feasible on the CPU-only 11 GB host); the native text path itself is verified end-to-end against the real monolithic text bundle in the T11 acceptance run (docs/ACCEPTANCE.md §3.2/§6.2). |
| T2 | Text encoder device options (api/local/fp32) | kimodo/model/load_model.py:22-105; model/text_encoder_api.py | remote Gradio text encoder or local; bf16 default | PARTIAL: baseline only native GGUF text bundle; no remote API | N/A (not ported): upstream remote text-encoder API (Gradio) and api/local/fp32 device options are not part of the plus runtime; local native GGUF text bundle (or precomputed embedding) is used instead. Documented in README/USAGE. |
| T3 | Precomputed embedding input | kimodo/model/kimodo_model.py:562-601 (text_feat arg) | run denoiser directly on a [1,4096] embedding | YES: kimodo.hpp:34 generate_embedding; capi kimodo_generate_embedding; src/sample_embedding.cpp | IMPLEMENTED (baseline + T8): embedding input model::generate_embedding / C API kimodo_generate_embedding; extended to constraints via src/model.cpp:363 generate_embedding_features, :645 generate_embedding_with_constraints and src/capi.cpp:191 kimodo_generate_features. Tests: kimodo-integration-capi-features-test; verified end-to-end on host via Python bridge --embedding (SMPLX/SOMA real GGUFs). |
| T4 | Single prompt -> motion | kimodo_model.py:380-560 | one prompt, one sample | YES: model.cpp:53 generate_text; src/generate.cpp | IMPLEMENTED (baseline + T8 CLI): src/model.cpp generate_text / generate_text_features, src/generate.cpp kmd-generate. Tests: kimodo-generate-smoke (weight-dependent), kimodo-integration-cli-constraint-test, kmd-generate --help; host-verified kmd-generate runs (embedding path). |
| T5 | Multi-prompt with transitions | kimodo_model.py:123-378 (_multiprompt); scripts/generate.py:20-128 | per-segment generation, transition constraints from previous output, overlap blending, translate to origin | PARTIAL: model.cpp:120 generate_text_sequence + denoiser.cpp:505 + sequence.cpp implement the no-user-constraint version (feature-space condition_row transition; nb==1 blend differs) | IMPLEMENTED (T8b): upstream `_multiprompt` loop in C++ (`model.generate_*_features_sequence` + `sequence.cpp` detail sampler): per-segment constraint `crop_move`, transition conditions from the generated tail, translate_2d + mask clear, `alpha = linspace(1,0,nb)` blend (nb==1 fixed), stitched length = `sum(segments)`. Flag mode: repeatable `--text`/`--prompt`, `--prompts-file`, `--multi-prompt`, per-segment `--num-frames`, `--num-transition-frames`, multi-prompt meta fields. Tests: `kimodo-integration-sequence-test`, `kimodo-integration-multiprompt-e2e` (real SOMA weights); a 1-segment sequence is bit-identical to single-prompt constrained generation. |
| T6 | Prompt sanitization | kimodo/sanitize.py:6-74 | strip/collapse/capitalize/append period | NO (baseline passes prompt bytes to tokenizer) | PORTED (Python): python/kimodo/sanitize.py (byte-identical upstream, used by kimodo_plus.generate). Tests: python/tests/test_04_misc.py, test_10_generate_cli.py (sanitize / --no-sanitize). |
| T7 | Prompt from meta.json / --input_folder | kimodo/meta.py:13-80; scripts/generate.py:239-273 | read text/duration(s), override generation params | NO | PORTED (Python): python/kimodo/meta.py + kimodo_plus.generate --input_folder. Test: python/tests/test_10_generate_cli.py::test_cli_input_folder. |
| T8 | Empty prompt handling | kimodo_model.py:591-599 | empty text -> zero embedding, text length 0 | PARTIAL: baseline tokenizer/encoder behavior for empty string unverified | PORTED/PARTIAL: prompt sanitization covers empty prompts (upstream sanitize.py); C++ empty-text path is the baseline encoder path. No dedicated upstream empty-prompt fixture; covered indirectly by sanitizer tests (python/tests/test_04_misc.py). |

## 2. Generation parameters and batching

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| G1 | num_frames int or list | kimodo_model.py:473-499 | per-sample lengths, pad mask, max length | PARTIAL: single frames per call; sequence API has per-segment frames (uniform batch) | IMPLEMENTED (T8): feature_options.frames_per_sample + per-sample lengths in src/model.cpp generate_*_features (resolve_frame_counts); CLI --num-frames N[,N...]. Tests: kimodo-integration-features-json-test, kimodo-integration-padding-test, kimodo-integration-capi-features-test. |
| G2 | num_samples | kimodo_model.py:424, 474-507; demo/generation.py | batch of independent samples (same prompt, different noise/seed stream) | NO (model API single-sample) | IMPLEMENTED (T8): model features API, C API kimodo_feature_options.num_samples, CLI --num-samples; multi-sample naming features_XX.f32/meta_XX.json. Tests: kimodo-integration-capi-features-test, kimodo-integration-cli-constraint-test, python/tests/test_10_generate_cli.py::test_cli_features_multi_sample. |
| G3 | seed | tools.py:305-313 seed_everything; model.cpp:88 mt19937_64 | reproducible sampling | YES: seed parameter in all model APIs | RETAINED + EXTENDED: seed plumbed everywhere (model APIs, feature_options.seed, C API, CLI, Python CLI); RNG is C++ mt19937_64 (NOT torch Philox, so equal seeds are not bit-identical). Deterministic replay via --noise-file / feature_options.initial_noise. Tests: kimodo-integration-features-json-test (noise contract), CLI help. |
| G4 | diffusion_steps (DDIM steps) | kimodo_model.py:494; diffusion.py:50-58 | subsample 1000-step cosine schedule | YES: diffusion.cpp make_cosine_schedule; steps validated 1..1000 | RETAINED + FIX: src/diffusion.cpp:76 make_cosine_schedule + space_timesteps (round-half-even fix per spec 8.10b); steps 1..1000. Tests: kimodo-integration-schedule-test (expected values generated from PyTorch), kimodo-diffusion-test. |
| G5 | cfg_type nocfg/regular/separated | model/cfg.py:10-133 | guidance modes | PARTIAL: separated only (denoiser.cpp:456-483 exact for full-length batches) | IMPLEMENTED (T8): src/diffusion.cpp:226 reduce_cfg + make_cfg_batch support nocfg/regular/separated with upstream batch layout; src/denoiser.cpp:480 run_cfg_denoiser_conditioned. Tests: kimodo-integration-cfg-test, CLI WILL_FAIL rule tests (bad/nocfg/separated weights). |
| G6 | cfg_weight float or (text,constraint) | cfg.py:39-133; scripts/generate.py:177-236 | 1 or 2 weights; CLI/meta resolution | PARTIAL: API exposes text_cfg + constraint_cfg floats; CLI hardcodes 2.0/2.0 | IMPLEMENTED (T8): text/constraint CFG weights in feature_options, C API, CLI --cfg-weight/--text-cfg/--constraint-cfg with upstream resolution rules (src/generate.cpp:322 resolve_cfg). Tests: kimodo-integration-cli-{bad-cfg-type,nocfg-weights,separated-single-weight}-test; python/tests/test_10_generate_cli.py (CFG matrix). |
| G7 | first_heading_angle | kimodo_model.py:255-263, 501-507; backbone.py:188-208 | initial heading radians; cos/sin token | PARTIAL: heading input exists in denoiser graph (denoiser.cpp:366-369, 313-316) and sequence transitions; no API/CLI parameter and single-prompt always 0 | IMPLEMENTED (T8): feature_options.first_heading_angle, model APIs generate_*_with_constraints, C API first_heading_angle/has_first_heading_angle, CLI --first-heading-angle, Python CLI --first_heading_angle. Tests: kimodo-integration-features-json-test, kimodo-integration-capi-features-test, kmd-generate --help. |
| G8 | num_transition_frames | kimodo_model.py:135, 187-196 | overlap frames between prompts | YES (sequence API transition parameter), differs for nb==1 (spec 8.6) | IMPLEMENTED (T8b): `--num-transition-frames` (default 5, range 1..60, must be shorter than every following segment) in multi-prompt flag mode; nb==1 now matches upstream `linspace(1,0,1) == [1]` (the pre-T8b 0.5/0.5 blend was a parity bug). Unit test `kimodo-integration-sequence-test`; `--num-transition-frames 1` E2E run in T11 acceptance. |
| G9 | post_processing flag + root_margin | kimodo_model.py:395-396, 540-551; postprocess.py:186 | enable postprocess, margin 0.04 | NO | PORTED (Python): python/kimodo/postprocess.py + MotionCorrection; kimodo_plus.generate --no-postprocess/--root-margin/--contact-threshold and upstream default rule (ON except G1). Tests: python/tests/test_09_postprocess.py, test_10_pipeline.py, test_10_generate_cli.py. |
| G10 | model selection / registry | model/registry.py:15-139; model/load_model.py:108-215 | model names -> HF repos, skeleton metadata | PARTIAL: baseline takes explicit GGUF paths; scripts/download_gguf_weights.py maps friendly names | PORTED (Python): python/kimodo_plus/models.py reproduces the upstream model-name registry + local GGUF discovery; explicit paths still supported. Tests: python/tests/test_10_models.py. |
| G11 | probe/CLI parameter matrix | scripts/generate.py:20-128 | see section 3 | see section 3 | IMPLEMENTED (Python CLI): kimodo-plus-generate mirrors the upstream generate.py parameter surface (C1–C15) and documents plus extensions. Tests: python/tests/test_10_generate_cli.py (parser surface/defaults). |
| G12 | random heading canonicalization helpers | reps/base.py:382-470 (rotate_to, translate_2d, canonicalize, random heading) | training-time canonicalization; translate_2d also used by multiprompt | PARTIAL: translate_2d equivalent code exists inline in sequence.cpp (root xz shift) | PARTIAL/EXTRA: translate_2d equivalent retained inline in src/sequence.cpp for multiprompt root shift; other canonicalization helpers are training-only (N/A for inference). Vendored Python reps/base helpers are available via python/kimodo. |

## 3. generate CLI (kimodo_gen / python -m kimodo.scripts.generate)

Upstream parameters (scripts/generate.py:20-128). "plus CLI" = T7
python/kimodo_plus CLI (or C++ --flags where noted).

| ID | parameter | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|
| C1 | prompt (positional) | text; multiple prompts separated by periods | PARTIAL: src/generate.cpp takes a prompt file argument | IMPLEMENTED (Python CLI): positional prompt(s), period-separated; sanitized upstream-style. Test: python/tests/test_10_generate_cli.py (prompt splitting/sanitize). |
| C2 | --model | model name/version (default latest kimodo-soma-rp) | PARTIAL: explicit GGUF paths | IMPLEMENTED (Python CLI): --model with upstream registry + aliases; .gguf path accepted. Tests: test_10_models.py, test_10_generate_cli.py. |
| C3 | --duration "5.0" or "5.0 4.0" | seconds per prompt; frames = int(duration*fps) | PARTIAL: frames given directly | IMPLEMENTED (Python CLI): --duration '5.0' or per-prompt '3 2'; frames = int(duration*fps) upstream rule. Test: test_10_generate_cli.py::test_cli_multi_prompt and duration helpers. |
| C4 | --num_samples | number of variations | NO | IMPLEMENTED: --num_samples forwarded to C++ --num-samples; multi-sample output naming. Test: test_10_generate_cli.py::test_cli_features_multi_sample. |
| C5 | --diffusion_steps | default 100 | YES via API, no CLI flag in generate.cpp | IMPLEMENTED: --diffusion_steps forwarded as --steps. Test: test_10_generate_cli.py (dry-run/forwarding). |
| C6 | --num_transition_frames | default 5 | YES in sequence API (hardcoded in CLI) | PARTIAL: --num_transition_frames accepted for CLI parity; used by the legacy sequence backend only, not by the single-prompt constraint path. Test: parser surface test. |
| C7 | --constraints PATH | constraints JSON | NO | IMPLEMENTED (C++ + Python): --constraints in kmd-generate (conditioning built in src/model.cpp:599 build_constraint_condition) and kimodo-plus-generate (also used for Python post-processing). Tests: kimodo-integration-cli-constraint-test, kimodo-integration-constraint-features-test, test_10_pipeline.py, test_10_generate_cli.py; host parity: C++ --condition-out == kmd-constraint-dump (bit-identical). |
| C8 | --output stem | NPZ/AMASS/CSV/BVH stem, multi-sample folder | PARTIAL: baseline writes raw f32 dir | IMPLEMENTED (Python): --output stem, single file vs multi-sample folder naming, per-format paths (kimodo_plus.motion.save_outputs). Tests: test_10_pipeline.py, test_10_generate_cli.py. |
| C9 | --save_example_dir | demo-compatible example folder (motion.npz, constraints.json, meta.json) | NO | IMPLEMENTED (Python): --save_example_dir writes motion.npz + constraints.json + meta.json (upstream payload). Tests: test_10_pipeline.py, test_10_generate_cli.py; host-verified via --features replay. |
| C10 | --bvh, --bvh_standard_tpose | SOMA BVH export | PARTIAL/EXTRA: scripts/export_bvh.py writes a 30-joint BVH from f32 buffers (not upstream format; no bvhio/standard tpose) | IMPLEMENTED (Python, ported): --bvh / --bvh_standard_tpose via vendored kimodo.exports.bvh (needs bvhio). Tests: test_08_exports.py (BVH round-trip), test_10_pipeline.py; host-verified BVH export via --features replay. |
| C11 | --no-postprocess | disable postprocess | NO (no postprocess at all) | IMPLEMENTED (Python): --no-postprocess; extension-missing degradation tested. Tests: test_09_postprocess.py, test_10_generate_cli.py. |
| C12 | --seed | reproducible seed | YES via API | IMPLEMENTED: --seed (upstream seed_everything + C++ --seed); prints effective seed when omitted. Tests: test_10_generate_cli.py, backend tests. |
| C13 | --input_folder | load meta.json (+constraints.json) generation settings | NO | IMPLEMENTED (Python): --input_folder reads meta.json + default constraints.json. Test: test_10_generate_cli.py::test_cli_input_folder. |
| C14 | --cfg_type / --cfg_weight | guidance mode/weights | PARTIAL (hardcoded separated 2/2) | IMPLEMENTED: --cfg_type/--cfg_weight with upstream resolve_cfg_kwargs semantics (explicit CLI > meta). Tests: test_10_generate_cli.py (CFG resolution matrix); C++ side kimodo-integration-cfg-test. |
| C15 | resolved CFG from meta.json | cfg enabled/text_weight/constraint_weight | NO | IMPLEMENTED (Python): meta.json cfg fallback ({enabled:false} -> nocfg, else separated weights). Test: test_10_generate_cli.py. |

## 4. Constraints (core plus feature)

Reference: docs/CONSTRAINT_INPUT_SPEC.md. Upstream root: kimodo/constraints.py,
kimodo/motion_rep/conditioning.py, kimodo/motion_rep/reps/kimodo_motionrep.py.

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| K1 | constraints JSON schema + loader | constraints.py:555-592 | 7 types, fields, from_dict | NO | IMPLEMENTED (C++, T5): src/constraint/constraints_json.cpp parse_constraints_json/load_constraints_lst (7 types, fields, coverage of upstream schema). Tests: kimodo-constraint-json-test; T9 parity error/edge paths; host-verified C++ constraints run. |
| K2 | root2d (dense path + waypoints + optional global heading) | constraints.py:75-179 | smooth_root_2d xz (+ heading) frames | NO | IMPLEMENTED (C++, T5): root2d parsing + resolution (JSON heading optional, smooth_root fallback not needed). Tests: kimodo-constraint-json-test, kimodo-constraint-conditioning-test, kimodo-constraint-conditioning-golden-test; T9 parity synthetic_all7_* + demo root_path/root_waypoints cases. |
| K3 | fullbody keyframes | constraints.py:182-325 | FK from local axis-angle + root pos; writes all-joint local positions, root xz/y, heading | NO | IMPLEMENTED (C++, T4+T5): fullbody from_dict via exact FK; all-joint local positions + root/heading writes. Tests: kimodo-constraint-fk-test, kimodo-constraint-conditioning-test/-golden; T9 demo full_body_keyframes cases (30/34/77). |
| K4 | left/right-hand, left/right-foot shorthand EE | constraints.py:515-553 | EE with fixed joint_names | NO | IMPLEMENTED (C++, T5): left/right hand/foot shorthand EE types with class-level joint_names. Tests: kimodo-constraint-conditioning-test/-golden; T9 demo EE cases all skeletons. |
| K5 | end-effector (base type, joint_names) | constraints.py:328-512 | arbitrary subset of 5 EE groups; positions of chain, rotations of chain heads | NO | IMPLEMENTED (C++, T5): base end-effector type with JSON joint_names (required) + EE expansion. Tests: kimodo-constraint-json-test, conditioning golden; T9 synthetic_all7_* cases (all skeletons). |
| K6 | EE name -> chain expansion | skeleton/base.py:135-173 | 5 PascalCase names, pos = chain, rot = chain head (+root) | NO (baseline end_effectors list is only first-of-chain for foot contact/tests) | IMPLEMENTED (C++, T4): skeleton_data.cpp end_effector_pos/rot_indices (upstream expand_joint_names order). Tests: kimodo-constraint-skeleton-test, fk-test; T9 parity FK indices verified. |
| K7 | axis-angle -> rotation matrix | geometry.py:53-77 | eps=1e-6 Rodrigues | NO in constraint module; decode path has matrix ops | IMPLEMENTED (C++, T4): src/constraint/math3d.hpp axis_angle_to_matrix (Rodrigues eps=1e-6). Tests: kimodo-constraint-math-test vs upstream goldens (tools/gen_fk_golden.py). |
| K8 | global heading from hips | feature_utils.py:110-125; constraints.py:50-54 | atan2(dz,-dx) -> [cos,sin] | PARTIAL: sequence.cpp:29 same formula inline | IMPLEMENTED (C++, T4): fk.cpp compute_heading_angle(s) + global-root (cos,sin). Tests: kimodo-constraint-fk-test vs upstream goldens; T9 parity fk-heading columns. |
| K9 | SOMA 30<->77 constraint conversion | constraints.py:17-35; definitions.py:246-262 | J dispatch, relaxed-hands fill / subset | NO (no 77 skeleton in baseline) | IMPLEMENTED (C++, T4+T5): skeleton_data.cpp soma77_to_soma30_rots / soma30_to_soma77_rots (+ relaxed-hands rest pose tables). Tests: kimodo-constraint-skeleton-test; T9 cross30to77_* and synthetic_cross77to30/30to77 cases. |
| K10 | FK (constraint poses) | skeleton/kinematics.py:15-184 | rest recenter, rel joints, level composition | PARTIAL: sequence.cpp:19-34 reconstructs feature rows with a custom FK; exact upstream FK absent | IMPLEMENTED (C++, T4): exact upstream FK port src/constraint/fk.cpp forward_kinematics(+_from_axis_angle) incl. rest-pose trap. Tests: kimodo-constraint-fk-test against upstream goldens (posed max diff 1.19e-7 per T2); T9 parity fk max_abs <= ~6e-7. |
| K11 | unique index/data gather (torch.unique + scatter) | conditioning.py:79-103 | sorted unique, last-write-wins | NO | IMPLEMENTED (C++, T5): conditioning.cpp gather semantics: torch.unique ascending rows + scatter so LAST duplicate occurrence wins (upstream first_idx name is misleading). Tests: kimodo-constraint-conditioning-test; T9 synthetic_duplicate_frames case PASS. |
| K12 | ConditionWriters (frames/joints writes) | conditioning.py:32-76 | component columns / stride writes | NO | IMPLEMENTED (C++, T5): ConditionWriters equivalents write_frames/write_joints (component cols + stride). Tests: kimodo-constraint-conditioning-test; T9 mask bit-identical on all 30 cases. |
| K13 | create_conditions (observed/mask [T,D]) | reps/kimodo_motionrep.py:267-327 | 5 feature blocks written in fixed order; normalize whole buffer | NO | IMPLEMENTED (C++, T5): conditioning.cpp create_conditions: 5 feature blocks in fixed order + whole-buffer normalization (never-written cells become normalize(0)). Tests: kimodo-constraint-conditioning-test + -golden-test; T9 30/30 conditioning cases PASS (max abs ~<=1e-6). |
| K14 | create_conditions_from_constraints | reps/base.py:540-549 | build dicts then conditions | NO | IMPLEMENTED (C++): conditioning.cpp build_constraint_condition_detailed / build_constraint_condition (parse+resolve+create_conditions); wired via src/model.cpp:599. Tests: kimodo-integration-constraint-features-test, kimodo-integration-cli-constraint-test. |
| K15 | batched wrapper (shared/per-sample) | reps/base.py:551-588 | T=max(lengths), repeat/stack | NO | PARTIAL (C++, T5): `create_conditions_batched_shared` + `build_constraint_condition_batched` implement the **shared** constraint-list batched form with per-sample lengths (T=max, repeat); CLI `--batch` uses it. The upstream per-sample **list-of-lists** constraint form is not implemented in C++ (documented; T11 review n4). Tests: kimodo-constraint-conditioning-test; T9 synthetic_batch_shared case PASS. |
| K16 | crop_move (constraint cropping for segments) | constraints.py:123-137, 261-270, 429-445 | keep/rebased segment constraints | NO | IMPLEMENTED (library, C++, T5): constraints_json.cpp crop_move(start,end) exact port. Wired into `generate_embedding/text_features_sequence` (T8b): full-sequence constraints are cropped per segment with T=segment_frames. Tests: kimodo-constraint-json-test; kimodo-integration-multiprompt-e2e (real SOMA, constraints cropped per segment); T9 parity section 1b (120 crops vs upstream `<class>.crop_move` on all four skeletons + 4 cross-skeleton rejections). |
| K17 | transition constraints from previous output | kimodo_model.py:187-243 | FullBody + EE built from inverse(previous tail) | PARTIAL: sequence.cpp prepare_sequence_transition reconstructs an equivalent feature-space condition (no constraint objects; differences documented) | PARTIAL (by design, T8b): the C++ multiprompt loop keeps the equivalent feature-space reconstruction (`prepare_sequence_transition`) instead of rebuilding upstream constraint objects; the resulting observed/mask/heading are fixture-verified (`kimodo-multiprompt-fixture-parity` when a fixture dir is supplied) and the stitched output is deterministic + seam-checked in `kimodo-integration-multiprompt-e2e`. |
| K18 | constraints save/load round-trip | constraints.py:595-625; get_save_info | serialize constraints to JSON | NO | PORTED (Python): python/kimodo/constraints.py save_constraints_lst/get_save_info. Tests: python/tests/test_06_constraints.py (round-trip 3.4e-6). |
| K19 | foot-contact constraints | docs key_concepts/constraints.md:30 | trained-for but NOT exposed in API/demo | NO | N/A: foot-contact constraints are trained-for but not exposed by the upstream API/demo; not implemented by design (same as upstream public surface). |
| K20 | 3-component smooth_root_2d quirk | constraints.py:92-93,200-201,355-356 | slices [0,1] | NO | IMPLEMENTED (C++, T5): 3-component smooth_root_2d sliced with columns [0,1] exactly like upstream + warning. Tests: kimodo-constraint-json-test, conditioning test; T9 synthetic_smooth_root_3comp_quirk PASS. |
| K21 | normalization (mean/std, eps 1e-5) | motion_rep/stats.py:93-101 | (x-m)/sqrt(s^2+1e-5) | PARTIAL: decode path uses same unnormalize formula (motion_decode.cpp, motion_rep.cpp); no constraint normalization | IMPLEMENTED (C++, T5): normalization (x-mean)/sqrt(std^2+1e-5), f32. Tests: kimodo-constraint-conditioning-golden-test; T9 normalized cases PASS vs upstream. |
| K22 | GGUF stats keys | (checkpoint; consumed by baseline) | stats.global_root/body/local_root mean/std | YES: model.cpp:97-102, denoiser.cpp:427-431 | RETAINED: stats.* mean/std read from motion GGUF in src/model.cpp + src/denoiser.cpp; exposed via motion_statistics and --stats-out. Test: kimodo-ggml-weights-test (weight-dependent); host-verified stats JSON from real SMPLX/SOMA GGUFs. |
| K23 | feature layout D = 9+12J | reps/kimodo_motionrep.py:51-66 | block order/slices | YES: baseline skeleton.hpp motion_dim(); decode uses same layout | RETAINED + EXTENDED: feature layout D=9+12J shared by C++ decode (src/motion_decode.cpp / motion_rep.cpp) and constraint layout (conditioning.hpp motion_feature_layout). Tests: kimodo-decode-test (weights), kimodo-integration-padding-test, T9 dims for all 4 skeletons. |

## 5. Skeletons and kinematics

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| S1 | smplx22 skeleton | definitions.py:338-371 | 22 joints, root pelvis | YES: src/skeleton.hpp smplx22 spec | RETAINED + GENERATED TABLE: smplx22 in baseline src/skeleton.hpp; plus static table src/constraint/skeleton_data_gen.inc (tools/gen_skeleton_data.py from repo/assets/skeletons). Tests: kimodo-constraint-skeleton-test, kimodo-constraint-fk-test. |
| S2 | somaskel30 skeleton | definitions.py:182-237 | 30 joints, root Hips | YES: skeleton.hpp soma30 | RETAINED + GENERATED TABLE: somaskel30 static table (src/constraint/skeleton_data.cpp). Tests: kimodo-constraint-skeleton-test, fk-test; T9 demo cases. |
| S3 | g1skel34 skeleton | definitions.py:286-335 | 34 joints, root pelvis_skel | YES: skeleton.hpp g1skel34 | RETAINED + GENERATED TABLE: g1skel34 static table. Tests: kimodo-constraint-skeleton-test, fk-test; T9 g1 demo cases. |
| S4 | somaskel77 skeleton | definitions.py:14-179 | 77 joints, relaxed hands, bvh_joints | NO | IMPLEMENTED (C++, T4): somaskel77 full static table + 30<->77 mapping. Tests: kimodo-constraint-skeleton-test; T9 synthetic_all7_somaskel77 + cross cases. |
| S5 | neutral joints / rest pose assets | base.py:70-88 | joints.p, bvh_joints.p, rest_pose_local_rot.p | PARTIAL: baseline offsets hardcoded in skeleton.hpp (extracted from reference container), no asset loading at runtime | IMPLEMENTED (generated): tools/gen_skeleton_data.py generates skeleton_data_gen.inc from repo/assets/skeletons (checked in; no runtime asset dependency). Tests: skeleton/fk goldens (tools/gen_fk_golden.py); assets integrity test_02_assets.py. |
| S6 | rest-pose FK trap (rest_local_rots dead) | kinematics.py:39-42 | dead branch | N/A (baseline already ignores) | DOCUMENTED + MATCHED: upstream kinematics.fk rest_local_rots branch is dead; C++ records rest_pose_local_rots as reference data and does not apply it. Evidence: docs/CONSTRAINT_INPUT_SPEC.md 3.2, fk.hpp header; kimodo-constraint-fk-test. |
| S7 | global_rots_to_local_rots | transforms.py:12-39 | parent^-1 * global | PARTIAL: decode does equivalent inline (motion_decode.cpp:12 local = parent^T*global) | IMPLEMENTED (C++, T4): fk.cpp global_rots_to_local_rots (parent^T * global). Tests: kimodo-constraint-fk-test (global/local round-trip vs upstream). |
| S8 | joints_from_global_rots | kinematics.py:200-269 | positions from global rotations | NO (C++ decode path does local FK) | PORTED (Python): python/kimodo/skeleton/kinematics.py joints_from_global_rots (byte-identical upstream). Tests: python/tests/test_05_skeleton.py, test_07_motion_rep.py (inverse uses it). |
| S9 | to/from_standard_tpose (+ global rot offsets) | transforms.py:42-106 | BVH rest-pose conversion | NO | PORTED (Python): python/kimodo/skeleton/transforms.py to/from_standard_tpose + global rot offsets. Tests: test_05_skeleton.py (standard t-pose round trip), test_08_exports.py (BVH rest pose). |
| S10 | skeleton registry build_skeleton(nbjoints) | skeleton/registry.py:17-42 | 22/30/34/77 -> class | PARTIAL: find_skeleton(key) in skeleton.hpp for 3 | IMPLEMENTED both sides: C++ detail::find_skeleton_data (4 keys + aliases); Python kimodo.skeleton.build_skeleton + kimodo_plus.skeleton.canonical_skeleton_key. Tests: kimodo-constraint-skeleton-test, python/tests/test_05_skeleton.py. |
| S11 | foot joints / hip indices metadata | base.py:120-133 | left/right foot/hand/hip indices | PARTIAL: hips and 4 end-effector first indices only | IMPLEMENTED (C++, T4): skeleton_data.hpp foot/hand/hip index chains. Tests: kimodo-constraint-skeleton-test; T9 FK fk/meta.json EE indices validated. |
| S12 | G1 MuJoCo XML asset | assets/skeletons/g1skel34/xml/g1.xml | joint axes/limits for CSV/projection | NO | PORTED (asset + Python): repo/assets/skeletons/g1skel34/xml/g1.xml (Apache-2.0 upstream) + python/kimodo/exports/mujoco.py. Tests: python/tests/test_02_assets.py, test_08_exports.py (G1 CSV/projection). |

## 6. Motion representation (KimodoMotionRep)

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| M1 | feature layout / dims / slices | reps/base.py:37-120; kimodo_motionrep.py:51-66 | blocks, root/body split, local root dim 4 | YES: motion_dim() in skeleton.hpp; motion_decode.cpp layout | RETAINED (C++) + PORTED (Python): same layout in src/skeleton.hpp motion_dim / motion_decode.cpp and python/kimodo/motion_rep. Tests: kimodo-decode-test (weights), test_07_motion_rep.py, T9 dims. |
| M2 | __call__ (features from local rots + root) | kimodo_motionrep.py:69-130 | FK, heading, smooth root, velocities, contacts, cont6d, normalize | PARTIAL: baseline decodes features to motion (inverse direction) but does not encode; sequence transition reconstructs features | PORTED (Python): python/kimodo/motion_rep/reps/kimodo_motionrep.py __call__ byte-identical upstream. Tests: test_07_motion_rep.py encode->inverse round-trips. |
| M3 | inverse (features -> motion dict) | kimodo_motionrep.py:185-265 | unnormalize, cont6d_to_matrix, global->local rots, positions, contacts>0.5 | PARTIAL: motion_decode.cpp decodes normalized features to local quats + root positions only (not full dict, no foot contacts/heading/smooth root outputs) | PORTED (Python, T6/T7): KimodoMotionRep.inverse (full dict) is the canonical plus decode; C++ motion_decode.cpp remains the fast legacy path. Tests: test_07_motion_rep.py, test_10_pipeline.py (encode->inverse <=7.2e-7 on demo data), T9 pipeline section. |
| M4 | Stats load/save/sliced/normalize | motion_rep/stats.py | split/flat layouts, eps, equality/hash | PARTIAL: mean/std read from GGUF; formula same | PORTED (Python): python/kimodo/motion_rep/stats.py (split/flat layouts, eps, save/load) with the torch<2.3 shim. Tests: test_04_misc.py (Stats normalize/unnormalize/save/load). |
| M5 | smooth root (ADMM multigrid) | motion_rep/smooth_root.py:16-234 | gets smooth_root_pos from root trajectory; margins 0.06 | NO (C++ only receives/returns features; smooth root is a feature) | PORTED (Python): python/kimodo/motion_rep/smooth_root.py ADMM multigrid (needs scipy). Tests: test_07_motion_rep.py encode path + test_10_pipeline.py re-encode. |
| M6 | velocity features | feature_utils.py:13-107 | diff_angles / compute_vel_xyz with last-valid repeat | PARTIAL: motion_rep.cpp implements velocity formula for root-to-local-root; full-body velocities only decoded, not computed | PORTED (Python): python/kimodo/motion_rep/feature_utils.py velocities; C++ retains decode-side layout. Tests: test_07_motion_rep.py. |
| M7 | foot contact detection | feet.py:11-59 | thresholds 0.15 m/s, 0.10 m | NO | PORTED (Python): python/kimodo/motion_rep/feet.py contact detection (0.15 m/s, 0.10 m thresholds). Tests: test_07_motion_rep.py encode/inverse contacts; test_10_pipeline.py. |
| M8 | heading / rotate / translate helpers | feature_utils.py:110-224; reps/base.py:353-470 | heading, RotateFeatures, canonicalize, translate_2d | PARTIAL: heading formula inline; translate root shift inline in sequence.cpp | PORTED (Python): feature_utils.py heading/rotate/translate + reps/base helpers; C++ heading formula in constraint/fk.cpp. Tests: test_03_geometry/test_04_misc/test_07_motion_rep; kimodo-constraint-fk-test. |
| M9 | root<->local root conversion | reps/base.py:242-351 | 4-dim local root features used by two-stage denoiser | YES: src/motion_rep.cpp exact formula | RETAINED + FIX: src/motion_rep.cpp global<->local root exact formula + per-sample lengths pad-mask fix (T8). Tests: kimodo-integration-padding-test, kimodo-root-parity (weights). |
| M10 | recenter_root_motion / get_root_pos | reps/base.py:174-240 | batch training helpers | NO | N/A: training-only batch helpers (recenter_root_motion/get_root_pos); inference uses translate_2d only (retained in sequence.cpp). |
| M11 | KimodoMotionRep.get_first_heading_angle | reps/base.py:369-380 | heading at frame 0 of features | NO | PORTED (Python, available): KimodoMotionRep.get_first_heading_angle vendored; not used by the current C++ feature path (C++ computes/sets first_heading_angle explicitly). Test: test_07_motion_rep.py. |
| M12 | output_to_SOMASkeleton77 (local rot 30->77, FK 77, foot contacts 4->6) | skeleton/definitions.py:264-283 | SOMA output expansion for the public API | NO | PORTED (Python, T6/T7): SOMASkeleton30.output_to_SOMASkeleton77 via python/kimodo/skeleton/definitions.py; used by kimodo_plus.motion.expand_output. Tests: test_05_skeleton.py (incl. foot contacts 4->6), test_10_pipeline.py; host-verified 30->77 NPZ shape (151,77,3). |

## 7. Diffusion / denoiser / CFG

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| D1 | cosine beta schedule (1000) | model/diffusion.py:12-26 | alpha_bar cos schedule, max beta 0.999 | YES: diffusion.cpp:7-33 | RETAINED: src/diffusion.cpp cosine beta schedule (1000 steps, max beta 0.999). Test: kimodo-diffusion-test. |
| D2 | space_timesteps / calc_diffusion_vars | diffusion.py:50-94 | subsample schedule, DDIM buffers | YES: diffusion.cpp | RETAINED + FIX: src/diffusion.cpp space_timesteps/DDIM buffers with round-half-even rounding. Tests: kimodo-integration-schedule-test (PyTorch-generated expected data), kimodo-diffusion-test. |
| D3 | DDIM step (eta=0) | diffusion.py:113-133 | deterministic update | YES: diffusion.cpp ddim_step; tests/diffusion_test.cpp | RETAINED: src/diffusion.cpp ddim_step eta=0. Test: kimodo-diffusion-test, kimodo-sampler2-test (weights). |
| D4 | Two-stage denoiser (root -> local root -> body, concat mask) | model/twostage_denoiser.py:15-153 | dims D->5, body input 2D-1, output D | YES: denoiser.cpp:417-445; validated dims (738/5, 737/364 for J=30) | RETAINED + EXTENDED: src/denoiser.cpp two-stage denoiser (root->local root->body, concat mask); batch/pad-mask support added T8. Tests: kimodo-denoiser-runtime-{root,body,full} (weights), kimodo-integration-padding-test. |
| D5 | CFG separated | model/cfg.py:94-129 | [text,constraint,uncond] batch, masks/text/heading | YES: denoiser.cpp:456-483 | RETAINED + HARDENED: separated CFG implemented exactly upstream; batch layout/mask/observed concat unified in src/diffusion.cpp make_cfg_batch + reduce_cfg. Tests: kimodo-integration-cfg-test; spec 8.10c. |
| D6 | CFG regular | cfg.py:70-93 | [cond,uncond], 1 weight | NO | IMPLEMENTED (T8): src/diffusion.cpp reduce_cfg regular (2 branches, single weight). Test: kimodo-integration-cfg-test. |
| D7 | CFG nocfg | cfg.py:59-69 | single pass | NO | IMPLEMENTED (T8): src/diffusion.cpp reduce_cfg nocfg (single pass). Test: kimodo-integration-cfg-test. |
| D8 | Transformer encoder backbone (prefix tokens, PE, time embed, text mask, heading token) | model/backbone.py:101-311 | token order text/time/heading/motion | YES: denoiser.cpp run_motion_transformer | RETAINED: src/denoiser.cpp transformer encoder (prefix tokens, PE, time embed, heading token); padding attention mask added T8. Tests: kimodo-integration-padding-test, weight-dependent fixture tests. |
| D9 | x_pad_mask / attention masking | kimodo_model.py:268, 499; backbone.py:217 | pad frames excluded from attention | PARTIAL: baseline has no attention mask (uniform-length only) | IMPLEMENTED (T8): pad_mask validation + attention bias (src/diffusion.cpp:262/298, src/denoiser.cpp) and per-sample lengths in sampling. Tests: kimodo-integration-padding-test, kimodo-integration-capi-features-test. |
| D10 | motion_mask_mode concat | twostage_denoiser.py:98-139 | blend + concat mask D | YES: denoiser.cpp | RETAINED: motion_mask_mode concat in src/denoiser.cpp. Test: kimodo-integration-padding-test, weight-dependent runtime tests. |
| D11 | text feat padding to num_text_tokens=50, use_text_mask | backbone.py:159-184 | pad text/mask, optional mask disable | PARTIAL: baseline hardcodes 50 tokens, token 0 only, no text mask (equivalent for released configs) | PARTIAL/RETAINED: text tokens padded to model_info.text_tokens (validated from GGUF metadata); the converter records `kimodo.activation`, `kimodo.norm_order`, `kimodo.motion_mask_mode` and `kimodo.use_text_mask`; the loader validates unsupported values, defaults legacy-missing keys with a warning, and explicitly rejects `use_text_mask=true` (no silent semantic change). Tests: kimodo-integration-gguf-metadata-test, kimodo-converter-test; documented limitation for the optional text-mask path. |
| D12 | first_heading_angle token | backbone.py:188-208 | cos/sin -> linear | YES in graph (denoiser.cpp:366-369) but no parameter | IMPLEMENTED (T8): first_heading_angle token cos/sin parameter plumbed (feature_options/API/CLI). Tests: kimodo-integration-features-json-test, CAPI features test. |
| D13 | 1-step / stage fixtures | reference/dump_kimodo_reference.py; tests/stage_fixture_parity.cpp, sample_fixture.cpp etc. | parity harness | YES: baseline reference/ + tests | RETAINED + EXTENDED: baseline reference/ harness retained; T9 adds constraint/reference generation (tests/parity/gen_reference.py, compare.py). Tests: kimodo-stage-fixture-parity etc. (weights), tests/parity/run_parity.sh (model-free). |

## 8. Sampling flows

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| F1 | single-shot sampling loop | kimodo_model.py:75-121, 562-633 | initial randn, DDIM loop | YES: denoiser.cpp sample_motion_from_noise | RETAINED + EXTENDED: src/denoiser.cpp sample_motion_from_noise; T8 adds batch/nocfg/regular/pad-mask variants. Tests: kimodo-sampler2-test, kimodo-fixture-sampler-parity (weights), integration tests. |
| F2 | conditioned sampling (observed/mask/heading) | denoiser.cpp equivalent of cfg.py + two-stage; upstream kimodo_model.py | blend observed by mask each step | YES: denoiser.cpp:505-523 (used by multiprompt transitions) | RETAINED + WIRED: sample_motion_from_noise_conditioned(_batch) consumes user constraints built by src/model.cpp build_constraint_condition. Tests: kimodo-integration-constraint-features-test, kimodo-integration-cli-constraint-test; host-verified C++ --constraints run. |
| F3 | multiprompt orchestration | kimodo_model.py:123-378 | segments, transitions, translate, blend, postprocess | PARTIAL: sequence.cpp implements no-user-constraint flow; nb==1 blend differs | IMPLEMENTED (T8b): C++ full upstream `_multiprompt` loop incl. user-constraint cropping (`crop_move`), transition conditions, translate/blend and the nb==1 fix. Per-segment `post_processing=True` remains Python-only (C++ has no MotionCorrection extension). Tests: `kimodo-integration-sequence-test`, `kimodo-integration-multiprompt-e2e`. |
| F4 | output dict assembly / 30->77 expansion | kimodo_model.py:534-560; definitions.py:264-283 | inverse + expansion | PARTIAL: baseline returns local quats + root positions; no inverse dict, no expansion | PORTED (Python): inverse dict assembly + 30->77 expansion in kimodo_plus.motion. Tests: test_10_pipeline.py, test_05_skeleton.py. |
| F5 | output formats/naming (single vs multi-sample folders) | scripts/generate.py:152-175, 340-499 | one file or folder _00.. | NO | IMPLEMENTED (Python): upstream single-file vs multi-sample folder naming in kimodo_plus.motion.save_outputs. Tests: test_10_pipeline.py, test_10_generate_cli.py::test_cli_features_multi_sample. |
| F6 | example dir output | scripts/generate.py:438-498 | motion.npz + constraints.json + meta.json | NO | IMPLEMENTED (Python): demo example dirs (motion.npz + constraints.json + meta.json) via --save_example_dir. Tests: test_10_pipeline.py, test_10_generate_cli.py; host-verified via --features replay. |

## 9. Post-processing

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| P1 | post_process_motion entry | postprocess.py:186-351 | masks by constraint type, rig, per-batch MotionCorrection call, FK re-derive | NO | PORTED (Python): python/kimodo/postprocess.py post_process_motion (vendored upstream plus the documented multi-constraint merge fix in PARITY_VENDOR_LOG §3.10 and canonical v2 payload digest §3.12; needs MotionCorrection extension). Tests: python/tests/test_09_postprocess.py, test_10_pipeline.py, test_11_postprocess_constraints.py, test_12_conflict_policy.py; host-verified via --features replay (SOMA EE). |
| P2 | extract_input_motion_from_constraints | postprocess.py:27-114 | hip translations + local quats targets; FullBody last; EE-without-Hips uses smooth_root xz | NO | PORTED (Python): postprocess.py extract_input_motion_from_constraints with the multi-constraint merge fix: each end-effector constraint writes only its limb ancestor chain plus constrained positions, `fullbody` writes all joints, deterministic priority end-effector < root2d < fullbody with stable name/joint-names/canonical v2 payload digest tie-break, order-independent; shared ancestor/root values follow the last sorted constraint (right-hand over left-hand, same-side duplicates by payload digest); JSON-loaded constraints carry the canonical input payload digest byte-identical to C++ deterministic conditioning (PARITY_VENDOR_LOG §3.12), programmatic objects use the legacy digest; single/empty/non-conflicting final outputs bit-identical (single EE leaves non-scope intermediate rotations as identity). Tests: test_09_postprocess.py (fullbody/EE/root2d demo cases), test_11_postprocess_constraints.py (both hands/feet, order swap, shared ancestor/same-side duplicate determinism, generic end-effector, root2d/fullbody precedence), test_12_conflict_policy.py (pinned digest vectors, crop payload, JSON-order winners, optional C++ CLI cross-check). |
| P3 | create_working_rig_from_skeleton | postprocess.py:117-183 | rig offsets, retarget tags, toe-ground offset 0.02 SOMA / 0.007 others | NO | PORTED (Python): postprocess.py create_working_rig_from_skeleton (SOMA above_ground_offset 0.02, others 0.007). Tests: test_09_postprocess.py. |
| P4 | MotionCorrection correct_motion (C++ IK + trajectory correction) | MotionCorrection/python/motion_correction/motion_postprocess.py:13-101; MotionCorrection/src/cpp/** | pybind11 C++ extension; contact/root/fullbody masks | NO | PORTED + BUILT: python/MotionCorrection (pybind11 C++ extension, aarch64 sse2neon shim). Evidence: extension builds/imports, upstream run_test.py passes; docs/PARITY_VENDOR_LOG.md 5.3; python/tests/test_09_postprocess.py. |
| P5 | foot-skate cleanup / contact threshold 0.5 | postprocess.py:192, 321-332 | passes contacts + threshold | NO | PORTED (Python): foot-skate cleanup with contacts + contact_threshold 0.5 (postprocess.py). Tests: test_09_postprocess.py (no-constraint corrector path). |
| P6 | root_margin | postprocess.py:193, root_margin=0.04 | root correction margin | NO | PORTED (Python): root_margin 0.04 plumbed through kimodo_plus.generate --root-margin. Tests: test_10_generate_cli.py. |
| P7 | per-segment postprocess in multiprompt | kimodo_model.py:290-352 | postprocess transition+segment together, re-encode | NO | PARTIAL: C++ cannot run `MotionCorrection` (Python extension). Flag-mode multi-prompt is upstream `post_processing=False` semantics; the Python pipeline post-processes the whole stitched sequence. Per-segment postprocessing remains the documented Python orchestration option (CONSTRAINT_INPUT_SPEC §9.4 option b). |
| P8 | G1 postprocess disabled by CLI | scripts/generate.py:326 | avoids bad G1 results | NO | IMPLEMENTED (Python CLI): post-processing default ON except G1 (upstream generate.py:326 rule); --no-postprocess. Tests: test_10_generate_cli.py::test_cli_g1_default_postprocess_disabled. |
| P9 | foot contacts 4 -> 6 expansion (SOMA 30->77) | definitions.py:278-282 | [L_heel,L_toe,L_toe_end,R_heel,R_toe,R_toe_end] | NO | PORTED (Python): foot contacts 4->6 in output_to_SOMASkeleton77. Tests: test_05_skeleton.py, test_10_pipeline.py; host-verified. |
| P10 | G1 real-robot projection | exports/mujoco.py:547-588; demo/generation.py:195-201 | project to 1-DoF + limits | NO | PORTED (Python, optional): G1 real-robot projection in exports/mujoco.py + apply_g1_real_robot_projection. Tests: test_08_exports.py (projection finite/expected shapes). |

## 10. Exports and conversion

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| E1 | Kimodo NPZ (8 keys) | exports/motion_io.py:133-204 | local_rot_mats/global_rot_mats/posed_joints/posed_joints_norootpos/root_positions/smooth_root_pos/foot_contacts/global_root_heading (upstream saves the whole inverse dict; posed_joints_norootpos keeps the session joint count after SOMA 30->77 expansion), 30 fps resample to 30 | NO (baseline writes raw .f32 buffers) | PORTED (Python): Kimodo NPZ 8-key writer + 30 fps resampling (kimodo/exports/motion_io.py). Tests: test_08_exports.py (reload equality), test_10_pipeline.py; host-verified real SOMA/SMPLX export. |
| E2 | fps resampling (step or slerp/lerp) | motion_io.py:42-130 | target 30 Hz | NO | PORTED (Python): fps resampling step/slerp/lerp helpers in motion_io.py. Tests: test_08_exports.py, test_10_convert_cli.py (--source-fps). |
| E3 | AMASS NPZ (SMPL-X) | exports/smplx.py:42-236 | trans/root_orient/pose_body/pose_hand/jaw/eye/betas/fps + Y-up<->Z-up | NO | PORTED (Python): AMASS/SMPL-X NPZ converter (Y-up/Z-up). Tests: test_08_exports.py (round-trip 1.9e-6), host-verified real export. |
| E4 | AMASS -> Kimodo (inverse) | smplx.py:74-159; motion_io.load_amass_npz:236-253 | load AMASS npz | NO | PORTED (Python): AMASS -> Kimodo load path. Tests: test_08_exports.py. |
| E5 | SOMA BVH write/read (bvhio, End Site stripping, rest tpose options) | exports/bvh.py:20-298; skeleton/bvh.py:13-578 | motion_to_bvh/save/read, parse_bvh_motion | PARTIAL/EXTRA: scripts/export_bvh.py exists (30-joint, no bvhio, different rest pose); not upstream format | PORTED (Python) + baseline EXTRA: upstream SOMA BVH write/read (exports/bvh.py, skeleton/bvh.py) needs bvhio; the baseline scripts/export_bvh.py remains a non-upstream extra. Tests: test_08_exports.py (BVH round-trip 2.7e-5), test_10_convert_cli.py. |
| E6 | G1 MuJoCo CSV (qpos 36 cols) | exports/mujoco.py:27-544 (to_qpos/save_csv) + motion_io:213-233, 333-347 | root xyz+quat + 29 dofs, limits clamping, rest-zero option | NO | PORTED (Python): G1 MuJoCo CSV/qpos (36 columns). Tests: test_08_exports.py (qpos round-trip ~3.4e-3 rad), host-verified G1 path in bridge tests. |
| E7 | G1 qpos -> Kimodo (inverse) | mujoco.py:249-327; motion_io.load_g1_csv | CSV import | NO | PORTED (Python): G1 CSV -> Kimodo inverse loader. Tests: test_08_exports.py, test_10_convert_cli.py. |
| E8 | G1 real-robot projection | mujoco.py:431-480, 547-588 | 1-DoF clamp + FK | NO | PORTED (Python, optional): G1 real-robot projection. Tests: test_08_exports.py. |
| E9 | MuJoCo model loading / qpos viewer | scripts/mujoco_load.py | demo viewer | NO | N/A: upstream MuJoCo viewer script is demo tooling, not ported (baseline demo retained instead). |
| E10 | format inference / conversion hub | exports/motion_formats.py:17-78; motion_convert_lib.py:28-159 | amass<->kimodo, soma-bvh<->kimodo, g1-csv<->kimodo | NO | PORTED (Python): format inference + conversion hub (exports/motion_formats.py, motion_convert_lib.py). Tests: test_08_exports.py, test_10_convert_cli.py (all format legs). |
| E11 | kimodo_convert CLI | scripts/motion_convert.py:1-112 | CLI flags --from/--to/--source-fps/--no-z-up/--mujoco-rest-zero/--bvh_standard_tpose | NO | PORTED (Python): motion_convert CLI options identical; plus wrapper kimodo-plus-convert. Tests: test_10_convert_cli.py, test_08_exports.py. |
| E12 | load_motion_file / complete_motion_dict | motion_io.py:373-443, 133-187 | load any supported file, fill derived channels | NO | PORTED (Python): load_motion_file / complete_motion_dict. Tests: test_08_exports.py. |
| E13 | numpy/torch helpers (to_numpy/to_torch) | tools.py:275-302 | conversion | NO | PORTED (Python): tools.to_numpy/to_torch. Tests: test_04_misc.py. |
| E14 | GLB skinned-mesh export | (not upstream) | - | EXTRA: scripts/export_glb.py (skeleton-only GLB from f32) | EXTRA (not upstream): baseline skeleton-only GLB export/viewer retained; not counted as upstream parity. |
| E15 | raw buffer output (root_positions.f32/local_rotations_xyzw.f32) | (not upstream) | baseline fast path | EXTRA | RETAINED EXTRA: C++ raw root_positions.f32/local_rotations_xyzw.f32 output kept as optional fast path (kmd-generate --out). |

## 11. Tooling, utilities, assets

| ID | feature | upstream (file:line) | semantics | baseline | final status — implementation + test evidence |
|---|---|---|---|---|---|
| U1 | assets paths | kimodo/assets.py:1-19 | package asset root | YES equivalent: repo/assets + skeleton.hpp | RETAINED + EXTENDED: repo/assets layout + python/kimodo/assets.py path resolution (repo/assets or $KIMODO_ASSETS_DIR); C++ tables compiled in. Tests: test_02_assets.py, kimodo-constraint-skeleton-test. |
| U2 | model registry / friendly names / version resolution | model/registry.py:15-488; load_model.py:22-215 | short keys, HF repos, latest version | PARTIAL: scripts/download_gguf_weights.py name mapping only | PARTIAL (baseline name mapping) + PORTED Python: kimodo_plus.models full upstream-name registry + local GGUF discovery; baseline scripts/download_gguf_weights.py name mapping retained. Tests: test_10_models.py. |
| U3 | checkpoint loading (safetensors/torch) | model/loading.py:44-68 | state dict loading | N/A (GGUF conversion path instead: scripts/convert_motion_to_gguf.py) | N/A: upstream torch/safetensors checkpoint loading is replaced by the GGUF conversion path (scripts/convert_motion_to_gguf.py retained). |
| U4 | stats save/load | stats.py:42-134 | npy folders | PARTIAL via GGUF | PORTED (Python): Stats save/load (split/flat npy); C++ reads stats from GGUF. Tests: test_04_misc.py. |
| U5 | reference fixture dumps | reference/dump_kimodo_*.py | capture upstream tensors for parity | YES: reference/ + tests/*fixture* | RETAINED: baseline reference/ harness; T9 extends with constraint dumps (tests/parity). |
| U6 | demo (viser/Gradio UI) | kimodo/demo/**; viz/** | interactive constraint editing/demo | N/A (baseline has Go demo + local viewers as EXTRA) | N/A (inventory only): upstream demo (viser/Gradio) not ported; baseline Go demo retained as EXTRA. |
| U7 | metrics | kimodo/metrics/** | foot skate, constraint follow, TMR retrieval | NO | N/A (inventory only): upstream metrics not ported. |
| U8 | benchmark | benchmark/** | benchmark dataset generation/eval | NO | N/A (inventory only): upstream benchmark not ported. |
| U9 | TMR retrieval model | model/tmr.py | text-motion retrieval embeddings | NO | N/A (inventory only): TMR retrieval model not ported. |
| U10 | LLM2Vec python internals | model/llm2vec/** | model definition for conversion/validation | N/A (C++ engine + conversion scripts replace) | RETAINED (baseline): LLM2Vec conversion scripts replace the Python model internals; weight-dependent text parity fixtures pending (see T1). |
| U11 | text encoder server | scripts/run_text_encoder_server.py | Gradio text encoder API | N/A | N/A: upstream text-encoder server script not ported. |
| U12 | requirement locking / theme / misc scripts | scripts/lock_requirements.py, gradio_theme.py | dev utilities | N/A | N/A: upstream requirement-locking/theme dev utilities not ported. |
| U13 | seed dataset docs | docs/source/user_guide/seed_dataset.md | dataset refs | N/A | N/A: upstream seed-dataset docs not ported. |
| U14 | system dependencies for BVH export | pyproject.toml / docker_requirements | bvhio, PyGLM, SpatialTransform | NO | PORTED/PARTIAL: bvhio+PyGLM+SpatialTransform are optional dependencies documented in docs/BUILD.md; BVH paths tested when installed (bvhio 1.5.4 on host). |


## 12. Environment / toolchain constraints (resolved during vendoring)

The T2 analysis flagged environment constraints that would shape T6/T7. Final
resolution (details and hashes in [PARITY_VENDOR_LOG.md](PARITY_VENDOR_LOG.md)):

| Constraint | Final resolution |
|---|---|
| torch >= 2.3 for `torch.compiler.is_compiling()` in `stats.py`; host torch 2.2 | SHIM: one-line guarded fallback in vendored `kimodo/motion_rep/stats.py`; eager numerics unchanged (PARITY_VENDOR_LOG §3.3) |
| scipy required by `motion_rep/smooth_root.py` | vendored `scipy>=1.14` dependency in `python/pyproject.toml`; ADMM smoother kept unchanged |
| numpy must stay < 2 for torch 2.2 | `numpy>=1.24,<2` pin in `python/pyproject.toml`; documented in README/BUILD |
| `bvhio`/PyGLM/SpatialTransform for BVH | optional `[bvh]` extra; BVH tests skip when missing; all other exports need no optional dependency |
| MotionCorrection pybind11 extension on aarch64 | builds via the vendored MIT sse2neon v1.9.1 shim + aarch64 CMake branch; upstream `run_test.py` passes (PARITY_VENDOR_LOG §3.6–3.8, §5.3) |
| heavy upstream `kimodo/__init__.py` (model stack) | INIT: vendored `__init__.py` replaced with a minimal one; callers import submodules (PARITY_VENDOR_LOG §3.1) |
| assets shipped inside the upstream package | PATH: `kimodo/assets.py` resolves `$KIMODO_ASSETS_DIR` or `repo/assets` (PARITY_VENDOR_LOG §3.2) |
| SPDX/Apache-2.0 headers, ATTRIBUTIONS, no weight redistribution | preserved verbatim; assets provenance in `repo/assets/README.md`; model weights never redistributed |
| upstream revision pinning | vendored files byte-compared against upstream `main`; hashes in `python/VENDOR_MANIFEST.sha256` and PARITY_VENDOR_LOG §5 |

## 13. Remaining gaps (ranked, as of T10)

P0 — required before a full upstream-parity claim:

1. ~~**Real-weight text→motion end-to-end** through the C++ text encoder +
   constraints + Python post-processing/exports, with SOMA and G1 checkpoints.~~
   **DONE in T11** (docs/ACCEPTANCE.md §6): the 8B Q8_0 text bundle is now
   available and the text prompt path was run end-to-end with constraints,
   post-processing and exports (single-prompt and multi-prompt, SOMA); G1/SMPLX
   runs used the embedding path with real checkpoints.
2. **Text-encoder (LLM2Vec) reference parity fixtures.** The baseline C++
   tokenizer/layer/embedding parity tests exist, but their fixtures require
   capturing the upstream 8B forward pass (≥16 GB RAM or a GPU CI host); not
   feasible on the CPU-only 11 GB development host.

P1 — runtime gaps documented as `PARTIAL` above:

3. **Per-segment post-processing of multi-prompt runs** (upstream
   `post_processing=True`): C++ cannot run the `MotionCorrection` extension, so
   flag-mode multi-prompt is `post_processing=False` semantics and the Python
   pipeline post-processes the whole stitched sequence. Multi-prompt itself,
   including user constraints and `crop_move`, is implemented in C++ (T8b).
4. Exact upstream `use_text_mask` handling (D11): released configurations behave
   equivalently (text padded to the GGUF token count), but the optional
   mask-disable path is not exercised.

P2 — optional/non-runtime (inventory only):

5. Upstream demo/Gradio/viser UI, metrics, benchmark, TMR retrieval, text-encoder
   server, seed-dataset docs — not ported (`N/A`), per project scope
   (runtime/post-processing parity, not demo parity).
6. Non-upstream extras kept from kimodo.cpp: skeleton-only GLB viewer/export,
   motion-denoiser quantization tooling, Go demo. Not claimed as upstream parity.

## 14. Evidence and method (final)

- Upstream reference: NVIDIA `nv-tlabs/kimodo` `main`, vendored into `repo/python`
  (byte-identical except the documented adaptations) and used as the read-only
  comparison snapshot during development. The vendored package is the normative
  reference for every Python row; C++ rows are compared against it via
  `tests/parity/`.
- Baseline: kimodo.cpp commit `75ed52d` (the plus branch keeps its full git
  history; baseline code citations were read from `src/` and `include/` and may
  shift by a few lines after T8).
- C++ vs upstream parity (model-free): `tests/parity/gen_reference.py` generates
  30 deterministic cases (10 upstream demo constraint files, the SOMA 30→77
  session branch, all 7 types on all 4 skeletons, 77→30/30→77 conversions, the
  3-component `smooth_root_2d` quirk, duplicate frames, empty constraints, a
  shared-constraint batch, canonical + custom statistics) with both the vendored
  upstream stack and the independent numpy oracle `docs/ref_conditioning.py`;
  `tests/parity/compare.py` runs `kmd-constraint-dump` on every case and compares
  observed/mask/FK element-wise (observed/FK max_abs ≤ 1e-5, mask bit-identical,
  CLI-vs-oracle ≤ 2e-5), recomputes the 21 committed T5 fixtures from scratch,
  checks CLI error/edge paths against upstream behaviour, compares 120
  `crop_move` per-segment crops with upstream Python through a C++ library probe,
  `tests/parity/verify_pipeline.py` checks the Python pipeline end-to-end, and
  `tests/parity/verify_static_parity.py` + `verify_cpp_pipeline.py` cover the
  phase-2 formulas and the real-GGUF feature pipeline. Latest run (2026-12-18,
  issue #1 audit-fix tree, clean working tree): **86/86 top-level checks PASS with
  zero skips** (1410 individual assertions; strict skip policy: a skipped section
  or check fails the harness unless `--allow-skips` is explicit; 30 conditioning
  cases: observed raw ≤ 4.77e-07, normalized ≤ 8.64e-07, FK ≤ 4.77e-07, mask
  mismatch 0 everywhere; 21 T5 goldens recomputed exactly; 30/30 CLI error/edge
  paths; Python pipeline 83 sub-checks; phase-2 static 31 sub-checks with the
  cosine schedule bit-identical to torch; real-GGUF feature pipeline 85
  sub-checks). Evidence: `tests/parity/REPORT.md` and the committed
  `tests/parity/results.json` (both host-path-free; chain verified by
  `tests/parity/check_report.py`). The harness covers the listed surfaces, not the
  complete sampler against the upstream PyTorch denoiser.
- Python stack evidence: `python/SMOKE_TEST.md` (encode→inverse 7.15e-7, FK
  1.07e-6, normalization 1.79e-7, all export round-trips, post-processing
  before/after constraint errors) and `python/tests/` (combined vendored + bridge
  suite; the final T11 run is recorded in docs/ACCEPTANCE.md §3; skips are
  optional-dependency degradation cases).
- C++ sampler evidence: model-free integration tests above; weight-dependent
  fixture tests (`kimodo-root-parity`, `kimodo-body-parity`,
  `kimodo-fixture-sampler-parity`, `kimodo-denoiser-runtime-*`,
  `kimodo-decode-test`, `kimodo-generate-smoke`) are registered when
  `KIMODO_ROOT_PARITY_MODEL`/`KIMODO_ROOT_PARITY_FIXTURE` are provided.
- Host-level integration evidence (this branch, aarch64 CPU): real motion-GGUF
  runs produced `features.f32`+`meta.json`; a `--constraints --condition-out` run
  produced conditioning buffers bit-identical to `kmd-constraint-dump` for
  SOMA/SMPLX/G1; those features were decoded, post-processed and exported through
  the vendored Python stack (Kimodo NPZ, AMASS NPZ, SOMA BVH, G1 CSV, demo example
  dirs) with the real `MotionCorrection` extension; the real **text-prompt** path
  (8B LLM2Vec Q8_0 monolith) was run single-prompt and multi-prompt with user
  constraints (T11, see docs/ACCEPTANCE.md §6).
- Not verified: upstream behaviour under `python -O` (asserts disabled), the
  upstream remote text-encoder API (intentionally not ported), the Vulkan/GPU
  backend path and the x86_64 MotionCorrection build (not available on the
  aarch64 CPU acceptance host; x86 sources unchanged), concurrency stress of
  simultaneous generations on one model, and any feature explicitly marked `N/A`
  above. CMake install/export rules were added in L-109 (public headers,
  kimodo libraries, CLI tools and a CMake package export under
  `lib/cmake/kimodo`; third-party trees and test binaries are not installed;
  see `docs/BUILD.md` §3.5).

## 15. Known limitations / environment constraints

| Limitation | Impact | Status / mitigation |
|---|---|---|
| **Weight-dependent end-to-end** | ~~pending T11~~ **Completed in T11**: all four GGUFs (8B Q8_0 text bundle + tokenizer, SOMA, G1, SMPLX) are downloaded and sha256-verified; the real text→motion + constraints + post-processing + exports acceptance run (single- and multi-prompt) is in docs/ACCEPTANCE.md. | No action; evidence recorded. |
| **8B text-encoder reference parity not feasible on the CPU-only 11 GB development host** | The baseline `kimodo-llm-*` parity tests cannot run here (they need captured 8B LLM2Vec forward fixtures, ≥16 GB RAM / GPU CI). | Documented; model-free parity and all constraint/post-process/export parity are unaffected. The tokenizer unit test does not need the 8B weights. |
| Per-segment post-processing in multi-prompt | Only the whole stitched sequence can be post-processed by the Python pipeline; the C++ flag mode runs upstream `post_processing=False` semantics (MotionCorrection is a Python extension). | Documented limitation; multi-prompt + user constraints itself is implemented in C++ (T8b) and E2E-verified; per-segment postprocess remains the Python orchestration option (spec §9.4 option b). |
| Vulkan backend parity on GPU hosts | No GPU on the development host; the Vulkan backend builds are unverified here (baseline feature, unchanged). | CPU backend fully tested; the Vulkan path retains the baseline tests for a GPU CI host. |
| SMPL-X model weights | Internal-R&D licence; cannot be redistributed. | Converted locally under NVIDIA terms; not committed; the embedding-path E2E was validated with a local conversion only. |
| G1 post-processing | Upstream disables post-processing for G1 by default (bad results); plus follows that rule. | default `--no-postprocess` for G1; `--format g1-csv` exports still work. |
| RNG differs from PyTorch | Equal seeds are not bit-identical between the C++ `mt19937_64` sampler and torch sampling; only post-sampling math is parity-tested. | Deterministic replay supported via `--noise-file` / `initial_noise` fixtures. |
| `torch 2.2` / `numpy < 2` / `scipy >= 1.14` pins | Environment constraints, not upstream feature gaps. | Pinned in `python/pyproject.toml`; documented in README/BUILD. |

## 16. Update protocol and change log

Rules (kept from T2): every row must carry a final-status class plus an
implementation location and test evidence; do not delete rows; when a feature is
superseded keep the row and update its status; add newly discovered upstream
features at the end of the matching section and record the change below. Status
claims must be backed by a named test or a documented manual verification.

| date | change |
|---|---|
| 2026-12-05 | initial complete inventory by T2 (analyst); baseline = kimodo.cpp 75ed52d |
| 2026-12-05 | T10 finalization: every row updated with final implementation location, status and test evidence; added §0 summary counts, §12 resolved environment constraints, §13 remaining gaps, §14 final evidence/method, §15 known limitations/environment constraints; row IDs and feature/semantics columns unchanged |
| 2026-12-06 | T10 verification pass: parity harness final run 81/81 checks PASS (conditioning 30/30, T5 goldens exact, CLI edge paths, Python pipeline); combined Python suite 186 passed / 4 skipped; documented commands and CLI help/flags re-verified against the built binaries |
| 2026-12-06 | T11 integration: T8b multi-prompt flag mode implemented — rows T5, G8, F3 updated to IMPLEMENTED, K16/K17/P7 annotated; summary counts updated (implemented 55 / partial 6); parity harness final 83/83 PASS; real text-prompt and multi-prompt E2E recorded in docs/ACCEPTANCE.md; review NIT K15 corrected to shared-batch scope |
| 2026-12-06 | T8 pre-release hardening (M2/m2/m4/m5/m6/m8/m9/m10/n2): C-API embedding batch replication + validation order + dedupe, denoiser GGML-context RAII, upstream-exact DDIM reciprocals and cosine schedule (PyTorch CPU double-accumulator cumprod; alpha_cumprod/prev **bit-identical** to torch on all five released schedules, parity static schedule max_abs 0.0 vs was 2.98e-07–4.77e-07), pad-mask shape validation, frame-accessor contract, shared `include/kimodo/cfg_type.h`. Golden `tests/integration/data/single_prompt_regression.f32` regenerated (sha256 `4acdbf8b…`; supersedes `b5b0a0d9…`); gated E2E Run E prints max_abs = 0 |
| 2026-12-06 | T11 release validation on the frozen tree: clean Release + Debug builds; Release ctest **40/40** (125.7 s) and Debug **40/40** (assert build; only host-blocked `llm-text-session` fixture test excluded from both), parity harness **83/83**, Python **192 passed / 5 skipped** (75.9 s), no-GGML build **18/18**, real-model E2E E1–E5 re-measured, public-release hygiene (no internal paths/secrets/weights). Shipped as functional snapshot `006da64` + release-validation commit on `main` |
| 2026-12-06 | Post-audit fixes (P-01…P-20): dry-run fixture preservation; constraint-API bounds/skeleton validation; frames/batch limits with structured errors; `-UNDEBUG` + SKIP-77 fixtures (tokenizer/sampler2 now registered); multi-prompt `--num_samples` forwarded; `--model-path` path-only resolution for G1/SMPL-X; C-API per-sample heading + `has_first_heading_angle`; per-key attention bias broadcast in-graph; upstream 8-key Kimodo NPZ; strict parity skip policy; distribution renamed `kimodo-plus` with wheel-bundled assets and regenerated 88-entry vendor manifest; ATTRIBUTIONS retained; docs re-aligned (SMOKE_TEST re-run: 199 passed / 5 skipped). Validation on the audit-fix tree: Release ctest **43/43**, parity **83/83 zero-skip**, Python **199/5**, no-GGML **18/18**; Debug re-run in the follow-up validation commit |
| 2026-12-18 | Issue #1 audit follow-up (evidence chain): §0 counts corrected (constraints implemented 17 / partial 2; total implemented 54 / partial 7 — L-099); parity harness gained section 1b (`crop_move` library probe vs upstream Python, L-102), pinned upstream source fixtures (H-06, L-093), strict skip policy with an explicit external-weight SKIPPED section (H-05), bridge-import failure as a real failure (H-07), defined counting (M-25), committed `REPORT.md` + `results.json` with CLI/manifest sha256 and `check_report.py` (C-01, M-28); spec §9.4 note on the upstream zero-frame `write_frames` RuntimeError observed by the probe; validation numbers re-attributed to the trees they were measured on (H-04) |
| 2026-12-19 | Post-processing multi-constraint merge fix (postprocess.py §3.10): end-effector targets are scoped to the constrained limb ancestor chain and merged with deterministic order-independent priority (end-effector < root2d < fullbody); rows P1/P2 evidence updated; new regression suite `python/tests/test_11_postprocess_constraints.py` (10 tests); Python suite 263 passed / 5 skipped |
| 2026-12-23 | Unified constraint-conflict semantics: opt-in C++ `deterministic_priority` policy replicates the Python rank/name/joint_names/digest total order behind explicit C++/C/CLI/env switches (`--constraint-conflict-policy upstream\|priority`, `KIMODO_CONSTRAINT_CONFLICT_POLICY`); shared canonical v2 payload digest in C++ and vendored `constraints.py`/`postprocess.py` (PARITY_VENDOR_LOG §3.12); structured warnings/policy exposed on condition/model/C API/CLI metadata; rotation mask cells aligned to Python scope winner; rows K1/K16/P1/P2 updated; new C++ `constraint_conflict_test`, extended CLI/CAPI/model tests, Python `test_12_conflict_policy.py` and parity conflict E2E sections |
