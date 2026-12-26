# Official PyTorch CPU reference vs kimodo.cpp-plus: diffusion numerical comparison

Status: **passed / recorded 2026-12-26** (host: aarch64, 8 cores, 11 GiB RAM, no GPU).
Scope: isolate the **diffusion/sampling + decode** stage and compare the official
PyTorch reference implementation (`upstream-src/`) with kimodo.cpp-plus running the
same model on CPU. This is not a GPU benchmark; GPU-vs-CPU caveats are listed at
the end.

## 1. Goal

Verify that our C++/GGML implementation of the v1.2 diffusion model produces
numerically the same motion as the official PyTorch model when given **identical
inputs**. Instead of comparing through the text encoder (which differs in backend
and quantization), both sides are fed:

* the same fixed 4096-value F32 text embedding (`text_feat`), and
* the same fixed initial Gaussian noise tensor (explicit noise file).

This removes text-encoder and RNG differences and measures the diffusion model,
CFG branches, DDIM scheduler, inverse motion representation and decode.

## 2. Reference and builds

| Side | Implementation | Weights / binary |
|---|---|---|
| Official reference | `upstream-src/` (NVIDIA Kimodo PyTorch, `localai-org/kimodo.cpp` base `75ed52d`, same base commit as our fork) | `kimodo-soma-rp-v1.2/model.safetensors` (official HF `nvidia/Kimodo-SOMA-RP-v1.2` @ `0e3c8902`, sha256 `fdcef624...e919e`), loaded via `config.yaml` + `stats/` |
| kimodo.cpp-plus | C++/GGML CPU backend (ARM64 optimized build) | `build/agent-conflict/kmd-generate`; GGUF converted from the same v1.2 safetensors: `/root/work/kimodo-data/models/kimodo-soma-rp-v1.2-f32.gguf` (414 F32 tensors, 408 source tensors identical in names/shapes to v1.1) |

Host Python: torch 2.2.0 (CPU), numpy 1.26.4, omegaconf/hydra/safetensors.
Two compatibility shims were needed because the comparison bypasses the LLM2Vec
text encoder:
* `torch.compiler.is_compiling` is absent in torch 2.2; it is monkey-patched to
  `lambda: False` (only used in `motion_rep/stats.py`).
* `peft` and `transformers` are stubbed as empty modules because importing
  `kimodo.model` pulls in LLM2Vec-only imports; the run passes `text_feat`
  directly and never instantiates the text encoder.

## 3. Inputs and settings

* Frames: **30**, diffusion steps: **10** (`--steps 10`), CFG: `separated`
  with `text_weight=2.0`, `constraint_weight=2.0`, `first_heading_angle=0`,
  no constraints, no post-processing.
* Seed argument: 42 (unused for noise because `--noise-file` supplies the initial
  noise explicitly).
* Text embedding: `repo/tests/integration/data/multiprompt_embedding.f32`
  (4096 little-endian f32; stats mean -5.20e-4, std 0.0502).
* Noise: `[1, 30, 369]` float32 standard normal generated with
  `torch.Generator().manual_seed(20261226)`, saved little-endian to `noise.f32`
  and consumed by both sides.
* SOMA 30-joint skeleton, motion_dim 369, 30 fps reference model representation.

### kmd-generate command (C++ side)

```sh
KIMODO_BACKEND=cpu KIMODO_THREADS=4 \
  build/agent-conflict/kmd-generate \
  /root/work/kimodo-data/models/kimodo-soma-rp-v1.2-f32.gguf - \
  --embedding embedding.f32 --noise-file noise.f32 \
  --frames 30 --steps 10 --seed 42 \
  --cfg-type separated --cfg-weight 2.0,2.0 \
  --features-out cpp/features --out cpp/decoded --progress off
```

### Official PyTorch side

Run `tools/official_torch_cpu_parity.py` (the script also invokes the C++ side
above). It:
1. instantiates `Kimodo` from `kimodo-soma-rp-v1.2/config.yaml` with
   `checkpoint_dir` resolved, `text_encoder=None`, `device="cpu"`;
2. replicates the `_generate` DDIM loop with the loaded noise tensor and
   `text_feat` shaped `[1, 1, 4096]` (pad mask all True), using
   `model.denoising_step(...)` and CFG `[2.0, 2.0]`;
3. unnormalizes the final normalized features (`motion_rep.unnormalize`) to
   raw features, and calls `motion_rep.inverse(..., is_normalized=True)` to get
   `local_rot_mats` / `root_positions` / `posed_joints`.

Measured wall time on this host: C++ whole process **12.5 s** (includes model load
and 10 steps); official PyTorch CPU **94.9 s** inference (+1.5 s model load).

## 4. Results

Raw features (30 × 369 f32) compared elementwise:

| Comparison | Max abs diff | Mean abs diff | RMS | Cosine similarity | Pearson corr |
|---|---:|---:|---:|---:|---:|
| All features | **1.401e-5** | 4.272e-7 | 7.915e-7 | 1.0000000000 | 1.0000000000 |
| Root block [0:5] | 2.980e-6 | 2.894e-7 | 5.511e-7 | 1.0 | 1.0 |
| Body block [5:369] | 1.401e-5 | 4.291e-7 | 7.943e-7 | 1.0 | 1.0 |

Per-frame cosine similarity (all dims): min `0.9999999999948`, mean
`0.9999999999989`, max `0.9999999999996`.

Decoded motion (C++ `decoded/root_positions.f32` + `local_rotations_xyzw.f32`
versus official `local_rot_mats` / `root_positions` / `posed_joints`):

| Metric | Max | Mean | P95 |
|---|---:|---:|---:|
| Root position error (m) | 4.377e-7 | 1.226e-7 | — |
| Joint position MPJPE (m) | **9.512e-7** (< 1 µm) | 2.919e-7 | 5.428e-7 |
| Joint local-rotation geodesic error (deg) | **0.03994°** | 0.00898° | 0.02946° |

## 5. Interpretation

* The C++/GGML diffusion path matches the official PyTorch reference to float32
  rounding/kernel-accumulation noise: feature max difference 1.4e-5, joint
  position differences below 1 µm, rotation below 0.04°, cosine similarity
  ≈ 1.0.
* The result is **not bit-identical** (expected: different kernels and reduction
  orders between PyTorch CPU and GGML CPU). There is no evidence of a diffusion
  correctness problem.
* For comparison, a separate fresh-clone test of the official C++ CLI
  (`localai-org/kimodo.cpp` stock build) vs our binary using the text-prompt path
  produced larger differences (root up to 2.67e-4 m, quaternion components up to
  1.04e-4 across 6 prompt/seed/frame-step cases). Optimized ggml alone was
  bit-identical to stock ggml in that isolation; the text-path difference points
  at the text-encoder/prompt pipeline rather than the diffusion core. With the
  same embedding and noise, the diffusion difference drops to the 1e-5 feature
  level shown above.

## 6. GPU caveat (not tested on this host)

This host has no GPU; the official PyTorch reference was run on CPU with fp32.
CPU and NVIDIA GPU PyTorch are not bit-identical either: kernel/accumulation
order differs, and TF32 / bfloat16 settings change results substantially. The
upstream CHANGELOG notes TF32 raised foot-skate by ~0.3–0.4 cm/s and bfloat16
text embeddings shift R@3 by up to ~0.5; the official benchmark disables TF32
and pins protocol. Any GPU-vs-C++ comparison should use fp32, TF32 disabled,
fixed versions, and compare with the same similarity metrics (feature cos/corr,
MPJPE, rotation error) plus metric-level distributions; bitwise equality is not
expected.

## 7. Artifacts

Under `/root/work/kimodo-plus/outputs/torch_compare/`:
* `run_official.py` (copy committed as `tools/official_torch_cpu_parity.py`)
* `run.log`, `summary.json`
* `embedding.f32`, `noise.f32`
* `official_features_raw.f32`, `official_motion.npz`
* `cpp/features/features.f32`, `cpp/features/meta.json`,
  `cpp/decoded/{root_positions,local_rotations_xyzw}.f32`
