# Inference profiling

Set `KIMODO_PROFILE=1` to print phase timings for text-component uploads,
embedding, transformer execution, motion-weight upload, graph construction,
graph allocation, host/device transfers, GPU compute, diffusion steps, and
decode. GGML's lower-level Vulkan counters remain available through
`GGML_VK_PERF_LOGGER=1`.

The measurements below were taken on an NVIDIA GeForce RTX 5070 Ti (16 GiB)
with the 19-token jump exemplar, the Q8_0 text bundle, and a 60-frame SOMA
SEED sample. Times vary with clocks and shader-cache state.  They predate the
masked-batch cache and one-time backend-environment changes described below
and were not re-measured on the current host, which has no Vulkan device.
Those changes do not alter graph arithmetic, but the one-time F32-parity
defaults (`GGML_VK_DISABLE_COOPMAT/COOPMAT2/F16`, see
`docs/IMPLEMENTATION.md`) now apply before any text or motion backend is
created, so both share the same process-wide Vulkan kernel policy; in
particular cooperative-matrix/F16 text kernels are disabled in the default
process configuration, which may change the text timings below.

| Path | Before | Current | Change |
| --- | ---: | ---: | ---: |
| Repeated Q8 text encode (isolated) | 1,253 ms | 60 ms | about 21x faster |
| 8-frame motion diffusion step | 53.7 ms | 25.5 ms | 53% faster |
| 150-frame, 100-step motion sample | 14.49 s | 4.55 s | 3.18x faster |
| Motion graph calls per step | 36 | 8 | 4.5x fewer |

The Q8 encoder's one-time upload takes about 1.1–1.2 seconds. The live worker
keeps that encoder and the selected motion checkpoint in VRAM, so requests
using the same model/quantization avoid subsequent weight uploads. On this
workstation the resulting native worker occupies about 8,894 MiB of VRAM.
Changing either selector replaces the worker and therefore incurs a new cold
load.

The BF16 bundle is 14,481 MiB before motion weights and inference buffers. It
cannot safely remain resident with the motion model on a 16 GiB GPU. The demo
therefore applies `KIMODO_TEXT_RESIDENT_LIMIT_MIB=10000`: Q8 and smaller
bundles stay resident, while BF16 streams eight-layer groups. The measured BF16
reference encode was 5.79 seconds in this safe mode.

## Operation breakdown

For a warm Q8 text encode, Vulkan timestamps reported about 49 ms of GPU work.
The main quantized FFN projections dominate. The rank-16 F32 LoRA down
projections are the next largest group and run at low utilization because of
their narrow shape. Sharing the attention normalization for Q, K, and V removes
two redundant RMS-normalization subgraphs per layer. Packing the Q/K/V LoRA A
projections into one rank-48 multiplication, and gate/up into one rank-32
multiplication, reduces a warm isolated encode from about 63.7 ms to 60.0 ms.
The resulting embedding is byte-identical. Set `KIMODO_TEXT_PACKED_LORA=0` to
select the reference graph.

Before motion-layer grouping, one 60-frame diffusion step spent approximately:

- 38.5 ms in `ggml_backend_graph_compute`
- 8.4 ms allocating graph buffers
- 3.4 ms uploading inputs
- 5.2 ms downloading intermediate outputs

Packed four-dimensional attention replaces the per-head branches, removing
most of their small launches and materializations. Executing eight transformer
layers per graph then reduces each root or body transformer to two layer
graphs. The compute allocator and its scratch buffer are retained with the
resident motion weights instead of being recreated for every graph. The latest
`(batch, frames, layer-chunk, padding-mask configuration)` shape also retains
its eight graph topologies, dedicated scratch buffers, position encoding, and
expanded text condition. Padded variable-length batches are cached the same
way: the key includes whether a pad mask is active and a fingerprint of its
validity pattern, while the small per-key attention bias is uploaded as a
normal graph input on each call. Repeated DDIM steps for the same padded batch
therefore reuse graphs too; changing batch, frames, chunk size, or padding
configuration replaces the single retained topology so memory stays bounded.
Warm executions do no graph construction or allocation and avoid regenerating
invariant host inputs. Set `KIMODO_MOTION_GRAPH_CACHE=0` to disable this cache
and release cached graphs, or set `KIMODO_MOTION_PACKED_ATTENTION=0` and
`KIMODO_MOTION_LAYER_CHUNK=1` to select the original reference layout and
grouping.

The packed path was compared against that reference for an 8-frame step and a
150-frame, 100-step in-distribution sample. The sampled state, root positions,
and local rotations were byte-identical. The longer sample fell from 14.49 to
4.55 seconds. Disabling only the graph cache raises it to 4.94 seconds. The
cache adds 96.4 MiB of GPU scratch and about 8 MiB of resident host memory, and
is bounded to the most-recent shape+mask configuration. Cached layer groups of
16 were also tested at 4.63 seconds, so eight remains the default.

Masked-batch cache reuse was verified bit-exactly on CPU: cached and
`KIMODO_MOTION_GRAPH_CACHE=0` raw outputs were byte-identical for padded
variable-length batches on all three released F32 motion checkpoints (SMPL-X,
SOMA and G1; one-step and multi-step DDIM) and on a synthetic-weight
transformer fixture, which additionally checks that the cached masked topology
is reused and that masked output differs from unmasked output.  The Vulkan
timings above were not re-run after this change because the verifying host has
no Vulkan device; exact GPU throughput impact is therefore unmeasured here.

### Masked-batch graph-cache benchmark (CPU, aarch64, 2026-12-20)

The masked-batch cache was measured on the released F32 motion checkpoints on
the audit host (aarch64, 8 cores, 11 GiB RAM + swap, no GPU/Vulkan; Linux
5.15.197-android13 kernel / Ubuntu 24.04.5 userland, glibc 2.39; GCC 13.3,
CMake 4.5.1, Ninja 1.13.2; GGML 0.20.2 @ `84fc743`).  Build:
`cmake -S . -B build/final-verify -G Ninja -DCMAKE_BUILD_TYPE=Release
-DKIMODO_ENABLE_VULKAN=OFF -DKIMODO_BUILD_TESTS=ON` and
`cmake --build build/final-verify -j2`; the other `KIMODO_*` cache variables
selected the local SMPL-X model and reference fixture for the ctest suite, but
the benchmark commands below pass the model path explicitly.  Runtime:
`KIMODO_BACKEND=cpu KIMODO_THREADS=4 KIMODO_PROFILE=1`, one process per run
(cold model load; the first diffusion step also builds the graphs on the
cached path), 5 DDIM steps, seed 42, separated CFG (the default).  The
embedding file was `tests/integration/data/multiprompt_embedding.f32`
replicated across samples by the CLI.  Two padded variable-length batch
configurations were measured:

* **C1**: `--num-frames 8,16` (B=2, max_frames=16, lengths 8/16; pad mask
  active; 4 unique CFG rows after row deduplication: text + constraint per
  sample, unconditional duplicate of constraint).
* **C2**: `--num-frames 6,12,18` (B=3, max_frames=18, lengths 6/12/18; pad
  mask active; 6 unique CFG rows).

Exact command shape (run once with each model, each `--num-frames` list, and
once with `KIMODO_MOTION_GRAPH_CACHE=0`; two replicates per cell):

```sh
KIMODO_BACKEND=cpu KIMODO_THREADS=4 KIMODO_PROFILE=1 \
  build/final-verify/kmd-generate MODEL.gguf - \
  --embedding tests/integration/data/multiprompt_embedding.f32 \
  --num-frames 8,16 --steps 5 --seed 42 --features-out OUTDIR
# reference: prepend KIMODO_MOTION_GRAPH_CACHE=0 to the same command
```

Per-step latency is the `profile motion.diffusion_step index=... ms=...`
value printed by the sampler (the first executed step is `index=4`); "warm"
is the median of executed steps 2-5.  Values are milliseconds; the bracket is
the min-max over all 10 step measurements (2 replicates x 5 steps).  `graph
builds` is the number of `profile motion.graph_cache nodes=...` lines per
5-step run: 8 (setup + two 8-layer graphs + output for both root and body)
on the first cached step and 0 thereafter; with caching disabled the run
prints 0 cache lines because every step constructs the same 8 stage graphs
anew (`profile motion.transformer ... calls=4` per transformer per step).

| model | config | cache | step median [min-max] | first step median | warm median | warm mean | wall median (s) | cache graph builds |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SMPLX-RP v1 f32 (273) | C1 (B=2,T=16) | on | 1521.3 [1436.0-1756.3] | 1639.1 | 1502.5 | 1502.9 | 8.73 | 8 |
| SMPLX-RP v1 f32 (273) | C1 (B=2,T=16) | off | 1574.5 [1543.7-1623.7] | 1607.8 | 1569.8 | 1575.1 | 8.82 | 0 |
| SMPLX-RP v1 f32 (273) | C2 (B=3,T=18) | on | 2510.5 [2460.3-2641.6] | 2491.8 | 2522.1 | 2526.9 | 13.41 | 8 |
| SMPLX-RP v1 f32 (273) | C2 (B=3,T=18) | off | 2512.0 [2464.0-2586.5] | 2546.7 | 2511.4 | 2509.5 | 13.53 | 0 |
| SOMA-RP v1.1 f32 (369) | C1 (B=2,T=16) | on | 1631.8 [1611.9-1752.7] | 1683.2 | 1631.8 | 1629.5 | 9.45 | 8 |
| SOMA-RP v1.1 f32 (369) | C1 (B=2,T=16) | off | 1646.1 [1598.9-1700.3] | 1616.3 | 1658.0 | 1657.2 | 8.93 | 0 |
| SOMA-RP v1.1 f32 (369) | C2 (B=3,T=18) | on | 2597.2 [2560.7-3141.6] | 2610.3 | 2594.7 | 2666.3 | 14.05 | 8 |
| SOMA-RP v1.1 f32 (369) | C2 (B=3,T=18) | off | 2621.1 [2605.0-4896.2] | 3414.7 | 2621.1 | 2952.5 | 16.50 | 0 |

Bit-exactness: every `features_XX.f32` output for both models, both configs and
both replicates was byte-identical between the cached and cache-disabled runs
(verified with `sha256sum`/`cmp`; e.g. SMPLX C1 `features_00.f32`
`009c102113da76630c7526130df47e0922b264537c53422df57e2f06ee247fd2`,
C2 `features_00..02` `4d54cb39...`/`4ddec090...`/`37e29483...`; SOMA C2
`features_00..02` `64973f19...`/`10f30c6f...`/`35c2246a...`).  The dedicated
cache-invalidation stress (`kimodo-cache-invalidation-test`) also passes
bit-exactly on SMPLX, SOMA and G1 across batch/frames/layer-chunk/mask changes,
single-slot A->B->A eviction, per-call input updates, cache disable/re-enable,
root/body/two-stage reuse, reload and a two-model-handle run
(SMPLX+SOMA) in about 23-29 s each; the synthetic-weight variant
(`kimodo-integration-motion-cache-parity-test`) adds a second G1-shaped model
and runs in ~27 s.

Honest reading of the CPU numbers: transformer compute dominates each step
(> 99%; about 1.4-2.6 s per step at 4 threads), so avoiding graph construction
and allocation yields only a small and noisy CPU speedup.  Median per-step
differences between cache on/off are within -3.4% to -0.1% on the first two
replicates (and a recheck of SOMA C2 uncached measured 2342-2903 ms, i.e.
comparable to or below the cached median).  Run-to-run variance on this shared
8-core ARM host is material and affects both modes: one SOMA C2 uncached
replicate had two outlier steps (4.2/4.9 s) before returning to ~2.6 s, and
one cached SOMA C2 replicate contained a 3.14 s step; a recheck uncached run
was faster than the cached median for some steps.  The cache's measurable
effect here is structural: 8 graph topologies are built once (first step) and
reused (0 rebuilds on warm steps) instead of 8 stage graphs per step, with
~39 MiB (C1) / ~60 MiB (C2) of retained CPU scratch across root+body and
tiny graph-metadata growth.  The earlier RTX 5070 Ti result (4.94 s
cache-disabled vs 4.55 s cached for a 150-frame 100-step sample, ~8%) suggests
that GPU/Vulkan latency benefits more from avoiding graph/allocation/upload
overhead, but Vulkan was not available on this host and the masked-batch cache
has not been GPU-timed.  Text-encoder timing and host/GPU wall-clock end-to-end
throughput were not part of this benchmark either.

The next optimization targets are:

1. Text LoRA kernel fusion. Packing reduces the number of narrow A projections,
   but the LoRA B result is still a separate F32 matrix multiplication and add
   for every base projection. A fused Vulkan operation would avoid those
   intermediate tensors.
2. Conversion-time packing. The LoRA A tensors are concatenated while each
   execution graph is built. Storing prepacked QKV and gate/up tensors in the
   bundle would reduce graph construction and metadata work.
3. Motion-kernel fusion. GPU compute is now about 38 ms of a 42 ms warm
   diffusion step. Fusing normalization/residual and feed-forward operations
   is the largest remaining single-request opportunity, but requires GGML or
   Vulkan kernel work and strict F32 parity validation.
4. Caller-controlled request batching. Independent prompts with matching
   shapes can share GPU launches when the caller can guarantee a full batch;
   this trades latency and activation memory for throughput.

For repeatable text measurements, `kmd-encode` accepts an optional repetition
count and reports every iteration:

```sh
KIMODO_BACKEND=vulkan KIMODO_TEXT_LAYER_CHUNK=32 KIMODO_PROFILE=1 \
  build/debug/kmd-encode generated/llm2vec-text-q8_0 \
  benchmarks/quantization/prompts/seed-train/03-jump.txt out/jump.f32 3
```

## Denoising progress reporting overhead (CPU, aarch64, 2026-12-20)

The DDIM progress display added to `kmd-generate` updates only at denoising
step boundaries.  The sampler checks one reporter pointer per step; when the
display is disabled (explicit off, or `auto` with a non-TTY stderr) the pointer
is null, so there is no formatting, allocation, clock query, or write.  When
enabled, each step formats into a fixed stack buffer (no `iostream`, no
allocation, no locks) and issues one `write(2)` to stderr (plus one 0% start
frame/line and one final 100% line/clear).  It does not touch GGML graphs,
threading, RNG, or numerical code; the reporter is invoked after the DDIM
`state.swap(next)` boundary only.  The hook is in
`src/denoiser.cpp`/`src/sequence.cpp`/`src/model.cpp`; the reporter and option
logic are in `src/progress.hpp` and `src/progress.cpp` (documented in
[docs/USAGE.md](USAGE.md#92-denoising-progress-display)).

Direct reporter microbenchmark (`progress_test`-style fixed-width 80-column
formatting plus `write(2)` to `/dev/null`, 200,000 updates in one session,
GCC 13.3 `-O2`): **452 ns/step** for forced-on plain non-TTY lines and
**653 ns/step** for TTY-style `\r` redraw frames.  This excludes terminal-device
latency and depends on the destination (a real TTY write can block/slow), but
shows the per-step work is small O(1) work at the step boundary: five steps
cost roughly 3 microseconds of CPU/syscall time, versus seconds of model
compute below.

### Real-model progress on/off wall-time comparison

Host and build: aarch64, 8 cores, 11 GiB RAM + swap, no GPU/Vulkan; Linux
5.15.197-android13 kernel / Ubuntu 24.04.5 userland, glibc 2.39; GCC 13.3,
CMake 4.5.1, Ninja 1.13.2; GGML 0.20.2 @ `84fc743`.  Build:
`cmake -S . -B build/agent-progress -G Ninja -DCMAKE_BUILD_TYPE=Release
-DKIMODO_ENABLE_VULKAN=OFF` then `cmake --build build/agent-progress -j4
--target kmd-generate`.  Runtime environment: `KIMODO_BACKEND=cpu
KIMODO_THREADS=4`; the pre-change baseline was `build/final-verify/kmd-generate`
(HEAD `593d9d5`).  One process per run (cold model load; piped stderr captured
by the harness), 16 frames, 5 DDIM steps, seed 42, separated CFG (default), no
constraints, embedding path.  Exact command per mode/model:

```sh
KIMODO_BACKEND=cpu KIMODO_THREADS=4 build/agent-progress/kmd-generate MODEL.gguf - \
  --embedding tests/integration/data/multiprompt_embedding.f32 \
  --frames 16 --steps 5 --seed 42 \
  --features-out OUTDIR/features --out OUTDIR/out MODE_FLAG
# MODE_FLAG: "--no-progress" or "--progress on" (stderr was a captured pipe,
# i.e. forced-on even on a non-TTY; --progress on emitted 6 plain lines:
# 0/5 start plus one per step, no carriage returns).
```

Five interleaved replicates per model/mode (alternating on/off order per
replicate, after one warm-up run per cell).  Times are wall-clock seconds for
the whole process (model load + graph setup + 5 steps + writes):

| Model | Progress OFF runs | OFF median | Progress ON runs | ON median | Median delta | Paired deltas (ON vs OFF) |
|---|---|---:|---|---:|---:|---|
| SMPLX-RP v1 f32 (273) | 6.262, 7.595, 6.974, 6.744, 6.893 | 6.893 | 5.880, 7.360, 6.453, 8.164, 7.528 | 7.360 | +6.77% | -6.10%, -3.09%, -7.47%, +21.06%, +9.21% |
| SOMA-RP v1.1 f32 (369) | 6.728, 6.580, 6.801, 8.214, 8.114 | 6.801 | 6.952, 6.980, 7.104, 7.274, 7.685 | 7.104 | +4.46% | +3.33%, +6.07%, +4.46%, -11.44%, -5.30% |
| G1-RP v1 f32 (417) | 7.161, 7.563, 8.180, 6.940, 7.697 | 7.563 | 7.365, 6.596, 7.762, 6.871, 9.440 | 7.365 | -2.62% | +2.85%, -12.80%, -5.10%, -1.00%, +22.65% |

Honest reading: the deltas change sign across models and replicates (paired
medians -3.09%, +3.33%, -0.99%; paired ranges span -12.8%..+22.7%), matching
the ~1.3-2.8 s spread of the individual runs on this shared 8-core host.  The
progress display has no repeatable measurable wall-time cost at this step
count; the variation is host/run noise, as expected from ~0.5 µs per step
formatting/write versus ~0.9-1.1 s per transformer step.  The benchmark's
per-step progress `elapsed` (denoising-only) at 5 steps was 5.4 s (SMPLX) and
4.4 s (SOMA, G1) in the baseline comparison below.

### Bit-exactness (real weights and synthetic)

Progress goes only to stderr.  All output files and stdout were compared:

* Synthetic-model CLI test (`kimodo-integration-progress-cli-test`, nonzero
  sparse synthetic GGUF): progress off, forced `--progress on` (piped), env
  `KIMODO_PROGRESS=on/off/auto`, and flag/env precedence combinations produce
  byte-identical stdout and every output file for single, batched multi-sample,
  multi-prompt sequence (2 samples × 2 segments), and steps=1 constrained
  `--features-out`/`--condition-out`/`--stats-out`/`--out` runs.
* Real weights, all three released F32 checkpoints, `--frames 16 --steps 5
  --seed 42` (same command shape above), baseline
  `build/final-verify/kmd-generate` (sha256
  `d71b2aedab13ed345c42b71ed70fd2a74eddd264fd9c4db2294fa18d1b5b2626`) vs new
  `--no-progress` vs new `--progress on`: stdout (64 bytes) and all four
  artifacts byte-identical (`cmp`/sha256); baseline stderr == new off stderr.
  Hashes verified identical across baseline/off/on and all benchmark runs:

  | Model | features.f32 | meta.json | root_positions.f32 | local_rotations_xyzw.f32 |
  |---|---|---|---|---|
  | SMPLX | `e51b14ccda5de67bf8288b349977687f05bbcd3a1672634048c8ab7a71f87189` | `c25259742d6a30028cbee9e077811241f08184919067472580b7b5d92a98e894` | `38c9b34886cf162313f17220dc1c6d00c626c9347f2dce6e9fa3f97303436dc8` | `600cf394120cc073deca5b5624a6a68ea3ce9c3b35d31f4e5d7346f3ef747ba9` |
  | SOMA | `2911594c94c6470f09e0576f03253f8c6e902ba8abf883d16b746dacc3a07d0c` | `c79b2a61960b08b5a8d4b81d247730fcd4fa6e6bbaa04061d27d55e29ec12d8d` | `7a94e15a285651e5d82ebef3ae6d4de368aa2adf805f59c976f1d4a2b37bdf44` | `265c71119807653207e8752cc1fde581e7aa54e734cbe349b8058dad8a3614d9` |
  | G1 | `b0391fe97728386fe998e75fc52ee7869295e17a0d750c77da70bbacb49c280d` | `c16ab43213ae6b2d02a50834e8293d95d2ee7c692bf433f03707663326adf37e` | `48927524f61cd3caf6ced8bd9c5db3d8567fd1a7551b4d804651336fc20bc9a1` | `2306c06e160cd52047f2b4145e3dc4057f68fb11a2512683c2c0cd3af9200d17` |

* Library opt-in check: `kimodo::model::generate_embedding` with the internal
  thread-local reporter installed vs absent produced bit-identical
  `root_positions`/`local_rotations_xyzw`; the reporter wrote only to its test
  pipe.  The C/C++ APIs leave the hook null by default; no public ABI changed.
