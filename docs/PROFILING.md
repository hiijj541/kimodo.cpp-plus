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

## F32 mul_mat weight-stationary blocking (CPU, aarch64, 2026-12-26)

### What changed

The CPU fallback in `ggml/src/ggml-cpu/ggml-cpu.c`
(`ggml_compute_forward_mul_mat`) split both the weight-row dimension (`nr0`)
and the activation-column dimension (`nr1 = ne1 * ne2 * ne3`) into
`chunk_size = 16` chunks and handed out `(row_chunk, column_chunk)` work items
with row chunks innermost.  The existing `small_quantized_nr1` optimization
(which keeps all columns in one chunk for 17–128 columns) deliberately
required `ggml_is_quantized(src0->type)`, so it did not cover F32.

For the motion transformer, `nr0` is 1024/2048/3072 and `nr1` is
`(52 + frames) * unique_cfg_rows`: 106–136 for short single-prompt runs, 404 for
150 frames with two CFG rows.  The old plan therefore used
`ceil(nr1 / 16) = 7..26` column chunks, and every column chunk re-streamed the
entire F32 weight matrix from L2/L3/DRAM.  Inside the F32 `2x2` NEON kernel the
outer loop is over 16-column blocks and the inner loop is a 16-row block, so a
16-row chunk's weight block (64 KiB for `K=1024`) plus one two-column activation
tile (8 KiB) exceeded the 64 KiB L1D: weight rows were reloaded from L2/L3 for
each column pair as well.

The new F32 path keeps all `nr1` columns in one chunk (`nchunk1 = 1`) and
parallelizes over weight-row chunks of at most 16 rows.  The row-block size is
chosen so that the weight block plus one 2-column activation tile fits a 48 KiB
L1 budget: `row_block = floor((48 KiB - 2*K*4) / (K*4))`, rounded down to an
even number and clamped to 2..16.  This yields 10 rows for `K=1024` (48 KiB
working set), 4 rows for `K=2048`, 14 rows for `K=737/738`, and up to 16 rows
for smaller `K`.  Each work item owns a row block that stays in L1D while the
kernel walks all column blocks and column pairs, so every weight row is loaded
once per matmul and reused across all activation columns; the activation matrix
is streamed once per row block, mostly from shared L3.

Because every chunk spans at most 16 rows, the existing 16x16 inner kernels
(`ggml_compute_forward_mul_mat_f32_2x2` and the generic
`ggml_compute_forward_mul_mat_one_chunk`) and their exact per-output FMA order
and reduction tree are unchanged.  Eligibility is conservative: contiguous
F32/F32 matrices, `nr1 > 16`, `0 < ne00 <= 2048`, weight size `nr0*ne00*4 >=
1 MiB`, `vec_dot_num_rows == 1`, non-NUMA, and at least `2*nth` row chunks
(103–308 chunks for the motion projections, so 9–77 chunks per thread at 4
threads).  Small per-slice attention matrices (33–163 KiB), the `K=4096`
`embed_text` projection (16 MiB weights, once per transformer), `nr1 <= 16`
timestep/heading projections, tiny root output projection, non-contiguous
operands, multi-row dot kernels and NUMA systems keep the previous chunking and
fallback.  `GGML_CPU_DISABLE_F32_WEIGHT_STATIONARY=1` is an A/B opt-out
(initialized once in `ggml_cpu_init`, like `GGML_CPU_DISABLE_FUSION`); the
default is enabled and bit-exact.

### Observed motion shapes and weight streaming

A temporary `GGML_CPU_F32_WS_LOG=1` counter was run for one SOMA v1.1 diffusion
step (two unique CFG rows, `KIMODO_THREADS=4`) at 16 and 150 frames, then
removed; the shapes/counts below are the observed values (per-step counts:
16 layers × 2 root/body transformers = 32 calls for the four per-layer
projections; setup/output once per transformer):

| Projection | nr0 | K | nr1 (16f / 150f) | Weight MiB | Old column chunks | New row block / chunks | Weight MiB read/step before → after (16f) | before → after (150f) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `self_attn.in_proj` QKV | 3072 | 1024 | 136 / 404 | 12.0 | 9 / 26 | 10 / 308 | 3456 → 384 | 9984 → 384 |
| `self_attn.out_proj` | 1024 | 1024 | 136 / 404 | 4.0 | 9 / 26 | 10 / 103 | 1152 → 128 | 3328 → 128 |
| `linear1` MLP up | 2048 | 1024 | 136 / 404 | 8.0 | 9 / 26 | 10 / 205 | 2304 → 256 | 6656 → 256 |
| `linear2` MLP down | 1024 | 2048 | 136 / 404 | 8.0 | 9 / 26 | 4 / 256 | 2304 → 256 | 6656 → 256 |
| `input_linear` root/body (2 calls) | 1024 | 738 / 737 | 32 / 300 | 2.88+2.88 | 2 / 19 | 14 / 74 | 11.5 → 5.8 | 109.5 → 5.8 |
| body `output_linear` (1 call) | 364 | 1024 | 32 / 300 | 1.42 | 2 / 19 | 10 / 37 | 2.84 → 1.42 | 27.0 → 1.42 |
| `embed_text` root/body (2 calls) | 1024 | 4096 | 100 / 100 | 16.0 | 7 / 7 | unchanged (K>2048) | 224 → 224 | 224 → 224 |
| attention scores `k·q` | 68/202 | 128 | 1088 / 3232 | 0.033/0.099 per slice | 68 / 202 | unchanged (<1 MiB) | tiny | tiny |
| attention values `p·vᵀ` | 68/202 | 68/202 | 2048 / 2048 | 0.018/0.156 per slice | 128 / 128 | unchanged (<1 MiB) | tiny | tiny |

Summing the four per-layer projections (the dominant 32 calls per step) gives
**9.0 GiB → 1.0 GiB of weight reads per step at 16 frames (9.0× fewer)** and
**26.0 GiB → 1.0 GiB at 150 frames (26.0× fewer)**; including `input_linear`,
body output and the unchanged `embed_text` gives about 9.23 GiB → 1.23 GiB
(7.5×) and 26.35 GiB → 1.23 GiB (21.5×) respectively.  These are logical stream bytes ignoring
shared-cache residency; each 4–12 MiB weight matrix is distinct per layer and
the 32 MiB/layer active set does not stay resident across layers, and the old
2x2 kernel additionally re-read weight rows from L2 for each column pair.
Eliminating those L2/L3 stalls is what matters: for one `3072x1024` QKV op at
16 frames, the old kernel's weight-row L2 traffic is ~816 MiB (12 MiB × 68
column pairs) plus activation traffic, versus ~12 MiB of weights read once plus
308 row-block activation streams of 0.531 MiB (~164 MiB, largely shared L3) —
roughly 4–5× less L1/L2 traffic.  At 150 frames the same comparison is ~2424
MiB versus ~486 MiB activation + 12 MiB weights.  FLOPs are identical and the
per-output arithmetic is unchanged: chunking only decides which thread/chunk
computes each output, and the 2x2 kernel computes each of its four outputs with
the exact `ggml_vec_dot_f32` FMA sequence and reduction tree (odd rows/columns
and column-dimension boundaries take the existing scalar fallback).

### Bit-exactness evidence

`kimodo-f32-mul-mat-test` runs 19 shapes in a child process with
`GGML_CPU_DISABLE_F32_WEIGHT_STATIONARY=1` and the parent with the default on,
then compares every output byte-for-byte.  It covers the motion projections
(K=1024/2048, N=17/33/136/201/404), odd row/column sizes, K=738 generic path,
3D column grouping across `ne1` boundaries, 4D broadcast columns, a
non-contiguous `src1` view, deliberately excluded shapes (K=4096, small
weights, K=2, N=16), and the same shape at 1/4/8 threads (whose outputs are
also asserted equal to each other).  All 19 cases are byte-identical.

### Reference speed measurements (interleaved; thermal/scheduling noise)

These numbers are reference evidence only.  The host is shared and its
sustained throughput shifted during the session (an earlier quiet run measured
shorter steps than the final interleaved sweep).  Three variants were rotated
in interleaved order per replicate (baseline binary, optimized binary, and the
optimized binary with `GGML_CPU_DISABLE_F32_WEIGHT_STATIONARY=1`), each in a
fresh process; all output hashes were identical across variants and replicates.

Full-model interleaved sweep (`KIMODO_BACKEND=cpu KIMODO_THREADS=4`, embedding
path, seed 42, 5-step/5-step/3-step cases; step = median of
`profile motion.diffusion_step` over executed steps, min–max in brackets;
wall includes model load):

| Case | Variant | Wall median (s) [min–max] | Step median (ms) [min–max] |
|---|---|---:|---:|
| v1.1, 16 frames, 5 steps (4 reps) | baseline | 7.350 [7.087–7.554] | 1284.3 [1183.3–1408.6] |
| | optimized | **6.503** [6.223–6.605] | **1079.7** [1035.0–1315.0] |
| | opt-out | 7.326 [7.266–7.386] | 1275.7 [1214.5–1378.0] |
| v1.1, 60 frames, 5 steps (3 reps) | baseline | 11.205 [11.177–12.040] | 2093.8 [1968.1–2253.5] |
| | optimized | **9.616** [9.575–10.544] | **1749.5** [1685.4–1956.9] |
| | opt-out | 11.050 [11.046–11.195] | 2024.3 [1953.6–2080.4] |
| v1.2, 150 frames, 3 steps (3 reps) | baseline | 13.622 [13.320–14.174] | 4125.9 [4019.8–4416.9] |
| | optimized | **11.883** [11.870–12.098] | **3615.8** [3552.6–3815.2] |
| | opt-out | 13.302 [13.180–13.450] | 4073.3 [4029.2–4202.2] |

Relative to baseline, optimized per-step medians are 15.9% (16f), 16.4% (60f)
and 12.4% (150f) lower (1.19×, 1.20× and 1.14× faster); wall medians are
11.5%, 14.2% and 12.8% lower.  The opt-out is within −3.3%..−0.7% of baseline
(noise), confirming the effect is from this change.  An earlier 4-replicate
interleaved run at frames 16 in a quieter host state measured step-0 medians
870.0 ms baseline / 683.8 ms optimized / 848.0 ms opt-out (1.27×).

Isolated kernel microbenchmark (`/tmp` standalone ggml driver using the same
baseline/optimized shared libraries; 40 iterations warm or 15 iterations with a
64 MiB read-flush, pinned to big cores; every output hash matched baseline):

| Shape (M×N×K) | 4-thread warm baseline → opt (ms) | 1-thread warm baseline → opt (ms) | 4-thread cold-flush baseline → opt (ms) |
|---|---:|---:|---:|
| 3072×136×1024 (QKV) | 12.63 → 9.95 (1.27×) | 43.78 → 33.51 (1.31×) | 14.00 → 11.86 (1.18×) |
| 1024×136×1024 (out) | 3.67 → 3.09 (1.19×) | 12.48 → 10.89 (1.15×) | 5.17 → 5.36 (0.96×, noisy) |
| 2048×136×1024 (linear1) | 7.81 → 6.47 (1.21×) | 28.27 → 21.92 (1.29×) | 10.31 → 7.39 (1.40×) |
| 1024×136×2048 (linear2) | 8.40 → 7.89 (1.06×) | 27.55 → 24.11 (1.14×) | 8.88 → 8.78 (1.01×) |
| 1024×136×738 (input_linear, generic path) | 4.11 → 4.96 (0.83×, very noisy min 4.00→3.90) | — | — |
| 3072×404×1024 (QKV, 150f) | 36.65 → 29.01 (1.26×) | — | 40.12 → 30.23 (1.33×) |
| 1024×404×1024 (out, 150f) | 11.19 → 9.98 (1.12×) | 36.69 → 31.74 (1.16×) | — |
| 1024×404×2048 (linear2, 150f) | 23.34 → 23.90 (0.98×, min 21.36→20.74) | 81.96 → 71.25 (1.15×) | — |

The F32 `2x2` wall is within a few percent of the per-core NEON FMA/load
throughput limit on the big cores (the kernel was already at ~1 FMA/load), so
the achievable gain is bounded by eliminating memory stalls rather than
raising peak FMA throughput.  Results on the small/medium projections are
consistently positive; the largest-K or very short matrices show run-to-run
noise, and the generic `K=738` path's warm-cache median is not a reliable win
(the full-model runs that include it are consistently faster).  This is why
the change is defended by the logical traffic reduction above and the
interleaved full-model results, not by any single timing sample.



## Text embedding cache (CPU, aarch64, 2026-12-26)

### Mechanism and where the work goes

`src/embedding_cache.hpp` adds a bit-exact cache inside
`llm_text_encoder::encode`.  Prompt tokenization and the existing
`1..511` token-count validation still run on every call; only then is the
SHA-256 cache key built and the process-wide in-memory LRU (default 64
entries) and, when enabled, the persistent disk cache
(`KIMODO_TEXT_EMBEDDING_CACHE=disk`) consulted.  On a miss the existing
embedding-table read, 32
transformer layers and final RMS norm/pooling run unchanged, then the 4096
F32 results are stored only if all values are finite.  On a hit no layer
weight tensor is read and no GGML graph is built or executed: the 4096 floats
are returned directly from the memory cache or from a validated disk entry.

The key is SHA-256 over a versioned length-delimited serialization of the
exact prompt bytes plus the encoder identity (canonical model/tokenizer paths,
POSIX size/mtime/ctime/device/inode, full tokenizer SHA-256, GGUF metadata and
sampled-window model fingerprint, actual/requested backend, Vulkan device and
parity switches or CPU feature flags, GGML version/commit, layer-chunk and
resident-limit settings, packed-LoRA flag, and cache/numerics versions).
Before each encode the file metadata is re-checked cheaply; a mid-process
change bypasses the cache (`cache=stale`) instead of reading or writing a
possibly stale entry.  Disk entries are 16464-byte little-endian records
(`KMDEMB01` magic, version, dimensions, key digest, payload SHA-256, 4096 F32
values), written through an exclusive same-directory temp file and atomic
rename, validated for exact size/version/key/checksum/finiteness, removed only
when the path still matches the inode/size/mtime that was read, and bounded by
oldest-mtime eviction.  Full details are in [docs/USAGE.md](USAGE.md) §9.4.

Identity fingerprinting at `llm_text_encoder::load` reads the 7.3 MB tokenizer
in full (SHA-256) plus the first 256 KiB GGUF metadata prefix and 64 KiB
midpoint/suffix windows of each large model file (384 KiB total for the
monolithic Q4_K bundle).  With `KIMODO_TEXT_LAYER_CHUNK=4` this added about
54–101 ms across host states (57 ms in the initial run, 101 ms in a slower
state) to the ~204–218 ms Q4_K load
(`profile text.cache_identity files=2 ms=...`), versus 7+ seconds for a fresh
encode.  `KIMODO_TEXT_EMBEDDING_CACHE=off` skips fingerprinting entirely.

### Reference measurements (profiling on)

Reference runs with the real `Llama-3-Kimodo-Q4_K.gguf` bundle
(4.39 GB, 16-token prompt) and `KIMODO_BACKEND=cpu KIMODO_THREADS=4
KIMODO_TEXT_LAYER_CHUNK=4 KIMODO_TEXT_RESIDENT_LIMIT_MIB=512`, one process per
row unless noted.  Wall times include model/tokenizer load; the host was
shared and page-cache/thermal state varied, so treat these as reference
evidence, not a benchmark guarantee:

| Case | Wall | Notes |
|---|---:|---|
| fresh encode, cache off, baseline binary | 10.544 s | reference output sha256 `e55e3a38…08308a` |
| fresh encode, cache off, optimized binary | 10.179 s | byte-identical to baseline; no fingerprinting |
| disk cache miss (fresh encode) | 10.161 s | writes one 16464-byte entry; profile `cache=miss` |
| disk cache hit, new process, empty memory cache | 0.348 s | profile `cache_hit=disk`; encode itself ~1 ms |
| memory hit in process (`REPETITIONS=2`; first iteration disk hit, second memory hit) | 0.384 s total | second iteration profile `cache_hit=memory`; encode ~1.8 ms |
| prompt 2 disk miss (baseline / optimized) | 7.658 s / 7.657 s | byte-identical; second entry; distinct output hash |
| `KIMODO_TEXT_PACKED_LORA=0` (optimized, same cache dir) | 9.711 s | key/entry miss, output still byte-identical |
| `KIMODO_TEXT_EMBEDDING_CACHE=off` with cache dir configured | 9.749 s | no directory/entry created, output byte-identical |
| alias bundle path (hardlink model+tokenizer) miss | 9.763 s | canonical-path key miss, output byte-identical |
| multi-prompt text, 2×8-frame segments, repeated prompt (baseline) | 23.291 s | encodes both segments |
| multi-prompt text, optimized cold disk cache | 13.208 s | encodes segment 1, memory hit for segment 2 |
| multi-prompt text, optimized warm process | 3.401 s | disk hit for segment 1, memory hit for segment 2; all outputs byte-identical to baseline |

The real-bundle model test (six full encodes plus hits/recoveries/invalidations)
passed in 45.10 s under CTest; in that test a memory hit measured 1.75 ms and a
repaired-entry disk hit 0.75 ms per encode against 7.3–8.1 s fresh encodes.
The single-prompt CLI cache test measured 8.01 s for the first process and a
sub-second hit in the second process.  The physical work removed is structural:
a fast encode reads/streams the quantized text model through all 32 layer
graphs plus the embedding/final-norm graphs; a hit runs only tokenization,
stat checks, one SHA-256 key and a cache lookup — zero transformer/LM forward
passes and zero layer weight-tensor reads.

### Invalidation and recovery spot checks

The real-bundle model test (`kimodo-text-embedding-cache-test`, CTest) and
the CLI test (`kimodo-text-embedding-cache-cli-test`) verify:

* cache-disabled fresh encode vs cache-enabled first encode: byte-identical
  (`memcmp`/SHA-256);
* memory hit and cross-instance disk hit: byte-identical to the fresh encode;
* prompt change: cache miss, distinct entry, output differs from prompt 1 and
  matches the unsaved baseline encode;
* corrupt/truncated disk entry: safe removal, re-encode, repaired file, next
  disk hit byte-identical;
* `KIMODO_TEXT_LAYER_CHUNK=4 → 8`: distinct key/entry, output still
  byte-identical;
* `KIMODO_TEXT_PACKED_LORA=0`: distinct key/entry, output byte-identical;
* canonical bundle/tokenizer path change (hardlinked temporary bundle):
  distinct key/entry, output byte-identical; additionally a real-bundle
  same-path tokenizer-content spot check (copy a tokenizer beside a symlinked
  model, then append one byte to that same tokenizer file: size/ctime/content
  change) produced `cache=miss`, a second entry, and byte-identical output
  (`/root/work/kimodo-plus/outputs/f32_opt_embed_cache/tokenizer_invalidation/`);
* `KIMODO_TEXT_EMBEDDING_CACHE=off` with a cache directory configured: no
  directory/entry created and output byte-identical;
* missing model path, malformed/empty GGUF and incomplete component bundle
  still fail at load even with a warm cache.

The model-free `kimodo-embedding-cache-test` additionally covers SHA-256 test
vectors, key field separation (including embedded NUL/UTF-8 prompts), every
entry corruption class (magic/version/dimensions/key/checksum/truncation/
extra bytes/non-finite), in-memory LRU bounds and thread safety, disk
permissions (0700 directory / 0600 entry), atomic concurrent writers/readers,
bounded eviction with unrelated-file preservation, symlink-entry rejection,
cross-process persistence, file-stat/content fingerprint invalidation, config
parsing, and an injected fake encoder (memory/disk hit, corrupt repair,
identity mismatch, encoder error, non-finite output, disabled mode).

### Limits and caveats

* The full multi-GB model payload is not hashed per run; identity uses
  metadata (size/mtime/ctime/device/inode) plus GGUF metadata and sampled
  windows, with the tokenizer fully hashed.  Normal writes, renames and
  same-size/same-mtime in-place replacement change ctime/inode and therefore
  miss; an exotic modification that preserves ctime and stays outside the
  sampled windows would not be seen on a POSIX filesystem that allowed it.
* A hardlink or metadata operation on the model/tokenizer updates ctime and
  conservatively invalidates existing entries (documented in USAGE §9.4).
* `KIMODO_TEXT_LAYER_CHUNK=32` resident mode still uploads all layers during
  `load`, before `encode`, so a cache hit saves compute but not that resident
  upload.  `load` validates the GGUF catalog/tokenizer but does not read layer
  weight payloads; a payload truncated only after catalog validation can be
  served from a warm entry while a fresh encode would fail.
* The reference timings above are from a shared, heterogeneous 8-core ARM
  host (per `/proc/cpuinfo` MIDR part IDs: 4× `0xd46`, 3× `0xd4d`, 1× `0xd4e`)
  with thermal/frequency drift; hits are small enough that load time and
  filesystem state dominate process wall time, while miss timings vary by
  ±20% between runs.  The CPU build has no Vulkan device; Vulkan identity
  fields were verified by unit tests and code inspection, not on a GPU.
