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
