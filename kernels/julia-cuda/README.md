# julia-cuda

A GPU inference engine for [Julia-1](https://huggingface.co/SupersonicLabs/Julia-1) (the
22-layer ModernBERT typed-decision model), with kernels in
Rust ([cuda-oxide](https://github.com/NVIDIA/cuda-rust)) and a host on
[cudarc](https://github.com/coreylowman/cudarc). [julia-rs](https://github.com/arnu515/julia-rs)
(the CPU engine) is the reference: checkpoint loading, tokenizer, request format and f32 outputs.

It has two encoder paths. The **per-step kernels** (the default; tag `unfused-reference`): every
step of the forward pass is its own kernel launch, with the fusions that fit in a GEMM epilogue.
The **layer kernel** (`--layer-fused`; tag `layer-kernel`): each encoder layer as one persistent
launch, its five steps as phases with grid barriers in between, running the same tile code. The
**megakernel** (`--mega`, `--mega-head`) runs the embedding and all 22 layers (and with
`--mega-head` the head) in one cooperative launch. Every path has run on the 2080 Ti and the RTX
PRO 5000 Blackwell (below).

## Results

The 2000 typed-decisions questions (`--max-length 1024 --head-length 512`, 293 tokens on
average), RTX 2080 Ti, one request at a time:

| engine | correct | same answer as julia-rs f32 | mean per request, wall | on the GPU |
| --- | ---: | ---: | ---: | ---: |
| julia-cuda, per-step kernels | 1451 | 2000 / 2000 | 2.18 ms | 1.92 ms |
| julia-cuda, layer kernel (`--layer-fused`) | 1450 | 1997 / 2000 | 2.10 ms | 1.83 ms |
| Julia-1's PyTorch runtime + CUDA graphs (`--cuda-graphs`) | 1452 | 1998 / 2000 | 6.28 ms | |
| Julia-1's PyTorch runtime (fp16, `tools/torch_baseline.py`) | 1452 | 1998 / 2000 | 23.2 ms | |
| julia-rs f32 (CPU) | 1451 | | 68.1 ms (Core Ultra 9 185H, 6 cores) | |

GPU time (embed to logits) is the mean of three runs of each julia-cuda engine, alternated in one
session: per-step kernels 1.934, 1.908, 1.920 ms; layer kernel 1.815, 1.833, 1.844 ms. The layer
kernel is faster in every pair, by 4.7% on average, mostly on long requests (the medians are
within 1.6%, the p99s ~6% apart). Wall time (parse to result) is from one earlier run of each.

Of the layer kernel's three different answers, two are near-ties (julia-rs's margin 0.04 logits)
and one is not (0.34); its mean |Δlogit| to julia-rs is the per-step kernels' (0.0224 vs 0.0225).
The likely cause is a different summation order (tile plans, atomic row statistics) in f16.

### RTX 2080 Ti at `master` (1de7551), 2026-11-14

Setup:
- the same 2000 questions and flags;
- gnode074, clocks not locked (no admin), SM at 1.74-1.89 GHz as the card warmed up;
- `--check` passes;
- one run of each path:

| path | correct | same answer as julia-rs f32 | mean per request, wall | on the GPU |
| --- | ---: | ---: | ---: | ---: |
| per-step kernels | 1451 | 1998 / 2000 | 1.993 ms | 1.834 ms |
| per-step, full head (`--head-full`) | 1451 | 1997 / 2000 | 2.027 ms | 1.869 ms |
| layer kernel (`--layer-fused`) | 1452 | 1999 / 2000 | 1.989 ms | 1.831 ms |
| megakernel (`--mega`) | 1451 | 1999 / 2000 | 1.958 ms | 1.799 ms |
| megakernel, preload | 1451 | 2000 / 2000 | 2.093 ms | 1.934 ms |
| megakernel with the head (`--mega-head`) | 1451 | 1998 / 2000 | 1.997 ms | 1.840 ms |
| megakernel with the head, preload | 1450 | 1999 / 2000 | 2.124 ms | 1.966 ms |
| per-step, batches (`--batch-concat`) | 1451 | 1999 / 2000 | 1.307 ms | 1.289 ms |
| layer kernel, batches | 1451 | 2000 / 2000 | 1.307 ms | 1.288 ms |

**Paths alternated, three rounds** (megaLaya's `julia_cuda_cli`), mean GPU ms:

| per-step | layer kernel | megakernel | megakernel, preload | mega-head | mega-head, preload |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.854 | 1.864 | 1.831 | 1.970 | 1.868 | 1.990 |

- The megakernel is the fastest single-request path, but only by about 1%. On this GPU (68 SMs,
  5.5 MB of L2) the three paths are within 2%.
- Preload costs 6-7% here, probably because the prefetches compete with the current phase for
  DRAM bandwidth. This isn't profiled: ncu needs the GPU counters, which are admin-only on this
  cluster.

**Against `master` before this round (abe3c6a)**, alternated in one job, three rounds each, mean
per request:

| path | GPU time | wall time |
| --- | --- | --- |
| per-step kernels | 1.983 → 1.895 ms (-4.4%) | 2.227 → 2.056 ms (-7.7%) |
| layer kernel | 1.898 → 1.905 ms (+0.4%, noise) | 2.140 → 2.065 ms (-3.5%) |

These numbers differ from the table at the top because they come from different sessions with
unlocked clocks. Compare runs only within one session.

**`--calibrate`.** It alternates between per-step and the megakernel from one length bucket to
the next: the paths differ by only 1-3% at each length, so single timings decide it. Over three
alternated rounds, Auto averaged 1.903 ms against 1.855 for `--mega` and 1.885 for per-step.
Pass `--mega` on this GPU.

### Where a GEMM's time goes on the 2080 Ti, and what was tried

In the layer kernel, barrier hand-overs are about 5% of a layer (2.4 of 45 µs at 72 tokens). The
GEMM tasks' K loops dominate, at about 0.47 µs per 32-deep step. Everything below was measured
in three alternated rounds of the 2000 questions against `master`, all in the same job on one
card.

- **Kept: each thread's load, store and `ldmatrix` addresses are computed once per task**
  (`gemm::Addrs`), not every K step. Mean GPU ms per request: per-step 1.866 → 1.845 (-1.1%),
  megakernel 1.840 → 1.821 (-1.0%), layer kernel 1.878 → 1.870 (-0.4%). Faster in every round,
  with the same answers.
- **Tried, not kept.** Each is recorded in a commit on `opt/kpipe` with its numbers, then
  reverted.

  | change | per-step | layer kernel | megakernel | notes |
  | --- | --- | --- | --- | --- |
  | two K steps' loads in flight, a second register set (first version) | +1.4% | | | |
  | the same, unrolled so no register copy waits for the loads | -2.4% | +4.4% | +2.9% | noisy node |
  | explicit `ld.global` / `st.shared` (the GEMM's loads and stores compile to generic `LD`/`ST`) | within ±0.6% | within ±0.6% | within ±0.6% | |
  | two groups of 4 warps per tile, each doing half of every K step | no gain | | | |
  | f16 accumulation within each K step, added to f32 once per step | -2.5% | +1.6% | -0.6% | 1995/2000 same answers as julia-rs; mean \|Δlogit\| 0.027 against 0.022 |

**What the K-step timing in `--time` shows** (thread 0's clock64; its clock reads order the
loop's instructions, so it overstates the wait for loads; use it for direction):

| | compute (next loads issued) | store (waiting for those loads) | barrier |
| --- | ---: | ---: | ---: |
| 72 tokens, 32-row tiles, one block per SM | 0.196 µs | 0.150 µs | 0.02 µs |
| 363 tokens, 64-row tiles, two blocks per SM | 0.45 µs | 0.06–0.07 µs | 0.03 µs |

The compute part is close to the tensor cores' rate. On GeForce cards f32 accumulation runs at
half the f16 rate (53.8 against 107.6 TFLOP/s on the 2080 Ti):
- 16 `HMMA.1688.F32` per warp per step need at least 256 cycles;
- with two warps per scheduler, a step needs 1024 cycles, about 0.55 µs.

So at long lengths the GEMMs are bound by the f32-accumulate tensor rate. At short lengths too
few tiles keep the SMs busy: 54 tasks for 68 SMs at 72 tokens.

### Batches on the 2080 Ti (`--batch-concat --batch-rows`)

A single request leaves most of the GPU idle: on average 296 tokens, while the per-row cost of
the forward pass keeps falling up to several thousand rows (the encoder alone: about 13 µs per row
at 72 rows and 4.4 at 1024; the whole forward pass in batches: 3.0 at 7447 rows on average). `--batch-concat` concatenates consecutive requests into one forward pass. Batches
used to stop at `--max-length` rows (1024 here); `--batch-rows` lets them grow (up to 16384 rows
and 32 requests).

Setup:
- `scripts/batch_sweep.sh` in megaLaya, at f229c71;
- the 2000 questions, 3 alternated rounds in one job;
- unlocked clocks, SM at 1.6–1.86 GHz.

Mean GPU ms per request (a batch's time divided by its requests, so this is the throughput),
with each batch's own GPU time (what a request waits for once its batch starts):

| | per request, per-step kernels | per request, layer kernel | one batch, per-step (mean / p99) | requests per batch | same answer as the per-step run alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| one request at a time | 1.858 | 1.864 | | 1 | 2000 / 2000 |
| megakernel, one at a time | 1.816 | | | 1 | 1998 / 2000 |
| batches of up to 1024 rows | 1.256 | 1.249 | 3.6 / 4.0 ms | 2.8 | 1999 / 2000 |
| 2048 rows | 1.017 | 1.096 | 6.5 / 7.0 ms | 6.3 | 1999 / 2000 |
| 4096 rows | 0.907 | 1.010 | 12.2 / 12.7 ms | 13.3 | 1998 / 2000 |
| 8192 rows | 0.869 | 0.964 | 22.1 / 24.3 ms | 25.2 | 1999 / 2000 |
| 16384 rows | 0.858 | 0.956 | 27.5 / 37.6 ms | 31.7 | 1998 / 2000 |

- **4096 rows halves the GPU time per request** against the megakernel one at a time (0.907
  against 1.816 ms): about 1100 requests per second.
  - Beyond that the gain is small: 8192 rows is 4% faster and makes each batch wait twice as
    long.
  - At 16384 rows the 32-request cap ends most batches first (9369 rows on average).
- **With batches the per-step kernels beat the layer kernel**, by 6–10% from 2048 rows on. Big
  batches give every GEMM enough tiles to fill the SMs, so the layer kernel's per-phase plans no
  longer help, and its grid barriers still cost. Batching inside the megakernel would not pay,
  so it isn't built.
- **Accuracy is unchanged:** 1450–1452 correct in every run, and julia-cuda's `--check` passes
  with batches of up to 24 requests and 5220 rows (within 2.9e-2 of each request alone; the limit
  is 0.1).
- **The old figure,** 1.307 ms per request with `--batch-concat` (the table above), is the 1024-row
  cap with 16 requests at most.

In megaLaya's bench (fixed shapes, median GPU ms per call), five requests as one pass
(`unfused-batch`) against five passes queued back to back (`unfused`):
- N = 128: 3.02 against 6.40 ms;
- N = 512: 8.48 against 13.29 ms;
- N = 1024: 17.04 against 21.62 ms.

PyTorch with CUDA graphs runs the same [5, N] batches in 6.22, 19.43 and 41.73 ms.

### RTX PRO 5000 Blackwell (sm_120, 110 SMs, 100 MB L2), 2026-11-14

The same 2000 questions and flags, one run of each path (per-step: three alternated runs, all
within 0.002 ms), clocks not locked (no admin on that machine), build `opt/sm120-tune`:

| path | correct | same answer as julia-rs f32 | mean per request, wall | on the GPU |
| --- | ---: | ---: | ---: | ---: |
| per-step kernels | 1451 | 1997 / 2000 | 0.925 ms | 0.852 ms |
| per-step, full head (`--head-full`) | 1451 | 1999 / 2000 | 0.931 ms | 0.858 ms |
| layer kernel (`--layer-fused`) | 1451 | 2000 / 2000 | 1.061 ms | 0.990 ms |
| megakernel (`--mega`) | 1451 | 2000 / 2000 | 1.017 ms | 0.947 ms |
| megakernel, preload (`--mega --mega-preload`) | 1452 | 1998 / 2000 | 1.027 ms | 0.955 ms |
| megakernel with the head (`--mega-head`) | 1453 | 1998 / 2000 | 1.054 ms | 0.980 ms |
| megakernel with the head, preload | 1450 | 1999 / 2000 | 1.041 ms | 0.969 ms |
| per-step, batches (`--batch-concat`) | 1452 | 1999 / 2000 | 0.497 ms | 0.488 ms |
| layer kernel, batches (`--batch-concat --layer-fused`) | 1451 | 2000 / 2000 | 0.604 ms | 0.595 ms |

(Batches: a batch's time divided by its requests.) Here the per-step kernels are the fastest
path at nearly every length: back-to-back launches cost ~0.2 µs each on this GPU (encoder at 72
tokens: 0.553 ms against 0.534 ms of summed kernel time), less than a grid barrier's hand-over
(~0.7 µs) and the waits for the slowest block; and the encoder's 84 MB of weights stay in the
100 MB L2. `--calibrate` picks per-step at every length but 384 tokens (megakernel 0.949 vs
0.971 ms before the GEMM rule below; after it, per-step everywhere). Preload is within noise
(±1%) of the plain megakernels. Marker-only head vs full head: 0.852 vs 0.858 ms.

`gemm::choose` has a second rule for GPUs with more SMs than the 2080 Ti (`choose_wide`, fitted
to `--time` sweeps on this GPU at 72-1024 rows, `JULIA_CUDA_SWEEP_ROWS`): per-step GPU time
0.913 -> 0.851 ms mean, 1.29 -> 1.05 ms p99, -11% at 256 tokens, -13% at 512. GPUs with up to 68
SMs (2080 Ti, 4070) keep the old rule unchanged.

## What runs on the GPU

Per request: `embed`, then per layer five launches, then the head, 125 launches in all.

| step | kernel | notes |
| --- | --- | --- |
| embedding + LayerNorm | `embed` | one warp per token |
| qkv | `gemm_*_rope` / `_lnrope` | attention LayerNorm folded in (from layer 1), RoPE in the epilogue |
| attention | `attention` | FlashAttention-2 style on tensor cores; global or ±64-token window |
| wo | `gemm_*_resstats` | + residual in place, and row Σ / Σ² for the next LayerNorm |
| wi | `gemm_*_lngeglu` | MLP LayerNorm folded in, GeGLU in the epilogue |
| wo_mlp | `gemm_*_resstats` | as wo |
| final norm + type embedding | `norm_add` | |
| head layers (2) | `gemm_*_lnbias`, `attention`, `gemm_*_biasresstats`, `gemm_*_lnbiasrelu`, `gemm_*_biasresstats` | LayerNorms with bias folded too |
| last head layer | `gemm_*_lnbias`, `gather_rows`, `attention_rows`, then the other three GEMMs on the K marker rows | in_proj on every row (keys, values); the marker rows of qkv and the stream gathered, their queries against every key |
| scorer | `gemm_*_lnbiasgelu`, `score` | on the marker rows; `score` is the last 384 → 1 linear |

The GEMMs are tensor-core `mma.sync` (two `m16n8k8` on Turing, `m16n8k16` from sm_80) with
`ldmatrix`, swizzled shared tiles and register prefetch. Tiles
are 32/64/128 × 64 (4 or 8 warps), with split-K; `gemm::choose` picks the configuration per
GEMM and token count. Storage is f16, accumulation f32.

Weights are prepared once at load (`weights.rs`, `prep.rs`): f16 conversion; LayerNorm γ (and β,
in the head) folded into the next linear with per-output column sums
(`LN(x)·Wᵀ = rstd·(x·W'ᵀ − μ·colsum)`); Wqkv's q/k rows permuted so RoPE pairs sit in one thread;
Wi's rows interleaved so GeGLU's input and gate sit in one thread; RoPE cos/sin tables.

`gemm_tiled`, a shared-memory GEMM on CUDA cores, is kept as a baseline (`--time`).

The layer kernel (`layer`) runs a layer's qkv, attention, wo, wi and wo_mlp tasks (the same
`gemm_tile` / `attention_task` device functions as the per-step kernels) with every block
striding over each phase's tasks and a grid barrier between phases; cooperative launch, grid =
resident blocks (2 per SM: ~228 registers, set by attention, and 24.7 KB of shared memory). Each
phase has its own plan (`forward::LayerPlan`): tile height (32 or 64) and split-K per GEMM, and
attention's keys split into ranges in global layers. The default plan takes, per GEMM, the
configuration with the lowest `forward::phase_cost`, a latency model fitted to the 2080 Ti's
sweeps (a task costs a fixed ~5 µs plus 0.35 µs per K step; the busiest SM decides): on the 2080
Ti it is within 1.6% of the best plan found by sweeping, at 72 to 607 tokens. Encoder on the
2080 Ti (`--time`), layer kernel vs per-step kernels: 0.995 vs 0.987 ms at 72 tokens, 1.904 vs
2.030 at 363, 2.070 vs 2.550 at 448. The gain is filling the GPU (per-phase tile heights and
splits; the per-step rule switches to 128-row tiles above 400 tokens); the 88 launches saved
cost about as much as the 88 grid barriers. `--time` prints per-phase profiles from the
kernel's own timestamps (`prof`, `src/profile.rs`).

The megakernel (`model`, `--mega`) runs the embedding and all 22 layers in one launch
(5 barriers per layer); `model_head` (`--mega-head`, `EncoderPath::MegaHead`) adds the head to
it, one launch from token ids to logits: norm_add, each head layer's five phases, the last layer
on the marker rows (in_proj on every row, gather, attention for the marker queries, the compact
GEMMs), the scorer's lin1 and `score`, 5·head layers + 4 more barriers. The head phases use
`GpuHead`'s tile plans (128-row shapes run as 64-row tiles with the same split-K: the same
arithmetic per row), so the logits are the launched head's up to the atomic statistics' order.
`--mega-preload` has each block issue an L2 prefetch (`prefetch.global.L2`) of the W rows of its
first task in the next GEMM phase before every grid barrier. Preload is a compile-time switch:
it is built as separate kernels, `model_pre` and `model_head_pre`, so the plain kernels don't pay
its registers. On the RTX PRO 5000: results above; `model` and `model_head` run with 2 blocks
per SM, and the head inside the megakernel gives the launched head's logits on the same encoder
output to 1e-4 (often bit-identical).

Per-layer synchronisation is still grid barriers; per-tile dependency counters (finer-grained
overlap of phases) are not implemented. There is no batching inside the megakernel.

Registers per thread (ptxas, 128-thread blocks; up to 255 keeps 2 blocks per SM), no spills:

| tier | `layer` | `model` | `model_pre` | `model_head` | `model_head_pre` |
| --- | ---: | ---: | ---: | ---: | ---: |
| sm_75 | 220 | 238 | 243 | 250 | 255 |
| sm_80 | 228 | 253 | 239 | 254 | 254 |
| sm_89 | 231 | 253 | 239 | 254 | 251 |
| sm_120 | 248 | 252 | 255 | 255 (24 B stack) | 255 (16 B stack) |

Other changes on this branch: buffer reuse (`engine::Pool`, always on); the GEMM epilogue loads
each column's values once and groups loads before stores (float op counts equal to the old code
on sm_75/80/89/120, compared in PTX; its speed on its own not measured); `--time` also prints a
per-GEMM-phase profile of the task parts (prologue, K loop, split-K, epilogue).

## Layout

- `kernels/`: the device crate (its own workspace, built by `cargo oxide`): `main.rs` (every
  kernel), `gemm.rs` and `attn.rs` (their building blocks), `helpers.rs`.
- `kernels/src/prof.rs`: the layer kernel's timestamps; `src/profile.rs` turns them into
  per-phase tables and sweeps the layer kernel's plans (`--time`).
- `src/lib.rs`: PTX selection and loading, the `embed` and `gemm_tiled` launches. `src/main.rs`:
  the CLI.
- `src/engine.rs`: `Engine`, for programs embedding julia-cuda: load a checkpoint onto GPU 0,
  tokenize requests, run them (a batch queued back to back, one wait).
- `src/checkpoint.rs`, `src/weights.rs`, `src/prep.rs`: reading the checkpoint, the weight
  layout and its preparation.
- `src/gemm.rs`, `src/attn.rs`: launching the GEMMs (and their checks) and attention.
- `src/forward.rs`: the forward pass, `GpuEncoder` (the layers) and `GpuHead`.
- `src/serve.rs`: the request mode.
- `src/check.rs`: `--check`: julia-rs references for every step, host emulations of the
  kernels' arithmetic, and the comparisons. `src/timing.rs`: `--time` (CUDA events).
- `tools/torch_baseline.py`: Julia-1's PyTorch runtime on the GPU, for baselines.
- `tools/typed_requests.py`, `tools/score.py`: the 2000 typed-decisions questions as requests,
  and scoring results against their labels and a reference run.

## Build

Everything builds inside the nix shell (`nix develop`, or direnv), which provides the CUDA
toolkit and the Rust nightly that cuda-oxide needs.

```sh
make                 # PTX for every tier + the release binary (tier ARCH, default 75)
make dist ARCH=75    # dist/julia-cuda-sm_75 and dist/libjulia_cuda-sm_75.so: stripped, run
                     # outside nix (need glibc 2.34+)
make dist ARCH=89    # the same for the 4070
make -B ptx VERBOSE=1    # ptxas's register / spill / shared memory report per kernel
make CHECKED=1       # PTX with slice bounds checks (an out-of-bounds index traps)
cargo test --release --features sm_89    # host-side tests (checkpoint in ./model or JULIA_MODEL)
```

Tiers: `sm_75` (Turing: 2080 Ti), `sm_80` (Ampere), `sm_89` (Ada: 4070), `sm_120` (Blackwell).
A binary embeds one tier's PTX and refuses older GPUs; it names the better tier for newer ones.
Tested on the 2080 Ti, the 4070 and (sm_120) the RTX PRO 5000 Blackwell; sm_80 builds but
hasn't run.

CI (`.github/workflows/build.yml`) builds `julia-cuda-sm_{75,80,89,120}` and
`libjulia_cuda-sm_{75,80,89,120}.so` this way on every push and keeps each as an artifact of the
run (`chmod +x` after downloading).

`libjulia_cuda` is the C interface (`src/capi.rs`): `julia_cuda_load`, `julia_cuda_run` (token
ids and marker positions in, logits and GPU time out; `path` 0 per-step kernels, 1 the layer kernel, 2 the megakernel, 3 the megakernel with the
head, 4 auto), `julia_cuda_paths` (5), `julia_cuda_configure` (flags: 1 preload, 2 head_full,
4 batch_concat), `julia_cuda_set_batch_rows`, `julia_cuda_calibrate`, `julia_cuda_free`, `julia_cuda_device`,
`julia_cuda_tier`. megaLaya's harness loads it with
ctypes.

## Run

```sh
julia-cuda MODEL_DIR --max-length 1024 --head-length 512 [--layer-fused | --mega | --mega-head | --calibrate] [--mega-preload] [--head-full] [--batch-concat [--batch-rows N]] < requests.jsonl > results.jsonl
```

`--batch-concat` (`Engine::batch_concat`) reads every request first and runs consecutive ones
together: their rows concatenated into one stream of Σn rows (no padding; up to `--max-length`
rows, or `--batch-rows N`, and 32 requests per batch), one forward pass per batch
(`engine::launch_batch`). `--batch-rows` (`Engine::set_batch_rows`,
`julia_cuda_set_batch_rows` in the C API) sizes the buffers and the GEMM scratch for N rows, at
most 16384: about 120 MB per set of buffers at 8192 rows, and 300 MB of scratch. With
`--batch-concat`, stderr also reports the batches: their count, requests and rows, each batch's
wall and GPU time, and the requests per second. Embed, the
GEMMs and the LayerNorms are row-wise and run on all Σn rows as they are. What is per request:
RoPE positions (each request's rows of the RoPE tables copied to its rows, so positions start at
0), attention (`attention_seg`, `attention_rows_seg`, and the layer kernel's `bounds`: each query
row's keys limited to its request's rows, a pair of bounds per row; a 64-query tile may span two
requests), the question type's embedding (`norm_add` per request), and the markers (offset into
the stream; the logits split back per request). A batch of one runs as without the flag. Per-step
kernels and the layer kernel; not the megakernel (its registers would go past 240 on sm_75).

`--calibrate` times the four paths (per-step, layer, mega, mega-head) at 64-1024 tokens at load;
the C API's path 4 (auto) then picks the path per request length. On the RTX PRO 5000 it picks
the per-step kernels at every length. On the 2080 Ti the paths are within 1-3% of each other, so
its picks flip with noise and it is 2-3% slower than `--mega` alone (see Results). `--head-full` runs the full head (every row of the last head layer and the scorer)
instead of the marker-only one. `--mega-preload` applies to the megakernel paths.

One request per line, julia-rs's format and result fields (`logits`, `probabilities`,
`truncated`, `choice` / `score` / `noul`); latency percentiles on stderr. `MODEL_DIR` is the
Julia-1 checkpoint (`model.safetensors`, `julia_config.json`, `encoder/config.json`,
`tokenizer/` from the Hugging Face repo).

The 2000 typed-decisions questions: download `all/test-00000-of-00001.parquet` from the
[LocalLLaMA/typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) dataset,
then

```sh
uv run --no-project --with pyarrow python tools/typed_requests.py test.parquet data   # rows.jsonl, labels.jsonl
julia-rs MODEL_DIR --max-length 1024 --head-length 512 < data/rows.jsonl > data/julia-rs-f32.jsonl
julia-cuda MODEL_DIR --max-length 1024 --head-length 512 < data/rows.jsonl > data/results.jsonl
python3 tools/score.py data/labels.jsonl data/results.jsonl data/julia-rs-f32.jsonl
```

`score.py` prints the accuracy, and the agreement and mean / max logit difference with the
reference run.

Diagnostics, on a 72- and a 363-token sample request:

- `julia-cuda MODEL_DIR --check`: the weight upload (bit-exact), then every step against julia-rs:
  embed, each layer's GEMMs and attention (from julia-rs's stream, then chained through the
  encoder), all 16 tile × split-K configurations, the head, the whole forward pass; and batches
  of the two requests concatenated (in order, reversed with the first repeated, and 24 of them
  alternated: 5220 rows) against each run alone. Each check
  has a limit derived from a host emulation of the kernels' arithmetic (`cargo test`).
- `julia-cuda MODEL_DIR --time`: GPU time per kernel (CUDA events after a warm-up), a sweep of
  every GEMM configuration, attention, the encoder and the forward pass; the layer kernel's
  plans phase by phase (at 72-607 tokens, with `phase_cost`'s estimates) and its per-phase
  profiles.

## Baselines: Julia-1's PyTorch runtime

`tools/torch_baseline.py` runs the Hugging Face repo's own PyTorch runtime (`FastEngine`, cuBLAS +
SDPA) on the same requests and writes the same result format. It needs `torch`,
`transformers` and `safetensors` (see its docstring).

```sh
python3 tools/torch_baseline.py MODEL_DIR --dtype fp16 < rows.jsonl > torch.jsonl               # eager
python3 tools/torch_baseline.py MODEL_DIR --dtype fp16 --cuda-graphs < rows.jsonl > graphs.jsonl # CUDA graphs
python3 tools/torch_baseline.py MODEL_DIR --dtype fp16 --batch < rows.jsonl > /dev/null         # throughput
```

`--dtype fp16` on Turing (no BF16 hardware; the runtime's own is BF16). With transformers newer
than the pinned 5.0.0, add `--upstream-encoder`.

## Limits

- One request at a time by default; `--batch-concat` runs batches of concatenated requests (not
  with `--mega` / `--mega-head`). It reads every request before running any: an offline
  throughput mode, with no time limit on gathering a batch for a live server.
- `--check`'s tolerances for the megakernel paths are reasoned from the host emulation. They
  passed on the 2080 Ti and the RTX PRO 5000.
- The head's last layer and the scorer run on the marker rows only, as julia-rs (`--head-full`,
  `Engine::head_full`: on every row, for comparison). The compact GEMMs keep the full head's
  split-K, so each marker row's arithmetic is the full head's; only the row statistics' atomic
  adds may land in another order.
- Attention uses ~214 registers per thread (the GEMMs 72-172), and with it the layer kernel ~228.
- Laptop GPUs vary in clock speed between and within runs; compare timings on the 2080 Ti.

## License

AGPL-3.0-or-later (`LICENSE`).
