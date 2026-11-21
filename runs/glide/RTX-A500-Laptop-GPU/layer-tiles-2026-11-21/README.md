# Layer kernel and megakernel tiles (GLiDE-0.4B, RTX A500 Laptop, 2026-11-21)

Conditions: SM clock locked at 600 MHz, memory at 6001 MHz. The power limit was 20 W
(platform profile "balanced"; the default is 30 W). Under load, every path hits that cap
(`sw_power_cap`), so the SM clock settles at 430–600 MHz, depending on how much power each
kernel draws and on the GPU's temperature. Absolute times therefore drift between runs. Every
comparison below is same-session; where clocks differed, cycles (ms × MHz) are given too.

## Changes (kernels/julia-cuda, not committed; Julia-1 builds unchanged except where noted)

1. **The persistent kernels' GEMM tasks go through one dispatcher (`ptask` / `ptile` /
   `ptasks`).** Each GEMM's 4-bit field in `mis` is now a tile code, BM·BN/2048:
   - 1, 2, 4: tiles 64 columns wide, with 32, 64 or 128 rows;
   - 8: the 128 × 128 tile (4 warps of 64 × 64; GLiDE builds only).

   On the host, `LayerPlan` has `bn`, `forward::TILES` replaces `TILE_HEIGHTS`, and the
   split-K scratch check uses BM·BN.
2. **4 pipeline stages in GLiDE builds (3 for 128 × 128),** up from 2. The shared buffer is
   48 KiB of dynamic shared memory (`persistent_smem_bytes`), which still fits 2 blocks per SM.
   Julia keeps 2 stages and its static 24 KiB buffer.
3. **Grouped task order (`Tile::of_task_grouped`, GLiDE only).** This is the per-step kernels'
   CUTLASS-style swizzle. Row-major tasks streamed all of W from DRAM once per row of tiles.
   It is the biggest win, mostly through power: less DRAM traffic left more of the 20 W for
   the SM clock.

   Same binary otherwise, 120 requests of 370 tokens, sustained:

   | path | row-major | grouped |
   |---|---|---|
   | layer kernel | 54.0 ms at 476 MHz | 46.5 ms at 555 MHz |
   | megakernel | 54.8 ms at 469 MHz | 47.5 ms at 555 MHz |
4. **Grid-barrier backoff (GLiDE only).** The polling thread runs `nanosleep 100` between
   loads. This gave 2–3% in a same-session A/B (layer kernel at 512 tokens: 67.6 → 65.7 ms).
5. **`gemm_plan_glide`: GLiDE's layer-kernel plan rule.** It uses a per-SM work model like
   `choose_glide`, fitted to plansweep-grouped.log, and is within ~1% of each length's best
   plan, except about 6% at 256 tokens:
   - the 32- and 64-row tiles are only chosen when bigger tiles would leave SMs idle;
   - 128 × 128 is used only with at least three row tiles (more than 256 tokens), and never
     for qkv. At 30 W, on 40 requests of 150–300 tokens, this beat allowing it everywhere:
     layer kernel 32.1 against 33.7 ms each, megakernel 32.6 against 34.5. On the 206–656
     token mix it was 0.4% better. (Under the 20 W cap, a four-row-tile rule had measured
     2–3% slower; that was within the cap's thermal drift.)
6. **`glide-cuda --gemm-check` also checks the plans.** After 2 layers, it compares the layer
   kernel and the megakernel, under their default plans and under `LayerPlan::others`, against
   the per-step kernels.
7. **`glide-cuda --plan-sweep M,...`** runs the plan sweep without the GEMM sweep.

## Known limitation: qkv's 128 × 128 tile spills

Inside the persistent kernels, `gemm_tile` is a real call, not inlined.

- The 128 × 128 RoPE epilogues spill 92 bytes (RoPE) and 284 bytes (LayerNorm + RoPE).
  The standalone `gemm_128x128_*` kernels have the same code inlined and don't spill.
- At 1024 tokens, qkv with this tile takes 121.3 ms against 117.1 with 128 × 64, so the plan
  rule never uses it.
- The kernel bodies also spill about 200 bytes around the calls (ptxas-persistent.txt).

## At 30 W (platform profile "performance"), final build

The firmware's platform profile set the 20 W cap. With `performance`, the limit is 30 W and
every path holds 600 MHz with no throttling (20–23 W).

**End to end** (bench-30W/, two rounds, GPU ms per forward pass):

| N | compile+graphs | per-step | layer kernel | megakernel |
|---|---|---|---|---|
| 128 | 16.0 | 14.5 | 16.7–16.8 | 16.7 |
| 256 | 34.7 | 27.9–28.0 | 31.6–31.8 | 32.6 |
| 384 | 53.9 | 38.5–38.7 | 43.7–43.8 | 43.8 |
| 512 | 64.3 | 51.6–51.7 | 56.7–56.9 | 57.1 |
| 1024 | 138.0 | 110.6–110.7 | 114.7 | 115.2 |

This bench ran with the earlier plan rule, which allowed 128 × 128 at every length; at 256
tokens that rule cost about 6% in the plan sweep.

**Typed-decisions questions** (glide_check.log, GPU ms per question):

| path | one at a time | batched |
|---|---|---|
| per-step | 28.7 | 26.1 |
| layer kernel | 30.0 | 27.0 |
| megakernel | 30.2 | 27.4 |

**Against yesterday's binary** (glide-db), 40 requests of 206–656 tokens, GPU ms per request,
mean of two rounds that agreed to 0.01 ms:

| path | 2026-11-20 | final |
|---|---|---|
| per-step | 54.9 | 51.9 |
| layer kernel | 59.5 | 57.1 |
| megakernel | 57.6 | 57.3 |

The plan sweep at 30 W (plansweep-grouped-30W.log) matches the capped one to within about 1%.

## Results under the 20 W cap

### Fixed-length requests: yesterday's binary against today's

`glide-cuda` serving 15 requests per length. GPU ms per request (embedding to logits), mean.
Today's build here is the row-major one with the first plan fit; grouped order came after.

| tokens | per-step, old | per-step, new | layer, old | layer, new | mega, old | mega, new |
|---|---|---|---|---|---|---|
| 200 | 30.2 | 27.4 | 31.1 | 31.0 | 29.8 | 31.8 |
| 370 | 50.6 | 42.8 | 51.6 | 52.0 | 49.9 | 52.5 |
| 650 | 97.5 | 75.9 | 104.8 | 95.1 | 99.8 | 98.6 |

Before the plan fix, the rule chose 32-row qkv tiles at 200 tokens, and the layer kernel took
45.4 ms.

### Typed-decisions questions (glide_check.log, final build, GPU ms per question)

| path | 2026-11-20 | final |
|---|---|---|
| per-step | 29.2 | 29.3 |
| layer kernel | 36.0 | 32.0 |
| megakernel | 34.7 | 32.9 |
| per-step, batched | 26.3 | 26.2 |
| layer kernel, batched | — | 31.2 |
| megakernel, batched | — | 33.0 |

### Encoder alone, layer kernel, final plan rule (plansweep-grouped.log; ms per encoder pass)

| tokens | default plan | each phase's best |
|---|---|---|
| 128 | 17.4 | 17.3 |
| 256 | 32.1 | 30.1 |
| 370 | 44.7 | 44.7 |
| 512 | 57.8 | 57.2 |
| 1024 | 117.1 | 117.0 |

The default plans above are the final rule's.

### End to end (bench/, two interleaved rounds, GPU ms per forward pass)

| N | compile+graphs | per-step | layer kernel | megakernel |
|---|---|---|---|---|
| 128 | 17.8–17.9 | 17.1–17.4 | 19.4–19.6 | 20.1 |
| 256 | 36.1–36.3 | 27.9 | 35.9–36.2 | 37.0 |
| 384 | 53.8–54.1 | 47.2–47.7 | 55.4–55.5 | 57.0 |
| 512 | 64.5–64.9 | 52.3–52.7 | 63.8–64.1 | 68.0–68.2 |
| 1024 | 152.7–152.8 | 110.6–110.7 | 142.2–142.4 | 151.0–151.1 |

The bench ran last, on a hot GPU. The persistent kernels clocked at about 465–530 MHz there,
against 550–600 for per-step. In cycles, the layer kernel is level with per-step at 1024 tokens
(142.2 ms × 480 MHz ≈ 68 M cycles; 110.6 ms × 600 MHz ≈ 66 M). Under the 20 W cap, the
persistent kernels lose because they draw more power per unit of work (2.83 J against 2.12 J
per pass at 1024 tokens).

## Correctness

- **gemm_check.log.** Every GEMM configuration matches the 64 × 64 tile bit for bit, at
  m = 1, 77, 300, 512 and 1000. Every layer-kernel and megakernel plan, including 128 × 64 and
  128 × 128 with and without split-K, is within 9.7e-4 of per-step after two layers. The
  per-step kernels' own run-to-run noise is 4.9e-4.
- **glide_check.log.** All six engine paths give 60/60 of the same answers as fp32
  (max |Δlogit| ≤ 0.015).
- **julia-check.log.** Julia was built into the scratchpad (sm_75 and sm_80 PTX assemble; its
  persistent kernels don't spill and keep static 24 KiB of shared memory). Its `--check` gives
  the same answers as julia-rs, Choice(3) at 72 and 363 tokens, on every path and plan.
  `forward::tests::plan_matches_the_sweeps` passes.
