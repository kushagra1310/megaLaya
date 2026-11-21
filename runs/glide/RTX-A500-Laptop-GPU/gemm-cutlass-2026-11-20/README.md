# CUTLASS-style GEMM rework (GLiDE-0.4B, RTX A500 Laptop, 2026-11-20)

The conditions were the same for every run: SM locked at 600 MHz. The power limit read 20 W
(platform profile "balanced"; the default is 30 W), so under GEMM load the SM clock sagged to
560–600 MHz (SW power cap). Every comparison below was run in the same session.

## Kernel changes (kernels/julia-cuda, not committed)

- **`cp.async` multistage main loop.** 4 stages for the 64-column tiles and 3 for the
  128-column tiles.
- **Fragment double buffering.** One barrier per K step, placed between its two k16 halves.
- **New tiles on dynamic shared memory:**
  - 128x128 on 4 warps (64x64 warp tiles)
  - 128x128 on 8 warps
  - 256x128 on 8 warps
- **Grouped tile rasterization.**
- **`gemm::choose_glide`.** A per-SM work model, fitted with scripts/fit.py.

## A layer's four GEMMs (µs)

| m    | old `choose` | new `choose_glide` | fastest config | cuBLAS (torch f16) |
|------|-------------:|-------------------:|---------------:|-------------------:|
| 128  | 639          | 611                | 570            | 480                |
| 256  | 1340         | 1014               | 988            | 1010               |
| 512  | 2329         | 1785               | 1776           | 1871–1878          |
| 1024 | 5480         | 3586               | 3556           | 3520–3616          |

The cuBLAS figures come from scripts/cublas_bench.py. Its output at m = 128 / 256 / 512 / 1024
was:

| GEMM   | m = 128 | m = 256 | m = 512 | m = 1024 |
|--------|--------:|--------:|--------:|---------:|
| qkv    | 121     | 272     | 653     | 900      |
| wo     | 42      | 133     | 172     | 288      |
| wi     | 228     | 389     | 752     | 1539     |
| wo_mlp | 89      | 217     | 302     | 791      |

## End to end (bench/, GPU ms per forward, batch 1, two interleaved rounds)

| N    | compile+graphs | glide-cuda per-step |
|------|---------------:|--------------------:|
| 128  | 17.2           | 16.7–16.9           |
| 256  | 35.0           | 27.9                |
| 384  | 54.2–54.3      | 45.9–46.4           |
| 512  | 64.9           | 51.7                |
| 1024 | 144.5–147.4    | 110.7               |

On 2026-11-18 (600 MHz, no power cap), per-step at N = 512 took 58.9 ms.

## Correctness

- **`glide-cuda --gemm-check 1,77,128,300,512,1000`.** Every split-1 configuration matches the
  64x64 tile bit for bit.
- **glide_check.log (`megalaya.checks.glide_check --engine`).** All six engine paths give
  60/60 of the same answers as fp32.
