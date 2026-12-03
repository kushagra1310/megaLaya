# Julia-1 with the GLiDE-era GEMMs (RTX A500 Laptop, 2026-12-03)

The GEMM rework done for GLiDE-0.4B (CUTLASS-style `cp.async` multistage main loop, fragment double
buffering, grouped tile order, 128x128 / 256x128 tiles) lives in the kernel code both models share,
but Julia-1's dist build (`kernels/julia-cuda/dist/libjulia_cuda-sm_80.so`, Nov 17) predates it. This
compares three builds in one session, `ab.sh`:

- **old**: the Nov 17 dist library;
- **rule**: a build of the current source (`make build ARCH=80`, MODEL=julia), with Julia's
  built-in tile rule (64-column tiles only), `JULIA_CUDA_TUNE=0`;
- **tuned**: the same build with this GPU's measured table (`cache/`, 51 s to measure; the four
  GEMMs summed over m = 64–1024: rule 2363 µs, tuned 2137 µs).

Conditions: SM locked at 1005 MHz, memory 6001 MHz, platform profile `performance`, 100 iterations.
The dist binaries were not touched; the new build was kept outside the repository.

Correctness: the new build's `julia-cuda --check` against julia-rs passes on every step and path
(`cli-check.log`); `megalaya.checks.check` with the tuned table passes for per-step, layer kernel,
megakernel and per-step one pass (`check-tuned.log`, `check-tuned/check.json`).

## GPU ms per forward pass, median

| N | B | old | rule | tuned | change | compile+graphs | tuned over compile+graphs |
|---|---|---|---|---|---|---|---|
| **per-step** | | | | | | | |
| 128 | 1 | 4.194 | 3.386 | **2.953** | −29.6% | 3.942 | 1.33× (old 0.94×) |
| 256 | 1 | 5.318 | 4.788 | **4.555** | −14.3% | 6.585 | 1.45× |
| 512 | 1 | 8.187 | 7.792 | **7.409** | −9.5% | 11.666 | 1.57× |
| 1024 | 1 | 15.643 | 14.202 | **13.159** | −15.9% | 27.998 | 2.13× (old 1.79×) |
| **per-step, 5 inputs in one pass** | | | | | | | |
| 128 | 5 | 9.256 | 8.875 | **8.200** | −11.4% | 14.383 | 1.75× |
| 256 | 5 | 17.666 | 16.417 | **14.742** | −16.6% | 28.623 | 1.94× |
| 512 | 5 | 35.793 | 33.189 | **28.776** | −19.6% | 56.759 | 1.97× |
| 1024 | 5 | 74.978 | 69.102 | **60.697** | −19.0% | 128.726 | 2.12× |
| **layer kernel** | | | | | | | |
| 128 | 1 | 4.008 | 3.940 | 3.928 | −2.0% | | |
| 512 | 1 | 11.582 | 11.257 | 11.262 | −2.8% | | |
| 1024 | 1 | 22.196 | 21.472 | 21.472 | −3.3% | | |
| **megakernel** | | | | | | | |
| 128 | 1 | 3.938 | 3.849 | 3.821 | −3.0% | | |
| 512 | 1 | 11.422 | 10.994 | 11.035 | −3.4% | | |
| 1024 | 1 | 21.801 | 21.090 | 21.032 | −3.5% | | |

Full output, including 256 tokens and the looped B = 5 rows: `ab.log`, `bench-*/`.

- Per-step is now the fastest path at every length, 128 tokens included (2.95 ms against the
  megakernel's 3.82). Before, the megakernel was fastest at 128 and nothing beat compile+graphs there.
- About half the per-step gain comes from the new main loop under the old rule, half from tuning,
  which moves the larger GEMMs onto 128-column tiles.
- The layer kernel and megakernel gain only 2–3.5%: in Julia builds they keep 64-column tiles (the
  128x128 persistent tiles are compiled for GLiDE only), so only the main loop changed for them.
- The one-pass rows at 256 × 5 and up ran power-limited in all three builds (SM 900–990 MHz in
  `ab.log`), so those rows compare like with like but aren't at a full 1005 MHz.
