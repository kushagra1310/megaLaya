# Standard suite rerun (RTX A500 Laptop, 2026-12-01)

The full GLiDE-0.4B suite (the steps of Julia-1's) with the current engine:
`dist/libglide_cuda-sm_80.so`, julia-cuda `glide` 259e158 (the GEMM rework of
gemm-cutlass-2026-11-20 and the tiles of layer-tiles-2026-11-21). It replaces the Nov 18 results in
`../bench`, `../eval`, `../kernels`, `../glide-cuda*`, `../plots`, `../index.html`,
`../../summary.md`. Conditions: SM locked at 600 MHz, memory at 6001 MHz, platform profile
`performance` (30 W). Every row ran at 600 MHz with no throttling. `run.sh` is the driver and
`run.log` its output. `scripts/run_glide.sh` is the portable version for other GPUs.

Compared with Nov 18, the suite adds step 2 (graphs) to the eval, `compile` and `mega-batch` to the
bench, and `mega-batch` to the check.

## Correctness

Every path passes `megalaya.checks.check`. Against the PyTorch reference, the logits of the
engine's paths are within 0.01 at N 128/512/1024 and their decisions agree 99–100%.
`glide_check` (60 questions) passes.

## GPU ms per forward pass, median

| N | B | HF | graphs | compile | compile+graphs | per-step | layer kernel | megakernel | floor |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 23.99 | 19.17 | 16.09 | 15.43 | **14.38** | 17.08 | 17.04 | 9.28 |
| 512 | 1 | 81.16 | 74.11 | 64.54 | 64.02 | **51.56** | 56.62 | 57.05 | 37.95 |
| 1024 | 1 | 162.52 | 156.66 | 138.51 | 138.11 | **110.55** | 114.70 | 115.11 | 78.13 |
| 128 | 5 | 91.52 | 86.40 | 74.04 | 73.62 | 71.72 (62.59 one pass) | 85.07 (68.55) | 85.16 (69.16) | |
| 512 | 5 | 332.87 | 329.02 | 284.27 | 283.62 | **257.95** | 283.62 (275.57) | 285.71 | |
| 1024 | 5 | 749.47 | 746.66 | 656.86 | 656.30 | 553.14 (**541.50** one pass) | 574.47 (573.10) | 576.27 | |

"One pass" is the batch run as one concatenated forward (the `-batch` backends). Against the best
PyTorch baseline (compile+graphs), per-step is 1.07× faster at 128 tokens, 1.24× at 512 and
1.25× at 1024. At B = 1 the layer kernel and megakernel are 1.10–1.13× faster than compile+graphs
at 512 and 1024 tokens, and 10% slower at 128. Per-step is 1.4× the roofline floor at every length.

## Accuracy, 2,000 typed-decisions questions

| backend | correct |
|---|---|
| GLiDE runtime (hf, bf16) | 1117 (55.85%) |
| graphs | 1117 |
| per-step | 1116 |
| layer kernel | 1116 |
| megakernel | 1117 |

The engine's paths differ from the bf16 runtime on at most 2 questions.

## julia-cuda CLI (2,000 questions, GPU ms per question, mean)

per-step 41.7, layer 45.7, mega 46.0; batched, per-step 36.7–38.3 and layer 39.0–41.5 over 1024–8192
rows per pass.
