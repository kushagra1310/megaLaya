# Engine autotuning (RTX A500 Laptop, 2026-12-03)

The engine measures its own configurations on the GPU it runs on (`kernels/julia-cuda/src/tune.rs`,
`Engine::tune`, `julia_cuda_tune`, `glide-cuda --tune/--retune`):

- the per-step GEMMs' tile × split-K for qkv, wo, wi and wo_mlp at row counts 64–8192;
- with plans, the layer kernel's and megakernel's plan at row counts up to 2048.

A measured choice replaces the built-in rule only where it is at least 3% faster. Before this, the engine used cost models
fitted on this GPU (`choose_glide`, `gemm_plan_glide`). The tables are cached per GPU and build in
`~/.cache/julia-cuda/` (`table.txt` here is this GPU's). The Python harness loads or measures them automatically
(`JULIA_CUDA_TUNE=0` turns that off, `JULIA_CUDA_TUNE_PLANS=0` skips plans). Measuring took 34 s for the GEMMs and
444 s with plans, at up to 1024 rows.

Conditions: SM locked at 600 MHz, memory at 6001 MHz, profile `performance`. The same library was run with
`JULIA_CUDA_TUNE=0` and `=1` in one session. Correctness: `glide_check --engine` passes on every path with both tables
(max |Δlogit| ≤ 0.026 against fp32, same answer on 100% of questions).

## Per-step path, GPU ms (`ab-tune0`, `ab-tune1`)

| N | B | rule | tuned | change |
|---|---|---|---|---|
| 128 | 1 | 14.43 | 14.44 | 0 |
| 256 | 1 | 27.88 | 26.45 | −5.1% |
| 512 | 1 | 51.58 | 50.05 | −3.0% |
| 768 | 1 | 77.45 | 73.65 | −4.9% |
| 1024 | 1 | 110.55 | 98.99 | −10.4% |
| 512 | 5, one pass | 261.48 | 235.66 | −9.9% |
| 1024 | 5, one pass | 541.37 | 486.17 | −10.2% |

The GEMM sweep summed over the measured row counts: rule 14.0 ms, tuned 13.0 ms (−7.3%). Typed-decisions
questions: per-step 27.2 ms per question (was 28.7), batched 23.4 (was 26.1).

## Layer kernel and megakernel (`ab-plan0`, `ab-plan1`)

No change on this GPU: the tuned plans are the ones `gemm_plan_glide` already picks. The 1–2% differences between
runs are noise. The L40S (142 SMs) is the test of plan tuning: see `HANDOFF-L40S.md`, part 3.
