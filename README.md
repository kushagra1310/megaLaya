# MegaLaya

A persistent CUDA megakernel for the **[Julia-1](https://huggingface.co/SupersonicLabs/Julia-1)**
typed-decision model (144.3M parameters, ModernBERT backbone). It fuses the full encoder and
the decision head into one launch with cross-layer weight prefetching.

The original proposal ([Proposal.pdf](Proposal.pdf)) targeted Laya. **[docs/PLAN.md](docs/PLAN.md)**
is the current plan for Julia-1. It covers the model's shapes, what the switch changes (the
model is compute-bound at N ≥ 128, so the DRAM-bandwidth target no longer fits), the four
steps and the weekly milestones.

## Steps

| # | Step | Status | Code |
| --- | --- | --- | --- |
| 1 | Julia runtime (HF ModernBERT, BF16 autocast) | done | `megalaya/backends/hf.py` |
| 2 | CUDA Graphs over step 1 | done | `megalaya/backends/graphs.py` |
| 3 | Layer-fused ThunderKittens kernels | weeks 3–4 | `megalaya/backends/fused.py`, `kernels/layer_fused/` |
| 4 | Full megakernel with weight prefetch | weeks 5–7 | `megalaya/backends/mega.py`, `kernels/megakernel/` |

## Quickstart

```sh
uv sync                                   # Python 3.14, torch cu132, nvcc 13.2 (kernels group)
uv run python -m megalaya.env             # GPU features, toolchain, clocks
uv run python -m megalaya.roofline        # work per forward and hardware floor at N = 128/512/1024
uv run python -m megalaya.check           # steps vs Julia runtime (must pass before timing)
uv run python -m megalaya.bench           # stepwise latency -> runs/<gpu>/bench/*.json
uv run pytest -q

# typed-decisions accuracy + end-to-end latency (Julia's published 1024/512 protocol)
uv run python -m harness.eval_typed       # add `laya` to compare against the original model
uv run python -m harness.plots && uv run python -m harness.report
uv run python -m harness.trial_run        # one request through the full runtime
```

## Profiling several GPUs

Each GPU writes to its own `runs/<gpu>/` (layout in `megalaya/runs.py`), which is committed.
On each machine, from the repo root:

```sh
scripts/run_gpu.sh --gpu 0 --lock --profile   # env, roofline, check, bench, eval, plots -> runs/<gpu>/
scripts/run_gpu.sh --quick --no-eval          # smoke test a new machine (-> runs/<gpu>/smoke/, ignored)
srun --gres=gpu:1 scripts/run_gpu.sh          # SLURM: uses the allocated GPU
```

Commit `runs/<gpu>/`, pull everything together, then `uv run python -m megalaya.compare`.
That writes `runs/summary.md` (every GPU × step × shape against its roofline floor) and
`runs/ladder.png`. Profiler output (`runs/<gpu>/profiles/`) stays local because it is large.
To redo a collected run's plots on another machine, set `MEGALAYA_RUN=runs/<gpu>`.

The first run downloads the pinned checkpoint (`SupersonicLabs/Julia-1@a85b1273`, about 600 MB)
and the pinned test split (sha256-checked).

## First measurements (RTX A500 Laptop, sm_86, clocks not locked)

Project environment: Python 3.14.7, torch 2.14.1+cu132, transformers 5.0.0, driver 580.

`megalaya.check`: the reference matches step 1 (max |Δprob| ≤ 0.006, 100% top-1 at
N = 128/512/1024). Step 2 is bit-identical to step 1.

GPU time per forward, median ms (`megalaya.bench`, 200 iterations, CIs in `runs/RTX-A500-Laptop-GPU/bench/`):

| N | B | step 1 (HF) | step 2 (graphs) | roofline floor |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 8.95 | 7.35 | 1.09 |
| 512 | 1 | 20.13 | 18.27 | 4.63 |
| 1024 | 1 | 43.73 | 40.32 | 9.97 |
| 128 | 5 | 23.88 | 22.39 | |
| 512 | 5 | 85.64 | 83.79 | |
| 1024 | 5 | 184.61 | 181.91 | |

The floor uses this GPU's measured peaks: 11.3 TFLOP/s BF16 GEMM and 88 GB/s copy, so the
ridge is at 128 FLOP/B. Step 1 runs at 4–8× the floor. Removing launch overhead (step 2)
recovers only 1.5–3.5 ms, which leaves most of the gap to fusion and to the kernels themselves.

Typed-decisions accuracy (`harness.eval_typed`, Julia protocol 1024/512 strict) is
1457/2000 = 72.85%: choice 71.0%, score 68.3%, noul 80.8%. Julia reports 73.15% on CUDA BF16
and 72.55% on CPU FP32. End-to-end median is 57 ms per 5-question case, well above the
device forward, so the runtime's host path (tokenization, pinned copies, syncs) dominates
on this machine. A 3-question request (`harness.trial_run`) takes 11.3 ms median.

## Layout

```
megalaya/            the benchmarked system
  julia.py           pinned checkpoint, loads Julia's own runtime
  inputs.py          pinned typed-decisions data, fixed [B, N] batches
  reference.py       op-by-op forward: the numerical contract for kernels/
  backends/          steps 1-4 (+ reference) behind one interface
  bench.py check.py roofline.py env.py
  runs.py compare.py per-GPU result directories; the cross-GPU table and chart
kernels/             CUDA / ThunderKittens sources for steps 3-4 (see kernels/README.md)
harness/             typed-decisions accuracy, e2e latency, profiling, plots, HTML report
scripts/             run_gpu.sh (whole protocol, one GPU), lock_clocks.sh, profile.sh (nsys / ncu)
tests/               steps agree with step 1
docs/PLAN.md         plan and milestones
runs/<gpu>/          per-GPU results (committed); runs/summary.md, ladder.png from megalaya.compare
```
