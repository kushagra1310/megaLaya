# MegaLaya

A persistent CUDA megakernel for the **[Julia-1](https://huggingface.co/SupersonicLabs/Julia-1)**
typed-decision model (144.3M parameters, ModernBERT backbone). It fuses the full encoder and
the decision head into one launch with cross-layer weight prefetching.

The original proposal ([Proposal.pdf](Proposal.pdf)) targeted Laya. **[docs/PLAN.md](docs/PLAN.md)**
is the current plan for Julia-1. It covers the model's shapes, what the switch changes (the
model is compute-bound at N ≥ 128, so the DRAM-bandwidth target no longer fits), the four
steps and the weekly milestones.

## Steps

| #   | Step                                         | Status    | Code                                                      |
| --- | -------------------------------------------- | --------- | --------------------------------------------------------- |
| 1   | Julia runtime (HF ModernBERT, BF16 autocast) | done      | `megalaya/core/backends/hf.py`                            |
| 2   | CUDA Graphs over step 1                      | done      | `megalaya/core/backends/graphs.py`                        |
| 3   | Layer-fused kernels (one launch per layer)   | done      | `kernels/julia-cuda/` (`--layer-fused`)                   |
| 4   | Full megakernel with weight prefetch         | weeks 5–7 | `kernels/julia-cuda/`                                     |

Steps 3 and 4 live in [julia-cuda](https://github.com/arnu515/julia-cuda), a Rust (cuda-oxide)
engine added as a submodule with the CPU engine [julia-rs](https://github.com/arnu515/julia-rs);
see [kernels/README.md](kernels/README.md). They are not wired into the harness yet
(`megalaya/core/backends/fused.py` and `mega.py` are still stubs).

## Quickstart

```sh
git submodule update --init   # kernels/julia-cuda, kernels/julia-rs
uv sync          # Python 3.14, torch cu132, nvcc 13.2 (kernels group)
make help        # every target, grouped as below
make all         # the full protocol on GPU 0 -> runs/<gpu>/
```

The first run downloads the pinned checkpoints (`SupersonicLabs/Julia-1@a85b1273`, about 600 MB;
Laya `convaiinnovations/laya@7b928d82` only when it is evaluated) and the pinned test split
(sha256-checked).

## Workflow

Everything runs from the repo root through `make`. Single steps call the Python modules
directly; the full protocol, profiling and clock locking call the scripts in `scripts/`.
Targets never trigger each other, so re-running `make report` does not redo the eval.

**Full protocol** (`scripts/run_gpu.sh`, one GPU): env, roofline, check, bench (steps 1-4 at
B = 1 and 5), then eval, plots and report. `check` must pass before anything is timed.

```sh
make all                              # everything, GPU 0
make all GPU=1 ARGS="--lock --profile"  # lock clocks (reset on exit), plus nsys timelines at N = 512
make forward ARGS="--quick"           # smoke test a new machine: no eval, -> runs/<gpu>/smoke/ (ignored)
srun --gres=gpu:1 make all            # SLURM: uses the allocated GPU
```

**Single steps**, each overridable (`make bench SEQ=512 BACKENDS=hf BATCH=1,5`):

| Forward pass (fixed [B, N])                            | End to end (real requests)                                      |
| ------------------------------------------------------ | --------------------------------------------------------------- |
| `make env`: GPU features, toolchain, clocks            | `make eval`: accuracy + case latency (`MODELS="julia laya"`)    |
| `make roofline`: measured peaks, per-N floors          | `make trial`: one request through the full runtime              |
| `make check`: `BACKENDS` against step 1                | `make plots`: confusion, latency CDF, reliability, flame graphs |
| `make bench`: latency of `BACKENDS` at `SEQ` × `BATCH` | `make report`: `runs/<gpu>/index.html`                          |
| `make test`: pytest                                    | `make e2e`: eval, plots, report                                 |

**Profiling** (`scripts/profile.sh` for the Nsight tools):

```sh
make flame BACKEND=graphs           # torch.profiler on Julia and Laya, then interactive flame-graph SVGs
make kernel-roofline SEQ=512        # ncu counters per kernel -> runs/<gpu>/plots/kernel_roofline.png
make nsys SEQ=512                   # Nsight Systems timeline per backend x N
make ncu SEQ=512                    # full Nsight Compute report per backend x N (slow)
```

The flame graphs open in a browser (hover, click to zoom, Ctrl+F to search). The kernel roofline
replays the whole application once per counter pass with warm caches (one forward per shape), and
draws each kernel against the hardware peaks at the clocks it actually ran at, and against what a
large cuBLAS GEMM and copy reach. Its shared-memory / L2 / DRAM bytes also feed `runs/roofline.png`. ncu needs GPU counter access (admin, or
`NVreg_RestrictProfilingToAdminUsers=0`).

**Clocks.** Without arguments the lock uses each clock's max. Laptop GPUs cannot hold their max
SM clock under load, so pass one the GPU sustains: watch
`nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv -l 1` during `make bench`:

```sh
make lock [SM_CLOCK=1800] [MEM_CLOCK=7001]  # sudo; default: both at max
make unlock
```

`make all ARGS=--lock` locks at the same default and resets on exit. Either way the locked clock is
recorded in `env.json` (run `make env` after a manual `make lock`), and bench measures the clock
each step actually ran at; the plots and `runs/summary.md` show both.

## Several GPUs

Each GPU writes to its own `runs/<gpu>/` (layout in `megalaya/core/runs.py`), which is committed.
Run `make all` on each machine, commit `runs/<gpu>/`, pull everything together, then
`make compare`. That writes `runs/summary.md` (every GPU × step × shape against its roofline
floor) and `runs/roofline.png` (one hierarchical roofline per GPU: every step's whole forward at
N = 128 / 512 / 1024 against shared memory, L2 and DRAM, labelled with its GPU time; a GPU without a
`make kernel-roofline` capture shows only the analytic DRAM point). Profiler output (`runs/<gpu>/profiles/`) stays local because it is
large; the kernel roofline's per-kernel CSVs (`runs/<gpu>/kernels/`) are small and committed.
To redo a collected run's plots on another machine, set `MEGALAYA_RUN=runs/<gpu>`.

## First measurements (RTX A500 Laptop, sm_86, clocks not locked)

Project environment: Python 3.14.7, torch 2.14.1+cu132, transformers 5.0.0, driver 580.

`megalaya.checks.check`: the reference matches step 1 (max |Δprob| ≤ 0.006, 100% top-1 at
N = 128/512/1024). Step 2 is bit-identical to step 1.

GPU time per forward, median ms (`megalaya.forward.bench`, 200 iterations, CIs in `runs/RTX-A500-Laptop-GPU/bench/`):

|    N |   B | step 1 (HF) | step 2 (graphs) | roofline floor |
| ---: | --: | ----------: | --------------: | -------------: |
|  128 |   1 |        8.95 |            7.35 |           1.09 |
|  512 |   1 |       20.13 |           18.27 |           4.63 |
| 1024 |   1 |       43.73 |           40.32 |           9.97 |
|  128 |   5 |       23.88 |           22.39 |                |
|  512 |   5 |       85.64 |           83.79 |                |
| 1024 |   5 |      184.61 |          181.91 |                |

The floor uses this GPU's measured peaks: 11.3 TFLOP/s BF16 GEMM and 88 GB/s copy, so the
ridge is at 128 FLOP/B. Step 1 runs at 4–8× the floor. Removing launch overhead (step 2)
recovers only 1.5–3.5 ms, which leaves most of the gap to fusion and to the kernels themselves.

Typed-decisions accuracy (`megalaya.e2e.eval_typed`, Julia protocol 1024/512 strict) is
1457/2000 = 72.85%: choice 71.0%, score 68.3%, noul 80.8%. Julia reports 73.15% on CUDA BF16
and 72.55% on CPU FP32. End-to-end median is 57 ms per 5-question case, well above the
device forward, so the runtime's host path (tokenization, pinned copies, syncs) dominates
on this machine. A 3-question request (`megalaya.e2e.trial_run`) takes 11.3 ms median.

## Layout

```
megalaya/
  core/              the system under test
    julia.py         pinned checkpoint, loads Julia's own runtime
    laya.py          pinned Laya checkpoint (comparison model), loads its own runtime
    inputs.py        pinned typed-decisions data, fixed [B, N] batches
    runs.py          per-GPU result directories
    backends/        steps 1-4 (+ reference) behind one interface
  checks/            correctness
    reference.py     op-by-op forward: the numerical contract for kernels/
    check.py         every step against step 1
  forward/           model forward only, fixed [B, N]
    env.py roofline.py bench.py   machine report, peaks + floors, step latency
    compare.py       cross-GPU table and forward-pass roofline per GPU
    kernel_roofline.py   per-kernel roofline from Nsight Compute, one plot per GPU
  e2e/               full runtime on real requests
    eval_typed.py trial_run.py   typed-decisions accuracy, request latency
    profile_run.py plots.py report.py   profiling, plots + flame graphs, HTML report
Makefile             `make help`: every step as a target; protocol, profiling and clocks via scripts/
kernels/             julia-cuda (GPU, steps 3-4) and julia-rs (CPU) as submodules (see kernels/README.md)
scripts/             run_gpu.sh (whole protocol, one GPU), lock_clocks.sh, profile.sh (nsys / ncu / roofline)
tests/               steps agree with step 1
docs/PLAN.md         plan and milestones
runs/<gpu>/          per-GPU results (committed); runs/summary.md, roofline.png from megalaya.forward.compare
```
