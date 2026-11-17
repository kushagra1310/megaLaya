# megalaya/

Run everything through `make` from the repo root (`make help`); each module also runs on its own
as `uv run -m megalaya.<folder>.<module>`. Results land in `runs/<gpu>/` (see `core/runs.py`).

## core/

The system under test and the plumbing everything else shares.

### julia.py, laya.py
Pin each checkpoint to a revision and load it through its own runtime, so every run uses the
same weights. Laya is the comparison model.

### inputs.py
Pins the typed-decisions test split and builds fixed [B, N] batches from it.

### kernel_types.py
Sorts CUDA kernels into coarse types (gemm, attention, elementwise, norm, copy, ...) by name, for
the flame graphs and the nsys timelines.

### runs.py
Decides where results go: one `runs/<gpu>/` per GPU, or `MEGALAYA_RUN` to point at another.

### backends/
Steps 1-4 (HF runtime, CUDA graphs, layer-fused, megakernel), the baselines the kernels are
measured against (`baselines.py`: BF16-stored weights, with and without CUDA graphs, and
`torch.compile` with and without CUDA graphs) and the reference, all behind one
`backend(batch) -> logits` interface.

## checks/

Correctness. Nothing is timed until this passes.

### reference.py
The op-by-op forward written out from the raw weights: the numerical contract every kernel step
must match.

### check.py
Compares each step and baseline against the FP32 forward on real questions (pass: no further
from FP32 than step 1, within a margin), reports the distance to step 1 too, and writes
`check.json`.

## forward/

The model forward alone, at fixed shapes.

### env.py
What this machine can run: GPU features, toolchain, clocks.

### roofline.py
FLOPs and bytes per forward, the GPU's measured peaks, and the floor they imply.

### bench.py
Step latency (GPU and wall time, energy) at each N and B.

### compare.py
Cross-GPU table (`runs/summary.md`) and forward-pass roofline (`runs/roofline.png`).

### kernel_roofline.py
Exports per-kernel Nsight Compute counters (time, FLOPs, DRAM / L2 / shared-memory bytes) to
`runs/<gpu>/kernels/*.csv`, which `compare.py` sums per forward for `runs/roofline.png`.

## e2e/

The full runtime (tokenizer, batching, forward, host) on real typed-decision requests.

### eval_typed.py
Accuracy and per-case latency for Julia and Laya, on any backend.

### trial_run.py
Latency of one request through the full runtime.

### profile_run.py
torch.profiler run per model and backend, written as folded stacks with kernel names.

### plots.py
One folder per benchmark under `runs/<gpu>/plots/` (typed-decisions, jevbench, bfcl, anli, bright,
mmlu-pro): confusion matrices (a row per model, in its own hue), reliability, latency CDF, and for the
Decision Index benchmarks the kit's score against chance. Interactive flame graphs (via the bundled
`flamegraph.pl`) stay in `plots/`.

