#!/usr/bin/env bash
# The full measurement of steps 1-3 on one GPU, julia-cuda included, results in runs/<gpu>/.
# Usage: scripts/measure.sh [--gpu I] [--lock [--sm MHZ]] [--lib fetch|build|keep] [--baselines]
#                           [--quick] [--no-eval] [--no-profile] [--no-cli]
#   --gpu I        GPU index as nvidia-smi numbers it (default 0)
#   --lock         lock clocks first (scripts/lock_clocks.sh: gpu-lockclk where it exists), reset on
#                  exit; --sm picks the SM clock (default: max; laptops hold less, see lock_clocks.sh)
#   --lib          where julia-cuda's library and CLI come from (scripts/julia_cuda.py): fetch (CI
#                  artifacts; needs GITHUB_TOKEN or GITHUB_TOKEN_FILE), build (nix), keep (what's in
#                  kernels/julia-cuda/dist). Default: keep if there, else fetch if a token is set,
#                  else build.
#   --baselines    also bench the PyTorch baselines (bf16 weights, torch.compile; sm_80+)
#   --quick        50 timed iterations into runs/<gpu>/smoke/, no roofline, eval or profiles
#   --no-eval      skip the 2,000-question runs through the harness (eval_typed)
#   --no-profile   skip nsys timelines and the ncu kernel roofline
#   --no-cli       skip julia-cuda's own measurements (megalaya.e2e.julia_cuda_cli)
#
# Low level (fixed shapes N = 128, 512, 1024 x B = 1, 5): check, bench, roofline, nsys, ncu.
# High level (the 2,000 questions): eval_typed per backend, torch.profiler flame graphs, plots;
# julia-cuda's CLI.
# Then compare across every runs/<gpu>/.
set -euo pipefail
cd "$(dirname "$0")/.."

gpu=0; lock=0; sm=; lib=; baselines=0; quick=0; eval=1; profile=1; cli=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) gpu="$2"; shift ;;
    --lock) lock=1 ;;
    --sm) sm="$2"; shift ;;
    --lib) lib="$2"; shift ;;
    --baselines) baselines=1 ;;
    --quick) quick=1 ;;
    --no-eval) eval=0 ;;
    --no-profile) profile=0 ;;
    --no-cli) cli=0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$gpu"
fi
step() { echo; echo "== $*"; }

step "julia-cuda's library and CLI"
tier=$(python3 -c 'import sys; sys.path.insert(0, "scripts"); import julia_cuda; print(julia_cuda.gpu_tier())')
if [[ -z "$lib" ]]; then
  if [[ -f "kernels/julia-cuda/dist/libjulia_cuda-$tier.so" && -f "kernels/julia-cuda/dist/julia-cuda-$tier" ]]; then lib=keep
  elif [[ -n "${GITHUB_TOKEN:-}${GITHUB_TOKEN_FILE:-}" ]]; then lib=fetch
  else lib=build; fi
fi
[[ "$lib" == keep ]] || scripts/julia_cuda.py "$lib" --tier "$tier"
ls -l "kernels/julia-cuda/dist/libjulia_cuda-$tier.so" "kernels/julia-cuda/dist/julia-cuda-$tier"

if [[ $lock == 1 ]]; then
  step "locking clocks"
  if scripts/lock_clocks.sh "$gpu" $sm; then
    export MEGALAYA_CLOCKS_LOCKED=1
    trap 'scripts/lock_clocks.sh reset "$gpu"' EXIT
  else
    echo "clock lock failed; continuing with default clocks (recorded in env.json)" >&2
  fi
fi

uv sync
py=(uv run --no-sync python -m)
# the -batch backends run a batch's rows as one forward pass (the same as unfused / fused at B = 1)
backends=hf,graphs,unfused,fused,mega,mega-head,unfused-batch,fused-batch
[[ $baselines == 1 ]] && backends=hf,graphs,hf-bf16,graphs-bf16,compile,compile-graphs,unfused,fused,mega,mega-head,unfused-batch,fused-batch

step "environment"
"${py[@]}" megalaya.forward.env --save
if [[ $quick == 0 ]]; then
  step "roofline"
  "${py[@]}" megalaya.forward.roofline --save
fi

step "correctness (nothing is timed unless this passes)"
# A failing PyTorch baseline (bf16 weights, torch.compile) is recorded in check.json and reported,
# but does not stop the run: only steps 1-3 and julia-cuda's backends gate the timing.
if ! "${py[@]}" megalaya.checks.check --backends "reference,${backends#hf,}"; then
  "${py[@]}" megalaya.checks.gate
fi

step "forward latency"
bench=(--backends "$backends" --batch 1,5)
if [[ $quick == 1 ]]; then
  bench+=(--iters 50 --energy-s 0.5 --energy-repeats 1 --energy-warmup-s 0.2 --out "$(uv run --no-sync python -c 'from megalaya.core.runs import run_dir; print(run_dir("smoke"))')")
fi
"${py[@]}" megalaya.forward.bench "${bench[@]}"
[[ $quick == 1 ]] && { echo "quick run done"; exit 0; }

if [[ $eval == 1 ]]; then
  step "the 2,000 questions through each backend"
  "${py[@]}" megalaya.e2e.eval_typed julia --backend hf,graphs,unfused,fused,mega,mega-head
  # torch.profiler over 50 cases per backend: the GPU flame graphs (julia-cuda's kernels are
  # charged to the ctypes call in megalaya/core/julia_cuda.py)
  for b in hf graphs unfused fused mega mega-head; do
    "${py[@]}" megalaya.e2e.profile_run julia "$b"
  done
  "${py[@]}" megalaya.e2e.plots
fi

if [[ $profile == 1 ]]; then
  # ncu needs the GPU's performance counters (admin, or NVreg_RestrictProfilingToAdminUsers=0);
  # a failed capture is reported and skipped, not fatal.
  step "nsys timelines (N = 512, B = 1)"
  for b in hf graphs unfused fused mega mega-head; do
    scripts/profile.sh nsys "$b" 512 1 || echo "nsys $b failed" >&2
  done
  step "kernel roofline counters (ncu)"
  ok=1
  for b in hf graphs unfused fused mega mega-head; do
    for n in 128 512 1024; do
      scripts/profile.sh roofline "$b" "$n" 1 || { echo "ncu $b N=$n failed" >&2; ok=0; }
    done
  done
  [[ $ok == 1 ]] && "${py[@]}" megalaya.forward.kernel_roofline --export --batch 1 \
    || echo "kernel roofline skipped (some captures failed)" >&2
fi

if [[ $cli == 1 ]]; then
  step "julia-cuda's own measurements"
  "${py[@]}" megalaya.e2e.julia_cuda_cli
fi

step "across GPUs"
"${py[@]}" megalaya.forward.compare --batch 1
echo "done: $(uv run --no-sync python -c 'from megalaya.core.runs import run_dir; print(run_dir())')"
