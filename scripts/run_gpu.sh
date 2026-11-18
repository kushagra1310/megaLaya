#!/usr/bin/env bash
# The full measurement protocol (docs/PLAN.md section 5) on one GPU, results in runs/<gpu>/.
# Usage: scripts/run_gpu.sh [--gpu I] [--lock] [--profile] [--no-eval] [--quick]
#   --gpu I     GPU index as nvidia-smi numbers it (default 0)
#   --lock      lock clocks first (needs sudo; continues unlocked if that fails), reset on exit
#   --profile   nsys timelines of every implemented step at N = 512, B = 1
#   --no-eval   skip the 2,000-question accuracy run
#   --quick     50 timed iterations into runs/<gpu>/smoke/ (git-ignored; not used by compare)
# Works the same under SLURM: srun --gres=gpu:1 scripts/run_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."

gpu=0; lock=0; profile=0; eval=1; quick=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) gpu="$2"; shift ;;
    --lock) lock=1 ;;
    --profile) profile=1 ;;
    --no-eval) eval=0 ;;
    --quick) quick=1 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

# PCI order makes CUDA's device numbers match nvidia-smi's, so --gpu means the same to both
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$gpu"
fi  # under SLURM the allocation already set it

if [[ $lock == 1 ]]; then
  if scripts/lock_clocks.sh "$gpu"; then
    export MEGALAYA_CLOCKS_LOCKED=1
    trap 'scripts/lock_clocks.sh reset "$gpu"' EXIT
  else
    echo "clock lock failed; continuing with default clocks (recorded in env.json)" >&2
  fi
fi

uv sync
py=(uv run --no-sync python -m)
"${py[@]}" megalaya.forward.env --save
"${py[@]}" megalaya.forward.roofline $([[ $quick == 1 ]] || echo --save)  # quick runs don't replace the peaks
backends=hf,graphs,hf-bf16,graphs-bf16,compile,compile-graphs,fused,mega  # steps + baselines
"${py[@]}" megalaya.checks.check --backends "reference,${backends#hf,}"  # no timing unless this passes
bench=(--backends "$backends" --batch 1,5)
if [[ $quick == 1 ]]; then
  bench+=(--iters 50 --energy-s 0.5 --energy-repeats 1 --energy-warmup-s 0.2 --out "$(uv run --no-sync python -c 'from megalaya.core.runs import run_dir; print(run_dir("smoke"))')")
fi
"${py[@]}" megalaya.forward.bench "${bench[@]}"
if [[ $eval == 1 ]]; then
  "${py[@]}" megalaya.e2e.eval_typed
  "${py[@]}" megalaya.e2e.plots
fi
if [[ $profile == 1 ]]; then
  for backend in hf graphs; do  # add fused / mega once they exist
    scripts/profile.sh nsys "$backend" 512 1
  done
fi
echo "done: $(uv run --no-sync python -c 'from megalaya.core.runs import run_dir; print(run_dir())')"
