#!/usr/bin/env bash
# julia-cuda's batching on one GPU, results in runs/<gpu>/: about 30-45 minutes.
# Usage: scripts/batch_sweep.sh [--gpu I] [--lib fetch|build|keep] [--rows 1024,2048,4096,8192,16384]
#                               [--repeat 3]
#   --lib     where julia-cuda's library and CLI come from, as scripts/measure.sh (default: keep
#             if kernels/julia-cuda/dist has them, else fetch with a token, else build). They must
#             take --batch-rows (julia-cuda opt/batch-rows or later); an older build is refused.
#   --rows    the batch row counts to sweep (julia-cuda --batch-rows)
#   --repeat  alternated rounds of every mode
#
# 1. julia_cuda_cli into runs/<gpu>/julia-cuda-batch/: --check, --time, then the 2,000 questions
#    one request at a time (per-step, layer kernel, megakernel) and as batches (per-step and
#    layer kernel at each --rows), alternated; per-run accuracy, agreement, per-request and
#    per-batch GPU time, throughput, clocks. summary.json has it all.
# 2. megalaya.checks.check on julia-cuda's backends, the batch ones included (runs/<gpu>/check.json).
# 3. megalaya.forward.bench at N = 128, 512, 1024 x B = 1, 5: CUDA graphs and julia-cuda's
#    backends (runs/<gpu>/bench/<time>.json).
set -euo pipefail
cd "$(dirname "$0")/.."

gpu=0; lib=; rows=1024,2048,4096,8192,16384; repeat=3
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) gpu="$2"; shift ;;
    --lib) lib="$2"; shift ;;
    --rows) rows="$2"; shift ;;
    --repeat) repeat="$2"; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$gpu"
fi
step() { echo; echo "== $*  ($(date +%H:%M:%S))"; }

step "julia-cuda's library and CLI"
tier=$(python3 -c 'import sys; sys.path.insert(0, "scripts"); import julia_cuda; print(julia_cuda.gpu_tier())')
bin="kernels/julia-cuda/dist/julia-cuda-$tier"; so="kernels/julia-cuda/dist/libjulia_cuda-$tier.so"
if [[ -z "$lib" ]]; then
  if [[ -f "$so" && -f "$bin" ]]; then lib=keep
  elif [[ -n "${GITHUB_TOKEN:-}${GITHUB_TOKEN_FILE:-}" ]]; then lib=fetch
  else lib=build; fi
fi
[[ "$lib" == keep ]] || scripts/julia_cuda.py "$lib" --tier "$tier"
ls -l "$so" "$bin"
# An unknown flag makes julia-cuda print its usage (before opening any checkpoint) and fail.
usage=$("$bin" /nonexistent --no-such-flag 2>&1 || true)
if ! grep -q -- --batch-rows <<<"$usage"; then
  echo "$bin has no --batch-rows: it's older than julia-cuda opt/batch-rows; replace it" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,clocks.max.sm,power.limit --format=csv

uv sync
py=(uv run --no-sync python -m)

step "environment"
"${py[@]}" megalaya.forward.env --save

step "julia-cuda: --check, --time, and the 2,000 questions alone and as batches of $rows rows"
"${py[@]}" megalaya.e2e.julia_cuda_cli --out julia-cuda-batch --repeat "$repeat" \
  --modes per-step,layer,mega,per-step-batch,layer-batch --batch-rows "$rows"

step "correctness of julia-cuda's backends (the batch ones included)"
"${py[@]}" megalaya.checks.check --backends reference,unfused,fused,mega,unfused-batch,fused-batch

step "forward latency, B = 1 and 5"
"${py[@]}" megalaya.forward.bench --backends graphs,unfused,fused,mega,unfused-batch,fused-batch --batch 1,5

echo "done: $(uv run --no-sync python -c 'from megalaya.core.runs import run_dir; print(run_dir())')"
