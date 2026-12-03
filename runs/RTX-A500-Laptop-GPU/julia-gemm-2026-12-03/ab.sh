#!/usr/bin/env bash
# Julia-1 on the A500: the Nov 17 dist library (old GEMMs) against a build of the current source
# (CUTLASS-style GEMMs from the GLiDE work) with the built-in rule and with this GPU's tuned table.
# Same session, SM locked at 1005 MHz. Usage: ab.sh <new libjulia_cuda.so>
set -uo pipefail
cd "$(dirname "$0")/../../.."
R=runs/RTX-A500-Laptop-GPU/julia-gemm-2026-12-03
NEW="$1"
PY="$PWD/.venv/bin/python"
SEQ=128,256,512,1024
bench() {  # tag backend [env...]
  local tag=$1 b=$2; shift 2
  env "$@" "$PY" -m megalaya.forward.bench --backends "$b" --seq $SEQ --batch 1,5 --iters 100 --warmup 20 \
    --out "$R/bench-$tag" 2>&1 | grep -E "^$b " | sed "s/^/$tag /"
}
echo "== $(nvidia-smi --query-gpu=name,clocks.sm,clocks.mem --format=csv,noheader), $(cat /sys/firmware/acpi/platform_profile)  ($(date +%H:%M:%S))"
for b in unfused fused mega unfused-batch; do
  bench old "$b" JULIA_CUDA_TUNE=0
  bench rule "$b" JULIA_CUDA_LIB="$NEW" JULIA_CUDA_TUNE=0
  bench tuned "$b" JULIA_CUDA_LIB="$NEW" JULIA_CUDA_TUNE=1 JULIA_CUDA_TUNE_DIR="$PWD/$R/cache"
done
bench torch compile-graphs
echo "== done  ($(date +%H:%M:%S))"
