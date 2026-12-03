#!/usr/bin/env bash
# Attention study for Julia-1 on this GPU: attention implementations (attn_impl.py) and
# sliding-window sizes (window.py: accuracy on the 2,000 typed-decisions questions + latency).
# Usage: run.sh <libjulia_cuda.so built from the current source> <scratch dir>
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=runs/RTX-A500-Laptop-GPU/attention-2026-12-03
export JULIA_CUDA_LIB="$1" JULIA_CUDA_TUNE_DIR="$PWD/runs/RTX-A500-Laptop-GPU/julia-gemm-2026-12-03/cache"
export MEGALAYA_RUN="$PWD/$D"
PY="$PWD/.venv/bin/python"
echo "== $(nvidia-smi --query-gpu=name,clocks.sm,clocks.mem --format=csv,noheader)  ($(date +%H:%M:%S))"
"$PY" -I "$D/attn_impl.py" 2>&1 | grep -v Fetching
for w in 128 32 64 256 512 global; do
  echo "== window $w  ($(date +%H:%M:%S))"
  "$PY" -I "$D/window.py" "$w" "$2" 2>&1 | grep -E "^(all |== |unfused |mega )"
done
echo "== done  ($(date +%H:%M:%S))"
