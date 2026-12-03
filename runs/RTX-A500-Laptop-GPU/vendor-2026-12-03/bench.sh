#!/usr/bin/env bash
# Vendor runtimes (ONNX Runtime, TensorRT: megalaya/core/backends/onnx.py) against compile+graphs and
# julia-cuda on this GPU, one session, one process per backend. Julia-1.
# Usage: bench.sh [libjulia_cuda.so of the current source] [GPU index]
set -uo pipefail
cd "$(dirname "$0")/../../.."
D="$(dirname "$0")"
[[ -n "${1:-}" ]] && export JULIA_CUDA_LIB="$1"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${2:-0}"
PY="$PWD/.venv/bin/python"
echo "== $(nvidia-smi -i "${2:-0}" --query-gpu=name,clocks.sm,clocks.mem --format=csv,noheader)  ($(date +%H:%M:%S))"
for b in tensorrt ort compile-graphs unfused unfused-batch mega; do
  "$PY" -m megalaya.forward.bench --backends "$b" --seq 128,256,512,1024 --batch 1,5 --iters 100 --warmup 20 \
    --out "$D/bench" 2>&1 | grep -E "^$b "
done
echo "== done  ($(date +%H:%M:%S))"
