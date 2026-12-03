#!/usr/bin/env bash
# Julia-1 on ONNX Runtime and TensorRT (megalaya/core/backends/onnx.py) against compile+graphs and
# julia-cuda, on one idle GPU: an accuracy check against FP32, then the forward bench, one process
# per backend. Results in runs/<gpu>/vendor-<date>/. Needs the vendor packages:
#   onnxruntime-gpu, tensorrt-cu13 (CUDA 13 torch) or tensorrt-cu12 (CUDA 12 torch), onnx, onnxscript
# Usage: scripts/vendor_bench.sh [--gpu I]
set -uo pipefail
cd "$(dirname "$0")/.."
gpu=0
[[ "${1:-}" == --gpu ]] && gpu="$2"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
unset MEGALAYA_MODEL
PY="$PWD/.venv/bin/python"
busy() {
  local procs util
  procs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  util=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  echo "   GPU $gpu: $procs compute processes, utilization ${util}%"
  [[ "$procs" != 0 || "$util" -ge 5 ]]
}
R=$("$PY" -c "from megalaya.core.runs import run_dir; print(run_dir())")
OUT="$R/vendor-$(date +%Y-%m-%d)"; mkdir -p "$OUT"
exec > >(tee "$OUT/vendor.log") 2>&1
echo "== $(nvidia-smi -i "$gpu" --query-gpu=name,driver_version,clocks.sm,clocks.mem --format=csv,noheader)  ($(date +%H:%M:%S))"
"$PY" -c "
import onnxruntime as ort, tensorrt as trt, torch
print('torch', torch.__version__, 'onnxruntime', ort.__version__, ort.get_available_providers(), 'tensorrt', trt.__version__)
from megalaya.core.julia_cuda import library_path; print('julia-cuda', library_path())" || exit 1
busy && { echo "GPU $gpu is busy: pick an idle one"; exit 1; }

echo; echo "== 1. accuracy against FP32 (builds the TensorRT engines)  ($(date +%H:%M:%S))"
MEGALAYA_RUN="$OUT" "$PY" -m megalaya.checks.check --backends ort,tensorrt,unfused 2>&1 \
  | grep -v "Fetching\|TRT\] \[W\|onnxruntime:Default\|return_actions"

echo; echo "== 2. forward latency, one process per backend  ($(date +%H:%M:%S))"
for b in tensorrt ort compile-graphs unfused unfused-batch mega; do
  busy && echo "   WARNING: GPU busy before $b"
  "$PY" -m megalaya.forward.bench --backends "$b" --seq 128,256,512,1024 --batch 1,5 --iters 100 --warmup 20 \
    --out "$OUT/bench" 2>&1 | grep -E "^$b "
done
busy && echo "   WARNING: GPU was busy at the end"
echo; echo "== done  ($(date +%H:%M:%S)): tar czf vendor.tar.gz $OUT"
