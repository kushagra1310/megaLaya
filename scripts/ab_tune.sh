#!/usr/bin/env bash
# A/B of the engine's autotuning (julia_cuda_tune) on this GPU: the same library with the built-in
# rules (JULIA_CUDA_TUNE=0) and with this GPU's measured tables, in one session on an idle GPU.
# Results in runs/glide/<gpu>/tune-<date>/.
# Usage: scripts/ab_tune.sh [--gpu I]
set -uo pipefail
cd "$(dirname "$0")/.."
gpu=0
[[ "${1:-}" == --gpu ]] && gpu="$2"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" MEGALAYA_MODEL=glide
PY="$PWD/.venv/bin/python"
busy() {
  local procs util
  procs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  util=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  echo "   GPU $gpu: $procs compute processes, utilization ${util}%"
  [[ "$procs" != 0 || "$util" -ge 5 ]]
}
R=$("$PY" -c "from megalaya.core.runs import run_dir; print(run_dir())")
OUT="$R/tune-$(date +%Y-%m-%d)"; mkdir -p "$OUT"
exec > >(tee "$OUT/ab.log") 2>&1
export JULIA_CUDA_TUNE_DIR="$OUT/cache"
CK=$("$PY" -c "from megalaya.core import glide; print(glide.checkpoint())")
lib=$("$PY" -c "from megalaya.demo.engine import library; print(library())")
CLI="${lib%/*}/glide-cuda-${lib##*libglide_cuda-}"; CLI="${CLI%.so}"
echo "== $(nvidia-smi -i "$gpu" --query-gpu=name,driver_version --format=csv,noheader), engine $lib  ($(date +%H:%M:%S))"
"$CLI" >/dev/null 2>&1 || true
strings "$lib" | grep -q julia_cuda_tune || { echo "this library has no julia_cuda_tune: copy the new build first"; exit 1; }
busy && { echo "GPU $gpu is busy: pick an idle one"; exit 1; }

echo; echo "== 1. measure this GPU's tables (GEMMs to 2048 rows, plans to 2048)  ($(date +%H:%M:%S))"
"$CLI" "$CK" --max-length 2048 --retune < /dev/null 2>&1 | grep -v Fetching | tail -3
cat "$JULIA_CUDA_TUNE_DIR"/*.txt

R2=runs/glide/RTX-A500-Laptop-GPU/layer-tiles-2026-11-21/scripts
echo; echo "== 2. end-to-end requests, rules vs tuned (GPU ms per request)  ($(date +%H:%M:%S))"
for f in req_short req_370x120; do for p in "" --layer-fused --mega "--batch-concat"; do
  for t in rule tuned; do
    flag=""; [[ $t == tuned ]] && flag=--tune
    line=$("$CLI" "$CK" --max-length 1024 $p $flag < "$R2/$f.jsonl" 2>&1 >/dev/null | grep "GPU (embed")
    echo "  $f ${p:-per-step} $t: $line"
  done
done; done

echo; echo "== 3. forward latency, rules vs tuned, one process per backend  ($(date +%H:%M:%S))"
for t in 0 1; do
  for b in unfused fused mega unfused-batch; do
    busy && echo "   WARNING: GPU busy before $b"
    JULIA_CUDA_TUNE=$t "$PY" -m megalaya.forward.bench --backends "$b" --seq 128,256,512,768,1024 --batch 1,5 \
      --iters 100 --warmup 20 --out "$OUT/bench-tune$t" 2>&1 | grep -E "^$b " | sed "s/^/tune=$t /"
  done
done
busy && echo "   WARNING: GPU busy before compile-graphs"
"$PY" -m megalaya.forward.bench --backends compile-graphs --seq 128,256,512,768,1024 --batch 1,5 \
  --iters 100 --warmup 20 --out "$OUT/bench-torch" 2>&1 | grep -E "^compile-graphs "
busy && echo "   WARNING: GPU was busy at the end"
echo; echo "== done  ($(date +%H:%M:%S)): tar czf ~/tune.tar.gz $OUT"
