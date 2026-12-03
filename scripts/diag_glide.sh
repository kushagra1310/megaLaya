#!/usr/bin/env bash
# Diagnostics for tuning the GLiDE engine on a new GPU: clean latency, every GEMM tile choice, the
# layer kernel's plans, and launch gaps. Results in runs/glide/<gpu>/diag-<date>/.
# Usage: scripts/diag_glide.sh [--gpu I]     (NO_SYNC is not needed: this never runs uv)
# The GPU must be idle: other processes on it make every number meaningless (the script checks).
set -uo pipefail
cd "$(dirname "$0")/.."
gpu=0
[[ "${1:-}" == --gpu ]] && gpu="$2"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" MEGALAYA_MODEL=glide
PY="$PWD/.venv/bin/python"
step() { echo; echo "== $*  ($(date +%H:%M:%S))"; }
idle() {  # no other compute process on the GPU and under 5% utilization over 10 s
  local procs util
  procs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  util=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 1 2>/dev/null & p=$!; sleep 10; kill $p; wait $p 2>/dev/null)
  util=$(echo "$util" | sort -n | tail -1)
  echo "   GPU $gpu: $procs other compute processes, max utilization ${util}% over 10 s"
  [[ "$procs" == 0 && "${util:-100}" -lt 5 ]]
}
gpuname=$("$PY" -c "from megalaya.core.runs import run_dir; print(run_dir())")
OUT="$gpuname/diag-$(date +%Y-%m-%d)"; mkdir -p "$OUT"
exec > >(tee "$OUT/diag.log") 2>&1
CK=$("$PY" -c "from megalaya.core import glide; print(glide.checkpoint())")
lib=$("$PY" -c "from megalaya.demo.engine import library; print(library())")
CLI="${lib%/*}/glide-cuda-${lib##*libglide_cuda-}"; CLI="${CLI%.so}"
step "GPU: $(nvidia-smi -i "$gpu" --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,power.limit --format=csv,noheader)"
echo "engine $lib, cli $CLI, results $OUT"
idle || { echo "GPU $gpu is not idle: pick an idle one (nvidia-smi) and rerun with --gpu"; exit 1; }

step "1. latency, one process per backend (100 iterations, N 128/256/512/1024, B 1)"
for b in compile-graphs unfused fused mega; do
  idle || echo "   WARNING: GPU busy before $b"
  "$PY" -m megalaya.forward.bench --backends "$b" --seq 128,256,512,1024 --batch 1 --iters 100 --warmup 20 \
    --out "$OUT/bench" 2>&1 | grep -E "^$b |FAILED|Error"
done

step "2. every GEMM configuration and the layer kernel's plans (glide-cuda --sweep)"
idle || echo "   WARNING: GPU busy"
"$CLI" "$CK" --max-length 1024 --sweep 128,256,512,1024 > "$OUT/sweep.txt" 2>&1; echo "   exit $? ($(wc -l < "$OUT/sweep.txt") lines)"

step "3. end-to-end requests per path (GPU latency on stderr)"
R=runs/glide/RTX-A500-Laptop-GPU/layer-tiles-2026-11-21/scripts
for f in req_short req_370x120; do for p in "" --layer-fused --mega; do
  echo "-- $f ${p:-per-step}"
  "$CLI" "$CK" --max-length 1024 $p < "$R/$f.jsonl" 2>&1 >/dev/null | tail -4
done; done

step "4. nsys timelines (launch gaps), if nsys exists"
if command -v nsys >/dev/null; then
  shim=$(mktemp -d); printf '#!/usr/bin/env bash\nshift; [[ "$1" == --no-sync ]] && shift; [[ "$1" == python ]] && shift; exec %q "$@"\n' "$PY" > "$shim/uv"
  chmod +x "$shim/uv"; export PATH="$shim:$PATH"
  for b in compile-graphs unfused mega; do for n in 128 1024; do
    scripts/profile.sh nsys "$b" "$n" 1 || echo "FAILED: nsys $b $n"; done; done
  cp "$gpuname/timeline.json" "$OUT/" 2>/dev/null
  mkdir -p "$OUT/nsys"; cp "$gpuname"/profiles/*_N128_B1.nsys-rep "$gpuname"/profiles/*_N1024_B1.nsys-rep "$OUT/nsys/" 2>/dev/null
else echo "nsys not found: skipped"; fi

step "5. engine per-kernel GPU time (torch profiler flame data)"
for b in unfused mega; do "$PY" -m megalaya.e2e.profile_run glide "$b" > "$OUT/flame_$b.txt" 2>&1 || echo "FAILED: flame $b"; done
cp "$gpuname"/profiles/glide_*gpu*.folded "$OUT/" 2>/dev/null

idle || echo "   WARNING: GPU was busy at the end: some numbers may be contaminated"
step "done: tar czf ~/diag.tar.gz $OUT"
