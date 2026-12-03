#!/usr/bin/env bash
# GLiDE-0.4B's full measurement suite on one GPU, results in runs/glide/<gpu>/: the same steps as
# Julia-1's (correctness, forward latency at N 128/512/1024 x B 1/5, the julia-cuda CLI, the
# 2,000-question eval, flame graphs, nsys timelines, ncu roofline, plots, report, compare).
# Usage: scripts/run_glide.sh [--gpu I] [--lock] [--sm MHZ] [--no-profile] [--no-eval]
#   --gpu I        GPU index as nvidia-smi numbers it (default 0)
#   --lock         lock clocks first (sudo), reset on exit; --sm MHZ picks the SM clock (default max;
#                  laptops: pass one they can hold under load, e.g. 600 on an RTX A500)
#   --no-profile   skip nsys and ncu (also skipped when the tool is missing)
#   --no-eval      skip the 2,000-question eval and flame graphs
# Needs the GLiDE build of the engine for this GPU: kernels/julia-cuda/dist/libglide_cuda-sm_XX.so
# (HANDOFF-glide.md, "Building"). Takes about 2-3 hours on a laptop GPU.
set -uo pipefail
cd "$(dirname "$0")/.."

gpu=0; lock=0; sm=""; profile=1; eval=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) gpu="$2"; shift ;;
    --lock) lock=1 ;;
    --sm) sm="$2"; shift ;;
    --no-profile) profile=0 ;;
    --no-eval) eval=0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID MEGALAYA_MODEL=glide
[[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]] && export CUDA_VISIBLE_DEVICES="$gpu"
COOL=${COOL:-70}; export MEGALAYA_COOL=$COOL

if [[ $lock == 1 ]]; then
  if scripts/lock_clocks.sh "$gpu" "$sm"; then
    export MEGALAYA_CLOCKS_LOCKED=1
    trap 'scripts/lock_clocks.sh reset "$gpu"' EXIT
  else
    echo "clock lock failed; continuing with default clocks (recorded in env.json)" >&2
  fi
fi

[[ -n "${NO_SYNC:-}" ]] || uv sync || exit 1   # NO_SYNC=1: keep the venv as is (e.g. another torch build)
PY="$PWD/.venv/bin/python"   # the venv's interpreter directly (snap uv can exit 120 and hangs ncu)
py=("$PY" -m)
step() { echo; echo "== $*  ($(date +%H:%M:%S))"; }
fails=0; fail() { echo "FAILED: $*"; fails=$((fails + 1)); }
cool() {  # wait (at most 10 min) until the GPU is at or below $COOL C
  local t i=0
  while t=$(nvidia-smi -i "$gpu" --query-gpu=temperature.gpu --format=csv,noheader); (( t > COOL && i < 300 )); do sleep 2; ((i++)); done
}
R=$("$PY" -c "from megalaya.core.runs import run_dir; print(run_dir())")
lib=$("$PY" -c "from megalaya.demo.engine import library; print(library())")
[[ -f "$lib" ]] || { echo "no engine build for this GPU: $lib (build it first, HANDOFF-glide.md)" >&2; exit 1; }
step "GPU $(nvidia-smi -i "$gpu" --query-gpu=name,clocks.sm,clocks.mem --format=csv,noheader), engine $lib, results $R"

step "environment, roofline peaks"
"${py[@]}" megalaya.forward.env --save || fail env
cool; "${py[@]}" megalaya.forward.roofline --save || fail roofline

step "correctness (timing results are only meaningful if this passes)"
cool; "${py[@]}" megalaya.checks.check --backends reference,graphs,unfused,fused,mega,unfused-batch,fused-batch,mega-batch || fail check
cool; "${py[@]}" megalaya.checks.glide_check --questions 60 --engine || fail glide_check

step "forward latency, one shape per process, cooled to ${COOL} C first"
B=$R/bench; mkdir -p "$B"
for b in hf graphs compile compile-graphs unfused fused mega unfused-batch fused-batch mega-batch; do
  for B_ in 1 5; do for n in 128 512 1024; do
    for try in 1 2 3; do
      cool
      before=$(ls -t "$B" | head -1)
      "${py[@]}" megalaya.forward.bench --backends "$b" --seq "$n" --batch "$B_" 2>&1 | grep -E "^$b |FAILED|Error" || fail "bench $b $n $B_"
      new=$(ls -t "$B" | head -1)
      [[ "$new" == "$before" ]] && break
      th=$("$PY" -I -c "import json,sys; r=json.load(open(sys.argv[1]))['runs']; print(','.join(r[0].get('throttle') or []) if r else 'none')" "$B/$new")
      [[ "$th" != *thermal* ]] && break
      echo "   $b N=$n B=$B_ throttled ($th): discarding $new, retry $try"; rm -f "$B/$new"
    done
  done; done
done

step "glide-cuda CLI: batch sweep and default"
cool; "${py[@]}" megalaya.e2e.julia_cuda_cli --out glide-cuda-batch --repeat 3 \
  --modes per-step,layer,mega,per-step-batch,layer-batch --batch-rows 1024,2048,4096,8192 || fail batch-sweep
cool; "${py[@]}" megalaya.e2e.julia_cuda_cli || fail cli

if [[ $eval == 1 ]]; then
  step "2000 questions"
  for b in hf graphs unfused fused mega; do cool; "${py[@]}" megalaya.e2e.eval_typed glide --backend "$b" || fail "eval $b"; done
  for b in hf unfused fused mega; do cool; "${py[@]}" megalaya.e2e.profile_run glide "$b" || fail "flame $b"; done
fi

if [[ $profile == 1 ]]; then
  # profile.sh calls `uv run`; point it at the venv instead (see PY above)
  shim=$(mktemp -d); printf '#!/usr/bin/env bash\nshift; [[ "$1" == --no-sync ]] && shift; [[ "$1" == python ]] && shift; exec %q "$@"\n' "$PY" > "$shim/uv"
  chmod +x "$shim/uv"; export PATH="$shim:$PATH"
  if command -v nsys >/dev/null; then
    step "nsys N=512"
    for b in hf graphs compile-graphs unfused fused mega; do cool; scripts/profile.sh nsys "$b" 512 1 || fail "nsys $b"; done
  else echo "nsys not found: skipping timelines"; fi
  if command -v ncu >/dev/null || [[ -x "${CUDA_HOME:-/usr/local/cuda}/bin/ncu" ]]; then
    step "ncu roofline (needs GPU performance counters: admin, or NVreg_RestrictProfilingToAdminUsers=0)"
    for b in hf unfused fused mega; do for n in 128 512 1024; do
      cool; scripts/profile.sh roofline "$b" "$n" 1 || fail "ncu $b $n"; done; done
    "${py[@]}" megalaya.forward.kernel_roofline --export --batch 1 || fail kernel_roofline
  else echo "ncu not found: skipping the kernel roofline"; fi
fi

step "plots, report, compare"
"${py[@]}" megalaya.e2e.plots || fail plots
"${py[@]}" megalaya.e2e.report || fail report
"${py[@]}" megalaya.forward.compare --batch 1 || fail compare
step "done with $fails failed steps: results in $R (send that directory back)"
