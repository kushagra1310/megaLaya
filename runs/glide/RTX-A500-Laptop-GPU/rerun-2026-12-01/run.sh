#!/usr/bin/env bash
# GLiDE-0.4B standard suite on the RTX A500 with the current engine (dist/libglide_cuda-sm_80.so,
# julia-cuda glide 259e158), the same steps as tile-rule-2026-11-18/glide_profile.sh plus step 2
# (graphs) in the eval, compile and mega-batch in the bench, mega-batch in the check.
# Needs the profile at performance and `make lock SM_CLOCK=600` first.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=runs/glide/RTX-A500-Laptop-GPU/rerun-2026-12-01
export PATH="$PWD/$D/shim:/opt/nvidia/nsight-compute/2026.3.1:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export MEGALAYA_MODEL=glide MEGALAYA_COOL=70 MEGALAYA_CLOCKS_LOCKED=1
py=(.venv/bin/python -m)
step() { echo; echo "== $*  ($(date +%H:%M:%S))"; }
fail() { echo "FAILED: $*"; }
COOL=${COOL:-70}
cool() {
  local t i=0
  while t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); (( t > COOL && i < 300 )); do sleep 2; ((i++)); done
  echo "   cooled to ${t} C after $((i*2)) s"
}
R=runs/glide/RTX-A500-Laptop-GPU
step "clocks: $(nvidia-smi -i 0 --query-gpu=clocks.sm,clocks.mem --format=csv,noheader), profile $(cat /sys/firmware/acpi/platform_profile)"

step "environment, roofline peaks"
"${py[@]}" megalaya.forward.env --save || fail env
cool; "${py[@]}" megalaya.forward.roofline --save || fail roofline

step "correctness"
cool; "${py[@]}" megalaya.checks.check --backends reference,graphs,unfused,fused,mega,unfused-batch,fused-batch,mega-batch || fail check
cool; "${py[@]}" megalaya.checks.glide_check --questions 60 --engine || fail glide_check

step "forward latency, one shape per process, cooled to ${COOL} C first"
B=$R/bench; mkdir -p $B
for b in hf graphs compile compile-graphs unfused fused mega unfused-batch fused-batch mega-batch; do
  for B_ in 1 5; do for n in 128 512 1024; do
    for try in 1 2 3; do
      cool
      before=$(ls -t $B | head -1)
      "${py[@]}" megalaya.forward.bench --backends "$b" --seq "$n" --batch "$B_" 2>&1 | grep -E "^$b |FAILED|Error" || fail "bench $b $n $B_"
      new=$(ls -t $B | head -1)
      [[ "$new" == "$before" ]] && break
      th=$(.venv/bin/python -I -c "import json,sys; r=json.load(open(sys.argv[1]))['runs']; print(','.join(r[0].get('throttle') or []) if r else 'none')" "$B/$new")
      [[ "$th" != *thermal* ]] && break
      echo "   $b N=$n B=$B_ throttled ($th): discarding $new, retry $try"; rm -f "$B/$new"
    done
  done; done
done

step "glide-cuda batch sweep (1024-8192 rows)"
cool; "${py[@]}" megalaya.e2e.julia_cuda_cli --out glide-cuda-batch --repeat 3 \
  --modes per-step,layer,mega,per-step-batch,layer-batch --batch-rows 1024,2048,4096,8192 || fail batch-sweep
cool; "${py[@]}" megalaya.e2e.julia_cuda_cli --out glide-cuda-batch-16384 --repeat 3 \
  --modes per-step-batch,layer-batch --batch-rows 16384 || fail batch-16384
cool; "${py[@]}" megalaya.e2e.julia_cuda_cli || fail cli

step "2000 questions"
for b in hf graphs unfused fused mega; do cool; "${py[@]}" megalaya.e2e.eval_typed glide --backend "$b" || fail "eval $b"; done
for b in hf unfused fused mega; do cool; "${py[@]}" megalaya.e2e.profile_run glide "$b" || fail "flame $b"; done

step "nsys N=512"
for b in hf graphs compile-graphs unfused fused mega; do cool; scripts/profile.sh nsys "$b" 512 1 || fail "nsys $b"; done

step "ncu roofline"
for b in hf unfused fused mega; do for n in 128 512 1024; do
  cool; scripts/profile.sh roofline "$b" "$n" 1 || fail "ncu $b $n"; done; done
"${py[@]}" megalaya.forward.kernel_roofline --export --batch 1 || fail kernel_roofline

step "plots, report, compare"
"${py[@]}" megalaya.e2e.plots || fail plots
"${py[@]}" megalaya.e2e.report || fail report
"${py[@]}" megalaya.forward.compare --batch 1 || fail compare
step "ALL DONE"
