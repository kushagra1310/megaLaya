#!/usr/bin/env bash
# GLiDE-0.4B on this GPU: the same steps as the Julia-1 A500 run (a500_profile.sh + a500_rest.sh),
# under MEGALAYA_MODEL=glide (results in runs/glide/<gpu>/). Needs `make lock` first.
set -uo pipefail
cd /home/kushagra-agrawal/Desktop/megaLaya
S=/tmp/claude-1000/-home-kushagra-agrawal-Desktop-megaLaya/1c52abd6-73f5-4fa3-a384-c4742690ba7f/scratchpad
export PATH="$S/shim:/opt/nvidia/nsight-compute/2026.3.1:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export MEGALAYA_MODEL=glide MEGALAYA_COOL=70
py=(.venv/bin/python -m)
step() { echo; echo "== $*  ($(date +%H:%M:%S))"; }
fail() { echo "FAILED: $*"; }
st="/tmp/megalaya-clocks-$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
step "waiting for make lock"
until [[ -f "$st" ]]; do sleep 2; done
echo "locked: $(cat "$st")"; export MEGALAYA_CLOCKS_LOCKED=1
COOL=${COOL:-70}
cool() {  # wait (at most 10 min) until the GPU is at or below $COOL C
  local t i=0
  while t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); (( t > COOL && i < 300 )); do sleep 2; ((i++)); done
  echo "   cooled to ${t} C after $((i*2)) s"
}
R=runs/glide/RTX-A500-Laptop-GPU

step "environment, roofline peaks"
"${py[@]}" megalaya.forward.env --save || fail env
cool; "${py[@]}" megalaya.forward.roofline --save || fail roofline

step "glide-cuda batch sweep (1024-8192 rows)"
cool; "${py[@]}" megalaya.e2e.julia_cuda_cli --out glide-cuda-batch --repeat 3 \
  --modes per-step,layer,mega,per-step-batch,layer-batch --batch-rows 1024,2048,4096,8192 || fail batch-sweep
step "glide-cuda batches of 16384 rows (separately: may not fit in 4 GB)"
cool; "${py[@]}" megalaya.e2e.julia_cuda_cli --out glide-cuda-batch-16384 --repeat 3 \
  --modes per-step-batch,layer-batch --batch-rows 16384 || fail batch-16384
step "glide-cuda CLI default"
cool; "${py[@]}" megalaya.e2e.julia_cuda_cli || fail cli

step "correctness"
cool; "${py[@]}" megalaya.checks.check --backends reference,graphs,unfused,fused,mega,unfused-batch,fused-batch || fail check
cool; "${py[@]}" megalaya.checks.glide_check --questions 60 --engine || fail glide_check

step "forward latency, one shape per process, cooled to ${COOL} C first"
B=$R/bench; mkdir -p $B
for b in hf graphs compile-graphs unfused fused mega unfused-batch fused-batch; do
  for B_ in 1 5; do for n in 128 512 1024; do
    for try in 1 2 3; do
      cool
      before=$(ls -t $B | head -1)
      "${py[@]}" megalaya.forward.bench --backends "$b" --seq "$n" --batch "$B_" 2>&1 | grep -E "^$b |FAILED" || fail "bench $b $n $B_"
      new=$(ls -t $B | head -1)
      [[ "$new" == "$before" ]] && break
      th=$(.venv/bin/python -I -c "import json,sys; r=json.load(open(sys.argv[1]))['runs']; print(','.join(r[0].get('throttle') or []) if r else 'none')" "$B/$new")
      [[ "$th" != *thermal* ]] && break
      echo "   $b N=$n B=$B_ throttled ($th): discarding $new, retry $try"; rm -f "$B/$new"
    done
  done; done
done

step "2000 questions"
for b in hf unfused fused mega; do cool; "${py[@]}" megalaya.e2e.eval_typed glide --backend "$b" || fail "eval $b"; done
for b in hf unfused fused mega; do cool; "${py[@]}" megalaya.e2e.profile_run glide "$b" || fail "flame $b"; done

step "nsys N=512"
for b in hf graphs unfused fused mega; do cool; scripts/profile.sh nsys "$b" 512 1 || fail "nsys $b"; done

step "ncu roofline"
for b in hf unfused fused mega; do for n in 128 512 1024; do
  cool; scripts/profile.sh roofline "$b" "$n" 1 || fail "ncu $b $n"; done; done
"${py[@]}" megalaya.forward.kernel_roofline --export --batch 1 || fail kernel_roofline

step "plots, report, compare"
"${py[@]}" megalaya.e2e.plots || fail plots
"${py[@]}" megalaya.e2e.report || fail report
"${py[@]}" megalaya.forward.compare --batch 1 || fail compare
step "ALL DONE"
