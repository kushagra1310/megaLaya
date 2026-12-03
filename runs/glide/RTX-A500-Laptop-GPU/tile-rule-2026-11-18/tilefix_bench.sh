#!/usr/bin/env bash
# Locked (600 MHz) re-bench after the GLiDE tile-rule fix, the profile's protocol: one shape per process, cooled to 70 C.
set -uo pipefail
cd /home/kushagra-agrawal/Desktop/megaLaya
export MEGALAYA_MODEL=glide MEGALAYA_CLOCKS_LOCKED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
O=/tmp/claude-1000/-home-kushagra-agrawal-Desktop-megaLaya/1c52abd6-73f5-4fa3-a384-c4742690ba7f/scratchpad/bench-locked
mkdir -p $O
while pgrep -f "megalaya.forward.bench --backends unfused-batch" >/dev/null; do sleep 5; done
cool() { local t i=0; while t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); (( t > 70 && i < 300 )); do sleep 2; ((i++)); done; }
for b in compile-graphs unfused unfused-batch; do for B in 1 5; do for n in 128 512 1024; do
  cool
  .venv/bin/python -m megalaya.forward.bench --backends $b --seq $n --batch $B --out $O 2>&1 | grep -E "^$b |FAILED|Error"
done; done; done
echo "ALL DONE"
