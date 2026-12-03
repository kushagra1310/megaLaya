#!/usr/bin/env bash
# Locked (600 MHz): mega-batch at the profile's bench shapes, then the batched paths on the 2000 questions.
set -uo pipefail
cd /home/kushagra-agrawal/Desktop/megaLaya
export MEGALAYA_MODEL=glide MEGALAYA_CLOCKS_LOCKED=1 MEGALAYA_COOL=70 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
O=runs/glide/RTX-A500-Laptop-GPU/tile-rule-2026-11-18/bench-mega-batch-locked
mkdir -p $O
cool() { local t i=0; while t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); (( t > 70 && i < 300 )); do sleep 2; ((i++)); done; }
for B in 1 5; do for n in 128 512 1024; do
  cool
  .venv/bin/python -m megalaya.forward.bench --backends mega-batch --seq $n --batch $B --out $O 2>&1 | grep -E "^mega-batch |FAILED|Error"
done; done
cool
.venv/bin/python -m megalaya.e2e.julia_cuda_cli --out glide-cuda-mega-batch --repeat 3 \
  --modes per-step-batch,layer-batch,mega-batch --batch-rows 4096 2>&1 | grep -vE "^\s*$" | tail -25
echo "ALL DONE"
