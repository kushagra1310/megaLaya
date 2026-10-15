#!/usr/bin/env bash
# Lock GPU clocks for reproducible timing (needs admin). Usage:
#   scripts/lock_clocks.sh [gpu_index]          lock SM and memory clocks to their max
#   scripts/lock_clocks.sh reset [gpu_index]    restore defaults
# Some laptop / consumer parts reject -lmc; the SM lock alone still removes most jitter.
set -euo pipefail
if [[ "${1:-}" == "reset" ]]; then
  gpu="${2:-0}"
  sudo nvidia-smi -i "$gpu" -rgc
  sudo nvidia-smi -i "$gpu" -rmc || true
  exit 0
fi
gpu="${1:-0}"
read -r sm mem < <(nvidia-smi -i "$gpu" --query-gpu=clocks.max.sm,clocks.max.mem \
                    --format=csv,noheader,nounits | tr -d ',')
sudo nvidia-smi -i "$gpu" -pm 1
sudo nvidia-smi -i "$gpu" -lgc "$sm,$sm"
sudo nvidia-smi -i "$gpu" -lmc "$mem,$mem" || echo "memory clock lock unsupported on this GPU"
nvidia-smi -i "$gpu" --query-gpu=name,clocks.sm,clocks.mem --format=csv
