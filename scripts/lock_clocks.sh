#!/usr/bin/env bash
# Lock GPU clocks for reproducible timing (needs admin). Usage:
#   scripts/lock_clocks.sh [gpu_index] [sm_mhz] [mem_mhz]   lock SM and memory clocks (default: max)
# Laptops cannot sustain their max SM clock under load and throttle anyway, so pick one they
# hold (watch clocks.sm during make bench). nvidia-smi rounds to the nearest supported clock;
# nvidia-smi -q -d SUPPORTED_CLOCKS lists them.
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
sm="${2:-$sm}"; mem="${3:-$mem}"
sudo nvidia-smi -i "$gpu" -pm 1
sudo nvidia-smi -i "$gpu" -lgc "$sm,$sm"
sudo nvidia-smi -i "$gpu" -lmc "$mem,$mem" || echo "memory clock lock unsupported on this GPU"
nvidia-smi -i "$gpu" --query-gpu=name,clocks.sm,clocks.mem --format=csv
