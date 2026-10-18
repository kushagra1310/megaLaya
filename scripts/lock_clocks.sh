#!/usr/bin/env bash
# Lock GPU clocks for reproducible timing (needs admin). Usage:
#   scripts/lock_clocks.sh [gpu_index] [sm_mhz] [mem_mhz]   lock SM and memory clocks
#                                               (default: both at their max)
# Laptops cannot sustain their max SM clock under load and throttle anyway, so pass one they
# hold as sm_mhz (watch clocks.sm during make bench). The driver snaps
# to the nearest supported clock (memory has only a handful); nvidia-smi -q -d SUPPORTED_CLOCKS
# lists them.
#   scripts/lock_clocks.sh reset [gpu_index]    restore defaults
# Some laptop / consumer parts reject -lmc; the SM lock alone still removes most jitter.
# The locked clocks go to ${TMPDIR:-/tmp}/megalaya-clocks-<gpu uuid> ("<sm> <mem or ->"), which
# megalaya.forward.env records in env.json; reset (or a reboot, which also drops the lock) clears it.
set -euo pipefail
state() { echo "${TMPDIR:-/tmp}/megalaya-clocks-$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)"; }
if [[ "${1:-}" == "reset" ]]; then
  gpu="${2:-0}"
  sudo nvidia-smi -i "$gpu" -rgc
  sudo nvidia-smi -i "$gpu" -rmc || true
  rm -f "$(state "$gpu")"
  exit 0
fi
gpu="${1:-0}"
read -r sm mem < <(nvidia-smi -i "$gpu" --query-gpu=clocks.max.sm,clocks.max.mem \
                    --format=csv,noheader,nounits | tr -d ',')
sm="${2:-$sm}"; mem="${3:-$mem}"
sudo nvidia-smi -i "$gpu" -pm 1
sudo nvidia-smi -i "$gpu" -lgc "$sm,$sm"
locked_mem=1
sudo nvidia-smi -i "$gpu" -lmc "$mem,$mem" || { echo "memory clock lock unsupported on this GPU"; locked_mem=0; }
# record what the driver applied, not what was asked: it snaps to supported clocks (memory has
# only a few, e.g. asking 1500 gives 5501 on an RTX 4070 Laptop)
read -r got_sm got_mem < <(nvidia-smi -i "$gpu" --query-gpu=clocks.sm,clocks.mem \
                           --format=csv,noheader,nounits | tr -d ',')
[[ "$got_sm" != "$sm" ]] && echo "note: asked SM $sm MHz, GPU is at $got_sm MHz" >&2
[[ $locked_mem == 1 && "$got_mem" != "$mem" ]] && echo "note: asked memory $mem MHz, GPU is at $got_mem MHz" >&2
[[ $locked_mem == 1 ]] || got_mem=-
echo "$got_sm $got_mem" > "$(state "$gpu")"
nvidia-smi -i "$gpu" --query-gpu=name,clocks.sm,clocks.mem --format=csv
