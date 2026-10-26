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
# Where /usr/local/bin/gpu-lockclk exists (a sudo-allowed wrapper around nvidia-smi -lgc / -rgc, for
# every GPU), it is used instead: it locks the SM clock only. Memory is then locked (through
# nvidia-smi, so sudo may ask for a password) only when mem_mhz is given, else recorded as unlocked.
set -euo pipefail
lockclk=$(command -v gpu-lockclk || true)
state() { echo "${TMPDIR:-/tmp}/megalaya-clocks-$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)"; }
if [[ "${1:-}" == "reset" ]]; then
  gpu="${2:-0}"
  if [[ -n "$lockclk" ]]; then
    sudo -n "$lockclk" reset
    # memory was locked too only if the record says so (lock with mem_mhz)
    if [[ -f "$(state "$gpu")" && "$(cut -d' ' -f2 "$(state "$gpu")")" != - ]]; then
      sudo nvidia-smi -i "$gpu" -rmc || true
    fi
  else
    sudo nvidia-smi -i "$gpu" -rgc
    sudo nvidia-smi -i "$gpu" -rmc || true
  fi
  rm -f "$(state "$gpu")"
  exit 0
fi
gpu="${1:-0}"
read -r sm mem < <(nvidia-smi -i "$gpu" --query-gpu=clocks.max.sm,clocks.max.mem \
                    --format=csv,noheader,nounits | tr -d ',')
sm="${2:-$sm}"; mem="${3:-$mem}"
# Snap to clocks this GPU supports (the driver would anyway; memory has only a handful), so
# what gets recorded is what gets applied.
# Reading clocks back after locking does not work: an idle GPU reports idle clocks.
# the driver rounds up (memory 1500 -> 5501 on an RTX 4070 Laptop), capped at the max
snap() { awk -F', ' -v t="$1" -v col="$2" -v m="${3:-}" '(m == "" || $1 == m) {
  if ($col >= t && (up == "" || $col < up)) up = $col; if (top == "" || $col > top) top = $col }
  END { print (up != "" ? up : top) }'; }
supported=$(nvidia-smi -i "$gpu" --query-supported-clocks=mem,gr --format=csv,noheader,nounits)
want_sm=$sm; want_mem=$mem
mem=$(snap "$want_mem" 1 <<< "$supported")
sm=$(snap "$want_sm" 2 "$mem" <<< "$supported")  # graphics clocks offered at that memory clock
[[ "$sm" != "$want_sm" ]] && echo "note: SM $want_sm MHz is not supported, using $sm MHz" >&2
[[ "$mem" != "$want_mem" ]] && echo "note: memory $want_mem MHz is not supported, using $mem MHz" >&2
if [[ -n "$lockclk" ]]; then
  sudo -n "$lockclk" "$sm" "$sm"
  if [[ -z "${3:-}" ]]; then
    mem=-
  else
    sudo nvidia-smi -i "$gpu" -lmc "$mem,$mem" || { echo "memory clock lock unsupported on this GPU"; mem=-; }
  fi
else
  sudo nvidia-smi -i "$gpu" -pm 1
  sudo nvidia-smi -i "$gpu" -lgc "$sm,$sm"
  sudo nvidia-smi -i "$gpu" -lmc "$mem,$mem" || { echo "memory clock lock unsupported on this GPU"; mem=-; }
fi
echo "$sm $mem" > "$(state "$gpu")"
nvidia-smi -i "$gpu" --query-gpu=name,clocks.sm,clocks.mem --format=csv
