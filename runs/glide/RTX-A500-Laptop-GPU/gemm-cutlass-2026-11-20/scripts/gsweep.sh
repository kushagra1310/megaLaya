#!/usr/bin/env bash
# gsweep.sh BIN ROWS OUT: the GEMM part of --sweep only, one run per row count (each stopped at
# the layer-kernel plans).
bin=$1 rows=$2 out=$3
CK=~/.cache/huggingface/hub/models--fastino--GLiDE-0.4B/snapshots/6bda7ab91aeb36dcad6d27828a8871e548c7fc71/
: > "$out"
for m in ${rows//,/ }; do
  tmp="$out.$m"; : > "$tmp"
  setsid "$bin" "$CK" --max-length 1024 --sweep "$m" >> "$tmp" 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    if grep -q "layer kernel plans" "$tmp"; then kill -- -$pid 2>/dev/null; break; fi
    sleep 1
  done
  wait $pid 2>/dev/null
  grep -E "^  m |chosen" "$tmp" | grep -v "layer kernel" >> "$out"; rm -f "$tmp"
done
cat "$out"
