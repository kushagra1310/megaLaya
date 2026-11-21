#!/usr/bin/env bash

cd /home/kushagra-agrawal/Desktop/megaLaya
export MEGALAYA_MODEL=glide GLIDE_CUDA_LIB=/tmp/claude-1000/-home-kushagra-agrawal-Desktop-megaLaya/1c52abd6-73f5-4fa3-a384-c4742690ba7f/scratchpad/tiles/new/libglide_cuda-sm_80.so
for round in 1 2; do
  uv run python -m megalaya.forward.bench --backends unfused,fused,mega --seq 128,256,384,512,1024 --batch 1 --iters 100 --warmup 20 --inputs 16 --out /tmp/claude-1000/-home-kushagra-agrawal-Desktop-megaLaya/1c52abd6-73f5-4fa3-a384-c4742690ba7f/scratchpad/tiles/bench
  uv run python -m megalaya.forward.bench --backends compile-graphs --seq 128,256,384,512,1024 --batch 1 --iters 100 --warmup 20 --inputs 16 --out /tmp/claude-1000/-home-kushagra-agrawal-Desktop-megaLaya/1c52abd6-73f5-4fa3-a384-c4742690ba7f/scratchpad/tiles/bench
done
