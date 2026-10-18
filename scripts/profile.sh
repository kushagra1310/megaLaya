#!/usr/bin/env bash
# Profile one step at one shape on the first visible GPU. Usage:
#   scripts/profile.sh nsys <backend> <N> [B]   timeline -> runs/<gpu>/profiles/<backend>_N<N>_B<B>.nsys-rep
#   scripts/profile.sh ncu  <backend> <N> [B]   per-kernel metrics -> runs/<gpu>/profiles/<backend>_N<N>_B<B>.ncu-rep
#   scripts/profile.sh roofline <backend> <N> [B]   only the counters megalaya.forward.kernel_roofline needs, 2 iterations
#                                               -> runs/<gpu>/profiles/<backend>_N<N>_B<B>_roofline.ncu-rep
# Pick the GPU with CUDA_VISIBLE_DEVICES (scripts/run_gpu.sh does this).
# The bench loop marks each step/shape with an NVTX range "<backend>:N<N>:B<B>".
# ncu needs access to GPU performance counters (admin, or NVreg_RestrictProfilingToAdminUsers=0).
set -euo pipefail
tool="$1"; backend="$2"; n="$3"; b="${4:-1}"
dir=$(uv run python -c "from megalaya.core.runs import run_dir; print(run_dir('profiles'))")
out="$dir/${backend}_N${n}_B${b}"
bench=(uv run python -m megalaya.forward.bench --backends "$backend" --seq "$n" --batch "$b"
       --iters 20 --warmup 5 --out "$dir/bench")
case "$tool" in
  nsys) nsys profile -t cuda,nvtx,osrt --capture-range=nvtx --nvtx-capture="${backend}:N${n}:B${b}" \
          --capture-range-end=stop -o "$out" --force-overwrite true "${bench[@]}" ;;
  ncu)  ncu --nvtx --nvtx-include "${backend}:N${n}:B${b}/" --set full -o "$out" -f "${bench[@]}" ;;
  roofline)
    metrics=$(uv run python -c "from megalaya.forward.kernel_roofline import METRICS; print(','.join(METRICS))")
    # --clock-control none: keep the clocks you set (make lock), not ncu's base clocks
    ncu --clock-control none --nvtx --nvtx-include "${backend}:N${n}:B${b}/" --metrics "$metrics" -o "${out}_roofline" -f \
        "${bench[@]}" --iters 2 --warmup 2 ;;  # later flags win in argparse
  *) echo "first argument must be nsys, ncu or roofline" >&2; exit 2 ;;
esac
