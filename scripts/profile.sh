#!/usr/bin/env bash
# Profile one step at one shape on the first visible GPU. Usage:
#   scripts/profile.sh nsys <backend> <N> [B]   timeline -> runs/<gpu>/profiles/<backend>_N<N>_B<B>.nsys-rep,
#                                               summarised into runs/<gpu>/timeline.json
#   scripts/profile.sh ncu  <backend> <N> [B]   per-kernel metrics -> runs/<gpu>/profiles/<backend>_N<N>_B<B>.ncu-rep
#   scripts/profile.sh roofline <backend> <N> [B]   only the counters megalaya.forward.kernel_roofline needs, one forward
#                                               -> runs/<gpu>/profiles/<backend>_N<N>_B<B>_roofline.ncu-rep
# Pick the GPU with CUDA_VISIBLE_DEVICES (scripts/run_gpu.sh does this).
# The bench loop marks each step/shape with an NVTX range "<backend>:N<N>:B<B>".
# ncu needs access to GPU performance counters (admin, or NVreg_RestrictProfilingToAdminUsers=0).
set -euo pipefail
tool="$1"; backend="$2"; n="$3"; b="${4:-1}"
# a CUDA install often puts ncu only in its own bin (nsys may be in /usr/local/bin)
for d in "${CUDA_HOME:-/usr/local/cuda}/bin" /usr/local/cuda/bin; do
  [[ -d "$d" && ":$PATH:" != *":$d:"* ]] && PATH="$PATH:$d"
done
export PATH
dir=$(uv run python -c "from megalaya.core.runs import run_dir; print(run_dir('profiles'))")
out="$dir/${backend}_N${n}_B${b}"
# the venv's interpreter, not uv run: under ncu application replay a (snap) uv parent hangs the capture
py=$(uv run python -c "import sys; print(sys.executable)")
bench=("$py" -m megalaya.forward.bench --backends "$backend" --seq "$n" --batch "$b"
       --iters 20 --warmup 5 --energy-s 0 --out "$dir/bench")
case "$tool" in
  nsys) # node: trace each kernel inside a CUDA graph, not the graph as one block. REGISTER_ONLY=0:
        # torch pushes unregistered NVTX strings, which --nvtx-capture otherwise never matches
        NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
        nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=nvtx --nvtx-capture="${backend}:N${n}:B${b}" \
          --capture-range-end=stop -o "$out" --force-overwrite true "${bench[@]}"
        # launches and busy / idle GPU time per forward -> runs/<gpu>/timeline.json
        uv run python -c "from megalaya.forward.compare import export_timeline; export_timeline('$out.nsys-rep')" ;;
  ncu)  ncu --nvtx --nvtx-include "${backend}:N${n}:B${b}/" --set full -o "$out" -f "${bench[@]}" ;;
  roofline)
    metrics=$(uv run python -c "from megalaya.forward.kernel_roofline import METRICS; print(','.join(METRICS))")
    # --clock-control none: keep the clocks you set (make lock), not ncu's base clocks.
    # Application replay re-runs the whole bench once per metric pass instead of replaying each kernel,
    # and --cache-control none keeps the caches warm, so every kernel sees what the previous ones left.
    ncu --replay-mode application --cache-control none --clock-control none \
        --nvtx --nvtx-include "${backend}:N${n}:B${b}/" --metrics "$metrics" -o "${out}_roofline" -f \
        "${bench[@]}" --iters 1 --warmup 2 ;;  # later flags win in argparse; one forward per report
  *) echo "first argument must be nsys, ncu or roofline" >&2; exit 2 ;;
esac
