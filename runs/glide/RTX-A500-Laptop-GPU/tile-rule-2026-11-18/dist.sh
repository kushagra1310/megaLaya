# dist.sh MODEL ARCH: host build + dist copy for one tier whose PTX is already built (make dist without rebuilding every tier)
set -euo pipefail
model=$1; arch=$2
cd /home/kushagra-agrawal/Desktop/megaLaya/kernels/julia-cuda
if [ "$model" = glide ]; then feat="sm_$arch,glide"; name=glide-cuda; lib=libglide_cuda; else feat="sm_$arch"; name=julia-cuda; lib=libjulia_cuda; fi
[ "$arch" = 75 ] && feat=${feat#sm_75,} && [ "$feat" = sm_75 ] && feat=""
cargo build --release ${feat:+--features $feat} 2>&1 | grep -E "^(error|warning)" -A7 || true
T=$(cargo metadata --format-version 1 --no-deps | grep -o '"target_directory":"[^"]*"' | cut -d'"' -f4)
mkdir -p dist
cp $T/release/julia-cuda dist/$name-sm_$arch && strip dist/$name-sm_$arch && patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 --remove-rpath dist/$name-sm_$arch
cp $T/release/libjulia_cuda.so dist/$lib-sm_$arch.so && strip --strip-unneeded dist/$lib-sm_$arch.so && patchelf --remove-rpath dist/$lib-sm_$arch.so
echo "built dist/$name-sm_$arch dist/$lib-sm_$arch.so"
