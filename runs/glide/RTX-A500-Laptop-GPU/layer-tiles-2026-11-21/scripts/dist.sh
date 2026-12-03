#!/usr/bin/env bash
# dist.sh MODEL ARCH: the Makefile's build+dist steps for one tier, without building every tier's PTX.
set -euo pipefail
model=$1 arch=$2
if [ "$model" = glide ]; then feat=",glide" name=glide-cuda lib=libglide_cuda; else feat="" name=julia-cuda lib=libjulia_cuda; fi
out=${OUT:-dist}
cargo build --release --features sm_$arch$feat
td=$(cargo metadata --format-version 1 --no-deps | grep -o '"target_directory":"[^"]*"' | cut -d'"' -f4)
mkdir -p "$out"
cp "$td/release/julia-cuda" "$out/$name-sm_$arch"; strip "$out/$name-sm_$arch"
patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 --remove-rpath "$out/$name-sm_$arch"
cp "$td/release/libjulia_cuda.so" "$out/$lib-sm_$arch.so"; strip --strip-unneeded "$out/$lib-sm_$arch.so"
patchelf --remove-rpath "$out/$lib-sm_$arch.so"
echo "built $out/$name-sm_$arch"
