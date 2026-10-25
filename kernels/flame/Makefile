# Builds engine-flame (see src/main.rs) into dist/, for scripts/engine_flame.py.
#
#   make ARCH=75    dist/engine-flame-sm_75: julia-cuda (sm_75 kernels) and julia-rs, built in
#                   julia-cuda's nix shell (its PTX first); runs outside nix (glibc 2.34+)
#   make cpu        dist/engine-flame: julia-rs only, plain cargo

ARCH ?= 75
JULIA_CUDA := ../julia-cuda
FEATURES := $(if $(filter 75,$(ARCH)),cuda,sm_$(ARCH))

.PHONY: gpu cpu clean
gpu:
	@mkdir -p dist
	nix develop $(JULIA_CUDA) --command bash -ec '\
		make -C $(JULIA_CUDA) ptx; \
		cargo build --release --target-dir target/gpu --features $(FEATURES); \
		cp target/gpu/release/engine-flame dist/engine-flame-sm_$(ARCH); \
		patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 --remove-rpath dist/engine-flame-sm_$(ARCH)'

cpu:
	@mkdir -p dist
	cargo build --release --target-dir target/cpu
	cp target/cpu/release/engine-flame dist/engine-flame

clean:
	rm -rf dist target
