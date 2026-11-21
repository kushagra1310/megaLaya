# Builds the kernels (one PTX file per GPU arch), the host binary that embeds them,
# and a copy of that binary that runs outside nix. Must be run in the nix shell.
#
#   make               PTX (every tier) + release host binary embedding tier ARCH
#   make dist          dist/julia-cuda-sm_ARCH: stripped, loader at /lib64, for the GPU machines;
#                      and dist/libjulia_cuda-sm_ARCH.so, the C interface (src/capi.rs)
#   make dist ARCH=89  the same for another tier: 75 (2080 Ti, default), 80, 89 (4070), 120
#   make CHECKED=1     PTX with slice bounds checks (an out-of-bounds index traps)
#   make -B ptx VERBOSE=1   also print ptxas's register / spill / shared memory report
#   make dist MODEL=glide   the same for GLiDE-0.4B (the `glide` feature): PTX in ptx-glide/,
#                      dist/glide-cuda-sm_ARCH and dist/libglide_cuda-sm_ARCH.so

TIERS := 75 80 89 120
ARCH ?= 75
ifeq ($(filter $(ARCH),$(TIERS)),)
$(error ARCH=$(ARCH) is not one of: $(TIERS))
endif
FEATURES_75 :=
FEATURES_80 := sm_80
FEATURES_89 := sm_80,sm_89
FEATURES_120 := sm_80,sm_89,sm_120

MODEL ?= julia
ifeq ($(MODEL),julia)
PTXDIR := ptx
NAME := julia-cuda
LIBNAME := libjulia_cuda
else ifeq ($(MODEL),glide)
PTXDIR := ptx-glide
NAME := glide-cuda
LIBNAME := libglide_cuda
MODEL_FEATURE := glide
else
$(error MODEL=$(MODEL) is not one of: julia glide)
endif
comma := ,
empty :=
space := $(empty) $(empty)
# Kernel features for tier $1: the tier's, then the model's.
kfeatures = $(subst $(space),$(comma),$(strip $(subst $(comma), ,$(FEATURES_$1)) $(MODEL_FEATURE)))

PTX := $(TIERS:%=$(PTXDIR)/sm_%/kernels.ptx)
KERNEL_SRC := $(sort $(shell find kernels/src -name '*.rs')) kernels/Cargo.toml kernels/Cargo.lock
# cargo oxide rewrites src/main.rs on every build (to force a recompile), so we use a hash instead.
SRC_HASH := $(shell { cat $(KERNEL_SRC); echo "CHECKED=$(CHECKED) MODEL=$(MODEL)"; } | sha256sum | cut -c1-16)
STAMP := $(PTXDIR)/.src-$(SRC_HASH)
# Recursive (=), so cargo is only asked when dist needs it. Not ./target: cargo's config may
# put it elsewhere.
TARGET_DIR = $(shell cargo metadata --format-version 1 --no-deps | grep -o '"target_directory":"[^"]*"' | cut -d'"' -f4)

.PHONY: build ptx dist clean
# Tiers can't build at the same time: they share cargo's target directory (and its lock), and
# cargo oxide rewrites src/main.rs during each build, which another tier's rustc may read half-written.
.NOTPARALLEL:
# A tier whose ptxas check fails must not be left behind looking up to date.
.DELETE_ON_ERROR:

build: ptx
	cargo build --release --features sm_$(ARCH)$(if $(MODEL_FEATURE),$(comma)$(MODEL_FEATURE))

ptx: $(PTX)

$(STAMP):
	@mkdir -p $(PTXDIR)
	@rm -f $(PTXDIR)/.src-*
	@touch $@

# CUDA_OXIDE_PTX_DIR puts the PTX (and the .ll files beside it) there instead of in kernels/.
$(PTXDIR)/sm_%/kernels.ptx: $(STAMP)
	cd kernels && CUDA_OXIDE_PTX_DIR=$(CURDIR)/$(PTXDIR)/sm_$* cargo oxide build --arch sm_$* $(if $(call kfeatures,$*),--features $(call kfeatures,$*)) \
		$(if $(CHECKED),,--unchecked-indexing)
	ptxas -arch=sm_$* $(if $(VERBOSE),-v) $@ -o /dev/null
	@echo "$@: $$(grep -m1 '^\.version' $@), $$(grep -c '^\.visible \.entry' $@) kernels"

dist: build
	@mkdir -p dist
	cp $(TARGET_DIR)/release/julia-cuda dist/$(NAME)-sm_$(ARCH)
	strip dist/$(NAME)-sm_$(ARCH)
	patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 --remove-rpath dist/$(NAME)-sm_$(ARCH)
	cp $(TARGET_DIR)/release/libjulia_cuda.so dist/$(LIBNAME)-sm_$(ARCH).so
	strip --strip-unneeded dist/$(LIBNAME)-sm_$(ARCH).so
	patchelf --remove-rpath dist/$(LIBNAME)-sm_$(ARCH).so

clean:
	rm -rf ptx ptx-glide dist
