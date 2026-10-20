# Orchestrates the megalaya scripts. Override any variable: make bench SEQ=512 BACKENDS=hf
# Every target writes into runs/<gpu>/ (layout in megalaya/core/runs.py). Targets don't depend on each
# other, so `make report` never re-runs the eval. The full protocol lives in scripts/run_gpu.sh;
# forward and all call it, with ARGS passed through (e.g. ARGS="--lock --quick --profile").

GPU      ?= 0
BACKENDS ?= hf,graphs
SEQ      ?= 128,512,1024
BATCH    ?= 1
MODELS   ?=
BACKEND  ?= hf
CASES    ?= 50
SM_CLOCK  ?=
MEM_CLOCK ?=
ARGS     ?=

# PCI order makes CUDA's device numbers match nvidia-smi's, as in scripts/run_gpu.sh
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= $(GPU)

PY    := uv run python -m
comma := ,
# stops at the first failed shape, so a partial capture is never exported
each_backend_seq = for b in $(subst $(comma), ,$(BACKENDS)); do for n in $(subst $(comma), ,$(SEQ)); do $(1) || exit 1; done; done

.PHONY: help env roofline check bench test eval trial profile plots report flame ncu nsys \
        kernel-roofline compare forward e2e all lock unlock

# LIST ALL TARGETS.
help:
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 18

# ----------------------
# Forward pass commands
# ----------------------

env:  # reports GPU measures -> env.json
	$(PY) megalaya.forward.env --save
roofline:  ## measured peaks and per-N floors -> roofline.json
	$(PY) megalaya.forward.roofline --save
check:  ## BACKENDS (+ reference) against step 1 -> check.json
	$(PY) megalaya.checks.check --backends reference,$(BACKENDS)
bench:  ## forward latency of BACKENDS at SEQ x BATCH -> bench/*.json
	$(PY) megalaya.forward.bench --backends $(BACKENDS) --seq $(SEQ) --batch $(BATCH)
test:  ## pytest
	uv run pytest -q
forward:  ## protocol without the eval: scripts/run_gpu.sh --no-eval $(ARGS)
	scripts/run_gpu.sh --gpu $(GPU) --no-eval $(ARGS)

# -------------------------------
# E2E (end-to-end) pass commands
# -------------------------------

eval:  ## typed-decisions accuracy + case latency for MODELS -> eval/
	$(PY) megalaya.e2e.eval_typed $(MODELS)
trial:  ## end-to-end request latency for MODELS
	$(PY) megalaya.e2e.trial_run $(MODELS)
profile:  ## torch.profiler of MODELS on BACKEND, CASES cases -> profiles/*.folded
	$(PY) megalaya.e2e.profile_run $(MODELS) $(BACKEND) $(CASES)
plots:  ## confusion, latency CDF, reliability, flame graph SVGs -> plots/
	$(PY) megalaya.e2e.plots
report:  ## results page -> index.html
	$(PY) megalaya.e2e.report
flame: profile plots  ## profile, then render the flame graphs
e2e: eval plots report  ## the end-to-end protocol

# -------------------------------
# Profiling
# -------------------------------
ncu:  ## full Nsight Compute report per backend x N (slow)
	$(call each_backend_seq,scripts/profile.sh ncu $$b $$n $(BATCH))
nsys:  ## Nsight Systems timeline per backend x N
	$(call each_backend_seq,scripts/profile.sh nsys $$b $$n $(BATCH))
kernel-roofline:  ## capture roofline counters per backend x N, export, plot every GPU
	$(call each_backend_seq,scripts/profile.sh roofline $$b $$n $(BATCH))
	$(PY) megalaya.forward.kernel_roofline --export --batch $(BATCH)
compare:  ## step ladder across all runs/<gpu>/ -> runs/summary.md, roofline.png, latency_wall.png, latency_diff.png
	$(PY) megalaya.forward.compare --batch $(BATCH)


all:  ## full protocol on one GPU: scripts/run_gpu.sh $(ARGS)
	scripts/run_gpu.sh --gpu $(GPU) $(ARGS)

# -------------------------------
# Clock locking
# -------------------------------

lock:  ## lock GPU clocks (sudo) to SM_CLOCK / MEM_CLOCK MHz, default both max
	scripts/lock_clocks.sh $(GPU) "$(SM_CLOCK)" "$(MEM_CLOCK)"
unlock:  ## reset GPU clocks
	scripts/lock_clocks.sh reset $(GPU)
