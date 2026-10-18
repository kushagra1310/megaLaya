# Orchestrates the megalaya scripts. Override any variable: make bench SEQ=512 BACKENDS=hf
# Every target writes into runs/<gpu>/ (layout in megalaya/runs.py). Targets don't depend on each
# other, so `make report` never re-runs the eval; the bundles (forward, e2e, all) chain them in order.

GPU      ?= 0
BACKENDS ?= hf,graphs
SEQ      ?= 128,512,1024
BATCH    ?= 1
MODELS   ?=
BACKEND  ?= hf
CASES    ?= 50

# PCI order makes CUDA's device numbers match nvidia-smi's, as in scripts/run_gpu.sh
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= $(GPU)

PY    := uv run python -m
comma := ,
each_backend_seq = for b in $(subst $(comma), ,$(BACKENDS)); do for n in $(subst $(comma), ,$(SEQ)); do $(1); done; done

.PHONY: help env roofline check bench test eval trial profile plots report flame ncu nsys \
        kernel-roofline compare forward e2e all lock unlock

help:  ## list targets
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 18

env:  ## GPU features, toolchain, clocks -> env.json
	$(PY) megalaya.env --save
roofline:  ## measured peaks and per-N floors -> roofline.json
	$(PY) megalaya.roofline --save
check:  ## BACKENDS (+ reference) against step 1 -> check.json
	$(PY) megalaya.check --backends reference,$(BACKENDS)
bench:  ## forward latency of BACKENDS at SEQ x BATCH -> bench/*.json
	$(PY) megalaya.bench --backends $(BACKENDS) --seq $(SEQ) --batch $(BATCH)
test:  ## pytest
	uv run pytest -q

eval:  ## typed-decisions accuracy + case latency for MODELS -> eval/
	$(PY) megalaya.eval_typed $(MODELS)
trial:  ## end-to-end request latency for MODELS
	$(PY) megalaya.trial_run $(MODELS)
profile:  ## torch.profiler of MODELS on BACKEND, CASES cases -> profiles/*.folded
	$(PY) megalaya.profile_run $(MODELS) $(BACKEND) $(CASES)
plots:  ## confusion, latency CDF, reliability, flame graph SVGs -> plots/
	$(PY) megalaya.plots
report:  ## results page -> index.html
	$(PY) megalaya.report
flame: profile plots  ## profile, then render the flame graphs

ncu:  ## full Nsight Compute report per backend x N (slow)
	$(call each_backend_seq,scripts/profile.sh ncu $$b $$n $(BATCH))
nsys:  ## Nsight Systems timeline per backend x N
	$(call each_backend_seq,scripts/profile.sh nsys $$b $$n $(BATCH))
kernel-roofline:  ## capture roofline counters per backend x N, export, plot every GPU
	$(call each_backend_seq,scripts/profile.sh roofline $$b $$n $(BATCH))
	$(PY) megalaya.kernel_roofline --export --batch $(BATCH)
compare:  ## step ladder across all runs/<gpu>/ -> runs/summary.md, ladder.png
	$(PY) megalaya.compare --batch $(BATCH)

forward: env roofline check bench  ## the forward-pass protocol
e2e: eval trial plots report  ## the end-to-end protocol
all: forward e2e compare  ## everything above except profiling

lock:  ## lock GPU clocks (sudo)
	scripts/lock_clocks.sh $(GPU)
unlock:  ## reset GPU clocks
	scripts/lock_clocks.sh reset $(GPU)
