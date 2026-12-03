# Orchestrates the megalaya scripts. Override any variable: make bench SEQ=512 BACKENDS=hf
# Every target writes into runs/<gpu>/ (layout in megalaya/core/runs.py). Targets don't depend on each
# other, so `make report` never re-runs the eval. The full protocol lives in scripts/run_gpu.sh;
# forward and all call it, with ARGS passed through (e.g. ARGS="--lock --quick --profile").

GPU      ?= 0
BACKENDS ?= hf,graphs,hf-bf16,graphs-bf16,compile,compile-graphs,unfused,fused,mega
SEQ      ?= 128,512,1024
BATCH    ?= 1
MODELS   ?=
BACKEND  ?= hf
CASES    ?= 50
SM_CLOCK  ?=
MEM_CLOCK ?=
ARGS     ?=
# what sweep runs: every backend at the fixed shapes, the steps through the 2,000 questions
E2E_BACKENDS ?= hf,graphs,unfused,fused,mega

# PCI order makes CUDA's device numbers match nvidia-smi's, as in scripts/run_gpu.sh
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= $(GPU)

PY    := uv run python -m
PY_C  := uv run python -c
comma := ,
# stops at the first failed shape, so a partial capture is never exported
each_backend_seq = for b in $(subst $(comma), ,$(BACKENDS)); do for n in $(subst $(comma), ,$(SEQ)); do $(1) || exit 1; done; done

.PHONY: help env roofline check bench test eval trial profile plots report flame ncu nsys \
        kernel-roofline compare forward e2e all lock unlock julia-cuda cli sweep \
        demo-serve demo-triage demo-check demo-bench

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
julia-cuda:  ## julia-cuda's library + CLI for this GPU from its CI -> kernels/julia-cuda/dist/ (scripts/julia_cuda.py)
	GITHUB_TOKEN=$${GITHUB_TOKEN:-$$(gh auth token 2>/dev/null)} scripts/julia_cuda.py fetch
test:  ## pytest
	uv run pytest -q
forward:  ## protocol without the eval: scripts/run_gpu.sh --no-eval $(ARGS)
	scripts/run_gpu.sh --gpu $(GPU) --no-eval $(ARGS)

# -------------------------------
# E2E (end-to-end) pass commands
# -------------------------------

eval:  ## typed-decisions accuracy + case latency for MODELS on BACKEND (comma list) -> eval/
	$(PY) megalaya.e2e.eval_typed $(MODELS) --backend $(BACKEND)
trial:  ## end-to-end request latency for MODELS
	$(PY) megalaya.e2e.trial_run $(MODELS)
profile:  ## torch.profiler of MODELS on each BACKEND (comma list), CASES cases -> profiles/*.folded
	for b in $(subst $(comma), ,$(BACKEND)); do $(PY) megalaya.e2e.profile_run $(MODELS) $$b $(CASES) || exit 1; done
plots:  ## confusion, latency CDF, reliability, flame graph SVGs -> plots/
	$(PY) megalaya.e2e.plots
report:  ## results page -> index.html
	$(PY) megalaya.e2e.report
flame: profile plots  ## profile, then render the flame graphs
e2e: eval plots report  ## the end-to-end protocol
cli:  ## julia-cuda's own measurements through its CLI (accuracy, latency, --check, --time) -> julia-cuda/
	$(PY) megalaya.e2e.julia_cuda_cli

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
# Lock first (make lock), unlock after; stops at the first step that fails, so check gates the timing
sweep:  ## everything on one GPU: forward, the 2,000 questions (Julia + Laya), profiles (nsys every N x B), then plots
	$(MAKE) env roofline
	$(MAKE) check bench BACKENDS=$(BACKENDS) BATCH=1,5
	$(MAKE) eval MODELS=julia BACKEND=$(E2E_BACKENDS)
	$(MAKE) eval MODELS=laya BACKEND=hf
	run=$$($(PY_C) 'from megalaya.core.runs import run_dir; print(run_dir())') && \
	  $(MAKE) -s trial MODELS="julia laya" > "$$run/trial.txt" && cat "$$run/trial.txt"
	$(MAKE) cli
	$(MAKE) profile MODELS=julia BACKEND=$(E2E_BACKENDS)
	$(MAKE) profile MODELS=laya BACKEND=hf,graphs
	$(MAKE) nsys BATCH=1
	$(MAKE) nsys BATCH=5
	$(MAKE) kernel-roofline BACKENDS=$(BACKENDS)
	$(MAKE) compare plots report

# -------------------------------
# Clock locking
# -------------------------------

lock:  ## lock GPU clocks (sudo) to SM_CLOCK / MEM_CLOCK MHz, default both max (gpu-lockclk: memory only if MEM_CLOCK)
	scripts/lock_clocks.sh $(GPU) "$(SM_CLOCK)" "$(MEM_CLOCK)"
unlock:  ## reset GPU clocks
	scripts/lock_clocks.sh reset $(GPU)

# -------------------------------
# GLiDE-0.4B demo (megalaya/demo): GLiDE's HTTP server on julia-cuda, and a ticket-triage client
# -------------------------------

PORT     ?= 8000
DEMO_BACKEND ?= engine
DEMO_PATH    ?= per-step
DEMO_OUT     ?= runs/glide/demo

demo-serve:  ## GLiDE's System One server on julia-cuda (DEMO_BACKEND=torch: GLiDE's own runtime) at http://127.0.0.1:$(PORT)
	uv run --group demo python -m megalaya.demo.serve --backend $(DEMO_BACKEND) --path $(DEMO_PATH) --port $(PORT)
demo-triage:  ## triage every demo ticket on the server at PORT; ARGS e.g. "--concurrency 8" or "--compare http://127.0.0.1:8001"
	uv run python -m megalaya.demo.triage --url http://127.0.0.1:$(PORT) $(ARGS) | cat
demo-check:  ## the demo's engine against fp32 on the triage questions and prompts up to 7999 tokens -> DEMO_OUT/check.json
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python -m megalaya.demo.check --out $(DEMO_OUT)/check.json | cat
demo-bench:  ## the triage workload in-process: every engine path, batched or not, and GLiDE's runtime -> DEMO_OUT/bench.json
	uv run python -m megalaya.demo.bench --torch --out $(DEMO_OUT)/bench.json | cat
