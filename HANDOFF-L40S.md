# Handoff: run the GLiDE-0.4B suite on this server's L40S

This is for the Claude Code session on `pkgpu2`. It covers one job: run megaLaya's GLiDE measurement suite on an L40S
and package the results to send back. The repository is already unpacked at **/scratch/kushagra/megaLaya**. Work only
inside that directory.

## What this is

megaLaya benchmarks a small encoder through a ladder of backends: PyTorch eager → CUDA graphs → torch.compile →
compile+graphs → our own engine (julia-cuda: per-step kernels, a persistent layer kernel, a megakernel). This
checkout is the `glide` branch: the engine ported to GLiDE-0.4B (ModernBERT, D = 1024, 28 layers). On a 16-SM RTX
A500 laptop GPU the engine's per-step path beats compile+graphs by 1.07–1.25×. The megakernel doesn't beat per-step
there, because that GPU is compute-bound. The L40S (142 SMs) is the test of whether the megakernel pays off on a big
GPU. HANDOFF-glide.md has the full background. You don't need to read it to do this job.

## Rules

- This is a **shared server**. Use one GPU that nobody else is using. Never kill processes you didn't start, and
  kill your own only by exact PID.
- **No sudo.** Don't lock clocks. Unlocked runs are fine and are recorded as unlocked.
- **Don't modify the code or rebuild the engine.** The engine is prebuilt for this GPU:
  `kernels/julia-cuda/dist/libglide_cuda-sm_89.so` and `glide-cuda-sm_89`. If a check fails, stop and report. Don't
  try to fix kernels or tune anything.
- **No git commits or pushes.** This directory came from a `git archive` and has no git history.
- Keep downloads and caches on /scratch if home is small (see the environment step).

## Steps

### 1. Look at the machine

```sh
cd /scratch/kushagra/megaLaya
nvidia-smi                                    # driver version, "CUDA Version", and which GPUs are idle
ls kernels/julia-cuda/dist/                   # must contain libglide_cuda-sm_89.so and glide-cuda-sm_89
grep -n NO_SYNC scripts/run_glide.sh          # must match (the updated script was copied over the archive's)
env | grep -i _proxy                          # does this server need a proxy for the internet?
```

Pick one idle L40S and call its index `G`.

### 2. A Python environment with a working CUDA PyTorch

The project pins Python ≥ 3.14 and PyTorch from the CUDA 13.2 wheel index (`pyproject.toml`). **CUDA 13.2 wheels need
driver 580 or newer.**

- **If `nvidia-smi` shows CUDA Version 13.2 or higher:** run `uv sync` and go to step 3 (without `NO_SYNC`).
- **If it's lower:** the CUDA 12.6 build is needed. A user already tried
  `uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126`
  and it timed out downloading `nvidia-cublas-cu12` from `pypi.nvidia.com`. The `.venv` may be in a mixed state.
  Try these in order and stop at the first that works:
  1. **Reuse what's already on this machine.** A Julia-1 run of this project on this server (2026-11-17) used
     `torch 2.14.1+cu126`, so uv's cache (`~/.cache/uv`, or `$UV_CACHE_DIR`) may already hold those wheels. Pin the
     same versions so uv can use the cache:
     `uv pip install --reinstall "torch==2.14.1+cu126" torchvision --index-url https://download.pytorch.org/whl/cu126`.
     Also look for an existing environment with that torch, for example
     `ls -d /scratch/*/megaLaya*/.venv ~/*/megaLaya*/.venv 2>/dev/null`. If one exists, install the same torch
     version as it has.
  2. **Longer timeouts and retries:** `UV_HTTP_TIMEOUT=900 UV_CONCURRENT_DOWNLOADS=2 uv pip install ...` (the same
     command as above). If there's a proxy variable, make sure it's exported in this shell.
  3. **pip instead of uv:** `.venv/bin/python -m ensurepip && .venv/bin/python -m pip install --timeout 600 --retries 10 "torch==2.14.1+cu126" torchvision --index-url https://download.pytorch.org/whl/cu126`.
  4. If none of these work, stop and report the errors. Don't install CUDA from other sources.

Check that the environment works (it should print an L40S and `True`):

```sh
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name($G))"
.venv/bin/python -c "from megalaya.demo.engine import library; print(library())"   # .../libglide_cuda-sm_89.so
```

Hugging Face downloads (the model `fastino/GLiDE-0.4B`, about 0.8 GB, and the eval dataset) happen on the first run.
If home is small, `export HF_HOME=/scratch/kushagra/hf` first, and use the same value in step 3.

### 3. Run the suite (about 1–1.5 h)

Run it in tmux so it survives disconnects:

```sh
tmux new -s glide
cd /scratch/kushagra/megaLaya
NO_SYNC=1 scripts/run_glide.sh --gpu $G 2>&1 | tee glide-l40s.log
```

- Leave out `NO_SYNC=1` if you used plain `uv sync` in step 2. Otherwise it's needed: without it the script runs
  `uv sync`, which reinstalls the CUDA 13.2 torch.
- If `nsys` or `ncu` is missing, those steps are skipped automatically. If ncu fails with a performance-counter
  permission error (needs admin), that's expected: it's counted as a failed step and the run continues. Or rerun
  with `--no-profile`.
- What the script does: an environment check, then correctness (every engine path against an fp32 reference).
  **If the correctness step prints FAILED, stop and report**: the timings aren't meaningful. After that: forward
  latency (10 backends × N 128/512/1024 × B 1/5, one process per shape), the engine CLI, the 2,000-question eval,
  nsys/ncu, and plots and report.
- It ends with `== done with K failed steps: results in .../runs/glide/L40S` (the directory name comes from the
  GPU name).

For a sense of scale, GPU ms per forward pass at batch 1 on the A500 laptop GPU (600 MHz):

| N | compile+graphs | per-step | layer kernel | megakernel |
|---|---|---|---|---|
| 128 | 15.4 | 14.4 | 17.1 | 17.0 |
| 1024 | 138.1 | 110.6 | 114.7 | 115.1 |

The L40S should be roughly 5–10× faster. If a path's correctness fails, or an engine path is far slower than
compile+graphs, report it. Don't fix it.

### 4. Package the results

```sh
cd /scratch/kushagra/megaLaya
grep -n "FAILED\|^== " glide-l40s.log          # summary of the steps
tar czf /scratch/kushagra/glide-L40S.tar.gz runs/glide/L40S glide-l40s.log
```

Then report back:
- the path of the tarball;
- the failed steps, with their error lines;
- the torch and driver versions;
- which GPU index you used;
- the latency table that the last step (`megalaya.forward.compare`) printed at the end of the log.

## Part 2: diagnostics on an idle GPU (do this after, or instead of, part 1)

The first run shared its GPU with other processes. Its numbers can't rank the backends: at 1024 tokens compile+graphs
came out slower than compile alone. The next step is tuning the engine for this GPU, and that needs clean
measurements plus a per-GEMM breakdown. `scripts/diag_glide.sh` collects all of it in about 30–40 minutes:

1. Latency of compile+graphs and the three engine paths at N 128/256/512/1024.
2. `glide-cuda --sweep`: every GEMM tile × split-K at each length, next to the one the engine picks, and the layer
   kernel's plans with a per-phase profile.
3. End-to-end request latency per path.
4. nsys timelines, which show gaps between kernel launches.
5. Per-kernel GPU time.

Steps:

```sh
cd /scratch/kushagra/megaLaya
nvidia-smi                                  # find a GPU with no processes and 0% utilization
scripts/diag_glide.sh --gpu G               # refuses to start if GPU G isn't idle
tar czf /scratch/kushagra/glide-L40S-diag.tar.gz runs/glide/L40S/diag-*
```

- The script never runs `uv`, so the environment from part 1 stays as it is.
- If no GPU is idle, wait or ask the user. Don't run it on a busy GPU: those numbers are useless for tuning.
- It prints a warning if the GPU becomes busy partway through. Report any warnings.

Report back:
- the tarball path;
- the latency lines from step 1 of the log;
- any FAILED or WARNING lines.

Also send `/scratch/kushagra/glide-L40S.tar.gz` from part 1 if it exists: its flame data helps even though the
GPU was contended.

## Part 3: test the engine's autotuning (2026-12-03)

The engine now measures its own GEMM configurations (tile × split-K per GEMM and row count) and the layer
kernel's and megakernel's plans on the GPU it runs on. Before, it used cost models fitted on a 16-SM laptop GPU.
The tables are cached per GPU and build, so measuring happens once. On the RTX A500 alone this made the per-step
path up to 10% faster. The L40S, with 142 SMs, is where the old models should be furthest off.

The user copies over the new build and four files (from the laptop's repo root):

```sh
scp kernels/julia-cuda/dist/glide-cuda-sm_89 kernels/julia-cuda/dist/libglide_cuda-sm_89.so \
    manas@pkgpu2:/scratch/kushagra/megaLaya/kernels/julia-cuda/dist/
scp megalaya/core/julia_cuda.py manas@pkgpu2:/scratch/kushagra/megaLaya/megalaya/core/
scp megalaya/demo/engine.py manas@pkgpu2:/scratch/kushagra/megaLaya/megalaya/demo/
scp scripts/ab_tune.sh HANDOFF-L40S.md manas@pkgpu2:/scratch/kushagra/megaLaya/scripts/
```

(`HANDOFF-L40S.md` lands in `scripts/` that way. Move it to the repo root.)

Then, on an idle GPU G:

```sh
cd /scratch/kushagra/megaLaya
strings kernels/julia-cuda/dist/libglide_cuda-sm_89.so | grep -c julia_cuda_tune   # must print 1
scripts/ab_tune.sh --gpu G          # about 30-45 min; refuses to start on a busy GPU
tar czf /scratch/kushagra/glide-L40S-tune.tar.gz runs/glide/L40S/tune-*
```

What it does:
1. Measures the tables, printing how much less time the tuned GEMMs take than the built-in rule.
2. Times end-to-end requests per path, rules vs tuned.
3. Runs the forward bench for each engine path with `JULIA_CUDA_TUNE=0` (rules) and `=1` (tuned), plus
   compile+graphs as the PyTorch reference.

Don't change code. If a step fails or a warning about a busy GPU appears, report it.

Report back:
- the tarball path;
- the "GEMM table: measured ..." line;
- the step 2 lines;
- the step 3 latency lines.

If there's time afterwards, rerun the full suite with tuning on. The Python harness now tunes automatically (it reads the
cache), so `NO_SYNC=1 scripts/run_glide.sh --gpu G` (or without `NO_SYNC` if plain `uv sync` worked) gives the
standard results with the tuned engine.
