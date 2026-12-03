# Handoff: GLiDE-0.4B on the julia-cuda engine (branch `glide`)

This is for whoever picks the work up next, human or Claude session. It says what exists, how
to build and check it, what has been measured, and what is still open. The state is as of
2026-11-21.

## The goal

megaLaya benchmarks a small encoder (Julia-1) through a ladder of backends: HF → CUDA graphs →
our own engine (`kernels/julia-cuda`: per-step kernels → a persistent layer kernel → a
megakernel). The `glide` branch ports that engine to a stronger model, **GLiDE-0.4B**
(`fastino/GLiDE-0.4B`: an Ettin-400M backbone, D = 1024, 28 layers, 16 heads, intermediate
2624). The aim is for the engine to beat PyTorch's best baseline (`compile-graphs`: torch.compile
plus CUDA graphs) on this model. On the RTX A500 laptop it now does: per-step at every length
measured (128–1024 tokens), the layer kernel and megakernel from 256 tokens up. At 128 tokens
they are 4% behind (table below).

## Repository layout on this branch

- `kernels/julia-cuda/` is a submodule: github.com/arnu515/julia-cuda, branch `glide`.
  megaLaya's `glide` branch pins it at the commit with all this work. The repo is private, so
  your GitHub account needs access to it. Commit kernel changes there, on its `glide` branch,
  and push that first. Then commit the new submodule pointer in megaLaya. The kernels are Rust
  compiled to PTX with cuda-oxide, under `kernels/julia-cuda/kernels/src/`. The host side is
  `kernels/julia-cuda/src/`.
  - `kernels/src/gemm.rs`: the tensor-core GEMM main loop, tiles and rasterization.
  - `kernels/src/main.rs`: every kernel, including the GEMM epilogues (`gemm_tile`), the layer
    kernel (`layer`), the megakernels (`model*`) and the persistent GEMM dispatcher
    (`ptask`, `ptile`, `ptile_of`).
  - `src/gemm.rs`: the per-step tile choice. GLiDE uses `choose_glide`; Julia keeps its fitted
    rules.
  - `src/forward.rs`: `GpuEncoder`, `LayerPlan` (with `bm`, `bn`, `splits` and `kv`),
    `TILES`, and `gemm_plan_glide` (GLiDE's plan for the layer kernel and megakernel).
  - `src/glide_cli.rs`: the `glide-cuda` binary (serve, `--sweep`, `--plan-sweep`,
    `--gemm-check`). `src/julia_cli.rs` is Julia-1's.
- `kernels/julia-rs/` is still a submodule: the Rust reference for Julia-1.
- Python harness (uv):
  - `megalaya/core/glide.py`: the pinned checkpoint and its runtime.
  - `megalaya/checks/glide_reference.py`, `glide_check.py`: the PyTorch reference and the
    engine checks.
  - `megalaya/core/backends/glide.py`: the bench backends.
  - `MEGALAYA_MODEL=glide` switches the harness to GLiDE.
- Results: `runs/glide/<gpu>/`. The newest work is in these, each with a README:
  - `runs/glide/RTX-A500-Laptop-GPU/gemm-cutlass-2026-11-20/`: the GEMM rework.
  - `runs/glide/RTX-A500-Laptop-GPU/layer-tiles-2026-11-21/`: 128-column tiles in the
    persistent kernels, grouped task order, and the 30 W numbers.

## Building

You need an NVIDIA GPU (sm_75 or newer), nix with flakes, and uv.

```sh
git clone git@github.com:kushagra1310/megaLaya.git && cd megaLaya && git checkout glide
git submodule update --init          # kernels/julia-cuda (needs access) and kernels/julia-rs
git -C kernels/julia-cuda switch glide  # the submodule checks out detached; switch before committing
cd kernels/julia-cuda
nix develop -c make dist MODEL=glide ARCH=80   # ARCH: 75 (Turing), 80 (Ampere), 89 (Ada), 120 (Blackwell)
# -> dist/glide-cuda-sm_80, dist/libglide_cuda-sm_80.so; Julia-1: drop MODEL=glide
cd ../.. && uv sync
```

- `make -B ptx MODEL=glide TIERS=80 ARCH=80 VERBOSE=1` prints ptxas's report: registers, spills
  and shared memory. Check it after any kernel change.
- To build one tier without rebuilding every tier's PTX, run `make ptx MODEL=glide TIERS=80
  ARCH=80`, then `cargo build --release --features sm_80,glide`.
  `runs/glide/RTX-A500-Laptop-GPU/layer-tiles-2026-11-21/scripts/dist.sh` does this, with an
  `OUT=dir` override.
- On the A500 the binary is sm_80 PTX, JIT-compiled to sm_86.
- If `cache.nixos.org` is slow, fetch with parallel range requests into a `file://` cache, then
  `nix copy --from file://...`.

The checkpoint downloads itself through huggingface_hub; the revision is pinned in
`megalaya/core/glide.py`. The binary takes the snapshot directory:
`~/.cache/huggingface/hub/models--fastino--GLiDE-0.4B/snapshots/<rev>/`.

## Checks: run all of these after any engine change

```sh
CK=~/.cache/huggingface/hub/models--fastino--GLiDE-0.4B/snapshots/<rev>/
B=kernels/julia-cuda/dist/glide-cuda-sm_80
$B $CK --max-length 1024 --gemm-check 1,77,300,512,1000
GLIDE_CUDA_LIB=$PWD/kernels/julia-cuda/dist/libglide_cuda-sm_80.so \
  uv run python -m megalaya.checks.glide_check --engine 2>&1 | cat
```

1. **`--gemm-check`.** Every unsplit GEMM configuration must match the 64×64 tile bit for bit,
   and split-K must match within f16 rounding. Then, after two layers, every layer-kernel and
   megakernel plan (`LayerPlan::others`, which includes 128×64 and 128×128) must be within
   1e-2 of per-step. Per-step's own run-to-run noise is about 5e-4. The run ends with "every
   GEMM configuration matches".
2. **`glide_check --engine`.** All six engine paths (per-step, layer, mega, and each batched)
   must give the same answers as fp32 on all 60 questions, with logits within 0.05. It
   rewrites `runs/glide/<gpu>/glide_check.json`.
3. **If you touch shared code** (anything not behind `cfg(feature = "glide")`), also build and
   check Julia-1:
   - `make dist ARCH=80`, then `dist/julia-cuda-sm_80 <Julia-1 snapshot> --check`;
   - `cargo test --release --features sm_80 --lib`.

   Julia's persistent kernels are deliberately unchanged in behaviour: 2 stages, a static
   24 KiB buffer, row-major tasks.

**`uv run` with stdout redirected to a file exited with code 120 on the laptop** (Python could
not flush stdout). Pipe through `| cat > file` instead.

## Measuring

<<<<<<< HEAD
=======
- **The full suite on one GPU** (the same steps as Julia-1's: check, bench, CLI, eval, nsys,
  ncu, plots, report, compare): `scripts/run_glide.sh --lock [--sm MHZ]`, results in
  `runs/glide/<gpu>/`. About 2-3 hours on a laptop GPU.
>>>>>>> 91e4713ab7315ac5b0f2a0f738665f51dd7511fb
- **Lock clocks for any comparison.** From the repo root, `make lock SM_CLOCK=600` (needs
  sudo), and `make unlock` afterwards. 600 MHz is used on the A500 because it can't hold its
  boost clock under GEMM load.
- **The A500's power cap is set by the laptop's ACPI platform profile.** `nvidia-smi -pl` is
  not supported on this GPU.
  - `balanced` caps the GPU at 20 W. Every path then throttles below 600 MHz, and the
    persistent kernels throttle more, since they draw more power per unit of work. Absolute
    times also drift with temperature.
  - `echo performance | sudo tee /sys/firmware/acpi/platform_profile` gives 30 W. Every path
    then holds 600 MHz, and runs repeat to within 0.01 ms.
  - Check with `nvidia-smi -q -d POWER` before timing anything.
- **Always A/B in the same session,** old binary against new, on the same inputs. Keep the old
  build in a separate directory.
- **Plan decisions:** encoder-alone plan sweeps (`--plan-sweep`) can mislead. Confirm with
  end-to-end request timing:
  `glide-cuda $CK --max-length 1024 [--layer-fused|--mega] < requests.jsonl`. GPU latency goes
  to stderr. Request files are in `layer-tiles-2026-11-21/scripts/`.
- End-to-end bench:
  `MEGALAYA_MODEL=glide GLIDE_CUDA_LIB=... uv run python -m megalaya.forward.bench --backends unfused,fused,mega --seq 128,256,384,512,1024 --iters 100 --warmup 20 --inputs 16 --out DIR`.
  For the PyTorch baseline, use `--backends compile-graphs`.
- GEMM micro-sweeps:
  - `glide-cuda $CK --max-length 1024 --sweep 128,512` times every tile × split-K per GEMM;
  - `layer-tiles-2026-11-21/scripts/` and `gemm-cutlass-2026-11-20/scripts/` have the helpers
    (`cublas_bench.py` for torch/cuBLAS timings, `gsweep.sh`, `fit.py`).

## Where things stand (RTX A500 Laptop, 16 SMs, 600 MHz, 30 W)

GPU ms per forward pass, batch 1:

| N | compile+graphs | per-step | layer kernel | megakernel |
|---|---|---|---|---|
| 128 | 16.0 | 14.5 | 16.7 | 16.7 |
| 256 | 34.7 | 27.9 | 31.7 | 32.6 |
| 384 | 53.9 | 38.6 | 43.8 | 43.8 |
| 512 | 64.3 | 51.6 | 56.8 | 57.1 |
| 1024 | 138.0 | 110.6 | 114.7 | 115.2 |

The layer kernel and megakernel rows above predate the last plan-rule change, which helped
inputs of 256 tokens or less by about 5%.

Typed-decisions questions, GPU ms per question: per-step 28.7, layer 30.0, mega 30.2;
batched 26.1 / 27.0 / 27.4.

At m ≥ 256 our GEMMs match cuBLAS. At m = 128 they are about 19% slower.

<<<<<<< HEAD
=======
## The demo: GLiDE's own HTTP API on the engine (2026-12-01)

`megalaya/demo/` serves GLiDE-0.4B through GLiDE's own System One server (`POST /v1/systemone`)
with the network replaced by the engine. The application is support-ticket triage (32 synthetic
tickets, seven typed questions each). Start it with `make demo-serve`; the triage client is
`make demo-triage`. `make demo-check` and `make demo-bench` check and time it. How to run it and
the results: `megalaya/demo/README.md` and `runs/glide/RTX-A500-Laptop-GPU/demo-2026-12-01/`.

- **Batching.** A micro-batch's questions are sorted longest first and run with `batch_concat`
  (8192 rows), the full 7999-token context. GPU time per ticket is 87 ms, against 146 ms one
  question at a time.
- **Speed.** About 1.9× GLiDE's runtime (bf16 PyTorch), both over HTTP and in-process. 223 of
  224 answers agree.
- **GLiDE's runtime rounds RoPE's frequencies to bf16.** Its loader casts the buffers along with
  the weights, so on long prompts its logits drift from an exact forward: 0.14 at 5000 tokens.
  The engine is exact, within 0.014 of fp32 at every length up to 7999. Compare long prompts
  against fp32 with exact frequencies (`demo/check.py: exact_rope_frequencies`), not against
  GLiDE's runtime.
- **Server dependencies.** fastapi and uvicorn are in an optional uv group, `demo`
  (`uv run --group demo ...`).

>>>>>>> 91e4713ab7315ac5b0f2a0f738665f51dd7511fb
## Open items, most promising first

1. **qkv's 128×128 tile spills in the persistent kernels.** There `gemm_tile` is a real call,
   not inlined. The RoPE epilogues spill 92 bytes (RoPE) and 284 bytes (LayerNorm + RoPE), so
   `gemm_plan_glide` keeps qkv on 128×64, which costs about 4 ms per encoder pass at 1024
   tokens. The standalone `gemm_128x128_*` kernels don't spill. Options:
   - inline that one call;
   - restructure the epilogue so less is live at once.
2. **8-warp tiles in the persistent kernels.** Per-step's fastest tiles at large m are
   128×128w8 and 256×128w8, with 256 threads per block. The persistent kernels run 128 threads.
   This would mean 256-thread persistent blocks, with attention and the other phases adapted.
3. **The m = 128 gap to cuBLAS,** about 19% (gemm-cutlass README).
4. **Split-K costs a flat ~25 µs** at small m, unexplained. Only m ≤ 128 is affected.
5. **The megakernel's head** (`gemm_phase`) still uses only the 32- and 64-row tiles.
6. The plan rule's efficiencies were fitted on one GPU (the A500). Re-fit on other GPUs with
   `--plan-sweep` and request A/Bs.

## Working rules for this repo

- **Commits** use the repo owner's own git identity. Nothing may name Claude: no Co-Authored-By
  trailer and no Claude author or committer. Commit or push only when asked.
- **sudo is the owner's to run:** clock locks, the platform profile, and anything system-wide.
  Ask them to run it.
- **Don't overwrite the Julia-1 binaries** in `kernels/julia-cuda/dist/` (julia-cuda-sm_80 and
  libjulia_cuda-sm_80.so) without asking. Build test copies elsewhere, for example with
  `OUT=dir`.
- **Kill processes only by exact PID or PGID.**
- **Untrusted downloads** go in their own directory. Run Python that reads them with `-I`.
- Keep durable results under `runs/glide/<gpu>/<topic-date>/` with a README, and profiler
  output out of git (`runs/**/profiles/` is ignored).
