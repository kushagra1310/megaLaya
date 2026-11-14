# MegaLaya plan

**The target model :
[SupersonicLabs/Julia-1](https://huggingface.co/SupersonicLabs/Julia-1).** Everything else in the proposal still holds: the four-step ladder,
the hardware matrix, the milestones and the success criteria. The sections below record what
the new model changes.

Julia-1 is in the same class as Jev and Laya: a non-autoregressive typed-decision model
(`choice`, ordered `score`, Boolean `noul`). It has open weights (Apache-2.0), runs locally
and reports 73.15% on the typed-decisions test split (Jev reference: 72.70%). We pin
revision `a85b1273` (weights sha256 `df853bf7…`) in `megalaya/core/julia.py`.

## 1. The model, as the kernels see it

| | Julia-1 |
| --- | --- |
| Backbone | mmBERT-small (ModernBERT), 22 encoder layers |
| Width | d = 384, 6 heads × 64, GeGLU MLP ff = 1152 (Wi is 384 → 2304) |
| Attention | layer i global if i % 3 == 0 (8 layers), else sliding window \|i−j\| ≤ 64 (14 layers) |
| Position | RoPE, θ = 160000, all layers |
| Norms | LayerNorm without bias, eps 1e-5; layer 0 has no attn_norm |
| Biases | none in the encoder |
| Activation | exact (erf) GELU in the GeGLU |
| Decision head | `final_norm` + `type_emb[qtype]` → 2 pre-norm `nn.TransformerEncoderLayer` (biases, ReLU, ff = 1536) → gather K option-marker rows → LN → Linear → GELU → Linear → K logits |
| Parameters | 144.3M total; **98.3M are the 256000 × 384 token embedding**, gathered N rows per call |
| Weights streamed per forward | 42.2M encoder + 3.5M head = **45.7M ≈ 91.4 MB in BF16** |
| Runtime numerics (CUDA) | BF16 autocast: GEMMs and SDPA in BF16; LayerNorm, RoPE and the residual stream in FP32 |
| Input | `[CLS] type question: … [SEP] [MASK] opt1 [MASK] opt2 … [SEP] state … [SEP]`, 2–20 options |

The op-by-op contract lives in [`megalaya/checks/reference.py`](../megalaya/checks/reference.py). Every
kernel step must match it (and step 1) within BF16 tolerance; `megalaya.checks.check` enforces this.

## 2. What changes from the proposal

1. **Size.** Wherever the proposal says "421M parameter", read 144.3M, and only 45.7M of
   those are dense weights the kernel streams. The embedding is a gather.
2. **Roofline. Julia-1 is compute-bound at the proposal's sequence lengths.** One forward
   at [1, N] does about 2·N FLOPs per weight, so arithmetic intensity is about N FLOP per BF16
   weight byte. That is ~128 at N = 128 and ~512–1024 beyond, above the ridge of every GPU
   in Table 2 (RTX 4090: ~165 TFLOP/s ÷ ~1 TB/s ≈ 165). Work per forward:

   | N | useful GFLOP (sliding layers skip masked keys) | dense-mask GFLOP |
   | ---: | ---: | ---: |
   | 128 | 12.3 | 12.3 |
   | 512 | 52.3 | 56.5 |
   | 1024 | 112.6 | 132.3 |

   So Table 3's "% peak DRAM BW ~99%" target does not fit this model. **We report % of
   measured tensor-core peak, plus launch gaps (nsys).** DRAM bandwidth is the secondary
   metric. Cross-layer weight prefetch is still the core idea, but its job changes: keep the
   tensor cores fed across layer boundaries instead of saturating DRAM. It matters most at
   N = 128 (near the ridge) and on small-L2 parts. The 91 MB of weights also exceeds the
   4090's 72 MB L2, so they do not stay cache-resident between calls.
   `python -m megalaya.forward.roofline` prints the floors for whatever GPU it runs on.
3. **Sliding-window layers.** 14 of the 22 layers attend ±64 tokens. A kernel that skips
   masked tiles saves 7–15% of FLOPs at N ≥ 512. At N = 128 the window covers the whole
   sequence. This is the "alternating attention" in the proposal.
4. **Decision head.** The proposal's "in-register typed decision head" is concrete here. The
   last head layer only needs queries at the K ≤ 20 marker rows (Julia's own
   `_selected_head` does this on CPU). The scorer reduces 384 → 384 → 1 per marker, so the
   megakernel writes B × K floats and nothing else.
5. **Tiles.** d = 6 × 64, head_dim = 64, ff = 18 × 64, N ∈ {128, 512, 1024}. Every dimension
   is a whole number of 64-wide ThunderKittens tiles.
6. **Hardware features (correction to Table 2).** `cp.async` and `mbarrier` arrive/wait both
   exist from sm_80 (Ampere and Ada). TMA with `mbarrier` transaction counts arrives with
   sm_90 (Hopper) and is also on consumer Blackwell (sm_120). Ada has no TMA. Turing (sm_75)
   has neither feature and no BF16 tensor cores, so run Turing with `--dtype fp16`.
   `python -m megalaya.forward.env` prints this per machine.
7. **Predicted numbers.** Table 3 was derived from Laya and is void. We will re-measure step
   1 on each GPU (`megalaya.forward.bench`) and redo the predictions from measured step 1 plus the
   roofline floor. Local dev box (RTX A500 Laptop, sm_86): step 1 takes 9.0 / 20.1 / 43.7 ms
   at N = 128 / 512 / 1024 against floors of 1.1 / 4.6 / 10.0 ms. CUDA graphs save 1.5–3.5 ms.

## 3. Steps (proposal Table 1)

| # | Step | Code | Isolates |
| --- | --- | --- | --- |
| 1 | Julia runtime: HF ModernBERT + head, BF16 autocast, eager | `megalaya/core/backends/hf.py` | baseline |
| 2 | Step 1's kernels, CUDA-graph captured per shape | `megalaya/core/backends/graphs.py` | CPU launch overhead |
| 3 | Layer-fused TK kernels, one persistent launch per layer | `megalaya/core/backends/fused.py`, `kernels/layer_fused/` | inter-op DRAM round-trips |
| 4 | Full megakernel, one launch, cross-layer weight prefetch, in-register head | `megalaya/core/backends/mega.py`, `kernels/megakernel/` | inter-layer barriers, weight-load stalls |

All four share one interface, `backend(batch) -> [B, K] logits`. The same scripts time
(`megalaya.forward.bench`) and validate (`megalaya.checks.check`) every step. The benchmark unit is one
forward of shape [B, N]: B = 1 is a single question, B = 5 is one typed-decisions case.

### Baselines in the primary eval

Step 1 is Julia's runtime as shipped, and it carries a cost that has nothing to do with kernel
design: its weights are FP32, so BF16 autocast re-casts every weight matrix on every call.
On the RTX A500 at N = 128 that is ~460 of ~800 kernels per forward and ~47% of GPU time.
A speedup measured only against step 1 would partly be this one-line fix. So the table also
carries the baselines a reviewer will ask for (`megalaya/core/backends/baselines.py`):

| Baseline | What it is | Numerics |
| --- | --- | --- |
| `hf-bf16` | step 1 with the linear weights stored in BF16 once | identical to step 1 |
| `graphs-bf16` | step 2 over the same weights | identical to step 1 |
| `compile` | `torch.compile`, inductor max-autotune, no CUDA graphs | own rounding (fused elementwise in FP32) |
| `compile-graphs` | `torch.compile(mode="max-autotune")`: autotuned kernels + CUDA graphs | same as `compile` |

Headline numbers for steps 3–4 are reported against the best baseline, not only step 1.
Not included yet: TensorRT / ONNX Runtime (vendor inference engines; need an export of the
custom head) and vLLM (the proposal lists it, but it serves autoregressive LLMs and would need
Julia's head registered as a custom model). Add one if a reviewer needs it.

## 4. Milestones

Commands assume the repo root. Tick items as they land.

**Week 1: Baselines and setup**
- [x] Pin model and data (`megalaya/core/julia.py`, `megalaya/core/inputs.py`, sha256-checked)
- [x] `megalaya.forward.env`: GPU features, toolchain, clocks per machine
- [x] Step 1 backend; typed-decisions accuracy and latency harness (`megalaya/e2e/eval_typed.py`)
- [x] Local dev box (RTX A500 Laptop) measured: see README
- [x] Per-GPU result layout (`runs/<gpu>/`) and one-command protocol (`scripts/run_gpu.sh`)
- [ ] `scripts/run_gpu.sh` on every cluster GPU; commit `runs/<gpu>/`
- [x] CUDA ≥ 12.8 toolkit: nvcc 13.2 from pip in the venv (`kernels` group), verified on the local box
- [ ] ThunderKittens submodule builds with nvcc 13.2; toolkit check on each cluster

**Week 2: Measurement infrastructure**
- [x] `megalaya.forward.bench`: CUDA-event and wall timing, bootstrap CIs, NVML energy, JSON output
- [x] `megalaya.checks.check`: logits/probabilities/top-1 against step 1
- [x] `megalaya.forward.roofline`: FLOPs, bytes and floors from config plus measured peaks
- [x] Step 2 (CUDA graphs)
- [ ] `scripts/lock_clocks.sh` on cluster GPUs (needs admin); nsys/ncu via `scripts/profile.sh`
- [x] Step ladder across GPUs: `megalaya.forward.compare` -> `runs/summary.md`, `runs/roofline.png`

**Week 3: Tile microkernels** (`kernels/layer_fused/`)
- [ ] LN + QKV GEMM + RoPE epilogue
- [ ] Attention with a full / sliding-window (±64) tile skip
- [ ] LN + GeGLU MLP (Wi GEMM → gelu·gate → Wo GEMM, intermediate kept on chip)
- [ ] Unit-test each against the matching slice of `megalaya/checks/reference.py`

**Week 4: Single-layer persistent fusion**
- [ ] One encoder layer per persistent launch; step 3 backend runs 22 of them plus the head
- [ ] ncu: DRAM bytes per layer against step 1 (activation traffic kept in SMEM)

**Week 5: Double buffering**
- [ ] cp.async + mbarrier weight pipeline (sm_80+); TMA variant for sm_90 / sm_120

**Week 6: End-to-end megakernel**
- [x] All 22 layers plus head in one launch; embedding gather at entry; marker-only last head layer: built in julia-cuda (`model`, `model_head`), wired as backends `mega` (PATH 2) and `mega-head` (PATH 3); `MEGALAYA_MEGA_PRELOAD=1` enables L2 preload via `julia_cuda_configure`. Measured on the RTX PRO 5000 Blackwell and the RTX 2080 Ti (`runs/RTX-PRO-5000-Blackwell/`, `runs/GeForce-RTX-2080-Ti/`, 2026-11-14)
- [x] `megalaya.checks.check --backends mega,mega-head` passes at N = 128 / 512 / 1024 on the RTX PRO 5000 (max |Δp| vs FP32 0.031–0.059, top-1 99–100%; step 1 is 0.23–0.32 away). The torch.compile baselines failed the N = 1024 margin in two of three runs (0.325 vs a limit of 0.302) and passed in the third (0.216): a failing PyTorch baseline is now recorded, not fatal (`megalaya.checks.gate`)
- [x] Megakernel latency vs step 3, preload on/off, RTX PRO 5000, B = 1, median GPU ms per forward (N = 128 / 512 / 1024): per-step kernels 0.77 / 1.08 / 1.62, step 3 0.83 / 1.35 / 2.23, step 4 0.79 / 1.31 / 1.96, step 4 + head 0.81 / 1.35 / 1.99. The megakernel beats step 3 at 512 and 1024 but not the per-step kernels: on this GPU a launch costs ~0.2 µs, a grid barrier ~0.7 µs plus imbalance, and the 84 MB of encoder weights fit in its 100 MB L2. Over the 2,000 questions (julia-cuda's CLI, 3 rounds): per-step 0.853 ms, layer 1.011, mega 0.960, mega + preload 0.958, mega-head 0.988, mega-head + preload 0.972; preload is within noise for `model` and ~1.6% for `model_head`. 2080 Ti (68 SMs, 5.5 MB L2; check passes at every N), same table: per-step kernels 1.38 / 2.81 / 4.56, step 3 1.40 / 2.91 / 4.62, step 4 1.37 / 2.85 / 4.53, step 4 + head 1.33 / 2.89 / 4.62 (the earlier row, 2026-10-25, julia-cuda 62d9108: per-step 1.90 / 3.27 / 4.84, step 3 1.73 / 3.12 / 4.82); over the 2,000 questions, 3 alternated rounds: per-step 1.854 ms, layer 1.864, mega 1.831, mega + preload 1.970, mega-head 1.868, mega-head + preload 1.990. On the 2080 Ti the megakernel is the fastest single-request path, by ~1%; preload costs 6-7%. ncu counters are admin-only on the cluster, so its kernel roofline is not captured. Dependency counters not implemented

- [x] Batches as one forward pass. julia-cuda's batch_concat concatenates a batch's requests
  into one stream, now past `max_length` (`--batch-rows`, up to 16384 rows and 32 requests).
  - Backends `unfused-batch` and `fused-batch` run a [B, N] batch as one pass. The plain backends
    queue B passes.
  - `scripts/batch_sweep.sh` runs julia_cuda_cli alone and in batches of 1024–16384 rows, the
    check and the bench. The L40S run is still to come.
  - 2080 Ti (`runs/GeForce-RTX-2080-Ti/julia-cuda-batch/`, 2026-11-14), the 2000 questions, 3
    alternated rounds, mean GPU ms per request:
    - per-step one at a time 1.858; megakernel one at a time 1.816;
    - per-step in batches of 1024 / 2048 / 4096 / 8192 / 16384 rows: 1.256 / 1.017 / 0.907 /
      0.869 / 0.858;
    - the layer kernel in the same batches: 1.249 / 1.096 / 1.010 / 0.964 / 0.956.
  - A 4096-row batch takes 12.2 ms of GPU time (p99 12.7). 1998–2000 / 2000 same answers.
  - Bench at B = 5, median GPU ms per call, at N = 128 / 512 / 1024:
    - `unfused-batch` 3.02 / 8.48 / 17.04;
    - `unfused` (five passes) 6.40 / 13.29 / 21.62;
    - step 2 (CUDA graphs) 6.22 / 19.43 / 41.73.
  - `checks.check` passes for both batch backends.
  - With batches the layer kernel loses to the per-step kernels, so batching inside the
    megakernel isn't pursued.

**Week 7: Microarchitecture profiling and tuning.** **Week 8: Demo.** **Week 9: Report.**

## 5. Measurement protocol

`scripts/run_gpu.sh --gpu I --lock --profile` runs steps 1–5 on one GPU into `runs/<gpu>/`:

1. `megalaya.forward.env --save`: GPU, features, toolchain, clocks (and whether they were locked)
2. Lock clocks (`scripts/lock_clocks.sh`), or record that they were not locked.
3. `megalaya.forward.roofline --save`: measured peaks and floors
4. `megalaya.checks.check`: no timing unless this passes (the script stops here on failure)
5. `megalaya.forward.bench --batch 1,5`, then the accuracy harness
6. nsys timeline for launch gaps; ncu for DRAM bytes, tensor-pipe utilization and achieved
   occupancy (`scripts/profile.sh`).

Then commit `runs/<gpu>/`, and `megalaya.forward.compare` builds the cross-GPU table. Run peaks
and bench in one sitting: a laptop GPU's GEMM peak moved from 11.3 to 7.4 TFLOP/s between
two days with default clocks.

Report medians with bootstrap 95% CIs. Report results that go against the prediction too.

## 6. Correctness

Each step and baseline is compared on real typed-decisions questions at each N (100 per N)
against the same model run in FP32 (`megalaya/checks/check.py`). It passes if it is no further from
FP32 than step 1 is, by more than 0.05 in max probability and 2 points in top-1 agreement.

Why not "match step 1": step 1 is itself up to ~0.25 in probability from FP32, with 95% top-1
agreement at N = 128. A backend that repeats eager PyTorch's rounding (the reference, step 2,
the BF16-weight baselines) matches step 1 almost exactly; one that fuses and rounds
differently (`torch.compile`, and the megakernel, which keeps GELU·gate in FP32) lands
about as far from FP32 as step 1, in a different direction, and would fail a
step-1 tolerance while being no less accurate. Distance to step 1 is still reported. End-to-end
accuracy on the 2,000-question test split comes from `megalaya/e2e/eval_typed.py`. Julia reports
73.15% (CUDA BF16) and 72.55% (CPU FP32).
