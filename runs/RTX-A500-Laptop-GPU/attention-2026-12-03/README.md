# Attention implementations and sliding-window sizes (Julia-1, RTX A500 Laptop, 2026-12-03)

SM locked at 1005 MHz, memory 6001 MHz, platform profile `performance`. julia-cuda is the current
source's build with this GPU's tuned table (../julia-gemm-2026-12-03). `run.sh` runs both parts;
`attn_impl.py` was rerun alone after a fix (`attn_impl.log`, `attn_impl.json`).

Julia-1 (ModernBERT) has global attention in every 3rd layer (8 of 22) and sliding-window attention
in the rest: each token sees keys within ±64 (`local_attention` = 128, as trained).

## 1. Implementations: time per attention call and error (`attn_impl.py`)

One request, 6 heads of 64, BF16 inputs. Error: max |Δ| of the output against FP32 on the same
inputs (random, Q·Kᵀ/8 of order 1). µs per call (CUDA events around the call; ours: the
kernel's device time inside the engine's forward, from the torch profiler).

| N | layer | eager | SDPA + mask (HF's default) | FlashAttention-2 (SDPA) | FlexAttention | **ours** |
|---|---|---|---|---|---|---|
| 128 | global | 68.6 | 33.8 | 25.5 | 54.2 | **10.2** |
| 128 | window | 70.7 | 33.8 | — | 53.4 | **10.2** |
| 512 | global | 672.8 | 104.4 | 68.6 | 93.2 | **56.5** |
| 512 | window | 673.7 | 104.3 | — | 88.0 | **32.8** |
| 1024 | global | 2531.2 | 347.1 | 158.7 | 186.4 | **80.3** |
| 1024 | window | 2529.3 | 345.1 | — | 115.7 | **38.2** |
| max error, any N | | 3.4e-3 – 1.4e-2 | 9.6e-4 – 4.1e-3 | 9.6e-4 – 2.1e-3 | 9.6e-4 – 4.1e-3 | see below |

(256 tokens: `attn_impl.log`.)

- **Accuracy:** the fused implementations (SDPA, FlashAttention, FlexAttention) give the same
  error, 3–5× lower than eager, which rounds the scores to BF16 before the softmax. Ours keeps
  scores and the softmax in FP32 too: its attention output is within 1.1e-3 relative error of the
  FP32 julia-rs on real requests (`../julia-gemm-2026-12-03/cli-check.log`), and the whole model
  matches FP32's answers on 99–100% of questions (`../julia-gemm-2026-12-03/check-tuned.log`).
  So the choice of implementation is a speed choice, not an accuracy trade-off (eager aside).
- **The window only saves time where the kernel skips blocks.** HF's default SDPA path applies the
  window as a dense N × N mask: a window layer costs the same as a global one (345 vs 347 µs at
  1024). FlexAttention's block mask and our kernel skip key blocks outside the window: 1.6× and
  2.1× cheaper than their global layers at 1024 tokens.
- Ours is the fastest at every size: 2.0× FlashAttention-2 on global layers and 3.0× FlexAttention
  on window layers at 1024 tokens (part of that is launch overhead the event timing includes for
  the others, which matters most at 128 tokens).

## 2. Window size: accuracy and latency (`window.py`)

The same checkpoint with only `local_attention` changed (or every layer global), run through
julia-cuda's per-step kernels on the 2,000 typed-decisions questions (`eval/`), and the forward
bench at N = 256 / 512 / 1024 (`bench-w*/`).

| window (±tokens) | accuracy | per-step 512 | per-step 1024 | megakernel 1024 |
|---|---|---|---|---|
| 32 (±16) | 62.3% | 7.33 | 13.04 | 20.94 |
| 64 (±32) | 68.8% | 7.36 | 13.16 | 21.04 |
| **128 (±64), trained** | **72.5%** | 7.29 | 13.03 | 20.91 |
| 256 (±128) | 53.6% | 7.50 | 13.31 | 21.26 |
| 512 (±256) | 44.6% | 7.68 | 13.77 | 21.73 |
| all global | 41.5% | 7.68 | 14.83 | 22.91 |

GPU ms per forward, one request.

- **There is no free trade-off: the trained window is the most accurate,** and moving it either
  way costs 4–31 points. A wider window is worse, not better: the model never saw those
  distances in its sliding layers. Changing the window would need retraining.
- **The window's speed is already taken.** Against all-global attention it saves 12% of the
  per-step forward at 1024 tokens (13.0 vs 14.8 ms) and 5% at 512; smaller windows save nothing
  more, because attention is a small part of Julia-1's time next to the GEMMs.
