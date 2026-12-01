# GLiDE-0.4B triage demo (RTX A500 Laptop, 2026-12-01)

These are the runs behind megalaya/demo/README.md. The engine is `kernels/julia-cuda/dist/libglide_cuda-sm_80.so`,
rebuilt on 2026-12-01 from the submodule's `glide` branch (259e158, the kernels of
layer-tiles-2026-11-21). The build recompiled nothing: the PTX and cargo outputs were already
current. Clocks were not locked (platform profile "balanced"). Every comparison below was made in
the same session.

| file | what |
|---|---|
| `engine.json`, `torch.json` | `triage.py --json`: all 32 tickets over HTTP, one at a time, on the engine server (per-step, batched) and on GLiDE's own runtime (bf16 PyTorch). Compare them with `python -m megalaya.demo.triage --diff engine.json torch.json`. |
| `check.json`, `check.log` | `check.py`: 252 questions (the 32 tickets × 7, and support-history states of about 2k, 4k, 7.6k and 12k tokens, the last truncated to 7999) against fp32 with exact RoPE frequencies. |
| `bench-unlocked.json` | `bench.py --torch`: the workload in-process, per ticket. |

## Results

**HTTP, one ticket at a time** (`--diff`):
- the answers agree on 223 of 224 questions; the largest probability difference is 0.018;
- median latency per ticket: 90.4 ms against 173.9 ms (1.92×);
- throughput: 10.7 against 5.5 tickets/s (1.94×).

**In-process, per ticket** (bench-unlocked.json):

| backend | wall ms | GPU ms |
|---|---|---|
| engine per-step, batched | 89.7 | 87.4 |
| engine per-step | 147.7 | 145.7 |
| engine layer kernel, batched | 111.8 | 109.6 |
| engine layer kernel | 148.1 | 145.8 |
| engine megakernel, batched | 121.0 | 119.0 |
| engine megakernel | 151.0 | 148.9 |
| GLiDE runtime, bf16 | 176.7 | |

Host time per ticket is 0.07 ms for prompt rendering and 1.17 ms for the tokenizer.

`--path auto` (calibrate at load) took 116 s to calibrate and ran at 96.1 ms per ticket. It only
times up to 1024 rows, and a batched ticket is about 2000.

**Accuracy** (check.log, against fp32 with exact RoPE frequencies):

| | same answer | max \|Δlogit\| | over 1024 tokens |
|---|---|---|---|
| GLiDE runtime bf16 | 252/252 | 0.171 | 0.171 |
| GLiDE runtime fp32 (its bf16 RoPE frequencies) | 252/252 | 0.140 | 0.140 |
| engine, each path, one question at a time | 252/252 | ≤ 0.0143 | ≤ 0.0081 |
| engine, batched paths | 251–252/252 | ≤ 0.0140 | ≤ 0.0074 |
| engine as served | 252/252 | 0.0108 | 0.0074 |

The one miss is T-1009's sentiment, a near tie (0.492 against 0.491).

### GLiDE's runtime and RoPE

GLiDE's loader (`glide/encoder.py`) builds the network and calls `.to(device, bf16)`. That also
casts the RoPE inverse-frequency buffers, which end up as much as 0.32% off. The angle error is
proportional to the position.

Engine against GLiDE's fp32 forward, and against the same forward with exact frequencies put back
(sentiment question, history state):

| tokens | vs GLiDE fp32 | vs exact-RoPE fp32 | GLiDE fp32 vs exact |
|---|---|---|---|
| 1000 | 0.0053 | 0.0011 | 0.0063 |
| 3000 | 0.0293 | 0.0018 | 0.0275 |
| 5000 | 0.1443 | 0.0015 | 0.1431 |
| 7999 | 0.1752 | 0.0037 | 0.1759 |

megalaya/checks/glide_reference.py (exact frequencies) agrees with the engine to within 0.005 at
1000–5000 tokens. The typed-decisions check (glide_check) stays at 1000 tokens or less, where the
difference is under 0.01, so it never showed this.
