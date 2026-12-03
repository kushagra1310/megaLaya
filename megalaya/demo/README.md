# GLiDE-0.4B demo: support-ticket triage on julia-cuda

GLiDE-0.4B (Fastino's typed-decision model) is served on our engine through **GLiDE's own HTTP
API**: the System One format, `POST /v1/systemone`. Clients can't tell it from GLiDE's runtime,
except that it is about twice as fast. The demo application triages support tickets. For each
ticket it asks seven typed questions: which team, what the customer wants, priority, sentiment,
whether to escalate today, churn risk, and whether a help-centre article can answer it.

## Run it

You need a GLiDE build of the engine (`kernels/julia-cuda/dist/libglide_cuda-sm_<tier>.so`; see
HANDOFF-glide.md, "Building") and the checkpoint, which downloads itself on first use.

```sh
make demo-serve                  # http://127.0.0.1:8000: a triage page, and the API
make demo-triage                 # in another shell: triage all 32 demo tickets, print a table and latency
make demo-triage ARGS="--concurrency 8"
```

To compare with GLiDE's own runtime: the two servers don't fit in a 4 GB GPU together, so run
them one after the other and compare the saved runs.

```sh
make demo-triage ARGS="--json engine.json"            # engine server on 8000
# stop it, then:
make demo-serve DEMO_BACKEND=torch                    # GLiDE's runtime, bf16 PyTorch
make demo-triage ARGS="--json torch.json"
uv run python -m megalaya.demo.triage --diff engine.json torch.json | cat
```

On a bigger GPU, run both servers (`PORT=8001` for the second) and use `ARGS="--compare
http://127.0.0.1:8001"`.

Checks and timing:

```sh
make demo-check    # engine vs fp32 on every triage question and on prompts up to 7999 tokens
make demo-bench    # the workload in-process: each engine path, batched or not, and GLiDE's runtime
```

Any System One client works against the server, for example:

```sh
curl -s localhost:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "My parcel never arrived and I want my money back.",
  "questions": {"team": {"type": "choice", "instructions": "Which team?",
                         "criteria": {"billing": "money", "shipping": "deliveries"}},
                "urgent": {"type": "noul", "instructions": "Escalate today?"}}}'
```

## Files

| file | what it is |
|---|---|
| `engine.py` | `EngineGlide`: GLiDE's runtime (`glide.Glide`) with only `_logits` (token ids → 255 logits) replaced by julia-cuda. Prompt rendering, tokenizer, truncation, softmax and the answer format stay GLiDE's code. PyTorch never touches the GPU. |
| `serve.py` | GLiDE's own server (`glide.server.create_app`: micro-batching of concurrent requests, `/health`, optional API key) on either backend, plus `GET /` (the page) and `GET /v1/engine` (the backend and its counters). |
| `page.html` | The triage page: pick or paste a ticket, edit the questions, see each answer's probabilities and the latency. |
| `triage.py` | The client application, and the questions it asks. |
| `tickets.jsonl` | 32 synthetic tickets for a made-up outdoor-gear shop with a developer API: billing, shipping, outages, SSO, security, sales, feedback, and one long email thread. |
| `check.py` | Accuracy check against fp32 (see below). |
| `bench.py` | In-process timing of the workload. |

## What the engine does for serving

- **Batching.** Every question of every request in a micro-batch is one sequence. They are sorted
  longest first and run concatenated (`batch_concat`): up to 8192 rows and 32 sequences per
  forward pass. Batching one ticket's seven questions this way cut GPU time per ticket from
  146 ms to 87 ms on the RTX A500.
- **Full context.** The engine is sized for the model's 7999 tokens (2.2 GB on the GPU), so long
  prompts are truncated exactly as GLiDE's runtime truncates them (the first 1024 tokens and the
  end).
- **Path.** Per-step kernels by default, the fastest on the A500 at every size. `--path auto`
  times the paths at startup, for trying other GPUs.

## Results (RTX A500 Laptop, 2026-12-01)

Clocks were not locked. Each comparison was made in the same session. Results are in
`runs/glide/RTX-A500-Laptop-GPU/demo-2026-12-01/`.

| | julia-cuda (per-step, batched) | GLiDE runtime (bf16 PyTorch) | |
|---|---|---|---|
| HTTP, one ticket at a time: median latency | 90.4 ms | 173.9 ms | 1.92× |
| HTTP: throughput | 10.7 tickets/s | 5.5 tickets/s | 1.94× |
| in-process, per ticket (7 questions, about 2000 tokens) | 89.7 ms | 176.7 ms | 1.97× |
| answers agreeing with the other backend | 223 of 224 | | |

The one disagreement is a near tie, T-1009's sentiment: "angry" at 0.492 against "frustrated" at
0.491. fp32 agrees with the engine.

**Accuracy** (`check.py`, 252 questions of 139 to 7999 tokens): every engine path gives the same
answer as fp32 on every question, except the batched layer kernel and megakernel, which miss one
each (the T-1009 near tie). Logits are within 0.014 of fp32. GLiDE's own bf16 runtime is within
0.171.

The fp32 baseline uses exact RoPE frequencies. GLiDE's loader casts the network to bf16, buffers
included, so its runtime (even when cast back to fp32) rotates with RoPE frequencies up to 0.3%
off. The resulting angle error grows with position: logits are about 0.14 off at 5000 tokens.
The engine computes the frequencies exactly. That is why it is closer to fp32 than GLiDE's own
runtime on long prompts.

Where the time goes per ticket: rendering prompts takes 0.07 ms, the tokenizer 1.2 ms, and the GPU
87 ms. About 1.4 TFLOP per ticket in 87 ms is about 15.6 TFLOP/s on this 16-SM laptop GPU.
Concurrency doesn't raise throughput: one ticket already fills the GPU.
