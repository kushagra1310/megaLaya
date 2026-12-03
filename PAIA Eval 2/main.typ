// MegaJulia — Evaluation 1 recap
// Compile with: typst compile MegaJulia_Eval1_Recap.typ
// Packages: Touying 0.8.0 (simple theme), Lilaq 0.6.0

#import "@preview/touying:0.8.0": *
#import themes.simple: *
#import "@preview/lilaq:0.6.0" as lq

// Simple theme's default palette: teal primary, grey header/footer, black on white.
#let teal = aqua.darken(50%)

#show: simple-theme.with(
  aspect-ratio: "16-9",
  primary: teal,
  footer: [MegaJulia · Evaluation 1 recap],
  // Bold text stays black, as in the reference look; teal is kept for the focus slide.
  config-methods(alert: (self: none, it) => text(weight: "bold", it)),
  config-info(
    title: [MegaJulia],
    subtitle: [Evaluation 1 recap],
    author: [Aarnav Pai, Kushagra Agrawal, Ritvik Avula],
    institution: [IIIT Hyderabad, Team 15],
  ),
)

// Calibri is PowerPoint's default; Arial is Google Slides'.
// Carlito / Liberation Sans are metric-compatible fallbacks.
#set text(font: "Libertinus Serif", size: 22pt)
#set par(leading: 0.6em, spacing: 0.8em)
#set list(spacing: 0.6em)
#set enum(spacing: 0.6em)

#title-slide[
  #text(size: 40pt, weight: "bold")[MegaJulia]
  #v(0.3em)
  #text(size: 24pt)[Evaluation 1 recap: local inference for typed decisions]
  #v(1.2em)
  Aarnav Pai, Kushagra Agrawal, Ritvik Avula \
  IIIT Hyderabad, Team 15 \
  #text(size: 16pt)[github.com/kushagra1310/megaLaya]
]

= Motivation

== Why Julia-1?

The task is structured decision-making, not open-ended text generation.

- Jev-style typed decision models return scores and confidence for candidate options, without the cost of autoregressive generation.
- Jev is closed source and runs remotely, which adds a network round trip of about 40 ms even in the best case.
- Julia-1 is an open-weights decision model (144.3M parameters) that can run on consumer hardware, removing that network dependency.
- Our project: make Julia-1's local inference fast enough to be useful.

== What are we running?

A ModernBERT encoder followed by a task-specific decision head:

+ *Encode:* ModernBERT builds contextual representations of the request and its options.
+ *Pool:* representations are pooled at the option-marker positions.
+ *Score:* Julia's custom head turns the pooled representations into candidate scores.

Backbone: 22 layers, hidden size 384, 6 heads of 64, GeGLU MLP of width 1152; 8 global and 14 sliding-window (±64 tokens) layers, with RoPE.

Reference implementation: Transformers' ModernBERT plus Julia's head in PyTorch eager mode. Weights are stored in FP32 and cast to BF16 (FP16 on Turing) for inference.

#text(size: 14pt)[144.3M parameters (about 98M embeddings, 46M in GEMMs); 91 MB in FP16.]

= Baseline

== Baseline performance

#grid(
  columns: (1fr, 1fr),
  gutter: 1.5em,
  [
    - Reference latency: 23.2 ms end-to-end on a 2080 Ti, for a request of about 300 tokens.
    - Estimated arithmetic intensity: 316 FLOP/B (28.92 GFLOP over 91.65 MiB).
    - Ridge point of the 2080 Ti: 98 FLOP/B, so the workload should be compute-bound.
    - Theoretical floors: 0.561 ms compute, 0.174 ms memory.
  ],
  [
    #set text(size: 11pt)
    #let intensities = (1, 2, 5, 10, 20, 40, 80, 98, 150, 316, 1000)
    #let ceiling = (0.527, 1.054, 2.635, 5.27, 10.54, 21.08, 42.16, 51.5, 51.5, 51.5, 51.5)
    #lq.diagram(
      width: 100%,
      height: 5.5cm,
      xlim: (1, 1000),
      ylim: (0.1, 100),
      xscale: "log",
      yscale: "log",
      xlabel: [Arithmetic intensity (FLOP/byte)],
      ylabel: [Performance (TFLOP/s)],
      legend: (position: right + bottom),
      lq.plot(intensities, ceiling, color: black, mark: none, label: [2080 Ti roofline]),
      lq.plot((98, 98), (0.1, 51.5), color: black, mark: none, stroke: (dash: "dashed"), label: [Ridge point (98)]),
      lq.plot((316, 316), (0.1, 51.5), color: teal, mark: none, stroke: (dash: "dotted", thickness: 1.5pt), label: [Workload (316)]),
    )
    #v(0.3em)
    Analytical ceiling from 51.5 TFLOP/s and 527 GB/s; not measured.
  ],
)

So the reference path is roughly *40× slower* than the compute floor.

== First bottleneck: launch overhead

PyTorch eager mode issues about 800 kernel launches per request.

- FP32 weights are converted to BF16 on every call.
- Each stage launches its own kernel, with repeated trips to memory.

Capturing the launch sequence with CUDA Graphs made it about *3.7× faster* than the baseline.

- This removes launch overhead but leaves the kernels themselves unchanged.
- It adds startup time for graph capture.

*Takeaway:* cutting dispatch overhead helps a lot, but it doesn't fix inefficiency inside the kernels.

= Methodology

== Test hardware and data

GPUs, spanning three NVIDIA generations:

- *RTX 2080 Ti* (Turing): high-end consumer card; no BF16 tensor cores or async copy, so FP16 is used.
- *RTX A500 Laptop* (Ampere): entry-level laptop GPU with 4 GB VRAM.
- *RTX 4070 Laptop* (Ada Lovelace): mid-range laptop GPU.

Benchmark set: 2,000 typed-decision test questions, averaging 293 tokens of input.

== How we measure

- *Timing:* 20 warm-up runs, then 200 timed runs using CUDA events. We report the median with a bootstrap 95% CI, plus mean, p50, p99 and max.
- *Telemetry:* NVML logs SM and memory clocks, power and throttle reasons during each run.
- *Accuracy:* output checks so that speedups can't come at the cost of correctness.
- *Profiling:* Nsight Systems for launch gaps, Nsight Compute for per-kernel roofline analysis.
- *Scope:* forward-pass timing starts after the request is tokenized. The tokenizer runs on the CPU and is counted only in end-to-end numbers.

= Summary

== Where Evaluation 1 left us

What we had:

+ A baseline of 23.2 ms end-to-end on a 2080 Ti for an approximately 300-token request.
+ A roofline estimate of 316 FLOP/B against a 98 FLOP/B ridge point.
+ Suspected causes: hundreds of launches, repeated dtype conversion and fragmented kernels.
+ CUDA Graphs giving about 3.7× over the baseline, with kernels unchanged.

Not yet shown: custom kernels compared against the reference and vendor libraries, per-kernel Nsight Compute measurements, and a cross-GPU results table.

#focus-slide[

  #text(size: 60pt)[*Evaluation 2*]

  #text(size: 22pt)[optimised kernels, profiler evidence, ablations and measured gains.]
]

= Custom kernels

== julia-cuda: our own inference engine

#grid(
  columns: (1.15fr, 1fr),
  gutter: 1.5em,
  [
    - Kernels written in Rust (cuda-oxide), with a cudarc host; our CPU engine julia-rs (FP32) is the correctness reference.
    - FP16 storage with FP32 accumulation; weights are converted and rearranged *once at load*, not on every call.
    - Three encoder paths, each with fewer launches than the last: *per-step kernels*, the *layer kernel* and the *megakernel*.
  ],
  [
    #set text(size: 11pt)
    // bottom to top, so PyTorch eager is the top bar
    #let paths = ([Megakernel + head], [Megakernel], [Layer kernel], [Per-step kernels], [PyTorch eager])
    #let launches = (1, 15, 37, 125, 800)
    #lq.diagram(
      width: 100%,
      height: 5.5cm,
      xscale: "log",
      xlim: (0.5, 2000),
      xlabel: [Kernel launches per request],
      yaxis: (ticks: paths.enumerate(), subticks: none),
      lq.hbar(launches, range(paths.len()), base: 0.5, fill: teal),
    )
  ],
)

#text(size: 14pt)[Launch counts at 72 tokens, from julia-cuda's `--time` output; PyTorch eager from Evaluation 1.]

== Per-step kernels: fusing work into GEMMs

One kernel per linear layer, with the step that follows done in its epilogue, before the result is written:

#{
  set text(size: 17pt)
  table(
    columns: (auto, 1fr),
    stroke: none,
    inset: (x: 0.6em, y: 0.35em),
    table.hline(),
    table.header([*GEMM*], [*Fused into it*]),
    table.hline(stroke: 0.5pt),
    [qkv], [attention LayerNorm folded in; RoPE applied as q and k are written],
    [wo, wo_mlp], [residual add in place; row Σx and Σx² for the next LayerNorm],
    [wi], [MLP LayerNorm folded in; GeGLU applied, so the 2× wider intermediate is never stored],
    table.hline(),
  )
}

- *LayerNorm folded into weights:* $"LN"(x) W^top = r dot (x W'^top - mu dot "colsum")$, with γ baked into $W'$. Each LayerNorm becomes two numbers per row.
- *Weight layout:* q/k rows permuted so each RoPE pair sits in one thread; Wi interleaved so each GeGLU input and gate sit in one thread.

== Inside the GEMMs, attention and head

- *Tensor cores:* `mma.sync` with `ldmatrix`, swizzled shared-memory tiles and register prefetch of the next K step.
- *Tile choice:* 32, 64 or 128 × 64 tiles with split-K, picked per GEMM and token count. A second rule for GPUs with many SMs cut per-step time by 7% on average and 13% at 512 tokens (RTX PRO 5000).
- *Addresses* computed once per task rather than every K step: about 1% faster.
- *Attention:* FlashAttention-2 style on tensor cores, so the N × N score matrix is never stored; global and ±64-token window layers.
- *Head:* the last head layer runs only on the option-marker rows, not every token.

= Fewer launches

== Layer kernel: one launch per encoder layer

#let phase(name, w, fill: teal.lighten(75%)) = box(width: w, height: 1.4em, fill: fill, stroke: 0.5pt + teal, inset: 0.25em)[#align(center + horizon, text(size: 12pt, name))]
#let gap(w) = box(width: w, height: 1.4em)
#let bar = box(width: 0.12cm, height: 1.4em, fill: black)

#grid(
  columns: (auto, 1fr),
  gutter: 0.6em,
  align: horizon,
  text(size: 14pt)[Per-step], [#phase([qkv], 2.2cm)#gap(0.5cm)#phase([attn], 1.4cm)#gap(0.5cm)#phase([wo], 1.2cm)#gap(0.5cm)#phase([wi], 3.2cm)#gap(0.5cm)#phase([wo_mlp], 2cm)],
  text(size: 14pt)[Layer kernel], [#phase([qkv], 2.2cm)#bar#phase([attn], 1.4cm)#bar#phase([wo], 1.2cm)#bar#phase([wi], 3.2cm)#bar#phase([wo_mlp], 2cm)],
)
#text(size: 14pt)[Gaps: launch overhead between kernels. Black bars: grid barriers inside one persistent launch.]

- The five steps become *phases* of one launch; resident blocks (2 per SM) stride over each phase's tasks, with a grid barrier between phases.
- Each phase gets its *own plan*: tile height, split-K and attention's key split, chosen by a latency model fitted on the 2080 Ti.
- Trade-off: saves 4 of every 5 launches, but each barrier costs about 1 µs and waits for the slowest block.
- 2080 Ti encoder: 2.03 → 1.90 ms at 363 tokens, 2.55 → 2.07 ms at 448.

== Megakernel: the whole model in one launch

- *`--mega`:* the embedding and all 22 layers in one cooperative launch, with 5 grid barriers per layer.
- *`--mega-head`:* adds the decision head, so a request goes from token IDs to logits in *one launch*.
- Fastest single-request path at short lengths, where launch gaps matter most. At 128 tokens: 0.85 vs 0.95 ms for per-step kernels (RTX 5000 Ada), 0.74 vs 0.82 ms (L40S).
- At 512 tokens and more, the per-step kernels win again: each launch has enough work to fill the GPU.
- *Tried: preloading* the next phase's weights into L2 before each barrier. It was 6--7% slower on the 2080 Ti, probably because the prefetches compete for memory bandwidth, so it's off by default.

= Throughput

== Batching: many requests in one forward pass

#grid(
  columns: (1fr, 1fr),
  gutter: 1.5em,
  [
    - One request (about 300 tokens) leaves most of a large GPU idle.
    - *`--batch-rows N`* joins consecutive requests into one pass of up to N rows; attention stays per request.
    - Every GEMM gets enough tiles, and each weight is read once per batch.
    - Accuracy unchanged (1450--1452 of 2,000); the cost is that a request waits for its batch.
  ],
  [
    #set text(size: 11pt)
    #let gpus = ([A500], [2080 Ti], [RTX 5000 Ada], [L40S])
    #let alone = (6.51, 1.86, 0.944, 0.908)
    #let batched = (4.27, 0.858, 0.330, 0.264)
    #lq.diagram(
      width: 100%,
      height: 6cm,
      yscale: "log",
      ylim: (0.1, 10),
      ylabel: [GPU ms per request],
      xaxis: (ticks: gpus.enumerate(), subticks: none),
      legend: (position: right + top),
      lq.bar(range(4), alone, offset: -0.2, width: 0.4, base: 0.1, fill: luma(180), label: [One at a time]),
      lq.bar(range(4), batched, offset: 0.2, width: 0.4, base: 0.1, fill: teal, label: [Best batch]),
    )
    #v(0.3em)
    Per-step kernels over the 2,000 questions: 1.5× (A500) to 3.4× (L40S).
  ],
)

= Fair baselines

== Stronger PyTorch baselines

Evaluation 1 compared against eager PyTorch and CUDA Graphs. We added BF16 everywhere, `torch.compile`, and `torch.compile` with CUDA Graphs.

#{
  set text(size: 17pt)
  align(center, table(
    columns: (auto, auto, auto, auto),
    stroke: none,
    align: (left, right, right, right),
    inset: (x: 0.8em, y: 0.35em),
    table.hline(),
    table.header([*Backend*], [*N = 128*], [*N = 512*], [*N = 1024*]),
    table.hline(stroke: 0.5pt),
    [PyTorch eager (HF)], [11.79], [11.99], [13.36],
    [CUDA Graphs], [2.00], [2.69], [3.91],
    [`torch.compile` + CUDA Graphs], [1.24], [1.88], [2.77],
    [julia-cuda, best path], [*0.84*], [*1.25*], [*1.90*],
    table.hline(),
  ))
}

#text(size: 14pt)[Median GPU ms per forward pass, one request, RTX 5000 Ada, clocks not locked.]

= A bigger model

== GLiDE-0.4B: what we tried (kernel level)

Same engine, a stronger model: GLiDE-0.4B (hidden 1024, 28 layers, 16 heads). FP16 holds once the residual stream is scaled by ¼, folded into the weights.

#{
  set text(size: 14pt)
  table(
    columns: (1.25fr, 1.5fr, auto),
    stroke: none,
    align: (left, left, right),
    inset: (x: 0.5em, y: 0.26em),
    table.hline(),
    table.header([*Change*], [*Before → after (A500, 600 MHz)*], [*Speedup*]),
    table.hline(stroke: 0.5pt),
    [`cp.async` pipeline, 4 stages], [layer's 4 GEMMs, 128 tokens: −10 to −20%], [1.1–1.25×],
    [Fragment double buffering], [128 tokens: 638 → 570 µs; 512: 1843 → 1775 µs], [1.12×, 1.04×],
    [128 × 128, 256 × 128 tiles; per-SM work rule], [256 tokens: 1340 → 1014 µs; 512: 2329 → 1785; 1024: 5480 → 3586 (cuBLAS 3520–3616)], [1.32×, 1.30×, 1.53×],
    [Grouped tile order (layer kernel, megakernel)], [layer kernel, 370 tokens, 20 W cap: 54.0 → 46.5 ms], [1.16×],
    [Barrier backoff], [layer kernel, 512 tokens: 67.6 → 65.7 ms], [1.03×],
    [All persistent-kernel changes (30 W)], [40 mixed requests: layer kernel 59.5 → 57.1 ms; megakernel 57.6 → 57.3], [1.04×; 1.01×],
    [128 × 128 for qkv in the persistent kernels], [dropped: register spills; 1024 tokens: 117.0 → 121.3 ms], [0.96×],
    table.hline(),
  )
}

#text(size: 13pt)[The GEMM rows are one layer's four GEMMs on GLiDE's shapes, old tile rule against the new one on the same kernels. The persistent-kernel rows apply to GLiDE builds only.]

== GLiDE-0.4B: whole-model speedups

#{
  set text(size: 15pt)
  table(
    columns: (auto, 1fr, 1fr, 1fr),
    stroke: none,
    align: (left, right, right, right),
    inset: (x: 0.5em, y: 0.26em),
    table.hline(),
    table.header([*GPU ms per forward pass*], [*N = 128*], [*N = 512*], [*N = 1024*]),
    table.hline(stroke: 0.5pt),
    [PyTorch eager (HF)], [24.6], [81.3], [163.0],
    [`torch.compile` + CUDA Graphs], [16.0], [64.3], [138.0],
    table.hline(stroke: 0.5pt),
    [per-step: first build → now], [32.8 → *14.5* (2.26×)], [58.9 → *51.6* (1.14×)], [119.6 → *110.6* (1.08×)],
    [layer kernel: first → now], [20.7 → 16.7 (1.24×)], [78.6 → 56.8 (1.38×)], [159.5 → 114.7 (1.39×)],
    [megakernel: first → now], [20.7 → 16.7 (1.24×)], [78.0 → 57.1 (1.37×)], [157.7 → 115.2 (1.37×)],
    table.hline(stroke: 0.5pt),
    [per-step over PyTorch eager], [*1.70×*], [*1.57×*], [*1.47×*],
    [per-step over compile + Graphs], [*1.10×*], [*1.25×*], [*1.25×*],
    table.hline(),
  )
}

#text(size: 13pt)[A500, SM locked at 600 MHz, 30 W, batch 1, median GPU ms. "First build" is our first GLiDE build (Nov 18) at the same lock; at 128 tokens it picked 32-row tiles (32.8 ms), and a tile rule alone brought it to 17.2. On the 2,000 typed-decision questions: 34 → 28.7 ms per question (PyTorch bf16: 31). All paths match FP32's answers.]

= What did not work

== Tried and dropped

#{
  set text(size: 17pt)
  table(
    columns: (1fr, auto),
    stroke: none,
    inset: (x: 0.6em, y: 0.35em),
    table.hline(),
    table.header([*Change*], [*Outcome*]),
    table.hline(stroke: 0.5pt),
    [Two K steps' loads in flight (a second register set)], [−2.4% to +4.4% across paths],
    [Explicit `ld.global` / `st.shared` instructions], [within ±0.6%],
    [Two groups of 4 warps per tile, half a K step each], [no gain],
    [FP16 accumulation within each K step], [−2.5% per-step, but 5 answers changed],
    [Megakernel preload of the next phase's weights], [6--7% slower on the 2080 Ti],
    table.hline(),
  )
}

- Each was measured over the 2,000 questions in alternated rounds against the code it changed, then reverted.
- The layer kernel's plan model, fitted on the 2080 Ti, doesn't carry over: on the A500 it is about 40% slower than the per-step kernels at 512 tokens.

= Measurement

== Harness additions since Evaluation 1

- *More GPUs:* L40S, RTX 5000 Ada and RTX PRO 5000 Blackwell, run by teammates with a script that needs no root.
- *Correctness gate:* each backend is checked against a reference before it is timed, and runs all 2,000 questions.
- *Clocks:* a lock isn't enough on a laptop. In "balanced" mode the A500 was capped at 20 W and ran 35% slower, so power limits are now checked.
- *Heat:* each shape runs after the GPU cools to 70 °C; rows that hit thermal throttling are rerun.
- *Profiling:* Nsight Compute 2026.3, since 2022.4 can't profile julia-cuda's kernels; a per-kernel roofline for every backend.
