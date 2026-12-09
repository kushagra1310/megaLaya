// MegaJulia — final evaluation
// Compile with: typst compile main.typ
// Packages: Touying 0.8.0 (simple theme), Lilaq 0.6.0

#import "@preview/touying:0.8.0": *
#import themes.simple: *
#import "@preview/lilaq:0.6.0" as lq

// Simple theme's default palette: teal primary, grey header/footer, black on white.
#let teal = aqua.darken(50%)

#show: simple-theme.with(
  aspect-ratio: "16-9",
  primary: teal,
  footer: [MegaJulia · Final evaluation],
  // Bold text stays black; teal is kept for the focus slide.
  config-methods(alert: (self: none, it) => text(weight: "bold", it)),
  // Section headings name the slides' header, without a divider slide each.
  config-common(new-section-slide-fn: none),
  config-info(
    title: [MegaJulia],
    subtitle: [Final evaluation],
    author: [Aarnav Pai, Kushagra Agrawal, Ritvik Avula],
    institution: [IIIT Hyderabad, Team 15],
  ),
)

#set text(font: "Libertinus Serif", size: 22pt)
#set par(leading: 0.6em, spacing: 0.8em)
#set list(spacing: 0.6em)
#set enum(spacing: 0.6em)

#let note(body) = text(size: 13pt, body)

#title-slide[
  #text(size: 40pt, weight: "bold")[MegaJulia]
  #v(0.3em)
  #text(size: 24pt)[Fast local inference for decision models]
  #v(1.2em)
  Aarnav Pai, Kushagra Agrawal, Ritvik Avula \
  IIIT Hyderabad, Team 15 \
  #text(size: 16pt)[github.com/kushagra1310/megaLaya]
]

= Recap

== Recap

#set text(size: 18pt)
*Problem.* Typed-decision models score a fixed set of options for a request, with no text generation. Frontier models such as Jev were closed source and thus had network roundtrips associated with each request. Julia-1 (144M parameters, ModernBERT encoder) is open-weights. We want its local inference on consumer GPUs as fast as the hardware allows.

#grid(
  columns: (1fr, 1fr),
  gutter: 1.5em,
  [
    *Evaluation 1*
    - PyTorch eager: 23.2 ms end to end on a 2080 Ti, about 800 kernel launches per request.
    - Compute-bound, about 40× above the roofline floor; CUDA Graphs alone 3.7× faster.
  ],
  [
    *Evaluation 2*
    - julia-cuda: our Rust CUDA engine. GEMMs with fused epilogues, FlashAttention-style attention.
    - Three paths with fewer launches each: per-step kernels (125), layer kernel (37), megakernel (15, or 1 with the head).
    - Batching, a bigger model (GLiDE-0.4B), stronger PyTorch baselines.
  ],
)

= Related work

== Related literature and novelty

#{
  set text(size: 14pt)
  table(
    columns: (1.25fr, 1.3fr, 1.2fr),
    stroke: none,
    inset: (x: 0.5em, y: 0.3em),
    table.hline(),
    table.header([*Work*], [*Idea*], [*In this project*]),
    table.hline(stroke: 0.5pt),
    [FlashAttention 1 and 2 (Dao et al., 2022; Dao, 2024)], [tiled attention; the N × N scores never reach memory], [our attention kernel follows FA-2],
    [CUTLASS (NVIDIA)], [multistage `cp.async` pipelines, threadblock swizzle], [our GEMM main loop and tile order],
    [Persistent threads (Gupta et al., 2012); "No Bubbles" Llama-1B megakernel (Hazy Research, 2025); Mirage Persistent Kernel (2025)], [the whole model as one long-lived launch], [our layer kernel and megakernel],
    [PyTorch 2 / TorchInductor (Ansel et al., 2024); CUDA Graphs], [compiler fusion; launch capture], [our strongest baselines],
    [Stream-K (Osama et al., 2023); Triton and TVM autotuning], [even work split across SMs; searching kernel configurations], [autotuning done; Stream-K is future work],
    table.hline(),
  )
}

#set text(size: 15pt)
*What is new here:*
- Published megakernels target LLM *decoding* (one token at a time, memory-bound). We target *encoder classifiers* over whole prompts (128–1024 tokens), compute-bound on small GPUs.
- LayerNorm, RoPE, GeGLU and the residual add folded into the GEMMs; the whole engine in Rust (cuda-oxide).
- Measured on 7 GPUs, Turing to Blackwell, including where the megakernel does *not* pay off.

= What we achieved

== Results at a glance

#grid(
  columns: (1fr, 1.25fr),
  gutter: 1.2em,
  [
    #set text(size: 17pt)
    - *Julia-1:* our best path beats `torch.compile` + CUDA Graphs (the fastest PyTorch setup) by *1.33–1.78×* from 512 tokens up, on every GPU with the full baseline set.
    - *Beats NVIDIA TensorRT* (FP16, same network, A500): *1.18-1.49×*. ONNX Runtime is slower than compile + Graphs.
    - *With the new GEMMs* (A500): *1.33–2.13×* at every length, 128 tokens included.
    - *GLiDE-0.4B* (2.8× larger): *1.07–1.40×*.
    - *Batching* over 2,000 real questions: up to 3.4× more throughput.
    - Every path matches an FP32 reference.
  ],
  [
    #set text(size: 11pt)
    #let gpus = ([A500 Laptop], [4070 Laptop], [RTX 5000 Ada], [PRO 5000 Blackwell])
    #lq.diagram(
      width: 100%,
      height: 7cm,
      ylim: (0, 2),
      ylabel: [Speedup over compile + CUDA Graphs (×)],
      xaxis: (ticks: gpus.enumerate(), subticks: none),
      legend: (position: left + top),
      lq.bar(range(4), (0.99, 1.34, 1.48, 1.39), offset: -0.27, width: 0.26, fill: teal.lighten(65%), label: [128 tokens]),
      lq.bar(range(4), (1.40, 1.33, 1.50, 1.64), offset: 0, width: 0.26, fill: teal.lighten(30%), label: [512 tokens]),
      lq.bar(range(4), (1.78, 1.35, 1.46, 1.66), offset: 0.27, width: 0.26, fill: teal, label: [1024 tokens]),
      lq.plot((-0.5, 3.5), (1, 1), color: black, mark: none, stroke: (dash: "dashed")),
    )
    #note[Julia-1, Evaluation 2 build, one request, median GPU time.]
  ],
)

== Where the speedup comes from, step by step

#grid(
  columns: (1fr, 1fr),
  gutter: 1.2em,
  [
    #set text(size: 11pt)
    // bottom to top, so PyTorch eager is the top bar
    #let steps = ([Megakernel + head], [Megakernel], [Layer kernel], [Per-step kernels (ours)], [compile + CUDA Graphs], [`torch.compile` only], [CUDA Graphs only], [PyTorch eager])
    #let ms = (0.84, 0.85, 0.90, 0.95, 1.24, 2.71, 2.00, 11.79)
    #lq.diagram(
      width: 100%,
      height: 7.5cm,
      xscale: "log",
      xlim: (0.5, 20),
      xlabel: [GPU ms per forward, 128 tokens (log scale)],
      yaxis: (ticks: steps.enumerate(), subticks: none),
      lq.hbar(ms, range(steps.len()), base: 0.5, fill: (teal, teal, teal, teal, luma(170), luma(170), luma(170), luma(170))),
    )
  ],
  [
    #set text(size: 14pt)
    #table(
      columns: (1.6fr, auto, auto),
      stroke: none,
      align: (left, right, right),
      inset: (x: 0.45em, y: 0.3em),
      table.hline(),
      table.header([*Each step on its own*], [*128*], [*1024*]),
      table.hline(stroke: 0.5pt),
      [CUDA Graphs alone (launches)], [5.9×], [3.4×],
      [`torch.compile` alone (fusion)], [4.4×], [4.3×],
      [both together], [9.5×], [4.8×],
      table.hline(stroke: 0.5pt),
      [our kernels over compile + Graphs], [1.31×], [1.46×],
      [layer kernel over per-step], [1.06×], [0.92×],
      [megakernel over layer kernel], [1.06×], [1.01×],
      [head inside the launch], [1.01×], [0.97×],
      table.hline(),
    )
    #v(0.3em)
    #set text(size: 16pt)
    Most of the gain is *removing PyTorch's overhead* and *better kernels*. Fewer launches add about 6% at 128 tokens and nothing at 1024.
  ],
)

#note[Julia-1 on the RTX 5000 Ada, one request, median GPU ms. Above 1× is faster.]

== Why the megakernel isn't as fast as we expected

#set text(size: 17pt)
#[
  #set list(spacing: 1.1em)
- *Expected:* removing launches would be the big win, as in megakernels for LLM decoding.
- *A launch is cheap:* about 2 µs per boundary, since queued launches overlap. 125 → 15 launches saves only about 0.1 ms at 128 tokens.
- *Its replacement isn't free:* every phase still ends in a grid-wide barrier (about 1 µs), where all blocks wait for the slowest.
- *One configuration for every phase:* shared memory and registers are split across phases, so GEMM tiles are smaller and registers spill (GLiDE: GEMMs 10–12% slower).
- *Our workload is compute-bound:* from 512 tokens up the GPU is busy with math, so launch gaps are a small share. Decoding is the opposite: tiny memory-bound kernels.
- *So it wins only where launches are expensive and kernels short:* 128 tokens, pre-Blackwell GPUs, up to 6% over the layer kernel.
]

== Megakernel vs layer kernel: it is only launch boundaries

#grid(
  columns: (1.15fr, 1fr),
  gutter: 1.2em,
  [
    #set text(size: 14pt)
    #table(
      columns: (auto, auto, auto, auto, auto),
      stroke: none,
      align: (left, right, right, right, right),
      inset: (x: 0.45em, y: 0.3em),
      table.hline(),
      table.header([*128 tokens, ms*], [*per-step*], [*layer*], [*mega*], [*mega vs layer*]),
      table.hline(stroke: 0.5pt),
      [2080 Ti (Turing)], [1.60], [1.39], [1.38], [−1%],
      [A500 (Ampere)], [4.20], [4.01], [3.93], [−2%],
      [4070 Laptop (Ada)], [2.42], [1.97], [1.93], [−2%],
      [RTX 5000 Ada], [0.95], [0.90], [0.85], [−6%],
      [L40S (Ada)], [0.82], [0.78], [0.74], [−5%],
      [PRO 5000 Blackwell], [*0.74*], [0.82], [0.78], [−5%],
      table.hline(),
    )
    #note[Julia-1, Evaluation 2 build. Launches per request: per-step 125, layer kernel 37, megakernel 15.]
  ],
  [
    #set text(size: 16pt)
    - The megakernel runs *the same phases with the same tiles* as the layer kernel. The only difference is 22 fewer launches, so the gap measures launch boundaries alone.
    - Each removed boundary is worth *about 2 µs* (0.04–0.08 ms over 22). Queued launches already overlap, and a grid barrier (about 1 µs) takes the boundary's place.
    - From 512 tokens up the GPU is busy with math and the gap disappears.
  ],
)

== Does the megakernel keep its advantage on newer GPUs?

#grid(
  columns: (1.2fr, 1fr),
  gutter: 1.2em,
  [
    #set text(size: 11pt)
    #let gpus = ([2080 Ti], [A500], [4070 L], [5000 Ada], [L40S], [Blackwell])
    #lq.diagram(
      width: 100%,
      height: 6.8cm,
      ylim: (0.6, 1.5),
      ylabel: [Megakernel time ÷ per-step time],
      xaxis: (ticks: gpus.enumerate(), subticks: none),
      legend: (position: left + top),
      lq.bar(range(6), (0.86, 0.94, 0.80, 0.89, 0.90, 1.05), offset: -0.18, width: 0.34, base: 0.6, fill: teal, label: [128 tokens]),
      lq.bar(range(6), (1.00, 1.39, 0.96, 1.06, 1.07, 1.21), offset: 0.18, width: 0.34, base: 0.6, fill: teal.lighten(55%), label: [512 tokens]),
      lq.plot((-0.5, 5.5), (1, 1), color: black, mark: none, stroke: (dash: "dashed")),
    )
    #note[Below 1: the megakernel is faster. Julia-1, Evaluation 2 build; Blackwell is the RTX PRO 5000.]
  ],
  [
    #set text(size: 15pt)
    *No.* On Blackwell, per-step kernels win even at 128 tokens.
    #table(
      columns: (auto, auto, auto),
      stroke: none,
      align: (left, right, right),
      inset: (x: 0.4em, y: 0.28em),
      table.hline(),
      table.header([*512 tokens*], [*5000 Ada*], [*Blackwell*]),
      table.hline(stroke: 0.5pt),
      [per-step: idle per launch], [1.4 µs], [0.7 µs],
      [per-step kernel time], [1.07 ms], [0.98 ms],
      [megakernel kernel time], [1.16 ms], [1.24 ms],
      table.hline(),
    )
    #note[From Nsight Systems timelines.]
    - Blackwell has half the launch gap to remove. The megakernel's own costs (grid barriers, a fixed tile plan) don't shrink.
    - The same thing happens with better kernels: with the new GEMMs, per-step beats the megakernel on the A500 too (2.95 vs 3.82 ms).
  ],
)

== Sequence lengths, batch sizes and request streams

#grid(
  columns: (1fr, 1fr),
  gutter: 1.5em,
  [
    #set text(size: 16pt)
    - *Every backend* is timed at 128–1024 tokens, with 1 and 5 inputs per call (one pass, or one at a time).
    - *Request streams:* the 2,000 real typed-decision questions (mixed lengths, about 300 tokens), queued and joined into batches of up to N rows (`--batch-rows`).
    - Throughput grows with batch size until the GPU is full; the cost is the wait for the batch.
    - *GLiDE on the L40S:* 3.29 → 1.58 ms per question. Our weak spot is 5 short inputs: 4.08 vs 3.55 ms for compile + Graphs at 128 tokens.
  ],
  [
    #set text(size: 11pt)
    #let gpus = ([A500], [2080 Ti], [RTX 5000 Ada], [L40S])
    #lq.diagram(
      width: 100%,
      height: 6.5cm,
      yscale: "log",
      ylim: (0.1, 10),
      ylabel: [GPU ms per request],
      xaxis: (ticks: gpus.enumerate(), subticks: none),
      legend: (position: right + top),
      lq.bar(range(4), (6.51, 1.86, 0.944, 0.908), offset: -0.2, width: 0.4, base: 0.1, fill: luma(180), label: [One at a time]),
      lq.bar(range(4), (4.27, 0.858, 0.330, 0.264), offset: 0.2, width: 0.4, base: 0.1, fill: teal, label: [Best batch]),
    )
    #note[Julia-1, per-step kernels, the 2,000 questions: 1.5× (A500) to 3.4× (L40S). Same answers batched or not.]
  ],
)

== A bigger model: GLiDE-0.4B
#v(1em)
#{
  set text(size: 15pt)
  align(center, table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    stroke: none,
    align: (left, right, right, right, right, right, right),
    inset: (x: 0.5em, y: 0.28em),
    table.hline(),
    table.header([*GPU ms per forward*], table.cell(colspan: 3, align: center)[*RTX A500 (600 MHz)*], table.cell(colspan: 3, align: center)[*L40S*]),
    [], [128], [512], [1024], [128], [512], [1024],
    table.hline(stroke: 0.5pt),
    [`torch.compile` + Graphs], [15.43], [64.02], [138.11], [2.21], [3.94], [7.07],
    [per-step kernels], [*14.44*], [*50.05*], [*98.99*], [*1.73*], [*3.48*], [*6.14*],
    [layer kernel], [17.25], [56.67], [114.73], [1.85], [4.03], [6.51],
    [megakernel], [17.11], [57.14], [115.15], [1.88], [4.08], [6.44],
    [roofline floor], [9.28], [37.95], [78.13], [1.06], [1.54], [3.16],
    table.hline(stroke: 0.5pt),
    [best over compile + Graphs], [1.07×], [1.28×], [1.40×], [1.27×], [1.13×], [1.15×],
    table.hline(),
  ))
}
#v(2em)
#set text(size: 16pt)
#[
  #set list(spacing: 1em)
- Ettin-400M backbone (hidden 1024, 28 layers); better than Julia-1 on JevBench (180 vs 111 of 231). FP16 holds with the residual stream scaled by ¼.

- *Why the speedup is smaller:* we save PyTorch about the same 0.4–0.9 ms per forward as on Julia-1, but GLiDE does 7.5× the work per token, mostly large GEMMs where cuBLAS is already good.

- Per-step leads everywhere: the persistent kernels get only 4-warp tiles and spill registers, so their GEMMs are 10-12% slower, more than the launch gaps they remove.
]

== Better GEMMs and autotuning

#grid(
  columns: (1fr, 1fr),
  gutter: 1.2em,
  [
    #set text(size: 15pt)
    #set list(spacing: 2em)
    - *GEMMs rebuilt along CUTLASS's lines:* multistage `cp.async` pipeline, 7 tile shapes up to 256 × 128, split-K, epilogue fusion kept. Now level with cuBLAS from 256 rows up (one GLiDE layer's GEMMs at 1024 tokens: 5.48 → 3.56 ms on the A500).
    - *Back-ported to Julia-1* (A500): per-step −30% at 128 tokens, −16% at 1024; now the fastest path at every length.
    - *Autotuning:* the tile rules were fitted on the A500's 16 SMs, so on first load the engine times each GEMM's configurations on the GPU it runs on and caches the winners (about 47 s on the L40S, once). GLiDE on the L40S: −20% at 256 and 512 tokens.
    - *Limit:* GEMMs are tuned alone at full clock; whole forwards run power-capped, so 1024 tokens got 2% slower.
  ],
  [
    #set text(size: 11pt)
    #let n = (128, 256, 512, 768, 1024)
    #lq.diagram(
      width: 100%,
      height: 7cm,
      xlabel: [Tokens per input],
      ylabel: [GPU ms per forward (GLiDE, L40S)],
      xaxis: (ticks: n),
      legend: (position: left + top),
      lq.plot(n, (2.208, 2.583, 3.944, 5.383, 7.071), color: luma(150), mark: "s", label: [`torch.compile` + Graphs]),
      lq.plot(n, (1.769, 2.633, 4.328, 5.406, 6.005), color: teal, mark: "o", stroke: (dash: "dashed"), label: [per-step, built-in rule]),
      lq.plot(n, (1.732, 2.094, 3.484, 4.756, 6.136), color: teal, mark: "o", label: [per-step, tuned]),
    )
  ],
)

== Evaluation 2 questions and our answers

#grid(
  columns: (1.5fr, 1fr),
  gutter: 1em,
  [
    #set text(size: 15pt)
    #set list(spacing: 2em)
    - *Megakernel vs layer kernel:* only launch boundaries, about 2 µs each.
    - *TensorRT, ONNX Runtime:* 1.18–1.49× faster than TensorRT, ONNX Runtime is slower than torch.compile + graphs.
    - *Lengths, batches, streams:* 128–1024 tokens, batch 1 and 5 covered.
    - *Megakernel on Blackwell:* Per-step kernels win.
    - *Attention, window size:* Same accuracy, ±64 is best.
    - *Speedup breakdown:* Covered in the previous slides: each step measured on its own.
  ],
  [
    #set text(size: 14pt)
    #align(center, table(
      columns: (auto, auto, auto, auto),
      stroke: none,
      align: (left, right, right, right),
      inset: (x: 0.5em, y: 0.32em),
      table.hline(),
      table.header([*ms*], [*128*], [*512*], [*1024*]),
      table.hline(stroke: 0.5pt),
      [ONNX Runtime], [6.57], [30.70], [86.80],
      [compile + Graphs], [4.01], [11.77], [28.62],
      [TensorRT], [3.37], [9.87], [19.58],
      [*ours*], [*2.86*], [*7.38*], [*13.15*],
      table.hline(),
    ))
    #note[Julia-1, one request, A500 at 1005 MHz. ORT and TensorRT: FP16, same network, within FP32 tolerance.]
  ],
)

= Lessons

== Lessons learned and future scope

#set text(size: 16pt)
#grid(
  columns: (1.15fr, 1fr),
  gutter: 1.5em,
  [
    *Lessons learned*
    + *Overhead is the easy win, and it is fixed.* We save PyTorch about 0.4-0.9 ms per forward. That is 1.5× on a small model, 1.15-1.3× on a larger one.
    + *Fewer launches is not automatically faster.* A launch boundary costs about 2 µs. The megakernel loses on Blackwell and against better per-step kernels.
    + *For bigger models the GEMM decides.* Matching cuBLAS took a CUTLASS-style pipeline, and back-porting it gave Julia-1 30%.
    + *Performance penalties don't transfer between GPUs:* measure on each one, under realistic clocks.
    + *Measurement needs care:* laptop power profiles (−35%), a shared server GPU and heat each corrupted runs. Only same-session A/B comparisons are trustworthy.
  ],
  [
    *Future scope*
    - Stream-K for short inputs: our GEMMs use only about 70% of the L40S's memory bandwidth at 128 tokens.
    - CUDA Graph capture of the per-step path (about 10% idle at 128 tokens).
    - FP8 weights on Ada and newer, with an accuracy check.
    - Autotune over whole forward passes.
    - 128-column tiles in Julia-1's persistent kernels.
    - Make a modular compiler and library that can fit on other models and compute-backends.
  ],
)

#focus-slide[
  #text(size: 60pt)[*Thank you*]

  #text(size: 22pt)[github.com/kushagra1310/megaLaya]
]
