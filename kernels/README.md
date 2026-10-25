# kernels/

Two inference engines for Julia-1, each its own repository, added here as git submodules
(`git submodule update --init` after cloning, or clone with `--recursive`):

```
julia-cuda/   GPU engine: CUDA kernels in Rust (cuda-oxide), host on cudarc (steps 3 and 4)
julia-rs/     CPU engine: Rust, AVX2 / AVX-VNNI; the f32 reference julia-cuda is checked against
```

## julia-cuda

[github.com/arnu515/julia-cuda](https://github.com/arnu515/julia-cuda). Two encoder paths:

- **per-step kernels** (default): every step of the forward pass is its own launch (embed, then
  qkv + RoPE, attention, wo, wi + GeGLU, wo_mlp per layer, then the head; 124 launches), with
  LayerNorms folded into the GEMMs and the residual / statistics / activations in their
  epilogues. Tag `unfused-reference`.
- **layer kernel** (`--layer-fused`, step 3): each encoder layer as one persistent cooperative
  launch, its five steps as phases with grid barriers in between. Tag `layer-kernel`.

Step 4 (one persistent kernel for all layers and the head) is next, in the same repository.

Numerics: f16 storage and GEMM operands, f32 accumulation, LayerNorm and softmax in f32 (Turing
has no BF16). Tensor-core `mma.sync` GEMMs and FlashAttention-2-style attention for sm_75
(Turing), sm_80, sm_89 (Ada) and sm_120 (Blackwell): one binary per tier.

On the 2000 typed-decisions questions, one request at a time, RTX 2080 Ti: 1.92 ms per request
on the GPU (per-step kernels) and 1.83 ms (layer kernel), against 23.2 ms for Julia's own
PyTorch runtime in fp16 and 6.28 ms with CUDA graphs on the same GPU; 1451 / 1450 correct, the
same answers as julia-rs f32 on 2000 / 1997 questions. Details in its README.

Interface: a binary, `julia-cuda MODEL_DIR --max-length 1024 --head-length 512 [--layer-fused]`,
reading julia-rs-format JSONL requests on stdin and writing results on stdout. `--check`
compares every step with julia-rs; `--time` times every kernel. Also a Rust library:
`julia_cuda::Engine` loads a checkpoint onto the GPU and runs requests (a batch queued back to
back), with a C interface (`libjulia_cuda-sm_<tier>.so`) that the harness loads with ctypes
(`megalaya/core/julia_cuda.py`; backends `fused` and `unfused`).

`scripts/julia_cuda.py fetch` puts the CLI and the library for this GPU's tier in
`kernels/julia-cuda/dist/`, from the CI run of the submodule's commit (needs a token that can read
Actions: `GITHUB_TOKEN` or `GITHUB_TOKEN_FILE`); `scripts/julia_cuda.py build` builds them in
julia-cuda's nix shell instead.

Build: inside its nix shell (`nix develop`), `make dist ARCH=75|80|89|120`
-> `dist/julia-cuda-sm_<arch>`. See its README.

## julia-rs

[github.com/arnu515/julia-rs](https://github.com/arnu515/julia-rs). Julia-1 on the CPU in fp32,
int16 or int8 (`--precision`), same JSONL interface. julia-cuda uses its checkpoint loader,
tokenizer and sequence builder, and its f32 outputs as the reference.

Build: `cargo build --release` (the nightly in its `rust-toolchain.toml`); needs AVX2, FMA,
F16C and BMI2 (and AVX-VNNI for `i16` / `i8`).

## Flame graphs of the Rust engines

`flame/` (`engine-flame`) runs either engine on typed-decisions requests and writes folded stacks:
for julia-cuda, the GPU time of every kernel per Rust call stack that launched it (julia-cuda's
`flame` hook: CUDA events around each launch), the counterpart of the torch.profiler GPU flame
graphs; for julia-rs, CPU samples of every thread (pprof's timer signal: no perf access needed).
`scripts/engine_flame.py` runs it and draws the SVGs with the same flamegraph.pl:

```sh
make -C kernels/flame ARCH=75                 # dist/engine-flame-sm_75 (nix; julia-cuda + julia-rs)
make -C kernels/flame cpu                     # dist/engine-flame (julia-rs only)
scripts/engine_flame.py julia-cuda --cpu      # runs/<gpu>/plots/flame_{gpu,cpu}_julia-cuda_{per-step,layer}.svg
scripts/engine_flame.py julia-rs --threads 6  # runs/<cpu>/plots/flame_cpu_julia-rs.svg
```

The drawn stacks fold rayon's and the iterators' plumbing into the engines' own frames (the
folded files in `runs/*/profiles/rust/` keep everything).

## CI

`.github/workflows/kernels.yml` builds `julia-cuda-sm_{75,80,89,120}`, `libjulia_cuda-sm_*.so` and `julia-rs`
on every push that changes `kernels/` and keeps each binary as an artifact of the run
(`chmod +x` after downloading).
