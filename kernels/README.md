# kernels/

CUDA / ThunderKittens sources for steps 3 and 4. Nothing here is built yet.

```
common/        weight packing, tile helpers, cp.async / mbarrier / TMA wrappers per arch
layer_fused/   step 3: one persistent launch per encoder layer (weeks 3-4)
megakernel/    step 4: all layers + head in one persistent launch (weeks 5-7)
```

## Contract

Each step is a PyTorch C++/CUDA extension behind the backend interface in
`megalaya/core/backends/` (`fused.py`, `mega.py`):

```
scores = backend({input_ids [B,N] i64, attention_mask [B,N] i64, marker_pos [B,K] i64,
                  marker_mask [B,K] bool, qtype [B] i64})      # -> [B,K] f32, K = 20
```

- Numerics: the target is `megalaya/checks/reference.py` (BF16 GEMM operands, FP32 accumulate,
  FP32 LayerNorm / RoPE / residual). `python -m megalaya.checks.check --backends <step>` must pass
  before any timing.
- Weights: pack once at backend construction from `engine.model.state_dict()`, using the
  key names in `Reference.__init__`. Layout is the kernel's choice: pre-tiled, layer-contiguous
  so step 4 can prefetch layer L+1 as one stream.
- Shapes: N in {128, 512, 1024}, d = 384, head_dim = 64, ff = 1152. Everything is a
  multiple of 64.
- Arch: sm_80 / sm_86 / sm_89 use cp.async + mbarrier; sm_90 / sm_120 add TMA; sm_75
  (Turing) is FP16 with plain loads.

## Build

The toolkit is in the venv: the `kernels` dependency group (installed by plain `uv sync`)
pulls NVIDIA's CUDA 13.2 pip wheels (nvcc, cccl, crt, cudart) and ninja.
`megalaya.forward.env.cuda_home()` points at it, so set `CUDA_HOME` from it before
`torch.utils.cpp_extension.load` (JIT, `TORCH_CUDA_ARCH_LIST` set to the local arch).
The system nvcc (Ubuntu's 12.0) is too old, and torch extensions need nvcc's major
version to match torch's CUDA (13).

Compile to SASS for the target arch (`TORCH_CUDA_ARCH_LIST="8.6"`, not `8.6+PTX`). The
binaries then run on drivers back to CUDA 13.0 (the dev box runs driver 580 / 13.0). PTX
would need a driver that knows 13.2. A cp.async test kernel built this way runs on the
RTX A500.

ThunderKittens goes in as a git submodule under `kernels/third_party/` (week 3).
