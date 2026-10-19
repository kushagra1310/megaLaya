"""Baselines for the primary eval: what a PyTorch user gets without writing kernels.

Step 1 is Julia's runtime as shipped. Its weights are FP32 and BF16 autocast re-casts every
weight matrix on every call: ~460 copy kernels, about half the GPU time at N = 128 on an
RTX A500. Steps 3-4 have to beat these, not only step 1:

hf-bf16         step 1 with the linear weights stored in BF16 once. Autocast would cast them to
                the same values, so the outputs match step 1; only the copies go away.
graphs-bf16     step 2 over the same BF16 weights
compile         torch.compile (inductor, max-autotune, no CUDA graphs) over the BF16 weights
compile-graphs  torch.compile mode="max-autotune": autotuned kernels replayed as CUDA graphs

LayerNorm weights, the embedding and the residual stream stay FP32 in all of them, as in step 1.
"""

import copy
import types
from functools import cache

import torch
from torch import nn

from .graphs import Graphs, _device_masks
from .hf import HF


def _structural_copy(model):
    """A new module tree that shares every parameter and buffer with `model`."""
    memo = {id(t): t for t in (*model.parameters(), *model.buffers())}
    return copy.deepcopy(model, memo)


@cache
def bf16_weights(model):
    """`model` with its linear weights (encoder, head, MHA in-projections) stored in BF16.

    The embedding and LayerNorm parameters are shared with `model`; only the ~91 MB of
    matmul weights are new. Cached so all baselines share one copy.
    """
    model = _structural_copy(model)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            m.weight = nn.Parameter(m.weight.detach().to(torch.bfloat16), requires_grad=False)
            if m.bias is not None:
                m.bias = nn.Parameter(m.bias.detach().to(torch.bfloat16), requires_grad=False)
        elif isinstance(m, nn.MultiheadAttention) and m.in_proj_weight is not None:
            m.in_proj_weight = nn.Parameter(m.in_proj_weight.detach().to(torch.bfloat16),
                                            requires_grad=False)
            if m.in_proj_bias is not None:
                m.in_proj_bias = nn.Parameter(m.in_proj_bias.detach().to(torch.bfloat16),
                                              requires_grad=False)
    return model


def _engine(model):
    return types.SimpleNamespace(model=model)


class HFBF16(HF):
    def __init__(self, engine, dtype=torch.bfloat16):
        if dtype != torch.bfloat16:
            raise NotImplementedError("BF16-weight baselines need BF16 tensor cores (sm_80+)")
        super().__init__(_engine(bf16_weights(engine.model)), dtype)


class GraphsBF16(Graphs):
    def __init__(self, engine, dtype=torch.bfloat16):
        if dtype != torch.bfloat16:
            raise NotImplementedError("BF16-weight baselines need BF16 tensor cores (sm_80+)")
        super().__init__(_engine(bf16_weights(engine.model)), dtype)


class Compiled(HF):
    MODE = "max-autotune-no-cudagraphs"

    def __init__(self, engine, dtype=torch.bfloat16):
        if dtype != torch.bfloat16:
            raise NotImplementedError("BF16-weight baselines need BF16 tensor cores (sm_80+)")
        model = _structural_copy(bf16_weights(engine.model))
        # HF builds the sliding-window mask on the host, which breaks the graph; same fix as step 2
        model.encoder._update_attention_mask = _device_masks(model.encoder)
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 16)
        super().__init__(_engine(torch.compile(model, mode=self.MODE, dynamic=False)), dtype)
        self.compiled = set()

    def prepare(self, batch):
        key = Graphs.key(batch)
        if key not in self.compiled:  # compile + autotune for this shape outside the timed loop
            for _ in range(3):
                self(batch)
            torch.cuda.synchronize()
            self.compiled.add(key)


class CompiledGraphs(Compiled):
    MODE = "max-autotune"
