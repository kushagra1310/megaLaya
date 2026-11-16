"""The four steps of the proposal, the baselines and the op-by-op reference, behind one interface.

backend = BACKENDS[name](engine, dtype)
backend.prepare(batch)   # once per shape: capture / allocate / pack weights
scores = backend(batch)  # [B, K] FP32 option logits, asynchronous on the current stream
"""

from .baselines import Compiled, CompiledGraphs, GraphsBF16, HFBF16
from .fused import Fused, FusedBatch, Unfused, UnfusedBatch
from .graphs import Graphs
from .hf import HF
from .mega import Mega, MegaHead
from .reference import ReferenceBackend

BACKENDS = {"hf": HF, "graphs": Graphs, "fused": Fused, "mega": Mega, "mega-head": MegaHead, "reference": ReferenceBackend,
            "unfused": Unfused, "unfused-batch": UnfusedBatch, "fused-batch": FusedBatch,
            "hf-bf16": HFBF16, "graphs-bf16": GraphsBF16, "compile": Compiled,
            "compile-graphs": CompiledGraphs}
STEPS = {"hf": 1, "graphs": 2, "fused": 3, "mega": 4}  # proposal Table 1
BASELINES = ["hf-bf16", "graphs-bf16", "compile", "compile-graphs"]  # backends/baselines.py
# julia-cuda's per-step kernels: step 3's own reference point (same kernels, one launch per step)
UNFUSED = ["unfused"]
# julia-cuda with a batch's rows concatenated into one forward pass (same as the others at B = 1)
BATCHED = ["unfused-batch", "fused-batch"]
LADDER = ["hf", "graphs", *BASELINES, *UNFUSED, "fused", "mega", "mega-head", *BATCHED]  # column order in tables and plots
