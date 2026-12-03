"""The four steps of the proposal, the baselines and the op-by-op reference, behind one interface.

backend = BACKENDS[name](engine, dtype)
backend.prepare(batch)   # once per shape: capture / allocate / pack weights
scores = backend(batch)  # [B, K] FP32 option logits, asynchronous on the current stream
"""

from .baselines import Compiled, CompiledGraphs, GraphsBF16, HFBF16
from .fused import Fused, FusedBatch, Unfused, UnfusedBatch
from .graphs import Graphs
from .hf import HF
from .mega import Mega, MegaBatch, MegaHead
from .onnx import ORT, TensorRT
from .reference import ReferenceBackend

BACKENDS = {"hf": HF, "graphs": Graphs, "fused": Fused, "mega": Mega, "mega-head": MegaHead, "reference": ReferenceBackend,
            "unfused": Unfused, "unfused-batch": UnfusedBatch, "fused-batch": FusedBatch, "mega-batch": MegaBatch,
            "hf-bf16": HFBF16, "graphs-bf16": GraphsBF16, "compile": Compiled,
            "compile-graphs": CompiledGraphs, "ort": ORT, "tensorrt": TensorRT}
# vendor runtimes (backends/onnx.py, optional dependencies): run by name, not in the default ladder
VENDOR = ["ort", "tensorrt"]
STEPS = {"hf": 1, "graphs": 2, "fused": 3, "mega": 4}  # proposal Table 1
BASELINES = ["hf-bf16", "graphs-bf16", "compile", "compile-graphs"]  # backends/baselines.py
# julia-cuda's per-step kernels: step 3's own reference point (same kernels, one launch per step)
UNFUSED = ["unfused"]
# julia-cuda with a batch's rows concatenated into one forward pass (same as the others at B = 1)
BATCHED = ["unfused-batch", "fused-batch", "mega-batch"]
LADDER = ["hf", "graphs", *BASELINES, *UNFUSED, "fused", "mega", "mega-head", *BATCHED]  # column order in tables and plots

# GLiDE-0.4B (MEGALAYA_MODEL=glide, megalaya/core/model.py): its own backends under the same names
# (no mega-head: GLiDE's readout runs after the megakernel; no hf-bf16 / graphs-bf16: GLiDE's
# weights are bf16 already, so those are hf and graphs).
from megalaya.core.model import GLIDE  # noqa: E402

if GLIDE:
    from . import glide as _glide

    BACKENDS = _glide.BACKENDS
    BASELINES = _glide.BASELINES
    LADDER = [b for b in LADDER if b in BACKENDS and b != "reference"]
