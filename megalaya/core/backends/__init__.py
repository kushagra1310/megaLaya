"""The four steps of the proposal, the baselines and the op-by-op reference, behind one interface.

backend = BACKENDS[name](engine, dtype)
backend.prepare(batch)   # once per shape: capture / allocate / pack weights
scores = backend(batch)  # [B, K] FP32 option logits, asynchronous on the current stream
"""

from .baselines import Compiled, CompiledGraphs, GraphsBF16, HFBF16
from .fused import Fused
from .graphs import Graphs
from .hf import HF
from .mega import Mega
from .reference import ReferenceBackend

BACKENDS = {"hf": HF, "graphs": Graphs, "fused": Fused, "mega": Mega, "reference": ReferenceBackend,
            "hf-bf16": HFBF16, "graphs-bf16": GraphsBF16, "compile": Compiled,
            "compile-graphs": CompiledGraphs}
STEPS = {"hf": 1, "graphs": 2, "fused": 3, "mega": 4}  # proposal Table 1
BASELINES = ["hf-bf16", "graphs-bf16", "compile", "compile-graphs"]  # backends/baselines.py
LADDER = ["hf", "graphs", *BASELINES, "fused", "mega"]  # column order in tables and plots
