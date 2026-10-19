"""The four steps of the proposal, plus the op-by-op reference, behind one interface.

backend = BACKENDS[name](engine, dtype)
backend.prepare(batch)   # once per shape: capture / allocate / pack weights
scores = backend(batch)  # [B, K] FP32 option logits, asynchronous on the current stream
"""

from .fused import Fused
from .graphs import Graphs
from .hf import HF
from .mega import Mega
from .reference import ReferenceBackend

BACKENDS = {"hf": HF, "graphs": Graphs, "fused": Fused, "mega": Mega, "reference": ReferenceBackend}
STEPS = {"hf": 1, "graphs": 2, "fused": 3, "mega": 4}  # proposal Table 1
