"""Step 4: the full megakernel, all layers and the decision head in one persistent launch
with cross-layer weight prefetching.

Not implemented yet: see kernels/README.md (weeks 5-7). Must match megalaya.checks.reference.
"""

import torch


class Mega:
    def __init__(self, engine, dtype=torch.bfloat16):
        raise NotImplementedError("step 4 (megakernel) is not built yet; see kernels/README.md")
