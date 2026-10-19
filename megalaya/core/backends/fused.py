"""Step 3: layer-fused kernels (ThunderKittens), one persistent launch per encoder layer.

Not implemented yet: see kernels/README.md (weeks 3-4). The backend loads the compiled
extension and runs the 22 layer kernels plus the head; it must match megalaya.checks.reference.
"""

import torch


class Fused:
    def __init__(self, engine, dtype=torch.bfloat16):
        raise NotImplementedError("step 3 (layer-fused TK kernels) is not built yet; see kernels/README.md")
