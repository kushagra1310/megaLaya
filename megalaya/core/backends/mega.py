"""Step 4: the megakernel, the embedding and every encoder layer in one persistent launch
(kernels/julia-cuda, `--mega`), with the marker-only head as in step 3.

Same host interface as step 3 (see fused.py); only the encoder path differs. Needs a julia-cuda
library built from a commit whose C API takes path 2 (opt/capi-mega or later): with an older library
`Engine.run` raises instead of silently running the layer kernel. Untested on a GPU. Must match megalaya.checks.reference.
"""

import os

import torch

from .fused import Fused, _Batched


class Mega(Fused):
    PATH = 2
    # Preload the megakernel's weights (julia_cuda_configure); MEGALAYA_MEGA_PRELOAD=1 turns it on.
    PRELOAD = False

    def __init__(self, engine, dtype=torch.bfloat16):
        super().__init__(engine, dtype)
        if self.PRELOAD or os.environ.get("MEGALAYA_MEGA_PRELOAD") == "1":
            self.jc.configure(preload=True)


class MegaBatch(_Batched, Mega):
    """The megakernel on a batch's rows concatenated: one launch for the encoder per batch, then
    the head's launches per request (the head inside the megakernel is per request)."""


class MegaHead(Mega):
    """The megakernel with the head folded in (julia_cuda_run path 3); needs opt/capi-more."""

    PATH = 3
