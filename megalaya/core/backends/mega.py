"""Step 4: the megakernel, the embedding and every encoder layer in one persistent launch
(kernels/julia-cuda, `--mega`), with the marker-only head as in step 3.

Same host interface as step 3 (see fused.py); only the encoder path differs. Needs a julia-cuda
library built from a commit whose C API takes path 2 (opt/capi-mega or later): with an older library
`Engine.run` raises instead of silently running the layer kernel. Untested on a GPU. Must match megalaya.checks.reference.
"""

from .fused import Fused


class Mega(Fused):
    PATH = 2
