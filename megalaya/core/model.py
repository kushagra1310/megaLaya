"""Which model the harness runs: MEGALAYA_MODEL=julia (Julia-1, the default) or glide (GLiDE-0.4B).

Every step (env, check, bench, eval, flame graphs, nsys / ncu, roofline, plots, report, compare)
reads it, so `MEGALAYA_MODEL=glide <the same command>` runs that step on GLiDE:
- results go to runs/glide/<gpu>/ (megalaya.core.runs.ROOT is runs/glide), next to Julia's
  runs/<gpu>/, so compare and kernel_roofline cover every GPU of one model;
- the backends are GLiDE's (megalaya/core/backends/glide.py): its PyTorch network as shipped
  (bf16), with CUDA graphs and torch.compile, and julia-cuda's GLiDE build;
- the fixed-shape batches are GLiDE's own prompts (megalaya.core.inputs.glide_fixed_batches).
"""

import os

NAME = os.environ.get("MEGALAYA_MODEL", "julia")
if NAME not in ("julia", "glide"):
    raise SystemExit(f"MEGALAYA_MODEL={NAME!r}: julia or glide")
GLIDE = NAME == "glide"
TITLE = "GLiDE-0.4B" if GLIDE else "Julia-1"


def ckpt():
    """The pinned checkpoint module (megalaya.core.julia or megalaya.core.glide)."""
    from megalaya.core import glide, julia

    return glide if GLIDE else julia


def load_engine():
    """The model's own runtime: Julia's FastEngine, or GLiDE's `Glide` (bf16)."""
    return ckpt().load_engine()


def revision():
    return {f"{NAME}_revision": ckpt().REVISION}


def fixed_batches(engine, n, batch, count, device="cuda"):
    """`count` [batch, n] batches of real questions for the bench / check / profile steps."""
    from megalaya.core import inputs

    if GLIDE:
        return inputs.glide_fixed_batches(engine, n, batch, count, device)
    return inputs.fixed_batches(engine.tokenizer, n, batch, count, device)
