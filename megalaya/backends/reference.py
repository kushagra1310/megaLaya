"""The op-by-op spec in megalaya/reference.py, eager. Correctness oracle, not a timed step."""

import torch

from ..reference import Reference


class ReferenceBackend:
    def __init__(self, engine, dtype=torch.bfloat16):
        self.ref = Reference(engine.model, dtype)

    def prepare(self, batch):
        pass

    def __call__(self, batch):
        return self.ref(**batch)
