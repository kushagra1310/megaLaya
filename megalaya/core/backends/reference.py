"""The op-by-op spec in megalaya/checks/reference.py, eager. Correctness oracle, not a timed step."""

import torch

from megalaya.checks.reference import Reference


class ReferenceBackend:
    def __init__(self, engine, dtype=torch.bfloat16):
        self.ref = Reference(engine.model, dtype)

    def prepare(self, batch):
        pass

    def __call__(self, batch):
        return self.ref(**batch)
