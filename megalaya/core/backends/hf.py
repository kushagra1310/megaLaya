"""Step 1: Julia's own runtime (HF ModernBERT + decision head), BF16 autocast, eager."""

import torch


class HF:
    def __init__(self, engine, dtype=torch.bfloat16):
        self.model, self.dtype = engine.model, dtype

    def prepare(self, batch):
        pass

    @torch.inference_mode()
    def __call__(self, batch):
        with torch.autocast("cuda", dtype=self.dtype):
            return self.model(**batch)
