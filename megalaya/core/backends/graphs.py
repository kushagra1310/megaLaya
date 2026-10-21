"""Step 2: step 1's exact kernels, captured once per shape into a CUDA graph and replayed.

Only the launch overhead changes. HF builds the sliding-window mask on the host and copies it
over every call, which cannot be captured, so during capture the encoder uses an
equivalent on-device mask builder.
"""

import torch

from .hf import HF


def _device_masks(encoder):
    def update(attention_mask, output_attentions=False):
        dtype, n = encoder.dtype, attention_mask.shape[1]
        lowest = torch.finfo(dtype).min
        keys = attention_mask[:, None, None, :].bool().expand(-1, 1, n, n)
        full = torch.zeros(keys.shape, dtype=dtype, device=keys.device).masked_fill(~keys, lowest)
        idx = torch.arange(n, device=keys.device)
        window = (idx[None, :] - idx[:, None]).abs() <= encoder.config.local_attention // 2
        return full, full.masked_fill(~window, lowest)

    return update


class Graphs(HF):
    def __init__(self, engine, dtype=torch.bfloat16):
        super().__init__(engine, dtype)
        self.graphs = {}
        # one memory pool for every shape's graph: replays never overlap, so they can share
        # intermediates (only each graph's static inputs and outputs stay live); a private pool
        # per shape ran a 4 GB GPU out of memory over the eval's ~50 shapes
        self.pool = torch.cuda.graph_pool_handle()

    @staticmethod
    def key(batch):
        return tuple((k, tuple(v.shape)) for k, v in sorted(batch.items()))

    @torch.inference_mode()
    def prepare(self, batch):
        if self.key(batch) in self.graphs:
            return
        static = {k: v.clone() for k, v in batch.items()}
        encoder = self.model.encoder
        encoder._update_attention_mask = _device_masks(encoder)  # instance override
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):  # warm up allocator and cuBLAS handles off the capture
                    HF.__call__(self, static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                out = HF.__call__(self, static)
        finally:
            del encoder._update_attention_mask  # back to the class method for step 1
        self.graphs[self.key(batch)] = (graph, static, out)

    @torch.inference_mode()
    def __call__(self, batch):
        graph, static, out = self.graphs[self.key(batch)]
        for k, v in batch.items():
            static[k].copy_(v, non_blocking=True)
        graph.replay()
        return out
