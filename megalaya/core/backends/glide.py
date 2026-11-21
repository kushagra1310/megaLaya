"""GLiDE-0.4B's backends (MEGALAYA_MODEL=glide), behind the interface of the package's __init__:
backend(batch) -> [B, 255] fp32 readout logits for a megalaya.core.inputs.glide_fixed_batches batch
(input_ids and padding, left-padded; marker_mask marks each question's options).

hf              step 1: GLiDE's network as its runtime runs it (`glide.Glide.network`: HF ModernBERT
                + the readout, weights and compute in bf16 as shipped, SDPA attention), eager
compile         torch.compile (inductor, max-autotune, no CUDA graphs) of the same network
compile-graphs  torch.compile mode="max-autotune": autotuned kernels replayed as CUDA graphs
graphs          step 2: the eager network captured once per shape into a CUDA graph (masks built
                on the device during capture, as Julia's step 2)
reference       megalaya/checks/glide_reference.py in bf16 (the op-by-op spec; not timed)
unfused, fused, mega            julia-cuda's GLiDE build (libglide_cuda): per-step kernels, the layer
                                kernel, the megakernel, one row after another
unfused-batch, fused-batch, mega-batch
                                the same with a batch's rows concatenated into one forward pass

GLiDE stores its weights in bf16, so Julia's hf-bf16 / graphs-bf16 baselines (bf16 copies of fp32
weights) are hf and graphs here. julia-cuda runs f16 storage and operands with f32 accumulation,
`dtype` aside; with `pad_to_shape` (bench sets it) it runs every row at the batch's full N, its left
pad tokens included, as the PyTorch backends compute all N positions (logits not meaningful then).
"""

from collections import OrderedDict

import numpy as np
import torch

from megalaya.core import julia_cuda

from .graphs import _device_masks


class HF:
    def __init__(self, engine, dtype=torch.bfloat16):
        self.net = engine.network

    def prepare(self, batch):
        pass

    @torch.inference_mode()
    def __call__(self, batch):
        return self.net(batch["input_ids"], batch["padding"]).float()


class Graphs(HF):
    def __init__(self, engine, dtype=torch.bfloat16):
        super().__init__(engine, dtype)
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()  # one pool for every shape, as Julia's step 2

    @staticmethod
    def key(batch):
        return tuple((k, tuple(v.shape)) for k, v in sorted(batch.items()))

    @torch.inference_mode()
    def prepare(self, batch):
        if self.key(batch) in self.graphs:
            return
        static = {k: v.clone() for k, v in batch.items()}
        # HF builds the sliding-window mask on the host and copies it over, which can't be
        # captured: the same on-device mask builder as Julia's step 2, during capture only
        encoder = self.net.model
        encoder._update_attention_mask = _device_masks(encoder)
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):  # warm up the allocator and cuBLAS outside the capture
                    HF.__call__(self, static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                out = HF.__call__(self, static)
        finally:
            del encoder._update_attention_mask
        self.graphs[self.key(batch)] = (graph, static, out)

    @torch.inference_mode()
    def __call__(self, batch):
        graph, static, out = self.graphs[self.key(batch)]
        for k, v in batch.items():
            static[k].copy_(v, non_blocking=True)
        graph.replay()
        return out


class Compiled(HF):
    MODE = "max-autotune-no-cudagraphs"

    def __init__(self, engine, dtype=torch.bfloat16):
        super().__init__(engine, dtype)
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 16)
        self.net = torch.compile(self.net, mode=self.MODE, dynamic=False)
        self.compiled = set()

    def prepare(self, batch):
        key = Graphs.key(batch)
        if key not in self.compiled:  # compile + autotune this shape outside the timed loop
            for _ in range(3):
                self(batch)
            torch.cuda.synchronize()
            self.compiled.add(key)


class CompiledGraphs(Compiled):
    MODE = "max-autotune"


class Reference:
    def __init__(self, engine, dtype=torch.bfloat16):
        from megalaya.checks.glide_reference import GlideReference
        from megalaya.core import glide

        net = engine.network
        sd = {"model." + k: v for k, v in net.model.state_dict().items()}
        sd["readout.weight"] = net.readout.weight
        self.ref = GlideReference(sd, glide.encoder_config(), dtype=dtype)

    def prepare(self, batch):
        pass

    def __call__(self, batch):
        return self.ref(batch["input_ids"], batch["padding"])


class _Host:
    """A batch as julia-cuda takes it: each row's tokens (the real ones, or all n with `pad`)
    concatenated, its readout row (the one before [SEP]: n - 2 of the tokens it runs)."""

    def __init__(self, batch, pad=False):
        ids, padding = batch["input_ids"].cpu().numpy(), batch["padding"].cpu().numpy()
        b, n = ids.shape
        lens = np.full(b, n) if pad else padding.sum(1)
        self.pad = pad
        self.ids = np.ascontiguousarray(np.concatenate([ids[i, n - l :] for i, l in enumerate(lens)]), np.uint32)
        self.lens = lens.astype(np.uintp)
        self.markers = (lens - 2).astype(np.uint32)
        self.n_markers = np.ones(b, dtype=np.uintp)
        self.qtypes = np.zeros(b, dtype=np.uint32)
        self.device = batch["input_ids"].device
        self.keep = batch["input_ids"]  # holds the id the cache is keyed on


class Fused:
    PATH = 1  # julia_cuda_run's `path`: 0 per-step, 1 layer kernel, 2 megakernel

    def __init__(self, engine, dtype=torch.bfloat16):
        self.jc = julia_cuda.glide_engine()
        self.prepared = OrderedDict()
        self.gpu_ms = []
        self.pad_to_shape = False

    def host(self, batch):
        key = id(batch["input_ids"])
        h = self.prepared.get(key)
        if h is None or h.keep is not batch["input_ids"] or h.pad != self.pad_to_shape:
            h = self.prepared[key] = _Host(batch, self.pad_to_shape)
            while len(self.prepared) > 64:
                self.prepared.popitem(last=False)
        return h

    def prepare(self, batch):
        self.host(batch)

    def __call__(self, batch):
        h = self.host(batch)
        logits, ms = self.jc.run(h.ids, h.lens, h.markers, h.n_markers, h.qtypes, self.PATH)
        self.gpu_ms.append(float(ms.sum()))
        return torch.from_numpy(logits.reshape(len(h.lens), -1)).to(h.device)


class Unfused(Fused):
    PATH = 0


class Mega(Fused):
    PATH = 2


# Rows a concatenated batch may have: B = 5 at N = 1024, padded (bench). The split-K scratch grows
# with it (about 4 · rows · 5248 floats), so no more than needed on a 4 GB GPU.
BATCH_ROWS = 5120


class _Batched:
    """A batch's rows concatenated into one forward pass (batch_concat); the shared engine's other
    options are put back after each call, as Julia's -batch backends do."""

    def __call__(self, batch):
        self.jc.set_batch_rows(BATCH_ROWS)
        before = dict(self.jc.options)
        self.jc.configure(**{**before, "batch_concat": True})
        try:
            return super().__call__(batch)
        finally:
            self.jc.configure(**before)


class FusedBatch(_Batched, Fused):
    pass


class UnfusedBatch(_Batched, Unfused):
    pass


class MegaBatch(_Batched, Mega):
    pass


BACKENDS = {"hf": HF, "graphs": Graphs, "compile": Compiled, "compile-graphs": CompiledGraphs,
            "reference": Reference, "unfused": Unfused, "fused": Fused, "mega": Mega,
            "unfused-batch": UnfusedBatch, "fused-batch": FusedBatch, "mega-batch": MegaBatch}
BASELINES = ["compile", "compile-graphs"]
