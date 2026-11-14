"""Step 3: layer-fused kernels, one persistent launch per encoder layer (kernels/julia-cuda,
`--layer-fused`), and its per-step kernels as a reference point (`unfused`).

julia-cuda is f16 storage and GEMM operands with f32 accumulation on every GPU (Turing has no
BF16), so `dtype` is ignored. julia-cuda has no attention mask: it runs each row's real tokens
(the attention mask's), unpadded. That's right for real requests (check, eval), but at bench's
fixed shapes the PyTorch steps compute all N positions of a padded row, and the longest
typed-decisions request is ~600 tokens, so at N = 1024 julia-cuda would do about half the work.
With `pad_to_shape` (bench sets it) julia-cuda runs every row at the batch's full N, pad tokens
included: the same work, logits not meaningful. The B rows of a batch are queued on the GPU back
to back and waited for once (julia_cuda::Engine::run): B forward passes. The `-batch` backends
(`FusedBatch`, `UnfusedBatch`) run the B rows as one forward pass instead, concatenated
(julia-cuda's batch_concat, up to BATCH_ROWS rows), as a padded [B, N] batch runs in PyTorch.

`prepare` copies a batch's inputs to the host once; a call then uploads the token ids, runs the
forward pass, and copies the logits back (so it returns synchronized). `gpu_ms` collects
julia-cuda's own CUDA-event time per call (embed to logits, summed over the rows), next to the
events bench records around the call.
"""

from collections import OrderedDict

import numpy as np
import torch

from megalaya.core import julia_cuda


class _Host:
    """A batch's inputs as julia-cuda takes them: concatenated rows, unpadded unless `pad`."""

    def __init__(self, batch, pad=False):
        lens = batch["attention_mask"].sum(1).cpu().numpy()
        if pad:
            lens[:] = batch["input_ids"].shape[1]
        self.pad = pad
        k = batch["marker_mask"].sum(1).cpu().numpy()
        ids, pos = batch["input_ids"].cpu().numpy(), batch["marker_pos"].cpu().numpy()
        self.ids = np.ascontiguousarray(np.concatenate([ids[i, :n] for i, n in enumerate(lens)]), np.uint32)
        self.markers = np.ascontiguousarray(np.concatenate([pos[i, :n] for i, n in enumerate(k)]), np.uint32)
        self.lens, self.n_markers = lens.astype(np.uintp), k.astype(np.uintp)
        self.qtypes = batch["qtype"].cpu().numpy().astype(np.uint32)
        self.shape = tuple(batch["marker_pos"].shape)
        self.rows = np.repeat(np.arange(len(k)), k)
        self.cols = np.concatenate([np.arange(n) for n in k])
        self.device = batch["input_ids"].device
        self.keep = batch["input_ids"]  # holds the id the cache is keyed on


class Fused:
    PATH = 1  # julia_cuda_run's `path`: 0 per-step, 1 layer kernel, 2 megakernel

    def __init__(self, engine, dtype=torch.bfloat16):
        self.jc = julia_cuda.engine()
        self.prepared = OrderedDict()
        self.gpu_ms = []
        self.pad_to_shape = False

    def host(self, batch):
        key = id(batch["input_ids"])
        h = self.prepared.get(key)
        if h is None or h.keep is not batch["input_ids"] or h.pad != self.pad_to_shape:
            h = self.prepared[key] = _Host(batch, self.pad_to_shape)
            while len(self.prepared) > 64:  # eval prepares every batch once
                self.prepared.popitem(last=False)
        return h

    def prepare(self, batch):
        self.host(batch)

    def __call__(self, batch):
        h = self.host(batch)
        logits, ms = self.jc.run(h.ids, h.lens, h.markers, h.n_markers, h.qtypes, self.PATH)
        self.gpu_ms.append(float(ms.sum()))
        out = np.full(h.shape, -1e4, dtype=np.float32)  # the model's fill for padding markers
        out[h.rows, h.cols] = logits
        return torch.from_numpy(out).to(h.device)


class Unfused(Fused):
    """julia-cuda's per-step kernels: every step its own launch (124 per forward at B = 1)."""

    PATH = 0


# Rows a concatenated batch may have: B = 5 at N = 1024, padded (bench), is 5120.
BATCH_ROWS = 8192


class _Batched:
    """A batch's rows concatenated into one forward pass (julia_cuda_configure batch_concat,
    julia_cuda_set_batch_rows). The engine is shared by every julia-cuda backend in the process
    (julia_cuda.engine()), so batch_concat is set for each call and the other backends' options
    put back after it: host-side flags; the batch rows are only reallocated the first time."""

    def __call__(self, batch):
        self.jc.set_batch_rows(BATCH_ROWS)
        before = dict(self.jc.options)
        self.jc.configure(**{**before, "batch_concat": True})
        try:
            return super().__call__(batch)
        finally:
            self.jc.configure(**before)


class FusedBatch(_Batched, Fused):
    """The layer kernel on a batch's rows concatenated: one forward pass per batch."""


class UnfusedBatch(_Batched, Unfused):
    """The per-step kernels on a batch's rows concatenated: one forward pass per batch."""
