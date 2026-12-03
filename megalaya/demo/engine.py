"""EngineGlide: GLiDE-0.4B's own runtime (`glide.Glide`) with its network replaced by julia-cuda.

Everything around the network stays GLiDE's code: request parsing, prompt rendering, the
tokenizer (with its truncation), the softmax and the answer format. Only `Glide._logits`, the
token ids -> 255 readout logits step, runs on julia-cuda's GLiDE build (libglide_cuda), so
responses are interchangeable with GLiDE's runtime and its HTTP server works unchanged.

No PyTorch weights are loaded and PyTorch never touches the GPU: the engine holds the only copy
of the weights (f16, about 0.8 GB).

Batching: every question of every request in a call (GLiDE's server gathers concurrent requests
into one call) is one sequence. They are sorted longest first and run with `batch_concat`: rows
concatenated into as few forward passes as fit `batch_rows` rows and 32 sequences.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from megalaya.core import glide as glide_ckpt
from megalaya.core import julia_cuda

PATHS = {"per-step": 0, "layer": 1, "mega": 2, "auto": 4}
BATCH_ROWS = 8192  # rows per concatenated forward pass (the engine's buffers are sized for it)


def library():
    """libglide_cuda for GPU 0: $GLIDE_CUDA_LIB, else dist/'s build for this GPU's tier. Uses NVML
    for the compute capability, so PyTorch doesn't create a CUDA context of its own."""
    if os.environ.get("GLIDE_CUDA_LIB"):
        return Path(os.environ["GLIDE_CUDA_LIB"])
    import pynvml

    pynvml.nvmlInit()
    try:
        cap = pynvml.nvmlDeviceGetCudaComputeCapability(pynvml.nvmlDeviceGetHandleByIndex(0))
    finally:
        pynvml.nvmlShutdown()
    return julia_cuda.DIST / f"libglide_cuda-{julia_cuda.tier(cap)}.so"


def tokenizer(root, config, max_len):
    """GLiDE's EncoderTokenizer (glide.encoder.load's, without the weights), truncating at max_len."""
    from transformers import AutoTokenizer

    from glide.encoder import RENDER_DIR, EncoderTokenizer

    render = AutoTokenizer.from_pretrained(os.path.join(root, config.get("render_tokenizer") or RENDER_DIR))
    enc = AutoTokenizer.from_pretrained(root)
    return EncoderTokenizer(render, enc, max_len, config.get("trunc_head", 1024))


def _calibrate(eng):
    f = eng.lib.julia_cuda_calibrate
    import ctypes

    f.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    f.restype = ctypes.c_int
    if f(eng.handle, eng.err, len(eng.err)):
        raise RuntimeError(f"julia-cuda: {eng.err.value.decode()}")


def load(path="per-step", max_len=None, batch=True, batch_rows=BATCH_ROWS, name=None):
    """An EngineGlide on the pinned checkpoint. `path`: per-step, layer, mega, or auto (times the
    paths at load and picks the fastest per length). `max_len` defaults to the model's 7999, so
    prompts are truncated exactly as GLiDE's runtime truncates them."""
    root = glide_ckpt.checkpoint()  # also puts GLiDE's `glide` package on sys.path
    from glide.model import DEFAULT_MAX_LEN, Glide

    class EngineGlide(Glide):
        def _logits(self, seqs, vis):
            if any(vis):
                raise ValueError("GLiDE-0.4B is text-only")
            return self.forward(seqs)[0]

        def forward(self, seqs):
            """255 logits per token-id list, and the GPU ms of the forward passes."""
            order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
            ordered = [seqs[i] for i in order]
            with self.lock:  # one caller at a time on the engine's stream and buffers
                logits, ms = julia_cuda.glide_logits(self.engine, ordered, self.path_id)
            gpu_ms = float(ms.sum())
            out = [None] * len(seqs)
            for i, row in zip(order, logits):
                out[i] = row.tolist()
            st = self.stats
            st["calls"] += 1
            st["questions"] += len(seqs)
            st["tokens"] += sum(len(s) for s in seqs)
            st["gpu_ms"] += gpu_ms
            st["last_gpu_ms"] = gpu_ms
            return out, gpu_ms

    config = glide_ckpt.decision_config()
    enc_max = glide_ckpt.encoder_config()["max_position_embeddings"]
    max_len = min(max_len or config.get("max_len", enc_max), enc_max)
    tok = tokenizer(str(root), config, max_len)

    t = time.perf_counter()
    eng = julia_cuda.Engine(root, max_length=max_len, lib=library())
    if eng.logits_per_marker == 1:
        raise RuntimeError(f"{eng.path} is a Julia-1 build, not GLiDE's")
    if batch:
        eng.set_batch_rows(max(batch_rows, max_len))
        eng.configure(batch_concat=True)
    if julia_cuda.tuning():
        eng.tune()  # this GPU's GEMM table (cached after the first load)
    if path == "auto":
        _calibrate(eng)
    load_s = time.perf_counter() - t

    # Glide.__init__ only reads `visual` from the network; the engine is the network here.
    # max_len as GLiDE's runtime leaves it (its own default): the tokenizer truncates every prompt
    # to the engine's max_len first, so the runtime's own length check never fires.
    model = EngineGlide(SimpleNamespace(visual=None), tok, config, device="cpu", max_len=max(DEFAULT_MAX_LEN, max_len + 8),
                        name=name or config.get("model_name") or "glide-0.4b")
    model.engine, model.path_id, model.path_name = eng, PATHS[path], path
    model.lock = threading.Lock()
    model.quantization, model.quantized_modules = None, []
    model.backend = f"julia-cuda {eng.tier} ({path}{', batched' if batch else ''}) on {eng.device}"
    model.stats = {"calls": 0, "questions": 0, "tokens": 0, "gpu_ms": 0.0, "last_gpu_ms": 0.0,
                   "load_s": round(load_s, 2)}
    return model


def load_torch(max_len=None, name=None, compile=False):
    """GLiDE's own runtime as shipped (bf16 PyTorch, SDPA), for comparison. `compile`:
    torch.compile mode max-autotune (autotuned kernels and CUDA graphs) on its network."""
    import torch

    root = glide_ckpt.checkpoint()
    from glide.model import Glide

    t = time.perf_counter()
    model = Glide.from_pretrained(str(root), device="cuda", vision=False, name=name)
    if max_len:
        model.tokenizer.max_len = min(max_len, model.tokenizer.max_len)
    if compile:
        model.network = torch.compile(model.network, mode="max-autotune", dynamic=True)
    model.backend = f"PyTorch {torch.__version__} bf16{' compile' if compile else ''} on {torch.cuda.get_device_name(0)}"
    model.stats = {"load_s": round(time.perf_counter() - t, 2)}
    return model
