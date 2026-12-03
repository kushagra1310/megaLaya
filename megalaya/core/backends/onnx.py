"""Vendor inference runtimes as baselines: ONNX Runtime and TensorRT on Julia-1's own network.

ort        ONNX Runtime, CUDA execution provider, all graph optimizations, CUDA graph replay
tensorrt   TensorRT engine, strongly typed (the FP16 model's types), default builder settings

Both run one FP16 ONNX export per shape (B, N) of Julia's forward from the token embeddings to the
[B, K] scores: encoder and decision head, the sliding-window mask built on the device as in step 2,
FP32 export converted with ORT's float16 converter: matrix multiplies and the rest in FP16,
LayerNorm and softmax kept FP32 (as julia-cuda keeps its LayerNorm statistics and softmax), inputs
and outputs FP32. Converting those two as well made TensorRT's probabilities 0.50 from FP32's at
128 tokens, more than twice step 1's distance, and fail the check. The token
embedding lookup (a gather from Julia's 256k × 384 table) stays in PyTorch, inside the timed call:
in the export the table alone would be 400 MB per shape. Shapes are static, as torch.compile's
are here (dynamic=False). The FP16 exports and the TensorRT plans are cached in
$MEGALAYA_ONNX_CACHE, else ~/.cache/megalaya/onnx (about 100 MB each; a TensorRT build takes a
minute or more); plans are keyed by GPU and TensorRT version.

Both read and write torch tensors in place (I/O binding / tensor addresses) on a stream of their own
(TensorRT and ONNX Runtime synchronize extra on the legacy default stream), ordered after the
caller's stream and back, so bench's CUDA events on the caller's stream time them like the others.

Optional dependencies (uv sync --group vendor): onnx, onnxscript, onnxruntime-gpu, tensorrt-cu13
(tensorrt-cu12 with a CUDA 12 torch).
"""

import os
import re
from pathlib import Path

import torch
from torch import nn

from .baselines import _structural_copy
from .graphs import Graphs, _device_masks

INPUTS = ("embeds", "attention_mask", "marker_pos", "marker_mask", "qtype")
# ops left in FP32 by the FP16 conversion
FP32_OPS = ("LayerNormalization", "Softmax")
CACHE = Path(os.environ.get("MEGALAYA_ONNX_CACHE", Path.home() / ".cache/megalaya/onnx"))


def _slug(s):
    return re.sub(r"[^A-Za-z0-9.]+", "-", s).strip("-")


class _Exporter:
    """FP16 ONNX files of a model's forward from token embeddings, one per batch shape."""

    def __init__(self, model):
        self.table = model.encoder.embeddings.tok_embeddings.weight.detach().float()
        self.model = _structural_copy(model).float().eval()
        self.model.encoder._update_attention_mask = _device_masks(self.model.encoder)
        # the embedding input arrives already looked up; `input_ids` carries it
        self.model.encoder.embeddings.tok_embeddings = nn.Identity()

    def embed(self, ids, out=None):
        """ids [B, N] -> embeddings [B, N, D] (into `out` if given)."""
        if out is None:
            return self.table[ids]
        torch.index_select(self.table, 0, ids.reshape(-1), out=out.view(-1, self.table.shape[1]))
        return out

    def path(self, batch):
        b, n = batch["input_ids"].shape
        path = CACHE / f"julia-{b}x{n}-fp16.onnx"  # (mixed: see FP32_OPS)
        if path.exists():
            return path
        import onnx
        from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16

        CACHE.mkdir(parents=True, exist_ok=True)
        fp32 = path.with_name(f"julia-{b}x{n}.tmp.onnx")
        args = (self.embed(batch["input_ids"]), *(batch[k] for k in INPUTS[1:]))
        # the head's nn.TransformerEncoderLayer would take PyTorch's fused fast path
        # (aten::_transformer_encoder_layer_fwd), which has no ONNX export; its plain path is the
        # same math
        fast = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            with torch.inference_mode():
                torch.onnx.export(self.model, args, str(fp32), input_names=list(INPUTS), output_names=["scores"],
                                  opset_version=17, do_constant_folding=True, dynamo=False)
        finally:
            torch.backends.mha.set_fastpath_enabled(fast)
        try:
            m = convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True,
                                         op_block_list=[*DEFAULT_OP_BLOCK_LIST, *FP32_OPS])
            tmp = path.with_name(path.stem + ".tmp.onnx")
            onnx.save(m, str(tmp))
            tmp.rename(path)
        finally:
            fp32.unlink(missing_ok=True)
        return path

    def static(self, batch):
        """Static input tensors for `batch`'s shape (embeddings in place of the ids)."""
        s = {k: batch[k].clone() for k in INPUTS[1:]}
        s["embeds"] = self.embed(batch["input_ids"]).contiguous()
        return s

    def fill(self, static, batch):
        for k in INPUTS[1:]:
            static[k].copy_(batch[k], non_blocking=True)  # also casts to the runtime's dtype
        self.embed(batch["input_ids"], out=static["embeds"])


class ORT:
    def __init__(self, engine, dtype=torch.bfloat16):
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(f"onnxruntime has no CUDA provider: {ort.get_available_providers()}")
        self.ort, self.export, self.shapes, self.sessions = ort, _Exporter(engine.model), {}, []

    def prepare(self, batch):
        key = Graphs.key(batch)
        if key in self.shapes:
            return
        ort = self.ort
        side = torch.cuda.Stream()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        sess = ort.InferenceSession(
            str(self.export.path(batch)), opts,
            providers=[("CUDAExecutionProvider", {"device_id": torch.cuda.current_device(),
                                                  "user_compute_stream": str(side.cuda_stream),
                                                  "enable_cuda_graph": "1"})],
        )
        if sess.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"onnxruntime fell back to {sess.get_providers()}")
        static = self.export.static(batch)
        out = torch.empty(batch["marker_pos"].shape, dtype=torch.float32, device=batch["input_ids"].device)
        io = sess.io_binding()
        for k in INPUTS:
            t = static[k]
            io.bind_input(k, "cuda", t.device.index, _np(t.dtype), tuple(t.shape), t.data_ptr())
        io.bind_output("scores", "cuda", out.device.index, _np(out.dtype), tuple(out.shape), out.data_ptr())
        run_opts = ort.RunOptions()
        # no host synchronization after each run: the caller's stream waits for ours instead
        run_opts.add_run_config_entry("disable_synchronize_execution_providers", "1")

        def run():
            _ordered(side, lambda: sess.run_with_iobinding(io, run_opts))

        self.shapes[key] = (static, out, run)
        self.sessions.append(sess)  # keep alive
        for _ in range(3):  # the first runs capture the CUDA graph
            run()
        torch.cuda.synchronize()

    def __call__(self, batch):
        static, out, run = self.shapes[Graphs.key(batch)]
        self.export.fill(static, batch)
        run()
        return out


class TensorRT:
    def __init__(self, engine, dtype=torch.bfloat16):
        import tensorrt as trt

        self.trt, self.export, self.shapes, self.engines = trt, _Exporter(engine.model), {}, []
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

    def _plan(self, batch):
        trt = self.trt
        b, n = batch["input_ids"].shape
        path = CACHE / f"julia-{b}x{n}-{_slug(torch.cuda.get_device_name())}-trt{trt.__version__}.plan"
        if path.exists():
            return path.read_bytes()
        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse_from_file(str(self.export.path(batch))):
            raise RuntimeError("TensorRT can't parse the ONNX export: "
                               + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT build failed")
        plan = bytes(plan)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(plan)
        tmp.rename(path)
        return plan

    def prepare(self, batch):
        key = Graphs.key(batch)
        if key in self.shapes:
            return
        engine = self.runtime.deserialize_cuda_engine(self._plan(batch))
        ctx = engine.create_execution_context()
        static = self.export.static(batch)
        out = torch.empty(batch["marker_pos"].shape, dtype=torch.float32, device=batch["input_ids"].device)
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        if set(names) != {*INPUTS, "scores"}:
            raise RuntimeError(f"engine tensors {names}")
        for name in names:
            want = _torch(self.trt, engine.get_tensor_dtype(name))
            if name == "scores":
                if want != out.dtype:
                    raise RuntimeError(f"scores as {want}")
                t = out
            else:
                if static[name].dtype != want:  # e.g. an int32 input where torch has int64
                    static[name] = static[name].to(want)
                t = static[name]
            ctx.set_tensor_address(name, t.data_ptr())
        side = torch.cuda.Stream()

        def run():
            _ordered(side, lambda: ctx.execute_async_v3(side.cuda_stream))

        self.shapes[key] = (static, out, run)
        self.engines.append((engine, ctx))  # keep alive
        run()
        torch.cuda.synchronize()

    def __call__(self, batch):
        static, out, run = self.shapes[Graphs.key(batch)]
        self.export.fill(static, batch)
        run()
        return out


def _ordered(side, fn):
    """fn's GPU work on `side`, after everything queued on the current stream, which then waits for it."""
    cur = torch.cuda.current_stream()
    side.wait_stream(cur)
    fn()
    cur.wait_stream(side)


def _np(dtype):
    import numpy as np

    return {torch.int64: np.int64, torch.int32: np.int32, torch.bool: np.bool_, torch.float32: np.float32,
            torch.float16: np.float16}[dtype]


def _torch(trt, dtype):
    return {trt.int64: torch.int64, trt.int32: torch.int32, trt.bool: torch.bool, trt.float32: torch.float32,
            trt.float16: torch.float16}[dtype]
