"""Inference loop to run under a profiler:
uv run python -m megalaya.e2e.profile_run [julia|laya] [hf|graphs|fused|mega] [plain|torch] [n_cases]

Defaults: both models (Julia-1 then Laya, each in its own profile), hf, torch mode, 50 cases.
The backend (megalaya.core.backends) applies to whichever models run.
Arguments can come in any order. Pick one model for py-spy / nsys / ncu, or both end up in one profile.

plain: NVTX-marked loop, for py-spy / nsys / ncu (ncu: filter on the "infer" range).
torch: torch.profiler run, writes runs/<gpu>/profiles/<model>_<backend>_gpu.folded (CUDA ns per Python stack;
       aten op; kernel type; kernel name).
       Use nsys for a timeline; a torch chrome trace with stacks runs to hundreds of MB.
"""

import gc
import json
import re
import sys
from collections import defaultdict

import torch
from torch.autograd.profiler_util import Kernel
from .eval_typed import LOADERS
from megalaya.core.backends import BACKENDS
from megalaya.core.inputs import cases
from megalaya.core.runs import run_dir

args = sys.argv[1:]
models = [a for a in args if a in LOADERS] or list(LOADERS)
backend = next((a for a in args if a in BACKENDS), "hf")
mode = "plain" if "plain" in args else "torch"
n = next((int(a) for a in args if a.isdigit()), 50)

# first match wins: attention before gemm (fmha kernels are cutlass too), norm/softmax before reduce
KERNEL_TYPES = [
    ("attention", r"fmha|flash|attention|sdpa"),
    ("gemm", r"gemm|gemv|cutlass|cublas|xmma|matmul|_mm_|bmm"),
    ("norm", r"norm"),
    ("softmax", r"softmax"),
    ("reduce", r"reduce|reduction|argmax"),
    ("copy", r"memcpy|memset|copy|gather|scatter|indexSelect"),
    ("sort", r"sort|topk"),
    ("triton", r"triton"),
    ("elementwise", r"elementwise|vectorized"),
]


def kernel_type(name):
    return next((t for t, pat in KERNEL_TYPES if re.search(pat, name, re.I)), "other")


def export_kernel_stacks(prof, path):
    """Like prof.export_stacks(path, "self_cuda_time_total"), plus the kernels each op launched."""
    clean = str.maketrans(" ;\t\n", "____")
    # kernels launched outside any aten op (all of a CUDA graph replay) aren't in evt.kernels;
    # they share a correlation id with their launch call (cudaGraphLaunch), which has the stack
    orphans = defaultdict(list)
    for e in prof.profiler.kineto_results.events():
        if e.device_type() == torch.autograd.DeviceType.CUDA and e.linked_correlation_id() == 0:
            orphans[e.correlation_id()].append((e.name(), e.duration_ns() / 1000))
    with open(path, "w") as f:
        for evt in prof.events():
            if not evt.stack:
                continue
            stack = ";".join(e.translate(clean) for e in reversed(evt.stack))
            for k in evt.kernels + [Kernel(n, 0, us) for n, us in orphans.pop(evt.id, [])]:
                ns = round(k.duration * 1000)
                if ns > 0:
                    f.write(f"{stack};{evt.name};{kernel_type(k.name)};{k.name.translate(clean)} {ns}\n")


def run(model):
    decide = LOADERS[model](backend)
    inputs = [(json.loads(c["state"]), json.loads(c["questions"])) for c in cases()[:n]]

    for state, qs in inputs:  # warmup over every input, so CUDA graphs are captured outside the profile
        decide(state, qs)
    torch.cuda.synchronize()

    if mode == "plain":
        for state, qs in inputs:
            torch.cuda.nvtx.range_push("infer")
            decide(state, qs)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
    else:
        out = run_dir("profiles")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            with_stack=True,
            experimental_config=torch._C._profiler._ExperimentalConfig(
                verbose=True
            ),  # needed for stacks
        ) as prof:
            for state, qs in inputs:
                decide(state, qs)
            torch.cuda.synchronize()
        export_kernel_stacks(prof, out / f"{model}_{backend}_gpu.folded")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))


for model in models:
    run(model)
    gc.collect()  # free one model's weights before loading the next
    torch.cuda.empty_cache()
