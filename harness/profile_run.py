"""Inference loop to run under a profiler: uv run python -m harness.profile_run [julia|laya] [plain|torch] [n_cases]

Defaults: Julia-1, torch mode, 50 cases. Arguments can come in any order.
Pick one model for py-spy / nsys / ncu, or both models end up in one profile.

plain: NVTX-marked loop, for py-spy / nsys / ncu (ncu: filter on the "infer" range).
torch: torch.profiler run, writes runs/<gpu>/profiles/<model>_gpu.folded (CUDA time per Python stack).
       Use nsys for a timeline; a torch chrome trace with stacks runs to hundreds of MB.
"""

import json
import sys

import torch
from harness.eval_typed import LOADERS
from megalaya.inputs import cases
from megalaya.runs import run_dir

args = sys.argv[1:]
models = [a for a in args if a in LOADERS] or ["julia"]
mode = "plain" if "plain" in args else "torch"
n = next((int(a) for a in args if a.isdigit()), 50)


def run(model):
    decide = LOADERS[model]()
    inputs = [(json.loads(c["state"]), json.loads(c["questions"])) for c in cases()[:n]]

    for state, qs in inputs[:5]:  # warmup, outside every profiled range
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
        prof.export_stacks(str(out / f"{model}_gpu.folded"), "self_cuda_time_total")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))


for model in models:
    run(model)
