"""Where each GPU's results go. One directory per GPU, committed so cluster runs can be compared:

runs/<gpu>/
  env.json            megalaya.forward.env --save
  roofline.json       megalaya.forward.roofline --save (measured peaks, floors)
  check.json          megalaya.checks.check
  timeline.json       scripts/profile.sh nsys (launches, GPU time by kernel type per forward)
  bench/<time>.json   megalaya.forward.bench (one file per invocation)
  eval/               megalaya.e2e.eval_typed (<model>.jsonl, <model>.meta.json)
  plots/ index.html   megalaya.e2e.plots, megalaya.e2e.report
  profiles/           nsys / ncu / torch.profiler output (git-ignored, large)
runs/summary.md, runs/roofline.png megalaya.forward.compare, across all GPUs
runs/glide/...      the same for GLiDE-0.4B (MEGALAYA_MODEL=glide, megalaya/core/model.py)

<gpu> is the device name of the first visible CUDA device ("RTX-A500-Laptop-GPU"). Set
MEGALAYA_RUN=runs/<gpu> to point the harness at a collected run on a machine without that GPU.
"""

import os
import re
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "runs"  # works from any directory
# Julia-1's results are runs/<gpu>/; another model's (MEGALAYA_MODEL, megalaya.core.model) are
# runs/<model>/<gpu>/, laid out the same.
ROOT = RUNS / "glide" if os.environ.get("MEGALAYA_MODEL") == "glide" else RUNS


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", name.removeprefix("NVIDIA ")).strip("-")


def run_dir(*parts) -> Path:
    if os.environ.get("MEGALAYA_RUN"):
        base = Path(os.environ["MEGALAYA_RUN"])
    else:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit(
                "no CUDA device: set MEGALAYA_RUN=runs/<gpu> to use a collected run"
            )
        base = ROOT / slug(torch.cuda.get_device_name(0))
    path = base.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def nvml_handle():
    """NVML handle of the GPU torch uses, matched by UUID: NVML ignores CUDA_VISIBLE_DEVICES."""
    import pynvml
    import torch

    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetHandleByUUID(
        f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    )
