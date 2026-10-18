"""Step 0: what this machine can run. uv run python -m megalaya.forward.env [--json] [--save]

Reports the GPU, the async-copy features each step relies on, toolchain versions and
whether clocks are locked. --save writes runs/<gpu>/env.json; bench embeds the same report.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

import torch

# (min compute capability, feature) — PTX ISA availability
FEATURES = [
    ((8, 0), "bf16 tensor cores"),
    ((8, 0), "cp.async (LDGSTS)"),
    ((8, 0), "mbarrier (arrive/wait)"),
    ((8, 9), "fp8 tensor cores"),
    ((9, 0), "TMA + mbarrier expect_tx"),
    ((9, 0), "thread-block clusters / DSMEM"),
]


def run(cmd):
    if not shutil.which(cmd[0]):
        return None
    out = subprocess.run(cmd, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def cuda_home():
    """The CUDA toolkit for kernels/: the venv's pip toolkit (`uv sync --group kernels`),
    else $CUDA_HOME, else whatever nvcc is on PATH."""
    try:
        import nvidia
    except ImportError:
        nvidia = None
    for root in map(Path, getattr(nvidia, "__path__", [])):
        if (root / "cu13/bin/nvcc").exists():
            return root / "cu13"
    if os.environ.get("CUDA_HOME"):
        return Path(os.environ["CUDA_HOME"])
    nvcc = shutil.which("nvcc")
    return Path(nvcc).resolve().parent.parent if nvcc else None


def report():
    info = dict(
        host=platform.node(),
        python=platform.python_version(),
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
    )
    home = cuda_home()
    info["cuda_home"] = str(home) if home else None
    nvcc = run([str(home / "bin/nvcc") if home else "nvcc", "--version"])
    info["nvcc"] = (
        next((ln.strip() for ln in nvcc.splitlines() if "release" in ln), None)
        if nvcc
        else None
    )
    if not torch.cuda.is_available():
        return info | dict(gpu=None)
    p = torch.cuda.get_device_properties(0)
    cc = (p.major, p.minor)
    info |= dict(
        gpu=p.name,
        compute_capability=f"{p.major}.{p.minor}",
        sms=p.multi_processor_count,
        vram_gib=round(p.total_memory / 2**30, 2),
        l2_mib=round(p.L2_cache_size / 2**20, 2),
        smem_per_block_optin_kib=getattr(p, "shared_memory_per_block_optin", 0) // 1024,
        smem_per_sm_kib=getattr(p, "shared_memory_per_multiprocessor", 0) // 1024,
        features={name: cc >= need for need, name in FEATURES},
        # wgmma is sm_90a only; consumer Blackwell (sm_120) keeps mma.sync + TMA
        wgmma=cc == (9, 0),
    )
    info["uuid"] = f"GPU-{p.uuid}"
    # scripts/lock_clocks.sh leaves the clocks it locked in a state file (cleared on reset)
    state = Path(os.environ.get("TMPDIR", "/tmp")) / f"megalaya-clocks-{info['uuid']}"
    sm, mem = state.read_text().split() if state.exists() else (None, None)
    info["locked_sm_mhz"] = int(sm) if sm else None
    info["locked_mem_mhz"] = int(mem) if mem and mem != "-" else None
    # run_gpu.sh also sets MEGALAYA_CLOCKS_LOCKED after a successful lock
    info["clocks_locked"] = bool(sm) or os.environ.get("MEGALAYA_CLOCKS_LOCKED") == "1"
    smi = run(
        [
            "nvidia-smi",
            "-i",
            info["uuid"],
            "--query-gpu=driver_version,clocks.sm,clocks.max.sm,clocks.mem,"
            "clocks.max.mem,power.limit,persistence_mode",
            "--format=csv,noheader",
        ]
    )
    if smi:
        keys = [
            "driver",
            "sm_clock",
            "sm_clock_max",
            "mem_clock",
            "mem_clock_max",
            "power_limit",
            "persistence",
        ]
        info["nvidia_smi"] = dict(
            zip(keys, (v.strip() for v in smi.splitlines()[0].split(",")))
        )
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save", action="store_true", help="write runs/<gpu>/env.json")
    args = ap.parse_args()
    info = report()
    if args.save:
        from megalaya.core.runs import run_dir

        path = run_dir() / "env.json"
        path.write_text(json.dumps(info, indent=2))
        print("wrote", path)
    if args.json:
        print(json.dumps(info, indent=2))
        return
    for k, v in info.items():
        if isinstance(v, dict):
            print(f"{k}:")
            for kk, vv in v.items():
                print(f"  {kk:32s} {vv}")
        else:
            print(f"{k:34s} {v}")
    if info.get("gpu") and not info["features"]["bf16 tensor cores"]:
        print(
            "\nNOTE: no BF16 tensor cores (pre-Ampere). Julia's runtime refuses BF16 here; "
            "run every step with --dtype fp16."
        )
    if info.get("nvcc"):
        release = tuple(
            map(int, info["nvcc"].split("release ")[1].split(",")[0].split("."))
        )
        if release < (12, 8):
            print(
                "\nNOTE: nvcc older than 12.8 (proposal requirement). "
                "`uv sync --group kernels` installs CUDA 13.2 into the venv."
            )
        elif torch.version.cuda and release[0] != int(torch.version.cuda.split(".")[0]):
            print(
                f"\nNOTE: nvcc {release[0]}.x but torch is built for CUDA {torch.version.cuda}; "
                "torch extensions need the same major version."
            )


if __name__ == "__main__":
    main()
