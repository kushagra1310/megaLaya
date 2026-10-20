"""Stepwise latency of the Julia-1 forward at fixed shapes.

uv run python -m megalaya.forward.bench [--backends hf,graphs] [--seq 128,512,1024] [--batch 1]
                                [--iters 200] [--warmup 20] [--dtype bf16]

Per iteration it records GPU time (CUDA events around the forward) and host wall time
(call + synchronize). Inputs cycle through real typed-decision questions. Writes
runs/<gpu>/bench/<time>.json with the environment report, raw samples and summaries.
Lock clocks first for publishable numbers (scripts/lock_clocks.sh).
"""

import argparse
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from megalaya.core import inputs, julia
from megalaya.core.backends import BACKENDS, STEPS
from megalaya.core.runs import nvml_handle, run_dir

from . import env

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def dtype_arg(name):
    """'auto' is BF16 where the tensor cores support it (sm_80+), else FP16 (Turing)."""
    if name == "auto":
        name = "bf16" if torch.cuda.get_device_capability() >= (8, 0) else "fp16"
    return name, DTYPES[name]


def summarize(ms, rng=np.random.default_rng(0)):
    ms = np.asarray(ms)
    boot = np.median(
        rng.choice(ms, (2000, len(ms))), axis=1
    )  # bootstrap CI of the median
    return dict(
        median=float(np.median(ms)),
        mean=float(ms.mean()),
        p5=float(np.percentile(ms, 5)),
        p95=float(np.percentile(ms, 95)),
        ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
    )


class Energy:
    """Board energy over a loop via NVML (Volta+), or None where unsupported."""

    def __init__(self):
        try:
            import pynvml

            self.nvml, self.handle = pynvml, nvml_handle()
            self.read()
        except Exception:
            self.nvml = None

    def read(self):
        return (
            self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            if self.nvml
            else None
        )  # mJ


class Clocks:
    """SM and memory clocks sampled via NVML in a background thread while a loop runs, so each
    result says what clock it actually ran at (a lock is a request; power/thermal caps win)."""

    def __init__(self, every_s=0.01):
        try:
            import pynvml

            self.nvml, self.handle = pynvml, nvml_handle()
        except Exception:
            self.nvml = None
        self.every_s, self.samples = every_s, []

    def __enter__(self):
        if self.nvml:
            self.stop = threading.Event()
            self.thread = threading.Thread(target=self.sample, daemon=True)
            self.thread.start()
        return self

    def sample(self):
        n, h = self.nvml, self.handle
        while not self.stop.is_set():
            self.samples.append(
                (
                    n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM),
                    n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM),
                )
            )
            self.stop.wait(self.every_s)

    def __exit__(self, *exc):
        if self.nvml:
            self.stop.set()
            self.thread.join()

    def summary(self):
        if not self.samples:
            return None
        sm, mem = np.array(self.samples, dtype=float).T
        return dict(
            sm_median=float(np.median(sm)),
            sm_min=float(sm.min()),
            sm_max=float(sm.max()),
            mem_median=float(np.median(mem)),
            mem_min=float(mem.min()),
            mem_max=float(mem.max()),
            samples=len(sm),
        )


def run(backend, batches, iters, warmup, label):
    for b in batches:
        backend.prepare(b)
    for i in range(warmup):
        backend(batches[i % len(batches)])
    torch.cuda.synchronize()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    wall = []
    with Clocks() as clocks:  # sampled over both timed loops
        for i, (start, stop) in enumerate(events):
            batch = batches[i % len(batches)]
            t0 = time.perf_counter()
            start.record()
            backend(batch)
            stop.record()
            stop.synchronize()
            wall.append((time.perf_counter() - t0) * 1e3)
        gpu = [s.elapsed_time(e) for s, e in events]

        energy = Energy()  # back-to-back loop, as a throughput-style energy figure
        e0 = energy.read()
        torch.cuda.nvtx.range_push(label)  # scripts/profile.sh captures this range
        t0 = time.perf_counter()
        for i in range(iters):
            torch.cuda.nvtx.range_push("forward")  # counted by compare.export_timeline
            backend(batches[i % len(batches)])
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        loop_s = time.perf_counter() - t0
        torch.cuda.nvtx.range_pop()
        e1 = energy.read()
    return dict(
        gpu_ms=gpu,
        wall_ms=wall,
        loop_ms_per_iter=loop_s * 1e3 / iters,
        mj_per_iter=None if e0 is None else (e1 - e0) / iters,
        clocks=clocks.summary(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="hf,graphs")
    ap.add_argument("--seq", default="128,512,1024")
    ap.add_argument(
        "--batch",
        default="1",
        help="comma list; one typed case of 5 questions is batch 5",
    )
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument(
        "--inputs", type=int, default=16, help="distinct input batches to cycle through"
    )
    ap.add_argument("--dtype", choices=["auto", *DTYPES], default="auto")
    ap.add_argument("--out", type=Path, help="directory; default runs/<gpu>/bench")
    args = ap.parse_args()

    info = env.report()
    engine = julia.load_engine()
    args.dtype, dtype = dtype_arg(args.dtype)
    out = args.out or run_dir("bench")
    record = dict(
        env=info,
        args={k: str(v) for k, v in vars(args).items()},
        julia_revision=julia.REVISION,
        runs=[],
    )
    print(
        f"{'backend':10s} {'step':>4s} {'N':>5s} {'B':>3s} {'gpu ms (95% CI)':>22s} "
        f"{'p95':>7s} {'wall ms':>8s} {'mJ':>7s} {'SM MHz (min-max)':>17s} {'mem MHz (min-max)':>17s}"
    )
    for name in args.backends.split(","):
        try:
            backend = BACKENDS[name](engine, dtype)
        except NotImplementedError as e:
            print(f"{name:10s} skipped: {e}")
            continue
        for b in map(int, args.batch.split(",")):
            for n in map(int, args.seq.split(",")):
                batches = inputs.fixed_batches(engine.tokenizer, n, b, args.inputs)
                r = run(backend, batches, args.iters, args.warmup, f"{name}:N{n}:B{b}")
                gpu, wall = summarize(r["gpu_ms"]), summarize(r["wall_ms"])
                record["runs"].append(
                    dict(
                        backend=name,
                        step=STEPS.get(name),
                        seq=n,
                        batch=b,
                        gpu=gpu,
                        wall=wall,
                        **r,
                    )
                )
                mj = (
                    f"{r['mj_per_iter']:7.1f}"
                    if r["mj_per_iter"] is not None
                    else "      -"
                )
                ci = f"{gpu['median']:.3f} ({gpu['ci95'][0]:.3f}-{gpu['ci95'][1]:.3f})"
                c = r["clocks"]
                sm, mem = (
                    (f"{c[k + '_median']:.0f} ({c[k + '_min']:.0f}-{c[k + '_max']:.0f})" for k in ("sm", "mem"))
                    if c
                    else ("-", "-")
                )
                print(
                    f"{name:10s} {STEPS.get(name, '-'):>4} {n:5d} {b:3d} {ci:>22s} "
                    f"{gpu['p95']:7.3f} {wall['median']:8.3f} {mj} {sm:>17s} {mem:>17s}"
                )

    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(record))
    print("wrote", path)


if __name__ == "__main__":
    main()
