"""Stepwise latency of the Julia-1 (or GLiDE-0.4B: MEGALAYA_MODEL=glide) forward at fixed shapes.

uv run python -m megalaya.forward.bench [--backends hf,graphs] [--seq 128,512,1024] [--batch 1]
                                [--iters 200] [--warmup 20] [--dtype bf16]

Per iteration it records GPU time (CUDA events around the forward) and host wall time
(call + synchronize). Inputs cycle through real typed-decision questions. Writes
runs/<gpu>/bench/<time>.json with the environment report, raw samples and summaries.
Lock clocks first for publishable numbers (scripts/lock_clocks.sh).

Energy: after the timed loop, forwards run back to back for --energy-warmup-s (unmeasured, so power
and clocks settle), then --energy-repeats loops of at least --energy-s each. Each loop reads NVML's
board energy counter before and after (it updates only every ~100 ms on some boards, so a loop must
be long against that) and samples board power alongside as a cross-check. The result is the median
over the repeats. Board idle power is measured at the start and end of the invocation.
--energy-s 0 runs a single loop of --iters forwards instead (scripts/profile.sh: a short capture).
"""

import argparse
import gc
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from megalaya.core import model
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


# NVML clock-event reasons worth flagging (nvmlClocksEventReason*); idle and app clocks omitted
THROTTLE = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal",
            0x80: "hw_power_brake"}


class Energy:
    """Board energy over a loop via NVML (Volta+), or None where unsupported. state() adds
    temperature and throttle reasons, so a slow run can be told apart from a slow backend."""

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

    def state(self):
        if not self.nvml:
            return {}
        n, h = self.nvml, self.handle
        try:
            reasons = n.nvmlDeviceGetCurrentClocksEventReasons(h)
        except Exception:
            reasons = 0
        return dict(temp_c=n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU),
                    throttle=[name for bit, name in THROTTLE.items() if reasons & bit])


class Power:
    """Board power (nvmlDeviceGetPowerUsage, W) sampled in a background thread while a loop runs."""

    def __init__(self, every_s=0.01):
        try:
            import pynvml

            self.nvml, self.handle = pynvml, nvml_handle()
            self.nvml.nvmlDeviceGetPowerUsage(self.handle)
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
        while not self.stop.is_set():
            self.samples.append(self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1e3)
            self.stop.wait(self.every_s)

    def __exit__(self, *exc):
        if self.nvml:
            self.stop.set()
            self.thread.join()

    def mean(self):
        return float(np.mean(self.samples)) if self.samples else None


def idle(seconds=3.0, settle_s=1.0):
    """Board power with the GPU idle (at whatever clocks are locked): energy counter and sampled."""
    torch.cuda.synchronize()
    time.sleep(settle_s)
    energy = Energy()
    with Power() as power:
        e0, t0 = energy.read(), time.perf_counter()
        time.sleep(seconds)
        e1, s = energy.read(), time.perf_counter() - t0
    return dict(seconds=s, watts=None if e0 is None else (e1 - e0) / 1e3 / s, sampled_watts=power.mean(),
                **energy.state())


def energy_loop(backend, batches, label, iters=None, seconds=None):
    """Forwards back to back (no sync between them): exactly `iters`, or until `seconds` have
    passed. Energy and time cover the same span, from before the first call to after the last
    forward finishes on the GPU."""
    energy = Energy()
    with Power() as power:
        e0 = energy.read()
        torch.cuda.nvtx.range_push(label)  # scripts/profile.sh captures this range
        t0 = time.perf_counter()
        i = 0
        while (i < iters) if iters else (time.perf_counter() - t0 < seconds):
            torch.cuda.nvtx.range_push("forward")  # counted by compare.export_timeline
            backend(batches[i % len(batches)])
            torch.cuda.nvtx.range_pop()
            i += 1
        state = energy.state()  # sampled while queued work still runs
        torch.cuda.synchronize()
        loop_s = time.perf_counter() - t0
        e1 = energy.read()  # before the range closes: nsys writes its report at range_pop
        torch.cuda.nvtx.range_pop()
    mj = None if e0 is None else (e1 - e0) / i
    ms = loop_s * 1e3 / i
    return dict(iters=i, seconds=loop_s, loop_ms_per_iter=ms, mj_per_iter=mj,
                watts=None if mj is None else mj / ms, sampled_watts=power.mean(), **state)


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


def run(backend, batches, iters, warmup, label, energy_s=3.0, energy_repeats=3, energy_warmup_s=1.0):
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
    own = getattr(backend, "gpu_ms", None)  # a backend's own GPU timing per call (julia-cuda's)
    if own is not None:
        own.clear()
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
        own_ms = list(own) if own is not None else None

        # back-to-back loops, as a throughput-style energy figure
        if energy_s:
            energy_loop(backend, batches, f"{label}:energy-warmup", seconds=energy_warmup_s)
            reps = [energy_loop(backend, batches, label, seconds=energy_s) for _ in range(energy_repeats)]
        else:
            reps = [energy_loop(backend, batches, label, iters=iters)]
    mid = lambda k: None if reps[0][k] is None else float(np.median([r[k] for r in reps]))  # noqa: E731
    return dict(
        gpu_ms=gpu,
        own_gpu_ms=own_ms,
        wall_ms=wall,
        loop_ms_per_iter=mid("loop_ms_per_iter"),
        mj_per_iter=mid("mj_per_iter"),
        watts=mid("watts"),
        sampled_watts=mid("sampled_watts"),
        energy_repeats=reps,
        clocks=clocks.summary(),
        temp_c=reps[-1].get("temp_c"),
        throttle=sorted({t for r in reps for t in r.get("throttle", [])}),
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
    ap.add_argument("--energy-s", type=float, default=3.0,
                    help="seconds per energy loop; 0: one loop of --iters forwards (short captures)")
    ap.add_argument("--energy-repeats", type=int, default=3, help="energy loops per shape (median reported)")
    ap.add_argument("--energy-warmup-s", type=float, default=1.0, help="unmeasured back-to-back run first")
    ap.add_argument(
        "--inputs", type=int, default=16, help="distinct input batches to cycle through"
    )
    ap.add_argument("--dtype", choices=["auto", *DTYPES], default="auto")
    ap.add_argument("--out", type=Path, help="directory; default runs/<gpu>/bench")
    args = ap.parse_args()

    info = env.report()
    engine = model.load_engine()
    args.dtype, dtype = dtype_arg(args.dtype)
    out = args.out or run_dir("bench")
    record = dict(
        env=info,
        args={k: str(v) for k, v in vars(args).items()},
        model=model.NAME,
        **model.revision(),
        runs=[],
        failed=[],
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    if args.energy_s:
        record["idle_start"] = idle()
        print(f"idle board power: {record['idle_start']['watts']} W (counter), "
              f"{record['idle_start']['sampled_watts']} W (sampled)", flush=True)
    print(
        f"{'backend':15s} {'step':>4s} {'N':>5s} {'B':>3s} {'gpu ms (95% CI)':>22s} "
        f"{'p95':>7s} {'wall ms':>8s} {'mJ':>7s} {'W':>5s} {'SM MHz (min-max)':>17s} "
        f"{'mem MHz (min-max)':>17s}  throttle",
        flush=True,
    )
    for name in args.backends.split(","):
        try:
            backend = BACKENDS[name](engine, dtype)
        except NotImplementedError as e:
            print(f"{name:15s} skipped: {e}", flush=True)
            continue
        if hasattr(backend, "pad_to_shape"):  # julia-cuda: compute all N positions, as the others do
            backend.pad_to_shape = True
        for b in map(int, args.batch.split(",")):
            for n in map(int, args.seq.split(",")):
                batches = model.fixed_batches(engine, n, b, args.inputs)
                try:
                    r = run(backend, batches, args.iters, args.warmup, f"{name}:N{n}:B{b}",
                            args.energy_s, args.energy_repeats, args.energy_warmup_s)
                except (RuntimeError, torch.AcceleratorError) as e:  # e.g. OOM during graph capture
                    record["failed"].append(dict(backend=name, seq=n, batch=b, error=str(e)[:500]))
                    print(f"{name:15s} {STEPS.get(name, '-'):>4} {n:5d} {b:3d}  FAILED: "
                          f"{str(e).splitlines()[0][:80]}", flush=True)
                    torch.cuda.synchronize()
                    break  # a failed capture can leave this backend unusable; move to the next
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
                path.write_text(json.dumps(record))  # after every shape: a crash keeps what ran
                mj = (
                    f"{r['mj_per_iter']:7.1f}"
                    if r["mj_per_iter"] is not None
                    else "      -"
                )
                w = f"{r['watts']:5.1f}" if r["watts"] is not None else "    -"
                ci = f"{gpu['median']:.3f} ({gpu['ci95'][0]:.3f}-{gpu['ci95'][1]:.3f})"
                c = r["clocks"]
                sm, mem = (
                    (f"{c[k + '_median']:.0f} ({c[k + '_min']:.0f}-{c[k + '_max']:.0f})" for k in ("sm", "mem"))
                    if c
                    else ("-", "-")
                )
                print(
                    f"{name:15s} {STEPS.get(name, '-'):>4} {n:5d} {b:3d} {ci:>22s} "
                    f"{gpu['p95']:7.3f} {wall['median']:8.3f} {mj} {w} {sm:>17s} {mem:>17s}  "
                    f"{','.join(r.get('throttle', [])) or '-'}",
                    flush=True,
                )
            else:
                continue
            break
        del backend  # release this backend's graphs and memory pools before the next one
        gc.collect()
        torch._dynamo.reset()
        torch.cuda.empty_cache()

    if args.energy_s:  # each backend was released after its shapes
        record["idle_end"] = idle()
    path.write_text(json.dumps(record))
    print("wrote", path)
    if record["failed"]:
        raise SystemExit(f"{len(record['failed'])} measurement(s) failed; see 'failed' in {path}")


if __name__ == "__main__":
    main()
