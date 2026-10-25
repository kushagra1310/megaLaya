"""The step ladder and baselines across GPUs: uv run python -m megalaya.forward.compare [--batch 1]

Reads every runs/<gpu>/ (bench/*.json, roofline.json, check.json, env.json). Where a
(backend, N, B) was benchmarked more than once, the latest run wins. Backends are the steps and
the baselines of megalaya/core/backends/baselines.py, in LADDER order. Writes runs/summary.md
(the table) and runs/roofline.png: one hierarchical roofline per GPU with every step's whole
forward at N = 128 / 512 / 1024. y is useful FLOPs (megalaya.forward.roofline) / measured GPU
time, labelled with that time. x is useful FLOPs per byte moved in shared memory, L2 and DRAM, the bytes
summed over the kernels of one forward from the ncu capture (runs/<gpu>/kernels/, make
kernel-roofline); a shape without one falls back to a single DRAM point with each weight read once.
Roofs: measured GEMM and copy, and the hardware shared-memory / L2 bandwidth from the same capture. Also writes runs/latency_wall.png: GPU time per forward of every step for every (N, B),
split into math / elementwise / overhead from runs/<gpu>/timeline.json (scripts/profile.sh nsys),
runs/latency_diff.png: CUDA graphs minus HF for the same shapes, and runs/energy.png: board energy
per forward from bench.
"""

import argparse
import json
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from megalaya.core.backends import BASELINES, LADDER, STEPS
from megalaya.core.kernel_types import kernel_type
from megalaya.core.runs import ROOT

# categorical slots 1-8 in validated order (same palette as megalaya/e2e/plots.py); the per-step
# kernels, a reference point for step 3, in a neutral grey
COLORS = dict(zip(["hf", "graphs", *BASELINES, "fused", "mega"],
                  ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
                   "#e34948"])) | {"unfused": "#8a8984"}
NAMES = {"hf": "1 HF runtime", "graphs": "2 CUDA graphs", "hf-bf16": "BF16 weights",
         "graphs-bf16": "BF16 weights + graphs", "compile": "torch.compile",
         "compile-graphs": "torch.compile + graphs", "unfused": "julia-cuda per-step kernels",
         "fused": "3 layer-fused",
         "mega": "4 megakernel"}
SHORT = {"hf": "step 1", "graphs": "step 2", "hf-bf16": "bf16", "graphs-bf16": "bf16+graphs",
         "compile": "compile", "compile-graphs": "compile+graphs", "unfused": "per-step kernels",
         "fused": "step 3",
         "mega": "step 4"}
GRAPHED = {"graphs", "graphs-bf16", "compile-graphs", "mega"}  # one host call per forward
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def one_clock(env, which, measured_mhz=None):
    """'SM locked at 1500 MHz, ran at 1495 MHz' / 'mem not locked, ran at 7001 MHz': the requested
    lock from env.json (scripts/lock_clocks.sh) and the clock the run actually measured, if known."""
    name, locked = {
        "sm": ("SM", env.get("locked_sm_mhz")),
        "mem": ("mem", env.get("locked_mem_mhz")),
    }[which]
    if locked:
        lock = f"{name} locked at {locked} MHz"
    elif which == "sm" and env.get("clocks_locked"):
        lock = (
            f"{name} locked"  # run_gpu.sh --lock before the locked clock was recorded
        )
    else:
        lock = f"{name} not locked"
    return lock + (f", ran at {measured_mhz:.0f} MHz" if measured_mhz else "")


def clock_label(env):
    """The locked clocks for plot titles; the memory one only when it was locked."""
    return one_clock(env, "sm") + (
        f" · {one_clock(env, 'mem')}" if env.get("locked_mem_mhz") else ""
    )


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


GPU_OPS = ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")


def export_timeline(rep):
    """One scripts/profile.sh nsys capture (<backend>_N<N>_B<B>.nsys-rep, the back-to-back bench loop
    at the clocks you locked) -> its entry in runs/<gpu>/timeline.json, per forward: kernel launches,
    memcpy / memset count, busy ms (union of every GPU operation's interval) and span ms (first start
    to last end). nsys's API tracing slows the host, so span overstates idle time on launch-bound
    shapes; gpu_ms is the event-timed median of the same profile.sh run (profiles/bench/, timed
    before the capture range opens, so untraced). idle_ms picks which of the two the plots use.
    Busy time also split by kernel type: math (gemm, attention, norm, and anything not below, so a
    fused kernel counts as math), elementwise, and copy (copy kernels plus memcpy / memset)."""
    rep = Path(rep)
    backend, rest = rep.stem.split("_N")
    n, b = (int(v) for v in rest.split("_B"))
    gpu_ms = next(  # newest bench run of this shape: the one profile.sh just wrote
        (
            r["gpu"]["median"] if "gpu" in r else float(np.median(r["gpu_ms"]))
            for f in sorted((rep.parent / "bench").glob("*.json"), reverse=True)
            for r in json.loads(f.read_text())["runs"]
            if (r["backend"], r["seq"], r["batch"]) == (backend, n, b)
        ),
        None,
    )
    db = rep.with_suffix(".sqlite")
    subprocess.run(
        ["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(db), str(rep)],
        check=True,
        capture_output=True,
    )
    con = sqlite3.connect(db)
    tables = {t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    count = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in GPU_OPS if t in tables}
    ops = sorted(
        op for t in count for op in con.execute(f"SELECT start, end FROM {t}")
    )
    kind = defaultdict(float)
    for name, ns in con.execute(
        "SELECT s.value, k.end - k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k"
        " JOIN StringIds s ON k.demangledName = s.id"
    ):
        t = kernel_type(name)
        kind[t if t in ("copy", "elementwise") else "math"] += ns
    for t in count:
        if t != "CUPTI_ACTIVITY_KIND_KERNEL":
            kind["copy"] += con.execute(f"SELECT COALESCE(SUM(end - start), 0) FROM {t}").fetchone()[0]
    forwards = con.execute(
        "SELECT COUNT(*) FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id"
        " WHERE COALESCE(e.text, s.value) = 'forward'"
    ).fetchone()[0]
    con.close()
    db.unlink()
    if not forwards or not ops:
        raise SystemExit(f"{rep}: no 'forward' NVTX ranges or no GPU work in the capture")
    busy, reach = 0, ops[0][0]
    for start, end in ops:  # sorted by start: count only the part past what is already covered
        busy += max(0, end - max(start, reach))
        reach = max(reach, end)
    out = rep.parents[1] / "timeline.json"
    timeline = read(out)
    timeline[rep.stem] = dict(
        forwards=forwards,
        kernels=count["CUPTI_ACTIVITY_KIND_KERNEL"] / forwards,
        copies=sum(v for t, v in count.items() if t != "CUPTI_ACTIVITY_KIND_KERNEL") / forwards,
        busy_ms=busy / forwards / 1e6,
        span_ms=(reach - ops[0][0]) / forwards / 1e6,
        gpu_ms=gpu_ms,
        **{f"{k}_ms": kind[k] / forwards / 1e6 for k in ("math", "elementwise", "copy")},
    )
    out.write_text(json.dumps(timeline, indent=1, sort_keys=True) + "\n")
    print("wrote", out, rep.stem, timeline[rep.stem])


def collect():
    gpus = {}
    for run in sorted(p for p in ROOT.iterdir() if (p / "bench").is_dir()):
        latest = {}
        for f in sorted(
            (run / "bench").glob("*.json")
        ):  # timestamped names sort by time
            for r in json.loads(f.read_text())["runs"]:
                latest[r["backend"], r["seq"], r["batch"]] = r
        env = read(run / "env.json")
        roof = read(run / "roofline.json")
        gpus[run.name] = dict(
            env=env,
            check=read(run / "check.json").get("passed"),
            floor={
                r["seq"]: r["floor_ms"] for r in roof.get("rows", []) if r["batch"] == 1
            },
            peaks=(roof.get("tflops"), roof.get("gbps")),
            # N -> (useful FLOPs, DRAM bytes) of one forward; bytes from the DRAM-time floor
            work={
                r["seq"]: (r["useful_gflop"] * 1e9, r["t_dram_ms"] * roof["gbps"] * 1e6)
                for r in roof.get("rows", [])
                if r["batch"] == 1
            },
            ms={
                (b, n, bb): r["gpu"]
                for (b, n, bb), r in latest.items()
                if b in LADDER
            },
            wall={
                (b, n, bb): r["wall"]
                for (b, n, bb), r in latest.items()
                if b in LADDER
            },
            # board energy per forward over the back-to-back loop (NVML; None where unsupported)
            mj={
                (b, n, bb): r["mj_per_iter"]
                for (b, n, bb), r in latest.items()
                if b in LADDER and r.get("mj_per_iter")
            },
            # average board power over that loop (older runs: energy / time)
            watts={
                (b, n, bb): r.get("watts") or r["mj_per_iter"] / r["loop_ms_per_iter"]
                for (b, n, bb), r in latest.items()
                if b in LADDER and r.get("mj_per_iter")
            },
            # (backend, N, B) -> export_timeline's entry, from scripts/profile.sh nsys
            timeline={
                (k.split("_N")[0], *(int(v) for v in k.split("_N")[1].split("_B"))): v
                for k, v in read(run / "timeline.json").items()
                if k.split("_N")[0] in LADDER
            },
            # median SM / memory clock each run measured (bench records them; older runs did not)
            **{
                k: {
                    (b, n, bb): (r.get("clocks") or {}).get(f"{k}_median")
                    for (b, n, bb), r in latest.items()
                    if b in LADDER
                }
                for k in ("sm", "mem")
            },
        )
    return gpus


def table(gpus):
    lines = [
        "# Step ladder across GPUs",
        "",
        "GPU time per forward, median ms (95% CI in runs/<gpu>/bench/). Floor: roofline at "
        "the GPU's measured peaks (B = 1 only). SM / memory clock: the lock recorded in env.json, and the "
        "median clock bench measured across the steps in that row. W: average board power during "
        "step 1 (a laptop GPU well below its rated power was power-limited). Baselines: "
        "megalaya/core/backends/baselines.py. Generated by `python -m megalaya.forward.compare`.",
        "",
        "| GPU | cc | SM clock | memory clock | check | N | B | W | "
        + " | ".join(SHORT[b] for b in LADDER) + " | floor | best / floor | best baseline / floor |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | "
        + " | ".join("---:" for _ in LADDER) + " | ---: | ---: | ---: |",
    ]
    for gpu, g in gpus.items():
        env = g["env"]
        check = {True: "pass", False: "FAIL", None: "-"}[g["check"]]
        for n, b in sorted({(n, b) for _, n, b in g["ms"]}, key=lambda k: (k[1], k[0])):
            ms = {s: g["ms"].get((s, n, b), {}).get("median") for s in LADDER}
            watts = g["watts"].get(("hf", n, b))
            floor = g["floor"].get(n) if b == 1 else None
            best = min(v for v in ms.values() if v is not None)
            base = min((ms[s] for s in BASELINES if ms[s] is not None), default=None)
            ratio = lambda v: f"{v / floor:.1f}×" if floor and v else ""  # noqa: E731
            cells = [f"{ms[s]:.2f}" if ms[s] is not None else "" for s in LADDER]
            mhz = {
                k: [v for s in LADDER if (v := g[k].get((s, n, b)))]
                for k in ("sm", "mem")
            }
            sm, mem = (
                one_clock(env, k, np.median(v) if v else None) for k, v in mhz.items()
            )
            lines.append(
                f"| {gpu} | {env.get('compute_capability', '?')} | {sm} | {mem} | {check} "
                f"| {n} | {b} | {f'{watts:.0f}' if watts else ''} | "
                + " | ".join(cells)
                + f" | {f'{floor:.2f}' if floor else ''} | {ratio(best)} | {ratio(base)} |"
            )
    return "\n".join(lines) + "\n"


MARKERS = {128: "o", 512: "s", 1024: "^"}
LEVEL_LINES = ("-.", ":")  # L2, shared-memory roofs


def measured_bytes(g, batch):
    """{(backend, N): (shared, L2, DRAM bytes)} of one forward from runs/<g>/kernels/*.csv, and the
    hardware {"L2": GB/s, "shared": GB/s} averaged over those captures. Empty for CSVs exported
    before shared memory and L2 were recorded."""
    from .kernel_roofline import kernels  # kernel_roofline imports this module

    levels, bw = {}, {"L2": [], "shared": []}
    for f in sorted((ROOT / g / "kernels").glob(f"*_N*_B{batch}.csv")):
        backend, n = f.stem.split("_N")[0], int(f.stem.split("_N")[1].split("_")[0])
        if backend not in LADDER:
            continue
        agg, _, pk = kernels(f)
        _, _, dram, smem, l2 = (sum(col) for col in zip(*agg.values()))
        if smem and l2 and dram:
            levels[backend, n] = (smem, l2, dram)
            bw["L2"].append(pk["l2_gbps"])
            bw["shared"].append(pk["smem_gbps"])
    return levels, {k: np.mean(v) for k, v in bw.items() if v}


def roofline(gpus, batch):
    names = [g for g in gpus if gpus[g]["work"] and all(gpus[g]["peaks"])]
    if batch != 1 or not names:
        print(
            "skip roofline.png: needs roofline.json (B = 1 rows) on at least one GPU, and --batch 1"
        )
        return None
    fig, axes = plt.subplots(
        1, len(names), figsize=(6 * len(names), 5.2), squeeze=False, facecolor=SURFACE
    )
    for ax, g in zip(axes[0], names):
        tflops, gbps = gpus[g]["peaks"]
        levels, cache_gbps = measured_bytes(g, batch)
        ax.set_facecolor(SURFACE)
        x = np.logspace(-1, 4, 300)
        bottom = tflops / 100
        ax.plot(
            x, np.minimum(tflops, gbps * x / 1e3), color=INK, linewidth=1.5, zorder=1
        )
        for (name, bw), style in zip(cache_gbps.items(), LEVEL_LINES):
            ax.plot(x, np.minimum(tflops, bw * x / 1e3), color=INK2, linewidth=1, linestyle=style, zorder=1)
            ax.text(  # just left of where the slope meets the compute roof
                tflops * 1e3 / bw / 1.1, tflops * 1.08, f"{name} {bw / 1e3:.1f} TB/s",
                fontsize=7, color=INK2, ha="right",
            )
        ridge = tflops * 1e3 / gbps
        ax.axvline(ridge, color=GRID, linestyle="--", linewidth=1)
        ax.text(
            ridge * 1.08,
            tflops * 1.25,
            f"ridge {ridge:.0f} FLOP/B",
            fontsize=7,
            color=INK2,
        )
        xs = []
        for n, (flops, nbytes) in sorted(gpus[g]["work"].items()):
            ai = flops / nbytes
            times = {s: gpus[g]["ms"].get((s, n, batch), {}).get("median") for s in LADDER}
            times = {s: v for s, v in times.items() if v is not None}
            fastest = min(times, key=times.get, default=None)
            for s, ms in times.items():
                perf = flops / (ms * 1e-3) / 1e12
                m = MARKERS.get(n, "o")
                if (s, n) in levels:  # measured: shared, L2, DRAM at the same y, joined
                    smem, l2, ai = (flops / b for b in levels[s, n])
                    xs += [smem, l2]
                    ax.plot([min(smem, l2), ai], [perf, perf], color=COLORS[s], linewidth=0.8, zorder=2)
                    ax.scatter(smem, perf, marker=m, s=30, facecolor=SURFACE, edgecolor=COLORS[s], linewidth=1.2, zorder=3)
                    ax.scatter(l2, perf, marker=m, s=60, facecolor=SURFACE, edgecolor=COLORS[s], linewidth=1.2, zorder=3)
                xs.append(ai)
                ax.scatter(
                    ai,
                    perf,
                    marker=m,
                    s=70,
                    color=COLORS[s],
                    edgecolor=SURFACE,
                    linewidth=1.2,
                    zorder=3,
                )
                if s not in ("hf", fastest):
                    continue  # label step 1 and the fastest only; the rest are in summary.md
                below = s == "hf"  # step 1 is slowest, so lowest: label it under, the fastest over
                ax.annotate(
                    f"{ms:.1f} ms",
                    (ai, perf),
                    xytext=(0, -12 if below else 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=COLORS[s],
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(min(10, 10 ** np.floor(np.log10(min(xs, default=10) / 1.2))), 1e4)
        ax.set_ylim(bottom, tflops * 2.5)
        ax.grid(True, which="major", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2)
        ax.set_xlabel(
            "arithmetic intensity of the forward, useful FLOP per byte", color=INK2
        )
        ax.set_ylabel("achieved TFLOP/s (useful FLOPs / GPU time)", color=INK2)
        env = gpus[g]["env"]
        ax.set_title(
            f"{env.get('gpu', g)} · B = {batch}\n{clock_label(env)}\n"
            f"roof: measured {tflops:.1f} TFLOP/s, DRAM {gbps:.0f} GB/s"
            + ("" if levels else " · DRAM only, analytic (no ncu capture)"),
            loc="left",
            fontsize=9,
            color=INK,
        )
    handles = [
        Line2D([], [], marker="o", linestyle="", color=COLORS[s], label=NAMES[s])
        for s in LADDER
        if any(k[0] == s and k[2] == batch for g in names for k in gpus[g]["ms"])
    ]
    handles += [
        Line2D([], [], marker=m, linestyle="", color=INK2, label=f"N = {n}")
        for n, m in MARKERS.items()
    ]
    handles += [
        Line2D([], [], marker="o", linestyle="", color=INK2, label="DRAM"),
        Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=SURFACE, color=INK2, label="L2"),
        Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=SURFACE, color=INK2, label="shared memory"),
    ]
    axes[0][-1].legend(
        handles=handles,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1, 1),
        labelcolor=INK,
        fontsize=8,
    )
    fig.tight_layout()
    path = ROOT / "roofline.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def grouped(gpus, name, parts, ylabel, label, layers=((None, 1, None),), log=True, note="", vertical=False,
            by_batch=False):
    """runs/<name>.png: one panel per GPU that has data, a group of bars per (N, B), one bar per step.
    parts(g) -> {(backend, N, B): (part, ...)}: each bar stacks its parts bottom to top, styled by
    layers = ((legend label or None, alpha, hatch or None), ...) in the same order; label(*parts) goes
    above it, rotated when `vertical` (long labels). by_batch: one row per GPU, one panel per B in
    it, each panel with its own y scale."""
    data = {g: parts(g) for g in gpus}
    names = [g for g in gpus if data[g]]
    if not names:
        print(f"skip {name}.png: no data")
        return None
    if by_batch:
        batches = sorted({b for g in names for _, _, b in data[g]})
        grid = [[(g, b) for b in batches] for g in names]
    else:
        grid = [[(g, None) for g in names]]
    fig, axes = plt.subplots(
        len(grid), len(grid[0]), figsize=(6 * len(grid[0]), 4.8 * len(grid)), squeeze=False,
        sharey=log and not by_batch, facecolor=SURFACE,
    )
    for ax, (g, batch) in zip(axes.flat, (p for row in grid for p in row)):
        d = {k: v for k, v in data[g].items() if batch in (None, k[2])}
        if not d:
            ax.set_visible(False)
            continue
        steps = [s for s in LADDER if any(k[0] == s for k in d)]
        cfgs = sorted({(n, b) for _, n, b in d}, key=lambda k: (k[1], k[0]))
        width = 0.76 / len(steps)
        ax.set_facecolor(SURFACE)
        for i, step in enumerate(steps):
            for j, (n, b) in enumerate(cfgs):
                if (step, n, b) not in d:
                    continue
                x = j + (i - (len(steps) - 1) / 2) * width
                bottom = 0.0
                for v, (_, alpha, hatch) in zip(d[step, n, b], layers):
                    ax.bar(x, v, width * 0.95, bottom=bottom, color=COLORS[step], alpha=alpha, hatch=hatch,
                           edgecolor=COLORS[step], linewidth=0, zorder=2)
                    bottom += v
                ax.annotate(label(*d[step, n, b]), (x, bottom), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", rotation=90 if vertical else 0, fontsize=7, color=INK)
        if log:
            ax.set_yscale("log")
        hi = max(sum(v) for v in d.values())  # headroom for the labels above the tallest bar
        ax.set_ylim(top=hi * (3 if log else 1.5 if vertical else 1.15))
        ticks = [f"N={n}" if batch else f"N={n}\nB={b}" for n, b in cfgs]
        ax.set_xticks(range(len(cfgs)), ticks, fontsize=8, color=INK2)
        ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2)
        ax.set_ylabel(ylabel, color=INK2)
        env = gpus[g]["env"]
        at = f" · B = {batch}" if batch else ""
        ax.set_title(f"{env.get('gpu', g)}{at}\n{clock_label(env)}{note}", loc="left", fontsize=9, color=INK)
    present = {s for g in names for s, _, _ in data[g]}
    handles = [Patch(color=COLORS[s], label=NAMES[s]) for s in LADDER if s in present]
    handles += [Patch(facecolor=INK2, alpha=a, hatch=h, edgecolor=INK2, linewidth=0, label=l) for l, a, h in layers if l]
    axes[0][-1].legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1, 1),
                       labelcolor=INK, fontsize=8)
    fig.tight_layout()
    path = ROOT / f"{name}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def idle_ms(step, t):
    """GPU idle ms per forward of one timeline.json entry. CUDA graphs launches the whole forward with
    one host call, so nsys tracing cannot stretch it and the capture's own gaps (span - busy) are
    exact. HF makes one call per kernel, which tracing slows, so its idle is the untraced event time
    minus busy, clipped at 0 (those come from two loops whose clocks drift by about 1%)."""
    if step in GRAPHED:  # one host call per forward (graph replay, or the megakernel's one launch)
        return t["span_ms"] - t["busy_ms"]
    return max(0.0, t["gpu_ms"] - t["busy_ms"]) if t.get("gpu_ms") else None


def latency_wall(gpus):
    """runs/latency_wall.png: GPU time per forward of every step for every (N, B), split by what a
    later step can remove, from the nsys capture (runs/<gpu>/timeline.json): math (gemm, attention,
    norm, fused kernels), elementwise kernels (fusion folds them into the gemm before them), and
    overhead: copy kernels, memcpy / memset and the GPU idle between kernels (idle_ms). The bar is
    their sum, from the profile.sh session, so it can differ from bench by the run-to-run clock
    drift. Shapes without a capture fall back to bench's median GPU time, unsplit. One row per GPU,
    one panel per B, linear y so the parts are to scale."""
    def split(g, k):
        t = gpus[g]["timeline"].get(k)
        if t and "math_ms" in t and idle_ms(k[0], t) is not None:
            return t["math_ms"], t["elementwise_ms"], t["copy_ms"] + idle_ms(k[0], t)
        return (gpus[g]["ms"][k]["median"],)

    def label(*parts):
        total = sum(parts)
        if len(parts) == 1:
            return f"{total:.1f} ms"
        return f"{total:.1f} ms ({parts[2] / total:.0%} + {parts[1] / total:.0%})"

    return grouped(
        gpus,
        "latency_wall",
        lambda g: {k: split(g, k) for k in gpus[g]["ms"]},
        "GPU time per forward, ms",
        label,
        layers=(
            ("math: gemm, attention, norm", 1, None),
            ("elementwise: fusion folds into the gemm (2nd %)", 0.55, None),
            ("overhead: launch gaps + copies (1st %)", 0.25, "////"),
        ),
        log=False,
        vertical=True,
        by_batch=True,
    )


def energy(gpus):
    """runs/energy.png: board energy per forward (NVML, over bench's back-to-back loop) of every step."""
    return grouped(
        gpus,
        "energy",
        lambda g: {k: (mj,) for k, mj in gpus[g]["mj"].items()},
        "board energy per forward, mJ (log)",
        lambda mj: f"{mj:.0f}",
    )


def latency_diff(gpus):
    """runs/latency_diff.png: step 2 minus step 1 (CUDA graphs minus HF), median wall ms per forward,
    for every (N, B) on every GPU. Below zero: graphs is faster. Medians of the latest
    run, no error bars (see bench/*.json for CIs)."""
    names = [g for g in gpus if any(s == "hf" for s, _, _ in gpus[g]["wall"])]
    if not names:
        print("skip latency_diff.png: no bench data")
        return None
    fig, axes = plt.subplots(
        1,
        len(names),
        figsize=(6 * len(names), 4.8),
        squeeze=False,
        sharey=True,
        facecolor=SURFACE,
    )
    for ax, g in zip(axes[0], names):
        wall = gpus[g]["wall"]
        have = {s: {(n, b) for t, n, b in wall if t == s} for s in ("hf", "graphs")}
        cfgs = sorted(have["hf"] & have["graphs"], key=lambda k: (k[1], k[0]))
        ax.set_facecolor(SURFACE)
        for j, (n, b) in enumerate(cfgs):
            diff = wall["graphs", n, b]["median"] - wall["hf", n, b]["median"]
            ax.bar(
                j,
                diff,
                0.6,
                color=COLORS["graphs"],
                label="CUDA graphs" if j == 0 else None,
                zorder=2,
            )
            ax.annotate(
                f"{diff:+.1f}",
                (j, diff),
                xytext=(0, 3 if diff >= 0 else -10),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK,
            )
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(
            range(len(cfgs)), [f"N={n}\nB={b}" for n, b in cfgs], fontsize=8, color=INK2
        )
        ax.grid(True, axis="y", color=GRID, linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2)
        ax.set_ylabel(
            "CUDA graphs − HF, wall ms per forward (below 0: graphs faster)", color=INK2
        )
        env = gpus[g]["env"]
        ax.set_title(
            f"{env.get('gpu', g)}\n{clock_label(env)}",
            loc="left",
            fontsize=9,
            color=INK,
        )
    axes[0][-1].legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1, 1),
        labelcolor=INK,
        fontsize=8,
    )
    fig.tight_layout()
    path = ROOT / "latency_diff.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch", type=int, default=1, help="batch size for the plot")
    args = ap.parse_args()
    gpus = collect()
    if not gpus:
        raise SystemExit(
            f"no {ROOT}/<gpu>/bench/*.json yet: run scripts/run_gpu.sh on each GPU"
        )
    md = table(gpus)
    (ROOT / "summary.md").write_text(md)
    print(md)
    print(
        "wrote",
        ROOT / "summary.md",
        roofline(gpus, args.batch),
        latency_wall(gpus),
        latency_diff(gpus),
        energy(gpus),
    )


if __name__ == "__main__":
    main()
