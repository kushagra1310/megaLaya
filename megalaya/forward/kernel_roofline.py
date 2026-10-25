"""Per-kernel roofline from Nsight Compute, one plot per GPU: uv run python -m megalaya.forward.kernel_roofline [--export] [--batch 1]

Capture first, on the GPU (needs counter access):
    scripts/profile.sh roofline <backend> <N> [B] -> runs/<gpu>/profiles/<backend>_N<N>_B<B>_roofline.ncu-rep (git-ignored, large)

--export turns each report into
    runs/<gpu>/kernels/<backend>_N<N>_B<B>.csv (small, committed).

Then, on any machine, every runs/<gpu>/ with kernels/*.csv and roofline.json gets
runs/<gpu>/plots/kernel_roofline.png: one panel per (N, step), each distinct kernel's achieved
TFLOP/s against its FLOPs per DRAM byte. Solid lines are the hardware peaks (tensor, FP32, DRAM)
at the clocks the kernels actually ran at, read from ncu in the same capture; the dashed line is
what a large cuBLAS GEMM and a large copy reach (megalaya.forward.roofline --save).
The capture replays the whole application (one forward) with warm caches, so each kernel sees the
cache state the previous kernels left; ncu still runs the kernels one at a time.
Shared-memory and L2 bytes feed the hierarchical forward roofline in megalaya.forward.compare.
"""

import argparse
import csv
import re
import subprocess
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from megalaya.core.backends import LADDER
from megalaya.core.kernel_types import kernel_type
from megalaya.core.runs import ROOT

from .compare import COLORS, GRID, INK, INK2, NAMES, SURFACE, clock_label, read

# FLOPs per counted unit. Tensor-path ops already count an FMA as 2; FMA instructions count 2.
# ponytail: packed half2 instructions are counted once, not twice
FLOPS = {
    "sm__ops_path_tensor_src_bf16_dst_fp32.sum": 1,
    "sm__ops_path_tensor_src_fp16_dst_fp32.sum": 1,
    "sm__ops_path_tensor_src_fp16_dst_fp16.sum": 1,
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum": 2,
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_hfma_pred_on.sum": 2,
    "smsp__sass_thread_inst_executed_op_hadd_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_hmul_pred_on.sum": 1,
}
# Some chips (GA107, the RTX A500) have no sm__ops_path_tensor_* counters: those read 0. There,
# tensor FLOPs come from tensor-pipe busy cycles, which scale with FLOPs whatever the MMA shape
# (an m16n8k16 holds the pipe 16 cycles, an m16n8k8 8): 4096 FLOP / 16 cycles for 16-bit inputs.
# Checked on the A500: QKV / out / MLP-up GEMMs at N = 128 give exactly 2 x 128 x 384 x {1152, 384, 2304}.
TENSOR_CYCLES = "sm__pipe_tensor_op_hmma_cycles_active.sum"
HMMA_FLOPS_PER_CYCLE = 256
# Hardware peaks per kernel launch: per-cycle peak x the clock that launch ran at
PEAKS = {
    "tensor_tflops": (
        "sm__ops_path_tensor_src_bf16_dst_fp32.sum.peak_sustained",
        "sm__cycles_elapsed.avg.per_second",
        1e-12,
    ),
    "fp32_tflops": (
        "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained",
        "sm__cycles_elapsed.avg.per_second",
        2e-12,
    ),
    "dram_gbps": (
        "dram__bytes.sum.peak_sustained",
        "dram__cycles_elapsed.avg.per_second",
        1e-9,
    ),
    # shared memory: LDS/LDSM/STS wavefronts, up to 128 B each (32 banks x 4 B)
    "smem_gbps": (
        "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.peak_sustained",
        "l1tex__cycles_elapsed.avg.per_second",
        128e-9,
    ),
    # L2 -> SM traffic, as ncu's hierarchical roofline section defines it for sm_75-sm_89
    "l2_gbps": (
        "lts__lts2xbar_cycles_active.sum.peak_sustained",
        "lts__cycles_elapsed.avg.per_second",
        32e-9,
    ),
}
# Bytes per counted unit at each level (same source as the peaks). Shared bytes are an upper bound:
# a wavefront that touches fewer than 32 banks still counts 128 B.
# (ncu's L1 roofline counter skips shared memory, where GEMMs and attention do most of their loads.)
BYTES = {
    "smem_bytes": ("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", 128),
    "l2_bytes": ("lts__lts2xbar_cycles_active.sum", 32),
}
METRICS = [
    "gpu__time_duration.sum",
    "dram__bytes.sum",
    *(m for m, _ in BYTES.values()),
    *FLOPS,
    TENSOR_CYCLES,
    f"{TENSOR_CYCLES}.peak_sustained",
    *sorted({m for per_cycle, clock, _ in PEAKS.values() for m in (per_cycle, clock)}),
]  # scripts/profile.sh collects these


def number(text):
    try:
        return float(text.replace(",", ""))  # ncu prints thousands separators
    except AttributeError, ValueError:
        return 0.0  # metric missing from the report, or "n/a"


def export():
    # ncu 2026.x writes compressed .ncu-repz; older versions .ncu-rep
    reports = sorted(p for p in ROOT.glob("*/profiles/*_roofline.ncu-rep*") if p.suffix in (".ncu-rep", ".ncu-repz"))
    if not reports:
        print(
            "no runs/<gpu>/profiles/*_roofline.ncu-rep: run scripts/profile.sh roofline <backend> <N> first"
        )
    for rep in reports:
        raw = subprocess.run(
            [
                "ncu",
                "--import",
                str(rep),
                "--csv",
                "--page",
                "raw",
                "--print-units",
                "base",
                "--print-kernel-base",
                "demangled",  # full names: short ones ("Kernel2") hide what the kernel is
                "--metrics",
                ",".join(METRICS),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        rows = list(csv.DictReader(raw.splitlines()))[1:]  # first row holds the units
        out = (
            rep.parent.parent
            / "kernels"
            / (rep.name.removesuffix(rep.suffix).removesuffix("_roofline") + ".csv")
        )
        out.parent.mkdir(exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "kernel",
                    "type",
                    "ns",
                    "flops",
                    "dram_bytes",
                    "sm_mhz",
                    "mem_mhz",
                    *BYTES,
                    *PEAKS,
                ]
            )
            for r in rows:
                flops = sum(k * number(r.get(m)) for m, k in FLOPS.items())
                peaks = {
                    name: number(r.get(per_cycle)) * number(r.get(clock)) * scale
                    for name, (per_cycle, clock, scale) in PEAKS.items()
                }
                sm_hz = number(r.get("sm__cycles_elapsed.avg.per_second"))
                if not peaks["tensor_tflops"]:  # no tensor-path counters on this chip
                    flops += HMMA_FLOPS_PER_CYCLE * number(r.get(TENSOR_CYCLES))
                    peaks["tensor_tflops"] = (
                        number(r.get(f"{TENSOR_CYCLES}.peak_sustained")) * sm_hz * HMMA_FLOPS_PER_CYCLE * 1e-12
                    )
                w.writerow(
                    [
                        r["Kernel Name"],
                        kernel_type(r["Kernel Name"]),
                        number(r.get("gpu__time_duration.sum")),
                        flops,
                        number(r.get("dram__bytes.sum")),
                        sm_hz / 1e6,
                        number(r.get("dram__cycles_elapsed.avg.per_second"))
                        / 1e6,  # = nvidia-smi's memory clock
                        *(number(r.get(m)) * k for m, k in BYTES.values()),
                        *peaks.values(),
                    ]
                )
        print("wrote", out, f"({len(rows)} kernel launches)")


def kernels(path):
    """Launches summed per kernel {name: [ns, flops, dram bytes, shared bytes, l2 bytes]} and per
    kernel type (same lists), and the hardware peaks (and clocks) averaged over all launches,
    weighted by time. Columns missing from older CSVs read as 0."""
    agg = defaultdict(lambda: [0.0] * 5)
    types = defaultdict(lambda: [0.0] * 5)
    peaks = dict.fromkeys(["sm_mhz", "mem_mhz", *PEAKS], 0.0)
    for r in csv.DictReader(path.open()):
        t = float(r["ns"])
        vals = [t, *(float(r.get(k) or 0) for k in ("flops", "dram_bytes", *BYTES))]
        for a in (agg[r["kernel"]], types[r.get("type") or kernel_type(r["kernel"])]):
            for i, v in enumerate(vals):
                a[i] += v
        for k in peaks:
            peaks[k] += t * float(
                r.get(k) or 0
            )  # 0 in CSVs exported before peaks were recorded
    total = sum(a[0] for a in agg.values())
    return agg, types, {k: v / total for k, v in peaks.items()}


def plot(batch):
    for run in sorted(p for p in ROOT.iterdir() if (p / "kernels").is_dir()):
        roof = read(run / "roofline.json")
        if not roof:
            print(
                f"skip {run.name}: no roofline.json (run megalaya.forward.roofline --save there)"
            )
            continue
        by_n = defaultdict(list)
        for f in sorted((run / "kernels").glob("*.csv")):
            m = re.fullmatch(r"([\w-]+?)_N(\d+)_B(\d+)", f.stem)  # backends like hf-bf16
            if m and int(m[3]) == batch and m[1] in LADDER:
                by_n[int(m[2])].append((m[1], f))
        if not by_n:
            print(f"skip {run.name}: no kernels/<backend>_N<N>_B{batch}.csv")
            continue

        tflops, gbps = (
            roof["tflops"],
            roof["gbps"],
        )  # measured: large cuBLAS GEMM, large copy
        env = read(run / "env.json")
        ns = sorted(by_n)
        present = {b for files in by_n.values() for b, _ in files}
        steps = [b for b in LADDER if b in present]
        # one panel per (N, step): the steps share most kernels, so overlaid points would hide each other
        fig, axes = plt.subplots(
            len(ns),
            len(steps),
            figsize=(6 * len(steps), 5 * len(ns)),
            squeeze=False,
            sharex=True,
            sharey=True,
        )
        fig.patch.set_facecolor(SURFACE)
        for ax in axes.flat:
            ax.set_facecolor(SURFACE)
            ax.set_axis_off()  # switched back on for panels that have data
        # x reaches the highest-intensity kernel of any panel: with warm caches GEMMs read almost
        # nothing from DRAM and land beyond 1e4 FLOP/B
        ai_max = max(
            fl / by
            for files in by_n.values()
            for _, f in files
            for _, fl, by, *_ in kernels(f)[0].values()
            if fl > 0 and by > 0
        )
        xhi = max(1e4, 10 ** np.ceil(np.log10(ai_max * 2)))
        for row, n in enumerate(ns):
            for backend, f in by_n[n]:
                step, (agg, types, pk) = backend, kernels(f)
                ax = axes[row, steps.index(step)]
                ax.set_axis_on()
                x = np.logspace(-1, np.log10(xhi), 300)
                top = max(tflops, pk["tensor_tflops"])
                ax.plot(
                    x,
                    np.minimum(tflops, gbps * x / 1e3),
                    color=INK2,
                    linewidth=1.2,
                    linestyle="--",
                    label=f"measured: GEMM {tflops:.1f} TFLOP/s, copy {gbps:.0f} GB/s",
                )
                if pk["tensor_tflops"]:
                    bw = pk["dram_gbps"]
                    ax.plot(
                        x,
                        np.minimum(pk["tensor_tflops"], bw * x / 1e3),
                        color=INK,
                        linewidth=1.5,
                        label=f"hardware: BF16 tensor {pk['tensor_tflops']:.1f} TFLOP/s, DRAM {bw:.0f} GB/s",
                    )
                    ax.plot(
                        x,
                        np.minimum(pk["fp32_tflops"], bw * x / 1e3),
                        color=INK,
                        linewidth=1,
                        linestyle=":",
                        label=f"hardware: FP32 (no tensor cores) {pk['fp32_tflops']:.1f} TFLOP/s",
                    )
                    ridge = pk["tensor_tflops"] * 1e3 / bw
                    ax.axvline(ridge, color=GRID, linestyle="--", linewidth=1)
                    ax.text(
                        ridge * 1.1,
                        top * 1.15,
                        f"ridge {ridge:.0f} FLOP/B",
                        fontsize=7,
                        color=INK2,
                    )
                ax.legend(frameon=False, loc="lower right", fontsize=7)
                total = sum(a[0] for a in agg.values())

                # every kernel as a faint dot, then one labelled point per kernel type
                pts = np.array(
                    [
                        (fl / by, fl / t / 1e3)
                        for t, fl, by, *_ in agg.values()
                        if fl > 0 and by > 0
                    ]
                )
                ax.scatter(
                    pts[:, 0],
                    pts[:, 1],
                    s=12,
                    color=COLORS[step],
                    alpha=0.25,
                    linewidth=0,
                    zorder=2,
                )
                for name, (t, fl, by, *_) in sorted(
                    types.items(), key=lambda kv: -kv[1][0]
                ):
                    if fl == 0 or by == 0:
                        continue
                    share = t / total
                    xy = (fl / by, fl / t / 1e3)  # FLOP/ns -> TFLOP/s
                    ax.scatter(
                        *xy,
                        s=30 + 600 * share,
                        color=COLORS[step],
                        edgecolor=INK,
                        linewidth=0.8,
                        zorder=3,
                    )
                    ax.annotate(
                        f"{name} {share:.0%}",
                        xy,
                        xytext=(9, -3),
                        textcoords="offset points",
                        fontsize=8,
                        color=INK,
                    )
                idle = sum(a[0] for a in agg.values() if a[1] == 0) / total
                cached = sum(a[0] for a in agg.values() if a[1] > 0 and a[2] == 0) / total
                ax.text(
                    0.01,
                    0.98,
                    f"not shown: {idle:.0%} of kernel time has no FLOPs (copies, memsets)"
                    + (f", {cached:.0%} has no DRAM traffic (all from cache)" if cached >= 0.005 else ""),
                    transform=ax.transAxes,
                    fontsize=7,
                    color=INK2,
                    va="top",
                )
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlim(1e-1, xhi)
                ax.set_ylim(1e-3, top * 2.5)
                ax.grid(True, which="major", color=GRID, linewidth=0.6)
                ax.set_xlabel("arithmetic intensity, FLOP per DRAM byte")
                ax.set_ylabel("achieved TFLOP/s")
                ax.set_title(
                    f"{NAMES[step]} · N = {n}, B = {batch}\n{clock_label(env)}",
                    loc="left",
                    fontsize=9,
                )
        fig.suptitle(
            f"{roof.get('gpu', run.name)} · per-kernel roofline · labelled points: kernel types, size = share of GPU time; faint dots: individual kernels\n"
            "whole-application capture, warm caches (kernels still run one at a time under ncu)",
            x=0.01,
            ha="left",
            fontsize=10,
        )
        fig.tight_layout()
        out = run / "plots" / "kernel_roofline.png"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--export",
        action="store_true",
        help="convert runs/*/profiles/*_roofline.ncu-rep first",
    )
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()
    if args.export:
        export()
    plot(args.batch)


if __name__ == "__main__":
    main()
