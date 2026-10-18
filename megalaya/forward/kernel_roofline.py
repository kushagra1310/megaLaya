"""Per-kernel roofline from Nsight Compute, one plot per GPU: uv run python -m megalaya.forward.kernel_roofline [--export] [--batch 1]

Capture first, on the GPU (needs counter access): scripts/profile.sh roofline <backend> <N> [B]
  -> runs/<gpu>/profiles/<backend>_N<N>_B<B>_roofline.ncu-rep (git-ignored, large)
--export turns each report into runs/<gpu>/kernels/<backend>_N<N>_B<B>.csv (small, committed).
Then, on any machine, every runs/<gpu>/ with kernels/*.csv and roofline.json gets
runs/<gpu>/plots/kernel_roofline.png: one panel per (N, step), each distinct kernel's achieved
TFLOP/s against its FLOPs per DRAM byte. Solid lines are the hardware peaks (tensor, FP32, DRAM)
at the clocks the kernels actually ran at, read from ncu in the same capture; the dashed line is
what a large cuBLAS GEMM and a large copy reach (megalaya.forward.roofline --save).
DRAM bytes are cold-cache: ncu flushes the caches before every kernel, so L2 reuse between
kernels does not show and arithmetic intensity reads low.
"""

import argparse
import csv
import re
import subprocess
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from megalaya.core.backends import STEPS
from megalaya.core.runs import ROOT

from .compare import COLORS, GRID, INK, INK2, NAMES, SURFACE, read

# FLOPs per counted unit. Tensor-path ops already count an FMA as 2; FMA instructions count 2.
# ponytail: the tensor counters exist on Ampere and newer only (Turing would need hmma inst counts),
# and packed half2 instructions are counted once, not twice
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
# Hardware peaks per kernel launch: per-cycle peak x the clock that launch ran at
PEAKS = {
    "tensor_tflops": ("sm__ops_path_tensor_src_bf16_dst_fp32.sum.peak_sustained", "sm__cycles_elapsed.avg.per_second", 1e-12),
    "fp32_tflops": ("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained", "sm__cycles_elapsed.avg.per_second", 2e-12),
    "dram_gbps": ("dram__bytes.sum.peak_sustained", "dram__cycles_elapsed.avg.per_second", 1e-9),
}
METRICS = [
    "gpu__time_duration.sum",
    "dram__bytes.sum",
    *FLOPS,
    *sorted({m for per_cycle, clock, _ in PEAKS.values() for m in (per_cycle, clock)}),
]  # scripts/profile.sh collects these


def number(text):
    try:
        return float(text.replace(",", ""))  # ncu prints thousands separators
    except AttributeError, ValueError:
        return 0.0  # metric missing from the report, or "n/a"


def export():
    reports = sorted(ROOT.glob("*/profiles/*_roofline.ncu-rep"))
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
                "function",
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
            / (rep.name.removesuffix("_roofline.ncu-rep") + ".csv")
        )
        out.parent.mkdir(exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kernel", "ns", "flops", "dram_bytes", "sm_mhz", *PEAKS])
            for r in rows:
                w.writerow(
                    [
                        r["Kernel Name"],
                        number(r.get("gpu__time_duration.sum")),
                        sum(k * number(r.get(m)) for m, k in FLOPS.items()),
                        number(r.get("dram__bytes.sum")),
                        number(r.get("sm__cycles_elapsed.avg.per_second")) / 1e6,
                        *(number(r.get(per_cycle)) * number(r.get(clock)) * scale
                          for per_cycle, clock, scale in PEAKS.values()),
                    ]
                )
        print("wrote", out, f"({len(rows)} kernel launches)")


def kernels(path):
    """Launches summed per kernel name {name: [ns, flops, dram bytes]}, and the hardware peaks
    (and SM clock) averaged over all launches, weighted by time."""
    agg = defaultdict(lambda: [0.0, 0.0, 0.0])
    peaks = dict.fromkeys(["sm_mhz", *PEAKS], 0.0)
    for r in csv.DictReader(path.open()):
        a = agg[r["kernel"]]
        t = float(r["ns"])
        a[0] += t
        a[1] += float(r["flops"])
        a[2] += float(r["dram_bytes"])
        for k in peaks:
            peaks[k] += t * float(r.get(k) or 0)  # 0 in CSVs exported before peaks were recorded
    total = sum(a[0] for a in agg.values())
    return agg, {k: v / total for k, v in peaks.items()}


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
            m = re.fullmatch(r"(\w+?)_N(\d+)_B(\d+)", f.stem)
            if m and int(m[3]) == batch and m[1] in STEPS:
                by_n[int(m[2])].append((m[1], f))
        if not by_n:
            print(f"skip {run.name}: no kernels/<backend>_N<N>_B{batch}.csv")
            continue

        tflops, gbps = roof["tflops"], roof["gbps"]  # measured: large cuBLAS GEMM, large copy
        ns = sorted(by_n)
        steps = sorted({STEPS[b] for files in by_n.values() for b, _ in files})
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
        for row, n in enumerate(ns):
            for backend, f in by_n[n]:
                step, (agg, pk) = STEPS[backend], kernels(f)
                ax = axes[row, steps.index(step)]
                ax.set_axis_on()
                x = np.logspace(-3, 4, 300)
                top = max(tflops, pk["tensor_tflops"])
                ax.plot(x, np.minimum(tflops, gbps * x / 1e3), color=INK2, linewidth=1.2,
                        linestyle="--", label=f"measured: GEMM {tflops:.1f} TFLOP/s, copy {gbps:.0f} GB/s")
                if pk["tensor_tflops"]:
                    bw = pk["dram_gbps"]
                    ax.plot(x, np.minimum(pk["tensor_tflops"], bw * x / 1e3), color=INK, linewidth=1.5,
                            label=f"hardware: BF16 tensor {pk['tensor_tflops']:.1f} TFLOP/s, DRAM {bw:.0f} GB/s")
                    ax.plot(x, np.minimum(pk["fp32_tflops"], bw * x / 1e3), color=INK, linewidth=1,
                            linestyle=":", label=f"hardware: FP32 (no tensor cores) {pk['fp32_tflops']:.1f} TFLOP/s")
                    ridge = pk["tensor_tflops"] * 1e3 / bw
                    ax.axvline(ridge, color=GRID, linestyle="--", linewidth=1)
                    ax.text(ridge * 1.1, top * 1.15, f"ridge {ridge:.0f} FLOP/B", fontsize=7, color=INK2)
                ax.legend(frameon=False, loc="upper left", fontsize=7)
                total = sum(a[0] for a in agg.values())
                pts = [(k, *a) for k, a in agg.items() if a[1] > 0 and a[2] > 0]
                ai = np.array([fl / by for _, _, fl, by in pts])
                perf = np.array(
                    [fl / t / 1e3 for _, t, fl, _ in pts]
                )  # FLOP/ns -> TFLOP/s
                share = np.array([t / total for _, t, _, _ in pts])
                ax.scatter(
                    ai,
                    perf,
                    s=15 + 900 * share,
                    color=COLORS[step],
                    alpha=0.75,
                    edgecolor=SURFACE,
                    linewidth=0.8,
                    zorder=3,
                )
                for i in np.argsort(-share)[:5]:  # label where the time goes
                    ax.annotate(
                        pts[i][0][:32],
                        (ai[i], perf[i]),
                        fontsize=6.5,
                        color=INK,
                        xytext=(4, 3),
                        textcoords="offset points",
                    )
                idle = sum(a[0] for a in agg.values() if a[1] == 0 or a[2] == 0) / total
                ax.text(
                    0.01,
                    0.01,
                    f"{idle:.0%} of kernel time has no FLOPs (copies, memsets), not shown",
                    transform=ax.transAxes,
                    fontsize=7,
                    color=INK2,
                    va="bottom",
                )
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlim(1e-3, 1e4)
                ax.set_ylim(1e-4, top * 2.5)
                ax.grid(True, which="major", color=GRID, linewidth=0.6)
                ax.set_xlabel("arithmetic intensity, FLOP per DRAM byte")
                ax.set_ylabel("achieved TFLOP/s")
                ax.set_title(
                    f"step {NAMES[step]} · N = {n}, B = {batch} · SM at {pk['sm_mhz']:.0f} MHz (time-weighted)",
                    loc="left",
                    fontsize=9,
                )
        fig.suptitle(
            f"{roof.get('gpu', run.name)} · per-kernel roofline, point size = share of GPU time\n"
            "DRAM bytes are cold-cache (ncu flushes caches per kernel), so intensity reads low",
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
