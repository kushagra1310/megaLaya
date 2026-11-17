"""Per-kernel Nsight Compute counters for the hierarchical forward roofline: uv run python -m megalaya.forward.kernel_roofline

Capture first, on the GPU (needs counter access):
    scripts/profile.sh roofline <backend> <N> [B] -> runs/<gpu>/profiles/<backend>_N<N>_B<B>_roofline.ncu-rep (git-ignored, large)

This turns each report into runs/<gpu>/kernels/<backend>_N<N>_B<B>.csv (small, committed): per
launch, time, FLOPs, and DRAM / L2 / shared-memory bytes, with the hardware peaks at the clocks it
ran at. megalaya.forward.compare sums them per forward into runs/roofline.png.
The capture replays the whole application (one forward) with warm caches, so each kernel sees the
cache state the previous kernels left; ncu still runs the kernels one at a time.
"""

import argparse
import csv
import subprocess
from collections import defaultdict


from megalaya.core.kernel_types import kernel_type
from megalaya.core.runs import ROOT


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
        for a in (agg[r["kernel"]], types[kernel_type(r["kernel"])]):
            for i, v in enumerate(vals):
                a[i] += v
        for k in peaks:
            peaks[k] += t * float(
                r.get(k) or 0
            )  # 0 in CSVs exported before peaks were recorded
    total = sum(a[0] for a in agg.values())
    return agg, types, {k: v / total for k, v in peaks.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", action="store_true", help="kept for old invocations; export always runs")
    ap.add_argument("--batch", type=int, default=1, help="unused")
    ap.parse_args()
    export()


if __name__ == "__main__":
    main()
