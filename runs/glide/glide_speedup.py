"""GLiDE-0.4B: engine speedup over compile+graphs on the A500 and L40S, B=1 and B=5 one pass.
Usage: python -I glide_plot.py <repo> <out.png>"""
import glob, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
G = repo / "runs/glide"


def load(pattern):
    d = {}
    for f in sorted(glob.glob(str(G / pattern))):
        for r in json.load(open(f))["runs"]:
            d[(r["backend"], r["seq"], r["batch"])] = r["gpu"]["median"]
    return d


def floor(gpu):
    return {r["seq"]: r["floor_ms"] for r in json.load(open(G / gpu / "roofline.json"))["rows"] if r["batch"] == 1}


A = "RTX-A500-Laptop-GPU"
a_rerun, a_t0, a_t1, a_p1 = (load(f"{A}/bench/20261201-*.json"), load(f"{A}/tune-2026-12-03/ab-tune0/*.json"),
                            load(f"{A}/tune-2026-12-03/ab-tune1/*.json"), load(f"{A}/tune-2026-12-03/ab-plan1/*.json"))
l_run2, l_t0, l_t1, l_cg = (load("L40S/bench/*.json"), load("L40S/tune-2026-12-03/bench-tune0/*.json"),
                            load("L40S/tune-2026-12-03/bench-tune1/*.json"), load("L40S/tune-2026-12-03/bench-torch/*.json"))

# series: (label, style key, [(source, backend, baseline source)])
gpus = {
    "RTX A500 Laptop (16 SMs, SM locked 600 MHz)": dict(
        Ns=[128, 512, 1024], floor=floor(A),
        cg=a_rerun,
        B1={"step": (a_t1, "unfused"), "rule": (a_t0, "unfused"), "layer": (a_p1, "fused"), "mega": (a_p1, "mega")},
        B5={"step": (a_t1, "unfused-batch"), "rule": (a_t0, "unfused-batch"),
            "layer": (a_rerun, "fused-batch"), "mega": (a_rerun, "mega-batch")},
    ),
    "L40S (142 SMs, clocks unlocked, power-capped)": dict(
        Ns=[128, 256, 512, 768, 1024], floor=floor("L40S"),
        cg=l_cg,
        B1={"step": (l_t1, "unfused"), "rule": (l_t0, "unfused"), "layer": (l_t1, "fused"), "mega": (l_t1, "mega")},
        B5={"step": (l_t1, "unfused-batch"), "rule": (l_t0, "unfused-batch"),
            "layer": (l_run2, "fused-batch"), "mega": (l_run2, "mega-batch")},
    ),
}
# run2's one-pass layer/mega are compared with run2's own compile+graphs (same session).
base_of = {id(l_run2): l_run2}

STY = {
    "step": dict(label="per-step kernels, tuned", color="#257de0", ls="-", marker="o", mfc="#257de0"),
    "rule": dict(label="per-step kernels, built-in rule", color="#257de0", ls=(0, (4, 3)), marker="o", mfc="white", alpha=0.75),
    "layer": dict(label="layer kernel (step 3)", color="#f47230", ls="-", marker="s", mfc="#f47230"),
    "mega": dict(label="megakernel (step 4)", color="#00b894", ls="-", marker="D", mfc="#00b894"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), sharey=True)
rows = []
for (gname, g), axrow in zip(gpus.items(), axes):
    for (bkey, B), ax in zip((("B1", 1), ("B5", 5)), axrow):
        ax.axhline(1.0, color=INK2, lw=1.2, label="compile+graphs (= 1×)")
        if B == 1:
            fN = [n for n in g["Ns"] if n in g["floor"]]
            ax.plot(fN, [g["cg"][("compile-graphs", n, 1)] / g["floor"][n] for n in fN], color="#9c9c9c",
                    ls=":", lw=2, marker="x", ms=7, label="roofline floor")
        for key, (src, be) in g[bkey].items():
            base = base_of.get(id(src), g["cg"])
            Ns = [n for n in g["Ns"] if (be, n, B) in src and ("compile-graphs", n, B) in base]
            sp = [base[("compile-graphs", n, B)] / src[(be, n, B)] for n in Ns]
            s = dict(STY[key])
            lab = s.pop("label")
            ax.plot(Ns, sp, lw=2, ms=8, mec=s["color"], label=lab, **s)
            for n, v in zip(Ns, sp):
                rows.append((gname.split(" (")[0], B, key, n, src[(be, n, B)], base[("compile-graphs", n, B)], v))
        ax.set_xticks(g["Ns"])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_title(f"{gname}\n{'1 input' if B == 1 else '5 inputs in one pass'}", color=INK, loc="left", fontsize=10.5)
        ax.set_xlabel("tokens per input")
    axrow[0].set_ylabel("speedup over compile+graphs (×)")

h, l = axes[0, 0].get_legend_handles_labels()
h5, l5 = axes[0, 1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.068), ncol=3, frameon=False, fontsize=9.5)
fig.suptitle("GLiDE-0.4B forward pass: julia-cuda engine vs the best PyTorch (compile+graphs), GPU time, higher is better",
             color=INK, fontsize=12, x=0.02, ha="left")
fig.text(0.02, 0.06, "L40S: per-step, layer kernel and megakernel at B=1, and compile+graphs, come from one session on an idle GPU "
         "(tune-2026-12-03).\nThe one-pass layer kernel and megakernel at B=5 are from run 2 (built-in plans), against run 2's own compile+graphs.\n"
         "A500: per-step from tune-2026-12-03 (same session, rule vs tuned), the rest from the 2026-12-01 rerun. "
         "Roofline floor: the time at the GPU's measured bandwidth and tensor throughput.",
         fontsize=8, color=INK2, va="top")
fig.tight_layout(rect=(0, 0.15, 1, 0.95))
fig.savefig(out, dpi=150, facecolor="white")
for r in rows:
    print(*r[:4], f"{r[4]:.3f} {r[5]:.3f} {r[6]:.2f}")
