"""Typed-decisions plots: flame graphs, confusion matrices, latency CDF, reliability diagrams.

Run from the repo root after eval_typed.py / profile_run.py: uv run python -m megalaya.e2e.plots
--data jevbench: confusion + reliability of eval_typed --data jevbench (runs/<gpu>/jevbench/)
into runs/<gpu>/plots/jevbench/; choice panels there are by option position (A = first shown).
Reads runs/<gpu>/eval/<model>.jsonl and runs/<gpu>/profiles/<model>_<backend>_{cpu,gpu}.folded (skips what's missing).
Writes PNGs (and interactive flame graph SVGs) to runs/<gpu>/plots/.
"""

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from megalaya.core.backends import STEPS
from megalaya.core.runs import run_dir

# validated categorical slots 1-5: the two models on their own runtimes, then Julia-1 on other
# backends (eval_typed --backend)
MODELS = {"julia": "#2a78d6", "laya": "#eb6834", "julia-graphs": "#1baf7a",
          "julia-unfused": "#eda100", "julia-fused": "#e87ba4",
          "julia-mega": "#e34948", "julia-mega-head": "#9c2a24"}
NAMES = {"julia": "Julia-1", "laya": "Laya (base)", "julia-graphs": "Julia-1 · CUDA graphs",
         "julia-unfused": "Julia-1 · julia-cuda per-step", "julia-fused": "Julia-1 · julia-cuda layer kernel",
         "julia-mega": "Julia-1 · julia-cuda megakernel",
         "julia-mega-head": "Julia-1 · julia-cuda megakernel incl. head"}
# GLiDE-0.4B (MEGALAYA_MODEL=glide: runs/glide/<gpu>/): its runtime and its backends, the same slots
MODELS |= {"glide": "#2a78d6", "glide-graphs": "#1baf7a", "glide-unfused": "#eda100",
           "glide-fused": "#e87ba4", "glide-mega": "#e34948"}
NAMES |= {"glide": "GLiDE-0.4B", "glide-graphs": "GLiDE-0.4B · CUDA graphs",
          "glide-unfused": "GLiDE-0.4B · julia-cuda per-step", "glide-fused": "GLiDE-0.4B · julia-cuda layer kernel",
          "glide-mega": "GLiDE-0.4B · julia-cuda megakernel"}
FLAME_COLORS = {"julia": "blue", "laya": "orange", "glide": "blue"}  # flamegraph.pl palettes, matching MODELS
BACKEND_NAMES = {
    "hf": "HF eager",
    "graphs": "CUDA graphs",
    "fused": "julia-cuda layer kernel",
    "unfused": "julia-cuda per-step kernels",
    "mega": "full megakernel",
    "mega-head": "full megakernel incl. head",
    "reference": "op-by-op reference",
    "hf-bf16": "BF16 weights (baseline)",
    "graphs-bf16": "BF16 weights + CUDA graphs (baseline)",
    "compile": "torch.compile (baseline)",
    "compile-graphs": "torch.compile + CUDA graphs (baseline)",
    "unfused-batch": "julia-cuda per-step kernels, batch as one pass",
    "fused-batch": "julia-cuda layer kernel, batch as one pass",
    "mega-batch": "julia-cuda megakernel, batch as one pass",
}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list(
    "seq", ["#fcfcfb", "#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"]
)

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": GRID,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)
OUT = run_dir("plots")
SRC, TITLE = "eval", ""  # main() switches these for --data jevbench


def load(model):
    path = run_dir(SRC) / f"{model}.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else None


def meta(model):
    path = run_dir(SRC) / f"{model}.meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


# ---------- flame graphs ----------


def clean(frame):
    frame = re.sub(
        r"_?(at|object at) ?_?0x[0-9a-f]+", "", frame
    )  # addresses split identical frames
    frame = re.sub(r"\S*/(site-packages|snapshots/[0-9a-f]+)/", "", frame)
    return frame.replace("_<", "<").strip("_ ")


def read_folded(path):
    """Folded stacks, trimmed to frames below the decide() lambda in eval_typed (drops model loading)."""
    stacks = defaultdict(int)
    for line in path.open():
        stack, _, count = line.rstrip().rpartition(" ")
        frames = stack.split(";")
        root = next(
            (i for i, f in enumerate(frames) if "<lambda>" in f and "eval_typed" in f),
            None,
        )
        if root is not None and frames[root + 1 :]:
            stacks[tuple(clean(f) for f in frames[root + 1 :])] += int(count)
    return stacks


def flame_graphs():
    """Interactive SVGs (hover, click-to-zoom, Ctrl+F search) via Brendan Gregg's flamegraph.pl."""
    for kind, unit in [
        ("cpu", "py-spy samples, wall time incl. GPU waits"),
        ("gpu", "CUDA time per launching Python stack"),
    ]:
        found = sorted(run_dir("profiles").glob(f"*_*_{kind}.folded"))
        if not found:
            print(f"skip {kind} flame graphs: no runs/<gpu>/profiles/<model>_<backend>_{kind}.folded")
        for p in found:
            m, backend, _ = p.stem.split("_")
            label = BACKEND_NAMES[backend] + (f" (step {STEPS[backend]})" if backend in STEPS else "")
            folded = "".join(
                f"{';'.join(fr)} {c}\n" for fr, c in read_folded(p).items()
            )
            svg = subprocess.run(
                [
                    "perl",
                    "-CA",  # decode the title as UTF-8; flamegraph.pl only decodes stdin
                    str(Path(__file__).with_name("flamegraph.pl")),
                    "--colors",
                    FLAME_COLORS[m],
                    "--width",
                    "1600",
                    "--title",
                    f"{NAMES[m]} · {label} · {kind.upper()} flame graph",
                    "--subtitle",
                    unit,
                    "--countname",
                    "samples" if kind == "cpu" else "ns",
                ],
                input=folded,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            (OUT / f"flame_{kind}_{m}_{backend}.svg").write_text(svg)


# ---------- confusion matrices ----------


def confusion(rows):
    by_q = defaultdict(list)
    for r in rows:
        by_q[(r["workflow"], r["qid"])].append(r)
    return by_q


def confusion_matrices(data):
    per_model = {m: confusion(rows) for m, rows in data.items()}
    workflows = sorted({w for cm in per_model.values() for w, _ in cm})
    for wf in workflows:
        qids = sorted({q for cm in per_model.values() for w, q in cm if w == wf})
        fig, axes = plt.subplots(
            len(data),
            len(qids),
            figsize=(3.3 * len(qids), 3.4 * len(data)),
            squeeze=False,
        )
        for i, (m, cm) in enumerate(per_model.items()):
            for j, q in enumerate(qids):
                ax, rows = axes[i, j], cm[(wf, q)]
                # union in first-seen order: JevBench panels mix 3-6 options
                labels = list(dict.fromkeys(k for r in rows for k in r["gold_probs"]))
                idx = {k: n for n, k in enumerate(labels)}
                mat = np.zeros((len(labels), len(labels)), int)
                for r in rows:
                    mat[idx[r["gold"]], idx[r["pred"]]] += 1
                norm = mat / np.maximum(mat.sum(1, keepdims=True), 1)
                ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
                for a in range(len(labels)):
                    for b in range(len(labels)):
                        ax.text(
                            b,
                            a,
                            mat[a, b],
                            ha="center",
                            va="center",
                            fontsize=8,
                            color=SURFACE if norm[a, b] > 0.55 else INK,
                        )
                ax.set_xticks(
                    range(len(labels)), labels, rotation=45, ha="right", fontsize=7
                )
                ax.set_yticks(range(len(labels)), labels, fontsize=7)
                ax.grid(False)
                acc = np.trace(mat) / mat.sum()
                ax.set_title(
                    f"{NAMES[m]} · {q}  (acc {acc:.2f})", fontsize=9, loc="left"
                )
                if j == 0:
                    ax.set_ylabel("gold")
                if i == len(data) - 1:
                    ax.set_xlabel("predicted")
        fig.suptitle(
            f"{wf} · rows = gold · choice by option position"
            if SRC == "jevbench"
            else f"{wf} · rows = gold label, cell shade = row share, number = count",
            x=0.01,
            ha="left",
        )
        fig.tight_layout()
        fig.savefig(OUT / f"confusion_{wf}.png", dpi=130)
        plt.close(fig)


# ---------- latency CDF ----------


def latency_cdf(data):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m, rows in data.items():
        ms = np.sort(list({r["id"]: r["case_ms"] for r in rows}.values()))
        y = np.arange(1, len(ms) + 1) / len(ms)
        ax.plot(ms, y, color=MODELS[m], linewidth=2, label=NAMES[m])
        p50, p95 = np.percentile(ms, [50, 95])
        ax.text(
            ms[-1] * 1.03,
            1.0,
            f"{NAMES[m]}\nP50 {p50:.0f} ms · P95 {p95:.0f} ms",
            fontsize=8,
            color=INK,
            va="top",
        )
    ax.set_xscale("log")
    ax.set_xlabel("latency per case (5 questions, one call), ms · log scale")
    ax.set_ylabel("share of cases ≤ x")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", frameon=False)
    cases = max(len({r["id"] for r in rows}) for rows in data.values())
    gpu = ", ".join(sorted({meta(m).get("gpu", "unknown GPU") for m in data}))
    ax.set_title(f"Latency CDF · typed-decisions test, {cases} cases, {gpu}", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "latency_cdf.png", dpi=130)
    plt.close(fig)


# ---------- reliability ----------


def reliability(data, bins=10):
    # Two stacked panels sharing x, not a dual axis
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    top.plot(
        [0, 1],
        [0, 1],
        color=INK2,
        linewidth=1,
        linestyle="--",
        label="perfect calibration",
    )
    edges = np.linspace(0, 1, bins + 1)
    width = 1 / bins / (len(data) + 1)
    for k, (m, rows) in enumerate(data.items()):
        conf = np.array([max(r["probs"].values()) for r in rows])
        ok = np.array([r["correct"] for r in rows], float)
        which = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
        xs, ys, ns = [], [], []
        for b in range(bins):
            sel = which == b
            if sel.any():
                xs.append(conf[sel].mean())
                ys.append(ok[sel].mean())
            ns.append(sel.sum())
        ece = sum(
            abs(ok[which == b].mean() - conf[which == b].mean()) * (which == b).sum()
            for b in range(bins)
            if (which == b).any()
        ) / len(conf)
        top.plot(
            xs,
            ys,
            color=MODELS[m],
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=f"{NAMES[m]} · ECE {ece:.3f}",
        )
        bottom.bar(
            edges[:-1] + width * (k + 0.5),
            ns,
            width=width,
            color=MODELS[m],
            edgecolor=SURFACE,
            linewidth=1,
        )
    top.set_ylabel("accuracy in bin")
    top.set_ylim(0, 1)
    top.legend(frameon=False, loc="upper left")
    top.set_title(
        f"{TITLE or 'Reliability · '}confidence = max option probability, "
        f"{max(map(len, data.values())):,} questions",
        loc="left",
    )
    bottom.set_ylabel("questions")
    bottom.set_xlabel("predicted confidence")
    bottom.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(OUT / "reliability.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if "--data" in sys.argv and sys.argv[sys.argv.index("--data") + 1] == "jevbench":
        SRC, TITLE, OUT = "jevbench", "JevBench reliability · ", run_dir("plots", "jevbench")
    OUT.mkdir(exist_ok=True)
    data = {m: rows for m in MODELS if (rows := load(m))}
    if SRC == "eval":
        flame_graphs()
    if data:
        confusion_matrices(data)
        reliability(data)
        if SRC == "eval":  # JevBench: accuracy only
            latency_cdf(data)
    else:
        print(f"skip result plots: run megalaya/e2e/eval_typed.py first (runs/<gpu>/{SRC}/)")
    print("wrote", sorted(p.name for p in OUT.glob("*.[ps][nv]g")))
