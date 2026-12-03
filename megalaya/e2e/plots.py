"""Result plots per benchmark, and flame graphs: uv run python -m megalaya.e2e.plots

Run from the repo root after eval_typed.py / profile_run.py / decision_index.py. Draws whatever
runs/<gpu>/ holds, one folder per benchmark under runs/<gpu>/plots/:
  typed-decisions/  eval/<model>.jsonl: confusion/<workflow>.png, reliability, latency CDF
  jevbench/         jevbench/<model>.jsonl: confusion/<tier>.png (choice panels by option
                    position, A = first shown), reliability
  bfcl/ anli/ bright/ mmlu-pro/   decision-index/<model>/: score against chance, latency CDF, and
                    (gold labels from the locally rebuilt suite, see decision_index.py) confusion and
                    reliability; BRIGHT is a ranking task, so score and latency only; MMLU-Pro adds
                    accuracy per subject
Confusion matrices have a row per model on its own runtime; the other Julia-1 backends appear in
the typed-decisions latency CDF and reliability. Flame graph SVGs (profiles/<model>_<backend>_{cpu,gpu}.folded)
go to plots/ itself.
"""

import gzip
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

# one hue per model (Julia-1 blue, Laya orange, Ettin green); Julia-1 on other backends
# (eval_typed --backend) are shades of its blue, told apart by line style
MODELS = {"julia": "#2a78d6", "laya": "#eb6834", "ettin": "#1baf7a",
          "julia-graphs": "#6da7ec", "julia-unfused": "#9ec5f4", "julia-fused": "#184f95",
          "julia-mega": "#0d366b", "julia-mega-head": "#0d366b"}
DASHES = {"julia-unfused": "--", "julia-fused": "--", "julia-mega": "-.", "julia-mega-head": ":"}
NAMES = {"julia": "Julia-1", "laya": "Laya (base)", "ettin": "Ettin", "julia-graphs": "Julia-1 · CUDA graphs",
         "julia-unfused": "Julia-1 · julia-cuda per-step", "julia-fused": "Julia-1 · julia-cuda layer kernel",
         "julia-mega": "Julia-1 · julia-cuda megakernel",
         "julia-mega-head": "Julia-1 · julia-cuda megakernel incl. head"}
# GLiDE-0.4B (MEGALAYA_MODEL=glide: runs/glide/<gpu>/): its runtime and its backends, the same slots
MODELS |= {"glide": "#2a78d6", "glide-graphs": "#1baf7a", "glide-unfused": "#eda100",
           "glide-fused": "#e87ba4", "glide-mega": "#e34948"}
NAMES |= {"glide": "GLiDE-0.4B", "glide-graphs": "GLiDE-0.4B · CUDA graphs",
          "glide-unfused": "GLiDE-0.4B · julia-cuda per-step", "glide-fused": "GLiDE-0.4B · julia-cuda layer kernel",
          "glide-mega": "GLiDE-0.4B · julia-cuda megakernel"}
# each model on its own runtime: the confusion matrices skip the other backends, whose predictions
# match the model's own up to a few rounding flips
OWN_RUNTIME = ("julia", "laya", "ettin", "glide")
FLAME_COLORS = {"julia": "blue", "laya": "orange", "ettin": "green", "glide": "blue"}  # flamegraph.pl palettes, matching MODELS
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
# confusion-matrix shades in each model's hue
CMAPS = {
    m: LinearSegmentedColormap.from_list(m, ramp)
    for m, ramp in {
        "julia": ["#fcfcfb", "#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"],
        "laya": ["#fcfcfb", "#fbdcc9", "#f4a576", "#eb6834", "#b4461a", "#6e2709"],
        "ettin": ["#fcfcfb", "#c9eedd", "#71d1a8", "#1baf7a", "#117a52", "#094a31"],
        "glide": ["#fcfcfb", "#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"],
    }.items()
}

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


def load(model, src="eval"):
    path = run_dir() / src / f"{model}.jsonl"  # run_dir(src) would create it
    return [json.loads(line) for line in path.open()] if path.exists() else None


def meta(model, src="eval"):
    path = run_dir() / src / f"{model}.meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def gpu_name():
    return next((g for m in MODELS for src in ("eval", "jevbench") if (g := meta(m, src).get("gpu"))), run_dir().name)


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


def confusion_matrices(data, out, note="rows = gold label, cell shade = row share, number = count"):
    """One figure per workflow in out/confusion/, a row of panels per model, shaded in its hue."""
    data = {m: [r for r in rows if "gold" in r] for m, rows in data.items() if m in OWN_RUNTIME}
    data = {m: rows for m, rows in data.items() if rows}
    if not data:
        return
    out = out / "confusion"
    out.mkdir(exist_ok=True)
    per_model = {m: confusion(rows) for m, rows in data.items()}
    workflows = sorted({w for cm in per_model.values() for w, _ in cm})
    for wf in workflows:
        qids = sorted({q for cm in per_model.values() for w, q in cm if w == wf})
        labels_max = max(len(r["gold_probs"]) for cm in per_model.values() for (w, _), rows in cm.items() if w == wf for r in rows)
        side = max(3.3, 0.5 * labels_max)  # MMLU-Pro's 10 options need bigger panels
        fig, axes = plt.subplots(
            len(data),
            len(qids),
            figsize=(max(side * len(qids), 7), (side + 0.1) * len(data)),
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
                ax.imshow(norm, cmap=CMAPS[m], vmin=0, vmax=1)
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
        fig.suptitle(f"{wf} · {note}", x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))  # room for the suptitle
        fig.savefig(out / f"{wf}.png", dpi=130)
        plt.close(fig)


# ---------- latency CDF ----------


def latency_cdf(data, out, title, xlabel="latency per case (5 questions, one call), ms · log scale"):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for m, rows in data.items():
        ms = np.sort(list({r["id"]: r["case_ms"] for r in rows}.values()))
        y = np.arange(1, len(ms) + 1) / len(ms)
        p50, p95 = np.percentile(ms, [50, 95])
        ax.plot(ms, y, color=MODELS[m], linestyle=DASHES.get(m, "-"), linewidth=2,
                label=f"{NAMES[m]} · P50 {p50:.0f} · P95 {p95:.0f} ms")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("share of cases ≤ x")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    cases = max(len({r["id"] for r in rows}) for rows in data.values())
    ax.set_title(f"Latency CDF · {title}, {cases:,} requests, {gpu_name()}", loc="left")
    fig.tight_layout()
    fig.savefig(out / "latency_cdf.png", dpi=130)
    plt.close(fig)


# ---------- reliability ----------


def reliability(data, out, title, bins=10):
    data = {m: [r for r in rows if "gold" in r] for m, rows in data.items()}
    data = {m: rows for m, rows in data.items() if rows}
    if not data:
        return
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
            linestyle=DASHES.get(m, "-"),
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
        f"Reliability · {title} · confidence = max option probability, "
        f"{max(map(len, data.values())):,} questions",
        loc="left",
    )
    bottom.set_ylabel("questions")
    bottom.set_xlabel("predicted confidence")
    bottom.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=130)
    plt.close(fig)


# ---------- Decision Index benchmarks ----------

# megalaya.e2e.decision_index.SUITE: the rebuilt rows (not redistributable), the only source of gold
DI_SUITE = Path.home() / ".cache" / "megalaya" / "decision-index" / "suite-0.3-partial"
DI_BENCHMARKS = {"BFCL": "bfcl", "ANLI": "anli", "BRIGHT": "bright", "MMLU-Pro": "mmlu-pro"}


def suite_gold():
    """{run_id: suite row} from the locally rebuilt suite; empty where it was not rebuilt."""
    rows = {}
    for name in ("selected-rows.jsonl.gz", "added-rows.jsonl.gz"):
        if (DI_SUITE / name).exists():
            with gzip.open(DI_SUITE / name, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    rows[r["_evaluation"]["run_id"]] = r
    return rows


def panel(bench, result):
    """Confusion panel of a request: BFCL by category (simple, multiple, ...), ANLI by round."""
    part = result["group_id"].split(":")
    return {"BFCL": part[1], "ANLI": part[1].removeprefix("test_")}.get(bench, "all")


def decision_index(model, gold):
    """{benchmark: rows in eval_typed's format, one per answered field} from
    runs/<gpu>/decision-index/<model>/results.jsonl. Rows without gold (BRIGHT's relevance lives in
    its scorer; no rebuilt suite) carry latency only."""
    path = run_dir() / "decision-index" / model / "results.jsonl"
    if not path.exists():
        return None
    out = defaultdict(list)
    for line in path.open():
        r = json.loads(line)
        if r["status"] != "ok":
            continue
        bench, row = r["dataset"], gold.get(r["run_id"])
        for k, ans in r["response"]["answers"].items():
            base = dict(id=r["run_id"], case_ms=r["total_wall_ms"], track=r["track"])
            # BRIGHT marks only the relevant documents ("yes"; the rest unlabelled): a ranking task
            # its scorer grades by nDCG, not a decision with a confusion matrix
            g = row and bench != "BRIGHT" and row["expected"].get(k)
            if not g:
                out[bench].append(base)
                continue
            criteria = row["questions"][k]["criteria"]
            # ANLI's letters stand for entailment / neutral / contradiction; elsewhere keep the key
            name = {c: v if bench == "ANLI" else c for c, v in criteria.items()}
            out[bench].append(base | dict(
                workflow=bench, qid=panel(bench, r), gold=name[g], pred=name[ans["choice"]],
                gold_probs=dict.fromkeys(name.values(), 0.0), probs=ans["probabilities"],
                correct=ans["choice"] == g,
            ))
    return out


def score_bars(bench, out):
    """The kit's own score per model (scores.json), against chance; BRIGHT also against BM25."""
    scores, extra = {}, {}
    for m in OWN_RUNTIME:
        d = run_dir() / "decision-index" / m
        if (d / "scores.json").exists():
            scores[m] = next(b for b in json.loads((d / "scores.json").read_text())["benchmarks"] if b["benchmark"] == bench)
            summary = json.loads((d / "benchmark-summary.json").read_text())["benchmarks"]
            detail = next(b for b in summary if b["dataset"] == bench).get("detail") or {}
            if bm25 := (detail.get("custom_metrics") or {}).get("bm25_ndcg_at_10"):
                extra["BM25"] = bm25
    if not scores:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (m, b) in enumerate(scores.items()):
        ax.bar(i, b["native"], color=MODELS[m], width=0.6)
        ax.text(i, b["native"], f"{b['native']:.3f}\n{b['answered']:,} / {b['requests']:,} answered",
                ha="center", va="bottom", fontsize=8, zorder=4,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
    chance = next(iter(scores.values()))["chance"]
    lines = {"chance": chance, **extra}
    for (label, v), style in zip(lines.items(), ("--", ":")):
        ax.axhline(v, color=INK2, linestyle=style, linewidth=1)
        ax.text(len(scores) - 0.45, v, f" {label} {v:.3f}", color=INK2, fontsize=8, va="center",
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
    ax.set_xticks(range(len(scores)), [NAMES[m] for m in scores])
    ax.set_xlim(-0.6, len(scores) - 0.4 + 0.5)
    ax.set_ylim(0, max(max(b["native"] for b in scores.values()), *lines.values()) * 1.3)
    ax.set_ylabel(next(iter(scores.values()))["metric"])
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{bench} · Decision Index {next(iter(scores.values())).get('edition', '0.3')} scorer", loc="left")
    fig.tight_layout()
    fig.savefig(out / "score.png", dpi=130)
    plt.close(fig)


def subject_accuracy(data, out, title):
    """Accuracy per track (MMLU-Pro's subjects), a bar per model."""
    data = {m: [r for r in rows if "gold" in r] for m, rows in data.items()}
    data = {m: rows for m, rows in data.items() if rows}
    if not data:
        return
    tracks = sorted({r["track"] for rows in data.values() for r in rows})
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(tracks) + 1.2))
    h = 0.8 / len(data)
    for k, (m, rows) in enumerate(data.items()):
        acc = [np.mean([r["correct"] for r in rows if r["track"] == t]) for t in tracks]
        ax.barh(np.arange(len(tracks)) + (k - (len(data) - 1) / 2) * h, acc, height=h, color=MODELS[m], label=NAMES[m])
    ax.set_yticks(range(len(tracks)), tracks)
    ax.invert_yaxis()
    ax.set_xlabel("accuracy")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"{title} · accuracy per subject", loc="left")
    fig.tight_layout()
    fig.savefig(out / "subjects.png", dpi=130)
    plt.close(fig)


def folder(name):
    path = OUT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    flame_graphs()
    wrote = []
    if typed := {m: rows for m in MODELS if (rows := load(m))}:
        out = folder("typed-decisions")
        confusion_matrices(typed, out)
        reliability(typed, out, "typed-decisions test")
        latency_cdf(typed, out, "typed-decisions test")
        wrote.append(out)
    if jev := {m: rows for m in OWN_RUNTIME if (rows := load(m, "jevbench"))}:
        out = folder("jevbench")
        confusion_matrices(jev, out, "rows = gold · choice by option position")
        reliability(jev, out, "JevBench")
        wrote.append(out)
    gold = suite_gold()
    di = {m: d for m in OWN_RUNTIME if (d := decision_index(m, gold))}
    if di and not gold:
        print(f"decision-index: no rebuilt suite at {DI_SUITE}: scores and latency only")
    for bench, name in DI_BENCHMARKS.items():
        data = {m: d[bench] for m, d in di.items() if d.get(bench)}
        if not data:
            continue
        out = folder(name)
        score_bars(bench, out)
        latency_cdf(data, out, bench, "latency per request (all its questions, one call), ms · log scale")
        confusion_matrices(data, out)
        reliability(data, out, bench)
        if bench == "MMLU-Pro":
            subject_accuracy(data, out, bench)
        wrote.append(out)
    if not wrote:
        print("skip result plots: run megalaya/e2e/eval_typed.py or decision_index.py first")
    for out in wrote:
        print("wrote", out.relative_to(OUT.parent), sorted(p.relative_to(out).as_posix() for p in out.rglob("*.png")))
