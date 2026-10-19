"""Typed-decisions results page (Julia-1, plus Laya if evaluated): summary tables + plots.

Run from the repo root after eval_typed / plots: uv run python -m megalaya.e2e.report
Writes runs/<gpu>/index.html (plots are linked from plots/, not embedded).
"""

import statistics
from collections import defaultdict
from html import escape

from .plots import MODELS, NAMES, load, meta
from megalaya.core.runs import run_dir


def latency(rows):
    ms = sorted({r["id"]: r["case_ms"] for r in rows}.values())  # one timing per case
    return ms[len(ms) // 2], ms[int(len(ms) * 0.95)], statistics.mean(ms), len(ms)


def accuracy_by(rows, key):
    stats = defaultdict(lambda: [0, 0])
    for r in rows:
        stats[r[key]][0] += r["correct"]
        stats[r[key]][1] += 1
    return {k: c / n for k, (c, n) in sorted(stats.items())}


def table(head, body):
    th = "".join(f"<th>{escape(h)}</th>" for h in head)
    tr = "".join(
        "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>"
        for row in body
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def breakdown(data, key, title):
    accs = {m: accuracy_by(rows, key) for m, rows in data.items()}
    groups = sorted({g for a in accs.values() for g in a})
    body = [[g, *(f"{accs[m].get(g, 0):.1%}" for m in data)] for g in groups]
    return f"<h2>{title}</h2>" + table([key, *(NAMES[m] for m in data)], body)


def summary(data):
    body = []
    for m, rows in data.items():
        p50, p95, mean, cases = latency(rows)
        body.append(
            [
                NAMES[m],
                f"{sum(r['correct'] for r in rows) / len(rows):.1%}",
                f"{statistics.mean(r['kl'] for r in rows):.3f}",
                f"{p50:.1f}",
                f"{p95:.1f}",
                f"{mean:.1f}",
                f"{1000 / p50:.1f}",
                f"{cases} / {len(rows)}",
            ]
        )
    head = ["model", "accuracy", "mean KL ↓", "P50 ms", "P95 ms", "mean ms",
            "cases/s (P50)", "cases / questions"]  # fmt: skip
    return "<h2>Summary</h2>" + table(head, body)


def figures():
    out = []
    for svg in sorted(run_dir("plots").glob("flame_*.svg")):  # <object> keeps zoom and search
        name = svg.stem.replace("_", " ")
        out.append(
            f'<figure><object data="plots/{svg.name}" type="image/svg+xml"></object>'
            f'<figcaption>{escape(name)} (interactive: click to zoom, Ctrl+F to search, '
            f'<a href="plots/{svg.name}">open full size</a>)</figcaption></figure>'
        )
    for png in sorted(run_dir("plots").glob("*.png")):
        name = png.stem.replace("_", " ")
        out.append(
            f'<figure><img src="plots/{png.name}" alt="{escape(name)}" loading="lazy">'
            f"<figcaption>{escape(name)}</figcaption></figure>"
        )
    return "<h2>Plots</h2>" + "".join(out) if out else ""


CSS = """
body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;
     background:#fcfcfb;color:#0b0b0b}
h1{margin-bottom:.2rem} p.sub{color:#52514e;margin-top:0}
table{border-collapse:collapse;margin:.5rem 0 1.5rem;font-variant-numeric:tabular-nums}
th,td{padding:.35rem .8rem;border-bottom:1px solid #e4e3df;text-align:right}
th:first-child,td:first-child{text-align:left} th{color:#52514e;font-weight:600}
figure{margin:1.5rem 0} img,object{max-width:100%;border:1px solid #e4e3df}
object{width:100%}
figcaption{color:#52514e;font-size:13px}
"""


if __name__ == "__main__":
    data = {m: rows for m in MODELS if (rows := load(m))}
    if not data:
        raise SystemExit(f"no eval/*.jsonl in {run_dir()}: run python -m megalaya.e2e.eval_typed first")
    title = " vs ".join(NAMES[m] for m in data)
    gpu = ", ".join(sorted({meta(m).get("gpu", "unknown GPU") for m in data}))
    html = (
        f"<!doctype html><html lang='en'><meta charset='utf-8'>"
        f"<title>{title} · typed decisions</title><style>{CSS}</style>"
        f"<h1>{title} · typed-decisions test split</h1>"
        f"<p class='sub'>Zero-shot, same inputs and scoring (megalaya/e2e/eval_typed.py) on {escape(gpu)}. "
        "Latency is per case, GPU-synchronised, after 5 warmup cases. "
        "KL is gold distribution vs predicted, lower is better.</p>"
        + summary(data)
        + breakdown(data, "type", "Accuracy by question type")
        + breakdown(data, "workflow", "Accuracy by workflow")
        + figures()
    )
    path = run_dir() / "index.html"
    path.write_text(html)
    print("wrote", path)
