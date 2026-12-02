"""runs/batching.png: one real batch of typed-decisions requests, packed the way julia-cuda packs them.

Tokenizes the pinned typed-decisions test split with Julia's serializer (1024/512, strict), cuts
batches with the engine's rule (`engine::batches`: consecutive requests until the next would pass
the row cap), and draws the first batch with MAX_REQUESTS requests: each request's rows are a
block on the diagonal, since attention never crosses requests.

    uv run python scripts/plot_batching.py [--rows 1024] [--requests 4] [--out runs/batching.png]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from megalaya.core import inputs, julia  # noqa: E402

MAX_BATCH = 32  # kernels/julia-cuda/src/forward.rs

COLORS = ["#6f8f9d", "#c8825a", "#9b7bc4", "#c4607e", "#7a9e5a", "#b0a040"]


def lengths(max_length=1024, head_length=512):
    root = julia.checkpoint()  # adds Julia's runtime to sys.path
    from julia.data import sequence  # Julia's own serializer

    tok = AutoTokenizer.from_pretrained(root / "tokenizer")
    return [
        len(
            sequence(
                tok, r, max_length=max_length, head_length=head_length, strict=True
            )["ids"]
        )
        for r in inputs.julia_rows()
    ]


def us_per_row(rows, gpu="GeForce-RTX-2080-Ti"):
    """Measured GPU us per row of `rows`-row batches (mean over the sweep's runs): the runs log
    only the mean batch time, not each batch's, so a batch's latency is estimated from this."""
    runs = json.loads(Path(f"runs/{gpu}/julia-cuda-batch/summary.json").read_text())[
        "runs"
    ]
    v = [r["gpu_us_per_row"] for r in runs if r["mode"] == f"per-step-batch-{rows}"]
    return sum(v) / len(v)


def batches(lens, max_rows, max_requests):
    """engine::batches: cut before a request that would pass max_rows (or the request cap)."""
    out, cur, rows = [], [], 0
    for n in lens:
        if cur and (rows + n > max_rows or len(cur) == max_requests):
            out.append(cur)
            cur, rows = [], 0
        cur.append(n)
        rows += n
    return out + ([cur] if cur else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1024, help="the engine's batch_rows")
    ap.add_argument(
        "--requests", type=int, default=4, help="requests in the batch to draw"
    )
    ap.add_argument("--out", default="runs/batching.png")
    a = ap.parse_args()

    lens = lengths()
    group = next(
        b for b in batches(lens, a.rows, MAX_BATCH)[1:] if len(b) == a.requests
    )
    total = sum(group)
    starts = [sum(group[:i]) for i in range(len(group))]

    batch_ms = us_per_row(a.rows) * total / 1e3
    fig, ax = plt.subplots(figsize=(4.6, 5.0))
    for s, n, c in zip(starts, group, COLORS):
        ax.add_patch(
            Rectangle(
                (s, -0.025 * total), n, -0.05 * total, color=c, lw=0, clip_on=False
            )
        )
        ax.add_patch(Rectangle((s, s), n, n, color=c, lw=0))
        ax.text(
            s + n / 2,
            -0.05 * total,
            f"{n}",
            ha="center",
            va="center",
            fontsize=8,
            color="white",
        )
        ax.text(
            s + n / 2,
            -0.095 * total,
            f"{batch_ms / len(group):.2f} ms",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.add_patch(Rectangle((0, 0), total, total, fill=False, ec="black", lw=0.8))
    ax.set_xlim(0, total)
    ax.set_ylim(total, -0.125 * total)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(
        total / 2,
        -0.19 * total,
        f"One pass: {len(group)} requests, {total} rows, GPU time ≈ {batch_ms:.1f} ms",
        ha="center",
        va="bottom",
        fontsize=10,
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, bbox_inches="tight")
    print(f"{a.out}: {group}")


if __name__ == "__main__":
    main()
