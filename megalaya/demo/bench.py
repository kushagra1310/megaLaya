"""Times the triage workload in-process (no HTTP): every ticket's seven questions, per backend.

    uv run python -m megalaya.demo.bench [--rounds 3] [--torch] [--out bench.json]

For each engine configuration (path × batched or one question at a time) and, with --torch, GLiDE's
own runtime (bf16 eager, its own micro-batching): the wall time of `decide` per ticket (prompt
rendering, tokenizer, forward passes, answers), the engine's GPU time, and the host-side split
(rendering + tokenizer) measured once.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

from megalaya.demo import engine as demo_engine
from megalaya.demo.triage import QUESTIONS, state, tickets

CONFIGS = [("per-step", True), ("per-step", False), ("layer", True), ("layer", False), ("mega", True), ("mega", False)]


def time_decide(model, reqs, rounds):
    for r in reqs[:3]:
        model.decide(**r)  # warm-up
    per_ticket, gpu = [], []
    for _ in range(rounds):
        for r in reqs:
            g0 = model.stats.get("gpu_ms", 0.0)
            t = time.perf_counter()
            model.decide(**r)
            per_ticket.append((time.perf_counter() - t) * 1e3)
            gpu.append(model.stats.get("gpu_ms", 0.0) - g0)
    return per_ticket, gpu


def host_split(model, reqs):
    """ms per ticket spent rendering prompts and tokenizing (GLiDE's code, either backend)."""
    t = time.perf_counter()
    entries = [model._prepare({"state": r["state"], "questions": r["questions"]})[0] for r in reqs]
    t1 = time.perf_counter()
    for e in entries:
        model.tokenizer([x[3] for x in e])
    t2 = time.perf_counter()
    n = len(reqs)
    return {"render_ms": (t1 - t) * 1e3 / n, "tokenize_ms": (t2 - t1) * 1e3 / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--torch", action="store_true", help="also time GLiDE's own runtime")
    ap.add_argument("--out")
    args = ap.parse_args()

    reqs = [{"state": state(t), "questions": QUESTIONS} for t in tickets()]
    rows, split = [], None
    model = demo_engine.load("per-step", batch=True)
    split = host_split(model, reqs)
    print(f"host per ticket: prompt rendering {split['render_ms']:.2f} ms, tokenizer {split['tokenize_ms']:.2f} ms")
    for path, batch in CONFIGS:
        model.path_id = demo_engine.PATHS[path]
        model.engine.configure(batch_concat=batch)
        wall, gpu = time_decide(model, reqs, args.rounds)
        name = f"engine {path}{' batched' if batch else ''}"
        rows.append({"backend": name, "wall_ms": statistics.median(wall), "gpu_ms": statistics.median(gpu)})
        print(f"{name:24s} per ticket: wall {rows[-1]['wall_ms']:6.1f} ms, GPU {rows[-1]['gpu_ms']:6.1f} ms")
    del model
    gc.collect()

    if args.torch:
        import torch

        model = demo_engine.load_torch()
        wall, _ = time_decide(model, reqs, args.rounds)
        rows.append({"backend": "GLiDE runtime bf16", "wall_ms": statistics.median(wall), "gpu_ms": None})
        print(f"{'GLiDE runtime bf16':24s} per ticket: wall {rows[-1]['wall_ms']:6.1f} ms")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        best = min(r["wall_ms"] for r in rows if r["backend"].startswith("engine"))
        print(f"speedup of the best engine configuration over GLiDE's runtime: {rows[-1]['wall_ms'] / best:.2f}x")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"host": split, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
