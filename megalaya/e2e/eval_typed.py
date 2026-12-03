"""Zero-shot typed-decisions test split, same inputs and scoring for every model.

Run from the repo root: uv run python -m megalaya.e2e.eval_typed [julia] [laya] [glide] [--backend hf,fused]
                                                                     [--data jevbench]
Default: Julia-1 only, on its own runtime (hf). Laya (the proposal's original model) is kept as
a comparison point; GLiDE-0.4B (megalaya/core/glide.py) is the larger model the kernels are being
ported to, on its own runtime only for now. --backend runs the model's forward through megalaya.core.backends instead
(e.g. fused: step 3); the results are named <model>-<backend> unless the backend is hf.
Writes per-question predictions + per-case latency to runs/<gpu>/eval/<name>.jsonl,
and the GPU / protocol used to runs/<gpu>/eval/<name>.meta.json.
--data jevbench runs JevBench's public split (megalaya/core/jevbench.py) into runs/<gpu>/jevbench/
instead. Julia then runs at its runtime's 8,192-token limit, not the 1024 protocol: 37 of the 231
items are longer, and strict encoding would reject them. Laya's runtime truncates to 512 itself.
"""

import gc
import json
import math
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

import torch

from megalaya.core import glide as glide_ckpt
from megalaya.core import inputs, jevbench
from megalaya.core import julia as julia_ckpt
from megalaya.core import laya as laya_ckpt
from megalaya.core.backends import BACKENDS
from megalaya.core.runs import run_dir


def backend_forward(model, backend):
    """model's forward through megalaya.core.backends, prepared (e.g. graph-captured) once per shape.

    Both models are HF ModernBERT + a decision head taking the same five tensors.
    """
    b = BACKENDS[backend](SimpleNamespace(model=model))

    def forward(**batch):
        b.prepare(batch)
        return b(batch)

    return forward


def load_laya(backend="hf", data="typed"):
    agent = laya_ckpt.load_agent()  # pinned revision
    if backend != "hf":  # hf is the agent's own eager forward
        f = backend_forward(agent.model, backend)
        agent.model = lambda input_ids, attention_mask, marker_pos, marker_mask, qtype: (
            f(
                input_ids=input_ids,
                attention_mask=attention_mask,
                marker_pos=marker_pos,
                marker_mask=marker_mask,
                qtype=qtype,
            )
        )
    return lambda state, qs: agent.system_one(state, qs)


def load_julia(backend="hf", data="typed"):
    # pinned revision, Julia's published 1024/512 protocol; JevBench at the runtime's own limit
    engine = julia_ckpt.load_engine(**({"max_length": None} if data == "jevbench" else {}))
    if backend != "hf":  # hf is the engine's own eager forward
        engine.forward = backend_forward(engine.model, backend)
    return lambda state, qs: engine.predict(state=state, questions=qs)


def load_glide(backend="hf", data="typed"):
    """GLiDE's own runtime (pinned revision, bf16, 7,999-token prompts; same request format).
    With another backend (megalaya/core/backends/glide.py) only its network call changes: the
    runtime still renders, tokenizes and micro-batches the questions (left-padded), and each
    micro-batch's forward runs on the backend (julia-cuda: each row's real tokens, unpadded)."""
    model = glide_ckpt.load_engine()
    if backend != "hf":
        from megalaya.core.backends import glide as glide_backends

        b = glide_backends.BACKENDS[backend](model)

        def network(input_ids, padding, pixel_values=None, image_grid_thw=None):
            batch = dict(input_ids=input_ids, padding=padding)
            b.prepare(batch)
            return b(batch)

        model.network = network
    return lambda state, qs: model.decide(state=state, questions=qs)


def probs(answer):
    # Laya's noul answer only carries P(true)
    if answer["type"] == "noul":
        p = answer["noul"]
        return {"false": 1 - p, "true": p}
    return answer["probabilities"]


DATA = {"typed": (inputs, "eval"), "jevbench": (jevbench, "jevbench")}


def evaluate(name, decide, backend="hf", data="typed"):
    source, outdir = DATA[data]
    cases = source.cases()
    for case in cases[:5]:  # warmup
        decide(json.loads(case["state"]), json.loads(case["questions"]))
    torch.cuda.synchronize()

    stats = defaultdict(lambda: [0, 0])
    out = run_dir(outdir) / f"{name}.jsonl"
    with out.open("w") as f:
        for case in cases:
            qs, gold = json.loads(case["questions"]), json.loads(case["gold"])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            answers = decide(json.loads(case["state"]), qs)["answers"]
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            for qid, q in qs.items():
                rename = case.get("rename", {})  # JevBench choice labels -> positions
                p = {rename.get(k, k): v for k, v in probs(answers[qid]).items()}
                pred = max(p, key=p.get)
                g = gold[qid]
                ok = pred == str(g["label"])
                gp = g["probabilities"]
                kl = sum(
                    v * math.log(v / max(p.get(k, 0.0), 1e-9))
                    for k, v in gp.items()
                    if v > 0
                )
                for key in ("all", q["type"], case["workflow"], case.get("family")):
                    stats[key][0] += ok
                    stats[key][1] += 1
                f.write(
                    json.dumps(
                        {
                            "id": case["id"],
                            "workflow": case["workflow"],
                            "qid": qid,
                            "type": q["type"],
                            "gold": str(g["label"]),
                            "pred": pred,
                            "correct": ok,
                            "kl": kl,
                            "probs": p,
                            "gold_probs": gp,
                            "case_ms": ms,
                            "state_chars": len(case["state"]),
                        }
                    )
                    + "\n"
                )
    meta = dict(
        gpu=torch.cuda.get_device_name(),
        cases=len(cases),
        questions=stats["all"][1],
        julia_revision=julia_ckpt.REVISION,
        laya_revision=laya_ckpt.REVISION,
        glide_revision=glide_ckpt.REVISION,
        protocol=julia_ckpt.PROTOCOL,
        backend=backend,
        dataset=data,
        dataset_revision=source.REVISION,
    )
    (out.parent / f"{name}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n== {name} ==")
    for key, (c, n) in stats.items():
        if key:
            print(f"{key:28s} {c:5d}/{n:<5d} {c / n:.4f}")


LOADERS = {"julia": load_julia, "laya": load_laya, "glide": load_glide}

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    from megalaya.core.model import NAME as MODEL

    ap.add_argument("models", nargs="*", default=[MODEL], choices=list(LOADERS))
    ap.add_argument("--backend", default="hf", help="comma list of megalaya.core.backends names")
    ap.add_argument("--data", default="typed", choices=list(DATA), help="typed-decisions test or JevBench public")
    args = ap.parse_args()
    for model in args.models:
        for backend in args.backend.split(","):
            if backend not in BACKENDS:
                raise SystemExit(f"unknown backend {backend!r}")
            name = model if backend == "hf" else f"{model}-{backend}"
            evaluate(name, LOADERS[model](backend, args.data), backend, args.data)
            # each loader holds its own model copy in a reference cycle (engine.forward -> backend ->
            # engine.model): free it before the next, or a 4 GB GPU runs out by the last backend
            gc.collect()
            torch.cuda.empty_cache()
