"""Correctness of every step against Julia's runtime (step 1) on real questions.

uv run python -m megalaya.checks.check [--backends reference,graphs] [--seq 128,512,1024] [--batch 5]

For each backend and N: max |logit diff| over real options, top-1 agreement with step 1,
and max |probability diff|. Writes runs/<gpu>/check.json and exits non-zero if any
backend falls outside BF16 tolerance.
"""

import argparse
import json
import sys

import torch

from megalaya.core import inputs, julia
from megalaya.core.backends import BACKENDS
from megalaya.forward.bench import DTYPES, dtype_arg
from megalaya.core.runs import run_dir

# BF16 has 8 mantissa bits; 22 layers of rounding put logit noise around 1e-2..1e-1
MAX_PROB_DIFF = 0.05
MIN_TOP1 = 0.98


def compare(backend, baseline, batches):
    logit = prob = 0.0
    agree = total = 0
    for batch in batches:
        backend.prepare(batch)
        want, got = baseline(batch).clone(), backend(batch).clone()
        m = batch["marker_mask"]
        neg = torch.tensor(float("-inf"), device=m.device)
        pw = torch.where(m, want, neg).softmax(-1)
        pg = torch.where(m, got, neg).softmax(-1)
        logit = max(logit, (want - got)[m].abs().max().item())
        prob = max(prob, (pw - pg).abs().max().item())
        agree += (pw.argmax(-1) == pg.argmax(-1)).sum().item()
        total += m.shape[0]
    return logit, prob, agree / total


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="reference,graphs")
    ap.add_argument("--seq", default="128,512,1024")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--inputs", type=int, default=20, help="batches per N")
    ap.add_argument("--dtype", choices=["auto", *DTYPES], default="auto")
    args = ap.parse_args()

    engine = julia.load_engine()
    args.dtype, dtype = dtype_arg(args.dtype)
    rows = []
    baseline = BACKENDS["hf"](engine, dtype)
    ok = True
    print(
        f"{'backend':10s} {'N':>5s} {'max |dlogit|':>12s} {'max |dprob|':>11s} {'top-1 agree':>11s}"
    )
    for name in args.backends.split(","):
        try:
            backend = BACKENDS[name](engine, dtype)
        except NotImplementedError as e:
            print(f"{name:10s} skipped: {e}")
            continue
        for n in map(int, args.seq.split(",")):
            batches = inputs.fixed_batches(engine.tokenizer, n, args.batch, args.inputs)
            logit, prob, agree = compare(backend, baseline, batches)
            passed = prob <= MAX_PROB_DIFF and agree >= MIN_TOP1
            ok &= passed
            rows.append(
                dict(
                    backend=name,
                    seq=n,
                    batch=args.batch,
                    max_dlogit=logit,
                    max_dprob=prob,
                    top1=agree,
                    passed=passed,
                )
            )
            print(
                f"{name:10s} {n:5d} {logit:12.4f} {prob:11.4f} {agree:11.2%}  "
                f"{'ok' if passed else 'FAIL'}"
            )
    path = run_dir() / "check.json"
    path.write_text(
        json.dumps(
            dict(
                dtype=args.dtype,
                julia_revision=julia.REVISION,
                max_prob_diff=MAX_PROB_DIFF,
                min_top1=MIN_TOP1,
                passed=ok,
                rows=rows,
            ),
            indent=2,
        )
    )
    print("wrote", path)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
