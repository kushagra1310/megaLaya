"""Correctness of every step and baseline on real questions, against an FP32 forward.

uv run python -m megalaya.checks.check [--backends reference,graphs] [--seq 128,512,1024] [--batch 5]

Julia's BF16 runtime (step 1) is itself up to ~0.25 in probability away from the same model in
FP32, so "matches step 1 to 0.05" only admits backends that repeat eager PyTorch's rounding.
A fused kernel rounds differently (e.g. GELU-gate kept in FP32) without being less accurate.
So each backend is measured against the FP32 forward and passes if it is no further from it
than step 1 is, within a margin. Distance to step 1 is reported too. Writes
runs/<gpu>/check.json and exits non-zero if any backend fails.
"""

import argparse
import gc
import json
import sys

import torch

from megalaya.core import model
from megalaya.core.backends import BACKENDS
from megalaya.core.runs import run_dir
from megalaya.forward.bench import DTYPES, dtype_arg

# tight agreement with step 1: what a backend that repeats step 1's arithmetic must meet
MAX_PROB_DIFF = 0.05
MIN_TOP1 = 0.98
# pass rule against FP32: no worse than step 1 by more than these
PROB_MARGIN = 0.05
TOP1_MARGIN = 0.02


class FP32:
    """The same model without autocast or TF32: the accuracy reference for every backend."""

    def __init__(self, engine):
        self.model = engine.model

    def prepare(self, batch):
        pass

    @torch.inference_mode()
    def __call__(self, batch):
        tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            return self.model(**batch)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32


class GlideFP32:
    """GLiDE's FP32 forward: megalaya/checks/glide_reference.py in fp32, which reproduces GLiDE's
    network run in fp32 to 6e-6 (checks/glide_check.py), without a second fp32 copy of HF's model."""

    def __init__(self, engine):
        from megalaya.core.backends.glide import Reference

        self.ref = Reference(engine, torch.float32)

    def prepare(self, batch):
        pass

    def __call__(self, batch):
        return self.ref(batch)


def outputs(backend, batches):
    out = []
    for batch in batches:
        backend.prepare(batch)
        out.append(backend(batch).clone())
    return out


def distance(got, want, batches):
    """(max |logit diff|, max |probability diff|, top-1 agreement) over real options."""
    logit = prob = 0.0
    agree = total = 0
    for g, w, batch in zip(got, want, batches):
        m = batch["marker_mask"]
        neg = torch.tensor(float("-inf"), device=m.device)
        pw = torch.where(m, w, neg).softmax(-1)
        pg = torch.where(m, g, neg).softmax(-1)
        logit = max(logit, (w - g)[m].abs().max().item())
        prob = max(prob, (pw - pg).abs().max().item())
        agree += (pw.argmax(-1) == pg.argmax(-1)).sum().item()
        total += m.shape[0]
    return logit, prob, agree / total


def compare(backend, baseline, batches):
    return distance(outputs(backend, batches), outputs(baseline, batches), batches)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="reference,graphs")
    ap.add_argument("--seq", default="128,512,1024")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--inputs", type=int, default=20, help="batches per N")
    ap.add_argument("--dtype", choices=["auto", *DTYPES], default="auto")
    args = ap.parse_args()

    engine = model.load_engine()
    args.dtype, dtype = dtype_arg(args.dtype)
    step1, fp32 = BACKENDS["hf"](engine, dtype), (GlideFP32 if model.GLIDE else FP32)(engine)
    shapes = {}
    for n in map(int, args.seq.split(",")):
        batches = model.fixed_batches(engine, n, args.batch, args.inputs)
        ref, base = outputs(fp32, batches), outputs(step1, batches)
        shapes[n] = batches, ref, base, distance(base, ref, batches)
    del fp32  # GLiDE's fp32 weights: the room is needed for the kernels' own copy on a 4 GB GPU
    gc.collect()
    torch.cuda.empty_cache()
    rows, ok = [], True
    print(f"{'':16s} {'vs step 1':>27s}   {'vs FP32 (step 1 in brackets)':>40s}")
    print(f"{'backend':16s} {'N':>5s} {'dlogit':>7s} {'dprob':>6s} {'top-1':>7s}   "
          f"{'dlogit':>7s} {'dprob':>15s} {'top-1':>17s}")
    for name in ["hf", *[b for b in args.backends.split(",") if b != "hf"]]:
        try:
            backend = step1 if name == "hf" else BACKENDS[name](engine, dtype)
        except NotImplementedError as e:
            print(f"{name:16s} skipped: {e}")
            continue
        for n, (batches, ref, base, (_, base_prob, base_top1)) in shapes.items():
            got = base if name == "hf" else outputs(backend, batches)
            vs1, vs32 = distance(got, base, batches), distance(got, ref, batches)
            passed = vs32[1] <= base_prob + PROB_MARGIN and vs32[2] >= base_top1 - TOP1_MARGIN
            ok &= passed
            rows.append(dict(backend=name, seq=n, batch=args.batch, passed=passed,
                             vs_step1=dict(zip(("max_dlogit", "max_dprob", "top1"), vs1)),
                             vs_fp32=dict(zip(("max_dlogit", "max_dprob", "top1"), vs32))))
            print(f"{name:16s} {n:5d} {vs1[0]:7.3f} {vs1[1]:6.3f} {vs1[2]:7.1%}   {vs32[0]:7.3f} "
                  f"{vs32[1]:6.3f} ({base_prob:5.3f}) {vs32[2]:7.1%} ({base_top1:6.1%})  "
                  f"{'ok' if passed else 'FAIL'}")
    path = run_dir() / "check.json"
    path.write_text(json.dumps(dict(dtype=args.dtype, model=model.NAME, **model.revision(),
                                    rule="vs FP32, no worse than step 1 by more than the margins",
                                    prob_margin=PROB_MARGIN, top1_margin=TOP1_MARGIN,
                                    questions_per_n=args.batch * args.inputs,
                                    passed=ok, rows=rows), indent=2))
    print("wrote", path)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
