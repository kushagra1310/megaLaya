"""End-to-end latency of one typed request through the full runtime (tokenize, forward, softmax, host).

uv run python -m megalaya.e2e.trial_run [julia] [laya] [--runs 200]

This is the "decisions/second" a caller sees. megalaya.forward.bench times only the device forward.
"""

import argparse
import time

import torch

from .eval_typed import LOADERS

# Benchmark payload matching real-world decision formats
state = (
    "Customer ticket #49281: I was double billed for my subscription this month. "
    "I need a refund for the duplicate transaction as soon as possible."
)
questions = {
    "department": {
        "type": "choice",
        "instructions": "Which department should handle this?",
        "criteria": {
            "billing": "invoices, payments, refunds",
            "technical": "bugs, outages, system errors",
            "other": "everything else",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this?",
        "criteria": ["not urgent", "soon", "blocking"],
    },
    "refund_intent": {
        "type": "noul",
        "instructions": "Does the user ask for a refund?",
    },
}


def bench(name, decide, runs, warmup=15):
    print(decide(state, questions))
    for _ in range(warmup):
        decide(state, questions)
    torch.cuda.synchronize()

    timings = []
    for _ in range(runs):
        t0 = time.perf_counter()
        decide(state, questions)
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - t0) * 1000.0)

    timings.sort()
    median = timings[len(timings) // 2]
    print(f"\n========== {name}: end-to-end, {len(questions)} questions per request ==========")
    print(f"Hardware:       {torch.cuda.get_device_name(0)}")
    print(f"Median (P50):   {median:.2f} ms")
    print(f"Mean:           {sum(timings) / len(timings):.2f} ms")
    print(f"P95:            {timings[int(len(timings) * 0.95)]:.2f} ms")
    print(f"Throughput:     {1000.0 / median:.1f} requests/sec")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="*", help=f"any of {list(LOADERS)}; default julia")
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()
    if unknown := set(args.models) - set(LOADERS):
        ap.error(f"unknown model(s) {sorted(unknown)}")
    for model in args.models or ["julia"]:
        bench(model, LOADERS[model](), args.runs)
