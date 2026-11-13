"""julia-cuda's own measurements, through its CLI (kernels/julia-cuda/dist/julia-cuda-<tier>).

uv run python -m megalaya.e2e.julia_cuda_cli [--repeat 3] [--skip-check] [--skip-time]

- The 2000 typed-decisions questions (the pinned test split, encoded as megalaya.core.inputs
  does), one request at a time, through the per-step kernels and the layer kernel, alternated
  --repeat times so clock drift hits both alike. Per run: accuracy against the labels, the
  latency percentiles julia-cuda reports (wall: parse to result; GPU: embed to logits), and
  agreement with the first per-step run, and the clocks and throttling NVML saw during it (a
  laptop GPU can slow down mid-run even with its SM clock locked).
- `--check`: every step against julia-rs, with limits derived from emulating the kernels.
- `--time`: every kernel's GPU time, the GEMM configuration sweep, and the layer kernel's
  per-phase profile (its own timestamps), on a 72- and a 363-token request.

Writes runs/<gpu>/julia-cuda/: requests.jsonl, labels.jsonl, <mode>-<i>.jsonl and .log,
check.log, time.log, and summary.json.
"""

import argparse
import json
import re
import subprocess
import sys
import time

from megalaya.core import inputs, julia
from megalaya.core.julia_cuda import DIST, tier
from megalaya.core.runs import run_dir
from megalaya.forward.bench import Clocks, Energy

MODES = {
    "per-step": [],
    "layer": ["--layer-fused"],
    "mega": ["--mega"],
    "mega-preload": ["--mega", "--mega-preload"],
    "mega-head": ["--mega-head"],
    "mega-head-preload": ["--mega-head", "--mega-preload"],
}
PROTOCOL = ["--max-length", "1024", "--head-length", "512"]


def requests_and_labels():
    """julia-rs-format requests and their labels (keys in option order, the gold key)."""
    rows, labels = inputs.julia_rows(), []
    for case in inputs.cases():
        gold = json.loads(case["gold"])
        for qid, q in json.loads(case["questions"]).items():
            kind, crit = q["type"], q.get("criteria")
            if kind == "noul":
                keys = ["false", "true"]
            elif isinstance(crit, dict):
                keys = list(crit)
            else:
                keys = [str(i) for i in range(len(crit))]
            labels.append(dict(type=kind, keys=keys, gold=str(gold[qid]["label"])))
    assert len(rows) == len(labels)
    return rows, labels


def latency(log, what):
    """{mean, p50, p90, p99, max} ms from julia-cuda's '  per request, <what> ...' line."""
    m = re.search(rf"per request, {what}.*?:\s+(mean .*?) ms", log)
    return {k: float(v) for k, v in re.findall(r"(\w+) ([\d.]+)", m[1])} if m else None


def argmax(p):
    return max(range(len(p)), key=p.__getitem__)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=3, help="alternated runs of each mode")
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--skip-time", action="store_true")
    args = ap.parse_args()

    import torch

    binary = DIST / f"julia-cuda-{tier(torch.cuda.get_device_capability(0))}"
    if not binary.exists():
        sys.exit(f"no {binary}: scripts/julia_cuda.py fetch (or build)")
    model = julia.checkpoint()
    out = run_dir("julia-cuda")
    out.mkdir(parents=True, exist_ok=True)
    rows, labels = requests_and_labels()
    req = out / "requests.jsonl"
    req.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in labels))

    summary = dict(binary=binary.name, gpu=torch.cuda.get_device_name(0), questions=len(rows), runs=[])
    first = None
    for i in range(args.repeat):
        for mode, flags in MODES.items():
            name = f"{mode}-{i + 1}"
            t = time.perf_counter()
            with req.open() as stdin, (out / f"{name}.jsonl").open("w") as stdout, Clocks() as clocks:
                p = subprocess.run([str(binary), str(model), *PROTOCOL, *flags], stdin=stdin,
                                   stdout=stdout, stderr=subprocess.PIPE, text=True)
            state = Energy().state()
            log = p.stderr
            (out / f"{name}.log").write_text(log)
            if p.returncode:
                sys.exit(f"{name} failed:\n{log[-2000:]}")
            results = [json.loads(l) for l in (out / f"{name}.jsonl").open()]
            pred = [argmax(r["probabilities"]) for r in results]
            correct = sum(l["keys"][k] == l["gold"] for l, k in zip(labels, pred))
            first = first or pred
            run = dict(mode=mode, run=i + 1, correct=correct, same_as_first_per_step=sum(a == b for a, b in zip(pred, first)),
                       wall=latency(log, "wall"), gpu=latency(log, "GPU"), seconds=time.perf_counter() - t,
                       clocks=clocks.summary(), **state)
            summary["runs"].append(run)
            c = run["clocks"] or {}
            print(f"{name:12s} {correct}/{len(rows)} correct; GPU {run['gpu']}; wall {run['wall']}; "
                  f"SM {c.get('sm_median', '-')} MHz ({c.get('sm_min', '-')}-{c.get('sm_max', '-')}), "
                  f"{run.get('temp_c', '-')} C, throttle {','.join(run.get('throttle', [])) or '-'}", flush=True)
    for mode in MODES:
        means = [r["gpu"]["mean"] for r in summary["runs"] if r["mode"] == mode and r["gpu"]]
        summary[f"{mode}_gpu_mean_ms"] = sum(means) / len(means) if means else None
    a = summary["per-step_gpu_mean_ms"]
    for mode in list(MODES)[1:]:
        b = summary[f"{mode}_gpu_mean_ms"]
        if a and b:
            summary[f"{mode}_speedup"] = a / b
            print(f"GPU mean: per-step {a:.3f} ms, {mode} {b:.3f} ms ({(a / b - 1) * 100:+.1f}%)")

    for flag, skip in (("--check", args.skip_check), ("--time", args.skip_time)):
        if skip:
            continue
        p = subprocess.run([str(binary), str(model), flag], capture_output=True, text=True)
        (out / f"{flag[2:]}.log").write_text(p.stdout + p.stderr)
        summary[flag[2:]] = "ok" if p.returncode == 0 else f"failed ({p.returncode})"
        print(f"julia-cuda {flag}: {summary[flag[2:]]} -> {out / (flag[2:] + '.log')}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
