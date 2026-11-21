"""julia-cuda's own measurements, through its CLI (kernels/julia-cuda/dist/julia-cuda-<tier>).

uv run python -m megalaya.e2e.julia_cuda_cli [--repeat 3] [--skip-check] [--skip-time]
    [--modes per-step,mega,per-step-batch] [--batch-rows 4096 | --batch-rows 1024,4096,8192]
    [--out julia-cuda-batch]

- The 2000 typed-decisions questions (the pinned test split, encoded as megalaya.core.inputs
  does) through each of MODES (the per-step kernels, the layer kernel, the megakernels one
  request at a time; the -batch modes concatenating consecutive requests into batches of up to
  --batch-rows rows; with several row counts, each -batch mode once per count, named e.g.
  per-step-batch-2048), alternated --repeat times so clock drift hits all alike. Per run: accuracy against the labels, the
  latency percentiles julia-cuda reports (wall: parse to result; GPU: embed to logits), and
  agreement with the first per-step run, and the clocks and throttling NVML saw during it (a
  laptop GPU can slow down mid-run even with its SM clock locked; MEGALAYA_COOL=<C> waits for the GPU
  to cool to C before each run).
- `--check`: every step against julia-rs, with limits derived from emulating the kernels.
- `--time`: every kernel's GPU time, the GEMM configuration sweep, and the layer kernel's
  per-phase profile (its own timestamps), on a 72- and a 363-token request.

Writes runs/<gpu>/julia-cuda/ (or runs/<gpu>/<--out>/): requests.jsonl, labels.jsonl, <mode>-<i>.jsonl and .log,
check.log, time.log, and summary.json.

With MEGALAYA_MODEL=glide: julia-cuda's GLiDE build (glide-cuda-<tier>) on GLiDE's prompts of the
same questions, as token ids (its own rendering and tokenizer), into runs/glide/<gpu>/; a question's
answer is the arg max of its options' logits. Its modes are the per-step kernels, the layer kernel,
the megakernel and the two -batch modes (no head in the megakernel, no preload); no --check / --time
(megalaya.checks.glide_check checks it against the reference instead).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

from megalaya.core import inputs, julia
from megalaya.core.julia_cuda import DIST, tier
from megalaya.core.model import GLIDE
from megalaya.core.runs import run_dir
from megalaya.forward.bench import Clocks, Energy

MODES = {
    "per-step": [],
    "layer": ["--layer-fused"],
    "mega": ["--mega"],
    "mega-preload": ["--mega", "--mega-preload"],
    "mega-head": ["--mega-head"],
    "mega-head-preload": ["--mega-head", "--mega-preload"],
    # Consecutive requests concatenated into batches of up to BATCH_ROWS rows, one forward pass
    # each; "per request" is then a batch's time divided by its requests (the throughput), and
    # the batches' own times (the latency) are in summary.json's batch_wall / batch_gpu.
    "per-step-batch": ["--batch-concat", "--batch-rows", "{rows}"],
    "layer-batch": ["--layer-fused", "--batch-concat", "--batch-rows", "{rows}"],
    "mega-batch": ["--mega", "--batch-concat", "--batch-rows", "{rows}"],
}
BATCH_ROWS = 4096
PROTOCOL = ["--max-length", "1024", "--head-length", "512"]
GLIDE_MODES = ["per-step", "layer", "mega", "per-step-batch", "layer-batch", "mega-batch"]
GLIDE_PROTOCOL = ["--max-length", "1024"]  # GLiDE's prompts here are 186-669 tokens


def glide_requests_and_labels():
    """GLiDE requests ({"ids": [...]}, one question each) and labels (option keys in GLiDE's order,
    the gold key), in the questions' order."""
    from megalaya.core import glide

    engine = glide.load_engine(device="cpu")  # only its prompt rendering and tokenizer
    rows, labels = [], []
    for case in inputs.cases():
        qs, gold = json.loads(case["questions"]), json.loads(case["gold"])
        entries, _ = engine._prepare({"state": json.loads(case["state"]), "questions": qs})
        ids = engine.tokenizer([e[3] for e in entries])["input_ids"]
        for (qid, kind, keys, _), x in zip(entries, ids):
            rows.append({"ids": x})
            labels.append(dict(type=kind, keys=keys, gold=str(gold[qid]["label"])))
    return rows, labels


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


def batch_stats(log):
    """The batch lines julia-cuda prints with --batch-concat (per batch wall / GPU, throughput),
    or {} for a run without them."""
    out = {}
    for what in ("wall", "GPU"):
        m = re.search(rf"per batch, {what}:\s+(mean .*?) ms", log)
        if m:
            out[f"batch_{what.lower()}"] = {k: float(v) for k, v in re.findall(r"(\w+) ([\d.]+)", m[1])}
    m = re.search(r"batches: (\d+) after the first, ([\d.]+) requests and (\d+) rows each", log)
    if m:
        out.update(batches=int(m[1]), requests_per_batch=float(m[2]), rows_per_batch=int(m[3]))
    m = re.search(r"throughput: (\d+) requests/s on the GPU, (\d+) requests/s wall; ([\d.]+) µs per row", log)
    if m:
        out.update(gpu_requests_per_s=int(m[1]), wall_requests_per_s=int(m[2]), gpu_us_per_row=float(m[3]))
    return out


def cool():
    """With MEGALAYA_COOL=<C>, waits (at most 10 min) until the GPU is at or below C before a run,
    so every mode starts from the same temperature (a laptop GPU heats up over consecutive runs and
    throttles its clock, lock or not)."""
    target = os.environ.get("MEGALAYA_COOL")
    if not target:
        return None
    import pynvml

    from megalaya.core.runs import nvml_handle

    h, t0 = nvml_handle(), time.perf_counter()
    while (t := pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)) > int(target):
        if time.perf_counter() - t0 > 600:
            break
        time.sleep(2)
    return dict(start_temp_c=t, cooled_s=round(time.perf_counter() - t0, 1))


def argmax(p):
    return max(range(len(p)), key=p.__getitem__)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=3, help="alternated runs of each mode")
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--skip-time", action="store_true")
    ap.add_argument("--batch-rows", default=str(BATCH_ROWS),
                    help="rows per batch for the -batch modes (julia-cuda --batch-rows); a comma "
                         "list runs each -batch mode once per row count")
    ap.add_argument("--out", default="julia-cuda", help="directory under runs/<gpu>/")
    ap.add_argument("--keep-results", action="store_true",
                    help="keep every run's <mode>-<i>.jsonl (default: only round 1's)")
    ap.add_argument("--modes", help="comma list of modes to run (default: all)")
    args = ap.parse_args()

    import torch

    name_ = "glide-cuda" if GLIDE else "julia-cuda"
    binary = DIST / f"{name_}-{tier(torch.cuda.get_device_capability(0))}"
    if not binary.exists():
        sys.exit(f"no {binary}: scripts/julia_cuda.py fetch (or build; `make dist MODEL=glide` for GLiDE)")
    if GLIDE:
        from megalaya.core import glide

        model, protocol = glide.checkpoint(), GLIDE_PROTOCOL
        rows, labels = glide_requests_and_labels()
        if args.out == "julia-cuda":
            args.out = "glide-cuda"
    else:
        model, protocol = julia.checkpoint(), PROTOCOL
        rows, labels = requests_and_labels()
    out = run_dir(args.out)
    out.mkdir(parents=True, exist_ok=True)
    req = out / "requests.jsonl"
    req.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "labels.jsonl").write_text("".join(json.dumps(l) + "\n" for l in labels))

    rows_list = [int(r) for r in args.batch_rows.split(",")]
    modes = {}
    for m, fl in MODES.items():
        if args.modes and m not in args.modes.split(","):
            continue
        if GLIDE and m not in GLIDE_MODES:
            continue
        if "{rows}" not in " ".join(fl):
            modes[m] = fl
        elif len(rows_list) == 1:
            modes[m] = [f.format(rows=rows_list[0]) for f in fl]
        else:
            for r in rows_list:
                modes[f"{m}-{r}"] = [f.format(rows=r) for f in fl]
    summary = dict(binary=binary.name, gpu=torch.cuda.get_device_name(0), questions=len(rows),
                   batch_rows=rows_list, runs=[])
    first = None
    for i in range(args.repeat):
        for mode, flags in modes.items():
            name = f"{mode}-{i + 1}"
            cooled = cool()
            t = time.perf_counter()
            with req.open() as stdin, (out / f"{name}.jsonl").open("w") as stdout, Clocks() as clocks:
                p = subprocess.run([str(binary), str(model), *protocol, *flags], stdin=stdin,
                                   stdout=stdout, stderr=subprocess.PIPE, text=True)
            state = Energy().state()
            log = p.stderr
            (out / f"{name}.log").write_text(log)
            if p.returncode:
                sys.exit(f"{name} failed:\n{log[-2000:]}")
            results = [json.loads(l) for l in (out / f"{name}.jsonl").open()]
            if GLIDE:  # the readout's logits; a question's options are the first len(keys)
                pred = [argmax(r["logits"][: len(l["keys"])]) for r, l in zip(results, labels)]
            else:
                pred = [argmax(r["probabilities"]) for r in results]
            correct = sum(l["keys"][k] == l["gold"] for l, k in zip(labels, pred))
            first = first or pred
            if i and not args.keep_results:
                (out / f"{name}.jsonl").unlink()  # round 1's are kept, for scoring
            run = dict(mode=mode, run=i + 1, correct=correct, same_as_first_per_step=sum(a == b for a, b in zip(pred, first)),
                       wall=latency(log, "wall"), gpu=latency(log, "GPU"), seconds=time.perf_counter() - t,
                       clocks=clocks.summary(), **batch_stats(log), **state, **(cooled or {}))
            summary["runs"].append(run)
            c = run["clocks"] or {}
            print(f"{name:12s} {correct}/{len(rows)} correct; GPU {run['gpu']}; wall {run['wall']}; "
                  f"SM {c.get('sm_median', '-')} MHz ({c.get('sm_min', '-')}-{c.get('sm_max', '-')}), "
                  f"{run.get('temp_c', '-')} C, throttle {','.join(run.get('throttle', [])) or '-'}", flush=True)
    for mode in modes:
        means = [r["gpu"]["mean"] for r in summary["runs"] if r["mode"] == mode and r["gpu"]]
        summary[f"{mode}_gpu_mean_ms"] = sum(means) / len(means) if means else None
    a = summary.get("per-step_gpu_mean_ms")
    for mode in [m for m in modes if m != "per-step"]:
        b = summary[f"{mode}_gpu_mean_ms"]
        if a and b:
            summary[f"{mode}_speedup"] = a / b
            print(f"GPU mean: per-step {a:.3f} ms, {mode} {b:.3f} ms ({(a / b - 1) * 100:+.1f}%)")

    for flag, skip in (("--check", args.skip_check), ("--time", args.skip_time)):
        if skip or GLIDE:
            continue
        p = subprocess.run([str(binary), str(model), flag], capture_output=True, text=True)
        (out / f"{flag[2:]}.log").write_text(p.stdout + p.stderr)
        summary[flag[2:]] = "ok" if p.returncode == 0 else f"failed ({p.returncode})"
        print(f"julia-cuda {flag}: {summary[flag[2:]]} -> {out / (flag[2:] + '.log')}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
