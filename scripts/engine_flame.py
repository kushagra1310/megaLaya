#!/usr/bin/env python3
"""Flame graphs of the Rust engines, drawn like megalaya.e2e.plots' (the bundled flamegraph.pl).

    scripts/engine_flame.py julia-cuda [-n 200] [--cpu]        GPU, per-step kernels and layer kernel
    scripts/engine_flame.py julia-rs   [-n 200] [--threads 6]  CPU
    common: [--bin PATH] [--model DIR] [--requests JSONL]

julia-cuda: GPU time per kernel and per Rust call stack that launched it (julia_cuda::flame's CUDA
events around every launch), the counterpart of the torch.profiler GPU flame graphs; --cpu adds
CPU samples of the host. -> runs/<gpu>/plots/flame_gpu_julia-cuda_{per-step,layer}.svg (and
flame_cpu_...), which the results page (megalaya.e2e.report) picks up.
julia-rs: CPU samples of every thread (pprof's SIGPROF timer; no perf access needed).
-> runs/<cpu>/plots/flame_cpu_julia-rs.svg.

The folded stacks go to runs/<...>/profiles/rust/ (git-ignored). The engine-flame binary
(kernels/flame) comes from kernels/flame/dist/: `make -C kernels/flame ARCH=75|80|89|120` (nix,
with julia-cuda) or `make -C kernels/flame cpu` (julia-rs only). Requests default to the run's
julia-cuda/requests.jsonl (megalaya.e2e.julia_cuda_cli), else the pinned typed-decisions split; the
model to the pinned checkpoint.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from megalaya.core.kernel_types import kernel_type  # noqa: E402
from megalaya.core.runs import ROOT as RUNS, slug  # noqa: E402

FLAMEGRAPH = ROOT / "megalaya" / "e2e" / "flamegraph.pl"
DIST = ROOT / "kernels" / "flame" / "dist"
MODES = {"per-step": ([], "per-step kernels"), "layer": (["--layer-fused"], "layer kernel (step 3)")}


def gpu():
    out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()
    name, cap = (s.strip() for s in out.split(","))
    major, minor = map(int, cap.split("."))
    tier = "sm_120" if major >= 12 else "sm_89" if (major, minor) >= (8, 9) else "sm_80" if major >= 8 else "sm_75"
    return name, tier


def cpu():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "CPU"


def clean(frame):
    """A frame without generic arguments: inlined frames carry them in full."""
    out, depth = [], 0
    for i, c in enumerate(frame):
        if c == "<" and (depth or (i and (frame[i - 1].isalnum() or frame[i - 1] in "_}:"))):
            if not depth and out[-2:] == [":", ":"]:  # a turbofish: f::<T> -> f
                del out[-2:]
            depth += 1
        elif c == ">" and depth:
            depth -= 1
        elif not depth:
            out.append(c)
    return "".join(out)


OWN = re.compile(r"(?:julia_rs|julia_cuda|engine_flame)::[A-Za-z_][A-Za-z0-9_:{}#]*")


def pretty(base):
    """`<julia_rs::Model>::forward` -> `julia_rs::Model::forward` (not `<T as Trait>::f`)."""
    if base.startswith("<") and ">::" in base and " as " not in base.split(">::", 1)[0]:
        return base[1:].replace(">::", "::", 1)
    return base


def collapse(frames):
    """The engines' own frames, with the plumbing between them folded: rayon's work stealing nests
    a request's parallel loops dozens of frames deep (join, execute, catch_unwind, ...), naming the
    engine's closure only in their type parameters, and iterator adapters do the same. A frame of
    the engines' own is kept (without generics); a plumbing frame that carries an engine closure
    becomes "<closure's function> (rayon)" on a rayon thread, else "<…> (via)"; repeats merge,
    other plumbing goes. Frames after the last engine frame (the leaf: the kernel loop and its
    intrinsics, or a GPU kernel's name) and the first (the thread or `main`) stay."""
    root, rest = frames[0], frames[1:]
    via = "rayon" if root == "rayon worker" else "via"
    labels = []
    for f in rest:
        base = pretty(clean(f))
        if OWN.match(base):
            labels.append((base, base))
        else:
            # only closures: an adapter generic over the engines' types alone is plumbing too
            m = [x for x in OWN.findall(f) if "{closure" in x]
            closure = re.sub(r"(::\{closure(_env)?#\d+\})+$", "", m[-1]) if m else None
            labels.append((f"{closure} ({via})" if m else None, base))
    own = [i for i, (label, _) in enumerate(labels) if label]
    if not own:
        idle = "idle: waiting for work" if root == "rayon worker" else "outside the engines"
        return [root, idle, labels[-1][1]] if labels else [root]
    out = [root]
    for label, _ in labels[: own[-1] + 1]:
        if label and out[-1] != label:
            out.append(label)
    return out + [base for _, base in labels[own[-1] + 1:]]


def render(folded, svg, title, subtitle, unit, colors, gpu_kernels):
    """folded -> collapsed stacks (kernel types before GPU kernel names) -> flamegraph.pl -> svg."""
    lines = []
    for line in folded.read_text().splitlines():
        stack, _, count = line.rpartition(" ")
        frames = collapse(stack.split(";"))
        if gpu_kernels:
            frames.insert(len(frames) - 1, kernel_type(frames[-1]))
        lines.append(f"{';'.join(frames)} {count}\n")
    svg.parent.mkdir(parents=True, exist_ok=True)
    out = subprocess.run(["perl", "-CA", str(FLAMEGRAPH), "--colors", colors, "--width", "1600",
                          "--title", title, "--subtitle", subtitle, "--countname", unit],
                         input="".join(lines), capture_output=True, text=True, check=True).stdout
    svg.write_text(out)
    print("wrote", svg.relative_to(ROOT))


def default_requests(run):
    path = run / "julia-cuda" / "requests.jsonl"
    if path.exists():
        return path
    from megalaya.e2e.julia_cuda_cli import requests_and_labels
    import json

    rows, _ = requests_and_labels()
    path = run / "profiles" / "rust" / "requests.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def default_model():
    from megalaya.core import julia

    return julia.checkpoint()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("engine", choices=["julia-cuda", "julia-rs"])
    ap.add_argument("-n", type=int, default=200, help="requests profiled (after 10 of warm-up)")
    ap.add_argument("--cpu", action="store_true", help="julia-cuda: also CPU samples of the host")
    ap.add_argument("--threads", type=int, default=0, help="julia-rs: threads (default: all)")
    ap.add_argument("--bin", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--requests", type=Path)
    args = ap.parse_args()

    if args.engine == "julia-cuda":
        name, tier = gpu()
        binary = args.bin or DIST / f"engine-flame-{tier}"
        run = RUNS / slug(name)
    else:
        name = cpu()
        binary = args.bin or DIST / "engine-flame"
        run = RUNS / slug(name)
    if not binary.exists():
        sys.exit(f"no {binary}: make -C kernels/flame {'ARCH=' + tier[3:] if args.engine == 'julia-cuda' else 'cpu'}")
    model = args.model or default_model()
    requests = args.requests or default_requests(run)
    prof = run / "profiles" / "rust"
    prof.mkdir(parents=True, exist_ok=True)
    common = [str(model), str(requests)]

    if args.engine == "julia-cuda":
        for mode, (flags, label) in MODES.items():
            out = prof / f"julia-cuda_{mode}_gpu.folded"
            cmd = [str(binary), "julia-cuda", *common, str(out), "-n", str(args.n), *flags]
            if args.cpu:
                cmd += ["--cpu", str(prof / f"julia-cuda_{mode}_cpu.folded")]
            subprocess.run(cmd, check=True)
            render(out, run / "plots" / f"flame_gpu_julia-cuda_{mode}.svg",
                   f"julia-cuda · {label} · GPU flame graph",
                   f"GPU time per launching Rust call stack, {args.n} typed-decisions requests on {name}",
                   "ns", "green", gpu_kernels=True)
            if args.cpu:
                render(prof / f"julia-cuda_{mode}_cpu.folded", run / "plots" / f"flame_cpu_julia-cuda_{mode}.svg",
                       f"julia-cuda · {label} · host CPU flame graph",
                       f"CPU samples at 997 Hz (pprof), {args.n} requests", "samples", "green", gpu_kernels=False)
    else:
        out = prof / "julia-rs_cpu.folded"
        subprocess.run([str(binary), "julia-rs", *common, str(out), "-n", str(args.n),
                        "--threads", str(args.threads)], check=True)
        render(out, run / "plots" / "flame_cpu_julia-rs.svg", "julia-rs · f32 · CPU flame graph",
               f"CPU samples at 997 Hz (pprof) of every thread, {args.n} typed-decisions requests on {name}",
               "samples", "orange", gpu_kernels=False)


if __name__ == "__main__":
    main()
