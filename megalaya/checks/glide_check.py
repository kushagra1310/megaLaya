"""Checks megalaya/checks/glide_reference.py against GLiDE-0.4B's own network, and measures what
f16 (julia-cuda's storage type) does to it.

Run from the repo root: uv run python -m megalaya.checks.glide_check [--questions 60]

On the first `--questions` typed-decisions questions (GLiDE's own prompt rendering and tokenizer):
  1. GLiDE's network in fp32 against the reference in fp32, one question at a time and as one
     left-padded batch: the reference must reproduce it (logits within 1e-3);
  2. the reference with bf16 (GLiDE's runtime) and f16 (julia-cuda) GEMM / attention operands,
     against fp32: logit error on the question's options and same-answer rate;
  3. the largest |value| each layer writes in the f16 run, against f16's 65504;
  4. with --engine, julia-cuda's GLiDE build (libglide_cuda-sm_<tier>.so, megalaya/core/julia_cuda.py)
     on each encoder path, one question at a time and in batches, against the fp32 reference:
     the same answer on every question and logits within 0.05 pass.
Writes runs/glide/<gpu>/glide_check.json.
"""

import argparse
import json

import torch

from megalaya.checks.glide_reference import GlideReference
from megalaya.core import glide as glide_ckpt
from megalaya.core import inputs
from megalaya.core.runs import RUNS, slug

F16_MAX = 65504.0
ENGINE_MAX_DLOGIT = 0.05  # f16 operands and stream: the reference's f16 run is within 0.0075
ENGINE_PATHS = (  # name, julia_cuda_run path, batch_concat
    ("per-step", 0, False),
    ("layer", 1, False),
    ("mega", 2, False),
    ("per-step-batch", 0, True),
    ("layer-batch", 1, True),
    ("mega-batch", 2, True),
)


def prompts(model, count):
    """[(token ids, number of options)] for the first `count` typed-decisions questions."""
    out = []
    for case in inputs.cases():
        entries, _ = model._prepare(
            {"state": json.loads(case["state"]), "questions": json.loads(case["questions"])}
        )
        ids = model.tokenizer([e[3] for e in entries])["input_ids"]
        out += [(x, len(e[2])) for x, e in zip(ids, entries)]
        if len(out) >= count:
            return out[:count]
    return out


def compare(ref, base, n_opts):
    """Max |Δlogit| over each question's options and the fraction with the same argmax."""
    err, same = 0.0, 0
    for r, b, n in zip(ref, base, n_opts):
        err = max(err, (r[:n] - b[:n]).abs().max().item())
        same += int(r[:n].argmax() == b[:n].argmax())
    return err, same / len(n_opts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--questions", type=int, default=60)
    ap.add_argument("--engine", action="store_true", help="also check julia-cuda's GLiDE build")
    args = ap.parse_args()

    model = glide_ckpt.load_engine(dtype=torch.float32)
    from glide.model import left_pad  # on sys.path once the checkpoint is
    net = model.network
    cfg = glide_ckpt.encoder_config()
    sd = {"model." + k: v for k, v in net.model.state_dict().items()}
    sd["readout.weight"] = net.readout.weight
    data = prompts(model, args.questions)
    seqs, n_opts = [x for x, _ in data], [n for _, n in data]
    lengths = [len(x) for x in seqs]
    print(f"{len(seqs)} questions, {min(lengths)}-{max(lengths)} tokens (mean {sum(lengths) / len(lengths):.0f})")

    def one_at_a_time(f):
        rows = []
        for s in seqs:
            x, m = left_pad([s], model.pad_id, "cuda")
            rows.append(f(x, m)[0].float().cpu())
        return rows

    with torch.inference_mode():
        official = one_at_a_time(net)
    report = {"questions": len(seqs), "tokens": [min(lengths), max(lengths)]}

    ref32 = GlideReference(sd, cfg, dtype=torch.float32)
    exact = one_at_a_time(ref32)
    err, same = compare(exact, official, n_opts)
    print(f"reference fp32 vs GLiDE fp32, one at a time: max |dlogit| {err:.2e}, same answer {same:.1%}")
    report["fp32_single"] = {"max_dlogit": err, "same": same}

    batch = sorted(range(len(seqs)), key=lambda i: lengths[i])[:16]  # 16 shortest, left-padded
    x, m = left_pad([seqs[i] for i in batch], model.pad_id, "cuda")
    padded = ref32(x, m).cpu()
    err, same = compare(list(padded), [official[i] for i in batch], [n_opts[i] for i in batch])
    print(f"reference fp32 vs GLiDE fp32, left-padded batch of 16: max |dlogit| {err:.2e}, same answer {same:.1%}")
    report["fp32_batch"] = {"max_dlogit": err, "same": same}
    del ref32
    if report["fp32_single"]["max_dlogit"] > 1e-3 or report["fp32_batch"]["max_dlogit"] > 1e-3:
        raise SystemExit("the reference does not reproduce GLiDE's network")

    for name, dtype in (("bf16", torch.bfloat16), ("f16", torch.float16)):
        # f16 as julia-cuda: the stream stored in f16 too (bf16 as GLiDE's runtime keeps it in fp32 here)
        ref = GlideReference(sd, cfg, dtype=dtype, stream_dtype=dtype if dtype == torch.float16 else torch.float32)
        peaks = {}

        def tracked(x, m, ref=ref, peaks=peaks):
            out = ref(x, m, track=True)
            for row in ref.stats:
                for k, v in row.items():
                    if k not in ("layer", "stream_at"):
                        peaks[k] = max(peaks.get(k, 0.0), v)
            return out

        rows = one_at_a_time(tracked)
        err, same = compare(rows, exact, n_opts)
        mean = sum((r[:n] - e[:n]).abs().mean().item() for r, e, n in zip(rows, exact, n_opts)) / len(rows)
        print(f"reference {name} vs fp32: max |dlogit| {err:.3f}, mean {mean:.4f}, same answer {same:.1%}")
        print(f"  largest |value| per tensor: " + ", ".join(f"{k} {v:.0f}" for k, v in peaks.items()))
        report[name] = {"max_dlogit": err, "mean_dlogit": mean, "same": same, "peaks": peaks}
        if name == "f16":
            nonfinite = sum(int(not torch.isfinite(r).all()) for r in rows)
            over = {k: v for k, v in peaks.items() if v > F16_MAX}  # julia-cuda stores the stream in f16 too
            report["f16"]["nonfinite_rows"] = nonfinite
            print(f"  non-finite logits in {nonfinite} questions; f16-stored tensors over 65504: {over or 'none'}")
        del ref

    if args.engine:
        import gc

        from megalaya.core import julia_cuda

        del model, net, sd  # the fp32 weights: the engine needs the room on a 4 GB GPU
        gc.collect()
        torch.cuda.empty_cache()
        eng = julia_cuda.glide_engine(max_length=max(julia_cuda.MAX_LENGTH, max(lengths)))
        print(f"engine: {eng.path.name} ({eng.tier}) on {eng.device}")
        report["engine"] = {}
        failed = []
        for name, path, batch in ENGINE_PATHS:
            eng.configure(batch_concat=batch)
            logits, ms = julia_cuda.glide_logits(eng, seqs, path)
            rows = [torch.from_numpy(r.copy()) for r in logits]
            err, same = compare(rows, exact, n_opts)
            mean = sum((r[:n] - e[:n]).abs().mean().item() for r, e, n in zip(rows, exact, n_opts)) / len(rows)
            ok = same == 1.0 and err <= ENGINE_MAX_DLOGIT
            failed += [] if ok else [name]
            print(f"engine {name:15s} vs fp32: max |dlogit| {err:.4f}, mean {mean:.4f}, same answer {same:.1%}, "
                  f"GPU {float(ms.mean()):.3f} ms per question {'ok' if ok else 'FAIL'}")
            report["engine"][name] = {"max_dlogit": err, "mean_dlogit": mean, "same": same, "gpu_ms": float(ms.mean())}
        eng.configure()
        report["engine"]["passed"] = not failed

    out = RUNS / "glide" / slug(torch.cuda.get_device_name(0))  # runs/glide/<gpu>/, as MEGALAYA_MODEL=glide
    out.mkdir(parents=True, exist_ok=True)
    out = out / "glide_check.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    if args.engine and not report["engine"]["passed"]:
        raise SystemExit("julia-cuda's GLiDE build does not match the reference")


if __name__ == "__main__":
    main()
