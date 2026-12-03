"""Checks the demo's engine (megalaya/demo/engine.py) against GLiDE's own runtime in fp32, on the demo's
own requests and on long prompts up to the model's 7999 tokens (and one over, which both truncate).

    uv run python -m megalaya.demo.check [--out runs/glide/<gpu>/demo-<date>/check.json]

megalaya.checks.glide_check covers the typed-decisions questions (at most about 1000 tokens); this
covers what the server sees: the triage questions on every ticket, and states of about 2k, 4k,
7.9k and 12k tokens (the last truncated by the tokenizer to 7999: the first 1024 tokens and the
end). Every engine path, one question at a time and batched, and GLiDE's runtime (bf16 as shipped,
and fp32), are compared with an fp32 forward with exact RoPE frequencies on each question's options:
same answer and max |Δlogit| (see exact_rope_frequencies for why not GLiDE's runtime itself).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from megalaya.core import julia_cuda
from megalaya.core.runs import RUNS, slug
from megalaya.demo import engine as demo_engine
from megalaya.demo.triage import QUESTIONS, state, tickets

ENGINE_PATHS = [("per-step", 0), ("layer", 1), ("mega", 2)]
MAX_DLOGIT = 0.05  # as glide_check's engine bound


def long_state(target_tokens, tok):
    """A support-history state of about `target_tokens` tokens: every ticket, repeated, as a log."""
    log, i, items = [], 0, tickets()
    while True:
        t = items[i % len(items)]
        log.append({"at": f"2026-11-{1 + i % 28:02d}", "ticket": t["id"], "subject": t["subject"], "body": t["body"]})
        i += 1
        if i % 8 == 0 and len(tok.enc(json.dumps(log))["input_ids"]) >= target_tokens:
            return {"customer_tier": "enterprise", "history": log,
                    "latest": "We need a decision on the open incidents today."}


def requests(model):
    """[(name, token ids, option count)] for every question the check runs."""
    reqs = [(t["id"], state(t)) for t in tickets()]
    reqs += [(f"history-{n}", long_state(n, model.tokenizer)) for n in (2000, 4000, 7600, 12000)]
    out = []
    for name, st in reqs:
        entries, _ = model._prepare({"state": st, "questions": QUESTIONS})
        ids = model.tokenizer([e[3] for e in entries])["input_ids"]
        out += [(f"{name}/{e[0]}", x, len(e[2])) for e, x in zip(entries, ids)]
    return out


def exact_rope_frequencies(net):
    """GLiDE's loader casts the whole network to bf16, RoPE's inverse frequencies (buffers) included,
    so its runtime rotates by frequencies up to 0.3% off, an angle error that grows with the
    position (logits about 0.14 off fp32 at 5000 tokens). julia-cuda computes them exactly; this
    puts the exact ones back for the fp32 baseline."""
    from megalaya.core import glide

    cfg = glide.encoder_config()
    assert cfg["global_rope_theta"] == cfg["local_rope_theta"]  # one theta for both buffers
    theta = cfg["global_rope_theta"]
    for mod in net.modules():
        for k, b in list(mod.named_buffers(recurse=False)):
            if k.endswith("inv_freq"):
                dim = 2 * b.numel()
                setattr(mod, k, 1.0 / theta ** (torch.arange(0, dim, 2, device=b.device).float() / dim))


def compare(rows, exact, n_opts):
    err, same = 0.0, 0
    for r, e, n in zip(rows, exact, n_opts):
        r, e = torch.as_tensor(r[:n]), torch.as_tensor(e[:n])
        err = max(err, (r - e).abs().max().item())
        same += int(r.argmax() == e.argmax())
    return err, same


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out")
    args = ap.parse_args()

    model = demo_engine.load("per-step")
    data = requests(model)
    names, seqs, n_opts = zip(*data)
    lens = [len(s) for s in seqs]
    print(f"{len(seqs)} questions, {min(lens)}-{max(lens)} tokens")
    eng = model.engine
    engine_rows = {}
    for name, path in ENGINE_PATHS:
        for batch in (False, True):
            eng.configure(batch_concat=batch)
            rows, _ = julia_cuda.glide_logits(eng, list(seqs), path)
            engine_rows[name + ("-batch" if batch else "")] = [r.copy() for r in rows]
    served, _ = model.forward(list(seqs))  # as the server runs them: longest first, batched
    engine_rows["served"] = served
    del model, eng
    gc.collect()

    from glide.model import left_pad

    def runtime(dtype, exact_rope=False):
        g = demo_engine.load_torch()
        if dtype != torch.bfloat16:
            g.network.to(dtype)
        if exact_rope:
            exact_rope_frequencies(g.network)
        out = []
        with torch.inference_mode():
            for s in seqs:
                x, m = left_pad([s], g.pad_id, "cuda")
                out.append(g.network(x, m)[0].float().cpu())
        del g
        gc.collect()
        torch.cuda.empty_cache()
        return out

    exact = runtime(torch.float32, exact_rope=True)
    report = {"questions": len(seqs), "tokens": [min(lens), max(lens)], "baseline": "fp32, exact RoPE frequencies",
              "results": {}}
    failed = []
    shipped = [("GLiDE runtime bf16", runtime(torch.bfloat16)), ("GLiDE runtime fp32", runtime(torch.float32))]
    for name, rows in shipped + list(engine_rows.items()):
        err, same = compare(rows, exact, n_opts)
        long_err, long_same = compare(*zip(*[(r, e, n) for r, e, n, l in zip(rows, exact, n_opts, lens) if l > 1024]))
        n_long = sum(l > 1024 for l in lens)
        ok = name.startswith("GLiDE") or (err <= MAX_DLOGIT and same >= len(seqs) - 1)
        failed += [] if ok else [name]
        print(f"{name:20s} vs fp32: same answer {same}/{len(seqs)}, max |dlogit| {err:.4f}; "
              f"over 1024 tokens: {long_same}/{n_long}, {long_err:.4f}{'' if ok else '  FAIL'}")
        report["results"][name] = {"same": same, "max_dlogit": err, "long_same": long_same, "long": n_long,
                                   "long_max_dlogit": long_err}
        if name == "served":
            report["served_disagreements"] = [
                {"question": q, "fp32": int(torch.as_tensor(e[:n]).argmax()), "engine": int(torch.as_tensor(r[:n]).argmax())}
                for q, r, e, n in zip(names, rows, exact, n_opts)
                if torch.as_tensor(r[:n]).argmax() != torch.as_tensor(e[:n]).argmax()]
    report["passed"] = not failed
    out = Path(args.out) if args.out else RUNS / "glide" / slug(torch.cuda.get_device_name(0)) / "demo_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    if failed:
        raise SystemExit(f"engine paths off fp32: {failed}")


if __name__ == "__main__":
    main()
