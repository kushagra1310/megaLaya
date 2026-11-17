"""Four Decision Index 0.3 public benchmarks, run on Julia-1 and Laya and scored by the kit's own scorer.

BFCL (1, tools), ANLI (12, language), BRIGHT (36, retrieval) and MMLU-Pro (57, knowledge): the
areas typed-decisions and JevBench leave out. The rows come from the pinned reproduction kit
(github.com/apolinario/decision-index), which rebuilds them from their pinned sources; the
suite is not redistributable, so it is built locally once:

  1. kit + rows, in any venv with the kit's [rebuild] extras (pandas, scipy, ...):
       python -m megalaya.e2e.decision_index kit       # prints the kit path
       PYTHONPATH=<kit> python -m decision_index suite rebuild --edition 0.3 --only 1 12 36 57 \
           --work ~/.cache/megalaya/decision-index/work
  2. run + score, in the project venv:
       uv run python -m megalaya.e2e.decision_index run [julia] [laya]

Step 2 cuts the rebuilt rows to the 0.3 edition (BRIGHT's 550-query subset, then its 220
answerable queries; the 442 board exclusions), runs every request through the kit's runner and
scores with the kit's score_run, into runs/<gpu>/decision-index/<model>/.

Protocol, as the board's (methodology.json, 0.4.1): nothing is ever truncated; a request the
encoding would cut is marked unsupported, which the scorer counts as wrong. Both models run their
own eager runtime (the "hf" backend), one request at a time, BF16 autocast.
- Julia: the board's four guard lifts on the pinned runtime, strict encoding kept: the 2-20
  option-count check opened, the 48-token option clip and its refusal removed, the head budget
  raised from 512 to 8,187 (max_length - 5), and the literal-mask-token refusal replaced by the
  runtime's own clean(). The 8,192-token window stays. Non-text instructions (BRIGHT's
  {candidate, task} objects) are serialized with the kit's own text(), as its engines do.
- Laya: the same lifts as Julia, on the pinned repo runtime (RLAgent): max_len 8,192 (its card
  allows up to 8,192; the default is 512), the question-plus-options budget raised from 192 to
  8,187, and the 48-token option clip removed. Anything else it would cut is refused. The board's
  Laya entry is the pip `laya` router, which picks among several checkpoints and has its own
  budgets, so Laya's numbers here are the pinned checkpoint's, not the board's system.
"""

import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

KIT_URL = "https://github.com/apolinario/decision-index.git"
KIT_REVISION = "25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"  # main, 2026-10-20 (docs for 0.4)
EDITION = "0.3"  # the public suite the 0.4.x boards use
BENCHMARKS = {1: "BFCL", 12: "ANLI", 36: "BRIGHT", 57: "MMLU-Pro"}
CACHE = Path.home() / ".cache" / "megalaya" / "decision-index"
WORK = CACHE / "work"
SUITE = CACHE / "suite-0.3-partial"


def kit():
    path = CACHE / f"kit-{KIT_REVISION[:12]}"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", KIT_URL, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "-q", KIT_REVISION], check=True)
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if head != KIT_REVISION:
        raise ValueError(f"{path} is at {head}, not the pinned {KIT_REVISION}")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def build_suite():
    """A suite directory holding only the four benchmarks, readable by the kit's Suite (edition 0.3)."""
    kit()
    from decision_index import editions
    from decision_index.suite.build import release_v2

    v1 = WORK / "artifacts/benchmark-suite/release-v1-rebuilt/selected-rows.jsonl"
    added = WORK / "artifacts/benchmark-suite/release-v2-rebuilt/added-rows.jsonl"
    for p in (v1, added):
        if not p.exists():
            raise SystemExit(f"missing {p}: run step 1 (suite rebuild) first; see this module's docstring")
    SUITE.mkdir(parents=True, exist_ok=True)
    exclusions = kit() / "hub" / editions.EXCLUSIONS_FILE
    shutil.copy(exclusions, SUITE / editions.EXCLUSIONS_FILE)
    cut = SUITE / "release-v2-cut.jsonl"  # BRIGHT -> its 0.2 query subset, as release_v2 does
    release_v2.cut(v1, cut, set(json.loads(exclusions.read_text())["rows"]))
    counts = {}

    def write(src, name, keep):
        with open(src, encoding="utf-8") as f, gzip.open(SUITE / name, "wt", encoding="utf-8", newline="\n") as out:
            for line in f:
                n = json.loads(line)["_evaluation"]["catalog_id"]
                if n in keep:
                    out.write(line)
                    counts[n] = counts.get(n, 0) + 1

    write(cut, editions.ROWS_FILE, {1, 12, 36})
    write(added, editions.ADDED_FILE, {57})
    with gzip.open(SUITE / editions.GSM8K_FILE, "wt"):
        pass  # GSM8K is not one of the four
    cut.unlink()
    missing = set(BENCHMARKS) - set(counts)
    if missing:
        raise SystemExit(f"rebuilt rows lack catalog ids {sorted(missing)}")
    from decision_index.suite.io import Suite

    suite = Suite(SUITE, EDITION)
    scored = {}
    for r in suite.rows(apply_exclusions=True):
        n = r["_evaluation"]["catalog_id"]
        scored[n] = scored.get(n, 0) + 1
    return suite, {BENCHMARKS[n]: scored.get(n, 0) for n in BENCHMARKS}


# --- engines: the kit's Engine interface over the project's pinned runtimes -------------------

def _kit_engine():
    kit()
    from decision_index.engines import base

    return base


base = _kit_engine()


def _lift(module, name, edits):
    """Recompile module.name from its own source with exact (old, new) edits, as the board did."""
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(getattr(module, name)))
    for old, new in edits:
        if src.count(old) != 1:
            raise ValueError(f"{module.__name__}.{name}: lift edit not found once: {old!r}")
        src = src.replace(old, new)
    scope = dict(vars(module))
    exec(compile(src, inspect.getsourcefile(module), "exec"), scope)
    return scope[name]


JULIA_LIFTS = {
    "validate_row": [("not 2 <= len(options) <= 20", "not 2 <= len(options)")],
    "sequence": [
        ("    if strict and any(tokenizer.mask_token in text for text in [state, row['question'], *row['options']]):\n"
         "        raise ValueError('Reserved model marker in request')\n", ""),
        ("    if strict and any(len(x) > 48 for x in option_ids):\n"
         "        raise ValueError('Option exceeds 48-token model contract')\n", ""),
        ("x[:48] for x in option_ids", "x for x in option_ids"),
    ],
}
JULIA_HEAD = 8187  # max_length - 5


class JuliaEngine(base.Engine):
    name = "julia-1"
    latency = "In-process request wall time of Julia's own runtime (eager, BF16 autocast); excludes model loading."

    def __init__(self, **options):
        super().__init__(**options)
        import importlib

        from megalaya.core import julia as ckpt

        ckpt.checkpoint()  # the runtime package onto sys.path
        modules = [importlib.import_module(m) for m in ("julia.data", "julia.typed", "julia.router.engine")]
        for name, edits in JULIA_LIFTS.items():
            fn = _lift(modules[0], name, edits)
            for m in modules:
                if hasattr(m, name):
                    setattr(m, name, fn)
        self.engine = ckpt.load_engine(max_length=None, head_length=JULIA_HEAD)  # strict encoding kept
        self.provenance = {"repo": ckpt.REPO, "revision": ckpt.REVISION, "weights_sha256": ckpt.WEIGHTS_SHA256, "runtime": f"julia FastEngine (model repo), strict_encoding, max_length 8192, head_length {JULIA_HEAD}, board guard lifts: {sorted(JULIA_LIFTS)}"}

    def __call__(self, state, questions):
        qs = {k: {**q, "instructions": base.text(q.get("instructions", ""))} for k, q in questions.items()}
        try:
            response = _split_on_oom(lambda s, q: self._predict(s, q))(state, qs)
        except ValueError as e:
            if "exceeds" in str(e) or "budget" in str(e):  # strict encoding refused to cut
                raise base.Unsupported(f"prompt longer than its 8,192-token context window (no truncation allowed): {e}") from e
            raise
        return response, None

    def synchronize(self):
        import torch

        torch.cuda.synchronize()


class LayaEngine(base.Engine):
    name = "laya"
    latency = "In-process request wall time of Laya's own runtime (RLAgent, eager, BF16 autocast); excludes model loading."
    MAX_LEN = 8192

    def __init__(self, **options):
        super().__init__(**options)
        from megalaya.core import laya

        self.agent = laya.load_agent()
        self.agent.cfg["max_len"] = self.MAX_LEN
        self.agent.cfg["head_max_len"] = self.MAX_LEN - 5  # a budget, not a reserved region
        import rl_agent_api
        import rl_common

        lifted = _lift(rl_common, "build_sequence", [('add_special_tokens=False)["input_ids"][:48])', 'add_special_tokens=False)["input_ids"])')])
        rl_common.build_sequence = rl_agent_api.build_sequence = lifted
        self.provenance = {"repo": laya.REPO, "revision": laya.REVISION, "weights_sha256": laya.WEIGHTS_SHA256, "runtime": f"rl_agent_api.RLAgent, max_len {self.MAX_LEN}, head_max_len {self.agent.cfg['head_max_len']}, 48-token option clip lifted, no truncation"}

    def _check(self, state, questions):
        """Reject what (the lifted) rl_common.build_sequence would cut: options, head, or state."""
        from rl_common import render_options, serialize_state

        tok, cfg = self.agent.tok, self.agent.cfg
        mask = tok.mask_token
        n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
        st = n(serialize_state(state).replace(mask, " "))
        for qdef in questions.values():
            q = self.agent._to_internal(qdef)
            opts = sum(1 + n(" " + o.replace(mask, " ")) for o in render_options(q))
            head = n("%s question: %s" % (q["t"], str(q["ins"]).replace(mask, " ")))
            budget = cfg["head_max_len"] - opts
            if budget < 16:  # the encoder would shrink every option
                raise base.Unsupported("answer options longer than its per-option budget (no truncation allowed)")
            if head > budget:
                raise base.Unsupported("instructions longer than its native budget (no truncation allowed)")
            if 1 + head + 1 + opts + 1 + st + 1 > cfg["max_len"]:
                raise base.Unsupported(f"prompt longer than its {cfg['max_len']:,}-token context window (no truncation allowed)")

    def __call__(self, state, questions):
        self._check(state, questions)
        return _split_on_oom(lambda s, q: self._predict(s, q))(state, questions), None

    def synchronize(self):
        import torch

        torch.cuda.synchronize()


def _split_on_oom(call):
    """Answer a request's questions in smaller batches when the whole request does not fit.

    Each question is its own sequence (state + that question), so the split changes only which
    sequences share a padded batch. Needed for BRIGHT (32 questions of up to 8K tokens) on an 8 GB card.
    """
    import torch

    def run(state, questions):
        try:
            return call(state, questions)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(questions) == 1:
                raise
        keys = list(questions)
        half = len(keys) // 2
        a = run(state, {k: questions[k] for k in keys[:half]})
        b = run(state, {k: questions[k] for k in keys[half:]})
        return {**a, "answers": {**a["answers"], **b["answers"]}}

    return run


JuliaEngine._predict = lambda self, state, qs: self.engine.predict(state=state, questions=qs)
LayaEngine._predict = lambda self, state, qs: self.agent.system_one(state, qs)

ENGINES = {"julia":"megalaya.e2e.decision_index:JuliaEngine", "laya": "megalaya.e2e.decision_index:LayaEngine"}


def run_model(model, suite):
    import gc

    import torch
    from decision_index import pipeline, runner

    from megalaya.core.runs import run_dir

    from megalaya.core.runs import run_dir

    out = run_dir("decision-index") / model
    final = runner.run(ENGINES[model], {}, suite.row_paths, out, compact=True, keep=suite.in_edition)
    gc.collect()
    torch.cuda.empty_cache()
    return final, score(suite, out, model)


def score(suite, out, model):
    """pipeline.score_run_v02 restricted to the four benchmarks (the index needs all 37)."""
    from decision_index.pipeline import load_results
    from decision_index.scoring import added, index02
    from decision_index.scoring.index import score_panel
    from decision_index.scoring.report import benchmark_summary
    from decision_index.suite.io import atomic_json

    results = load_results(out / "results.jsonl")
    spec = index02.spec(EDITION)
    added_ids = {int(n) for n in spec["added"]}
    rows = list(suite.rows(apply_exclusions=True))
    base_rows = [r for r in rows if r["_evaluation"]["catalog_id"] not in added_ids]
    metrics = {int(n): (m["name"], m["key"]) for n, m in spec.get("metrics", {}).items()}
    summary = benchmark_summary(suite, results, model, None, rows=base_rows, metrics=metrics)
    native = {b["catalog_id"]: b for b in summary["benchmarks"]}
    for n in sorted(added_ids & set(BENCHMARKS)):
        native[n] = added.report(n, [r for r in rows if r["_evaluation"]["catalog_id"] == n], results)
    scored = score_panel(suite, results)
    report = []
    for n, name in BENCHMARKS.items():
        b, v = native[n], index02.benchmark_value(n, spec, scored.get(n), native.get(n))
        report.append(dict(id=n, benchmark=name, metric=b.get("metric"), requests=b.get("requests"), answered=b.get("answered"), unsupported=b.get("unsupported"), errors=b.get("errors"), native=b.get("score"), raw=v["raw"], skill=v["skill"], chance=v.get("random"), coverage=v["coverage"], median_ms=b.get("median_ms")))
    atomic_json(out / "benchmark-summary.json", {"edition": EDITION, "kit_revision": KIT_REVISION, "benchmarks": summary["benchmarks"] + [native[n] for n in sorted(added_ids & set(BENCHMARKS))]})
    atomic_json(out / "scores.json", {"engine": model, "edition": EDITION, "kit_revision": KIT_REVISION, "benchmarks": report})
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["kit", "suite", "run", "score"])
    ap.add_argument("models", nargs="*", default=["julia", "laya"], choices=list(ENGINES))
    args = ap.parse_args()
    if args.command == "kit":
        print(kit())
        raise SystemExit
    suite, counts = build_suite()
    print(json.dumps({"suite": str(SUITE), "scoreable_requests": counts}))
    if args.command == "run":
        for m in args.models:
            final, report = run_model(m, suite)
            print(json.dumps({"model": m, "run": final, "benchmarks": report}, indent=1))
    elif args.command == "score":
        from megalaya.core.runs import run_dir

        for m in args.models:
            print(json.dumps({"model": m, "benchmarks": score(suite, run_dir("decision-index") / m, m)}, indent=1))
