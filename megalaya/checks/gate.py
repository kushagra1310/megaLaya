"""Whether a failed check (runs/<gpu>/check.json) should stop the measurement.

uv run python -m megalaya.checks.gate

Exits 0 when only PyTorch baselines (bf16 weights, torch.compile) failed: they are not ours and
their failures stay recorded in check.json. Exits 1 when step 1-3 or a julia-cuda backend failed.
"""

import json
import sys

from megalaya.core.runs import run_dir

BASELINES = {"hf-bf16", "graphs-bf16", "compile", "compile-graphs"}


def main():
    rows = json.loads((run_dir() / "check.json").read_text())["rows"]
    failed = sorted({(r["backend"], r["seq"]) for r in rows if not r["passed"]})
    ours = [f for f in failed if f[0] not in BASELINES]
    for name, n in failed:
        kind = "baseline, not gating" if name not in {o[0] for o in ours} else "GATING"
        print(f"check failed: {name} N={n} ({kind})")
    sys.exit(1 if ours else 0)


if __name__ == "__main__":
    main()
