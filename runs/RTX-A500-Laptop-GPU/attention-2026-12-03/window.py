"""Julia-1 with a different sliding-window size: typed-decisions accuracy and engine latency.

python -I window.py <local_attention | global> <work dir>   (from the repo root; see run.sh)

Julia-1 alternates global attention (every 3rd layer) with sliding-window layers where each token
sees +-local_attention/2 neighbours (trained with local_attention = 128). Both HF and julia-cuda
read `local_attention` and `layer_types` from the checkpoint's encoder/config.json, so this builds
a copy of the pinned checkpoint (symlinks) with only that file changed, points
megalaya.core.julia at it, and runs:
- the 2,000 typed-decisions questions on julia-cuda's per-step kernels (eval/<name>.jsonl);
- the forward bench of per-step kernels and megakernel at N = 256, 512, 1024 (bench-<name>/).
"global" makes every layer full attention. Results go to $MEGALAYA_RUN (this directory).
"""

import json
import os
import runpy
import sys
from pathlib import Path

window, work = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, os.getcwd())  # -I drops the cwd; the repo root has megalaya/

from megalaya.core import julia  # noqa: E402

src = julia.checkpoint()
dst = work / f"julia-w{window}"
if not dst.exists():
    (dst / "encoder").mkdir(parents=True)
    for p in src.iterdir():
        if p.name != "encoder":
            (dst / p.name).symlink_to(p)
    for p in (src / "encoder").iterdir():
        if p.name != "config.json":
            (dst / "encoder" / p.name).symlink_to(p)
    cfg = json.loads((src / "encoder/config.json").read_text())
    if window == "global":
        cfg["layer_types"] = ["full_attention"] * cfg["num_hidden_layers"]
        cfg["global_attn_every_n_layers"] = 1
    else:
        cfg["local_attention"] = int(window)
    (dst / "encoder/config.json").write_text(json.dumps(cfg, indent=2))


def checkpoint():
    if str(dst) not in sys.path:
        sys.path.append(str(dst))
    return dst


julia.checkpoint = checkpoint  # load_engine, julia_cuda.engine and the inputs all call this

from megalaya.e2e import eval_typed  # noqa: E402

name = f"w{window}"
eval_typed.evaluate(f"julia-unfused-{name}", eval_typed.load_julia("unfused"), "unfused")

out = Path(os.environ["MEGALAYA_RUN"]) / f"bench-{name}"
sys.argv = ["bench", "--backends", "unfused,mega", "--seq", "256,512,1024", "--batch", "1",
            "--iters", "100", "--warmup", "20", "--out", str(out)]
runpy.run_module("megalaya.forward.bench", run_name="__main__")
