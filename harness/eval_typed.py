"""Zero-shot typed-decisions test split: base Laya vs Julia-1, same inputs, same scoring.

Run from the repo root: uv run python harness/eval_typed.py
Writes per-question predictions + per-case latency to results/<model>.jsonl.
"""

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download

REVISION = (
    "c76749ec58bd8c3d2ea706b31c333a9059c38f90"  # same pin as Julia's reproduce_typed.py
)
data = hf_hub_download(
    "LocalLLaMA/typed-decisions",
    "all/test-00000-of-00001.parquet",
    repo_type="dataset",
    revision=REVISION,
)
cases = pq.read_table(data).to_pylist()


def load_laya():
    d = snapshot_download("convaiinnovations/laya")
    sys.path.append(d)
    from rl_agent_api import RLAgent

    agent = RLAgent(d, device="cuda")
    return lambda state, qs: agent.system_one(state, qs)


def load_julia():
    d = snapshot_download("SupersonicLabs/Julia-1")
    sys.path.append(d)
    from julia import load_model

    # 1024/512 matches Julia's published typed-decisions protocol
    engine = load_model(
        d, device="cuda", strict_encoding=True, max_length=1024, head_length=512
    )
    return lambda state, qs: engine.predict(state=state, questions=qs)


def probs(answer):
    # Laya's noul answer only carries P(true)
    if answer["type"] == "noul":
        p = answer["noul"]
        return {"false": 1 - p, "true": p}
    return answer["probabilities"]


def evaluate(name, decide):
    for case in cases[:5]:  # warmup
        decide(json.loads(case["state"]), json.loads(case["questions"]))
    torch.cuda.synchronize()

    stats = defaultdict(lambda: [0, 0])
    out = Path("results") / f"{name}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        for case in cases:
            qs, gold = json.loads(case["questions"]), json.loads(case["gold"])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            answers = decide(json.loads(case["state"]), qs)["answers"]
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            for qid, q in qs.items():
                p = probs(answers[qid])
                pred = max(p, key=p.get)
                g = gold[qid]
                ok = pred == str(g["label"])
                gp = g["probabilities"]
                kl = sum(
                    v * math.log(v / max(p.get(k, 0.0), 1e-9))
                    for k, v in gp.items()
                    if v > 0
                )
                for key in ("all", q["type"], case["workflow"]):
                    stats[key][0] += ok
                    stats[key][1] += 1
                f.write(
                    json.dumps(
                        {
                            "id": case["id"],
                            "workflow": case["workflow"],
                            "qid": qid,
                            "type": q["type"],
                            "gold": str(g["label"]),
                            "pred": pred,
                            "correct": ok,
                            "kl": kl,
                            "probs": p,
                            "gold_probs": gp,
                            "case_ms": ms,
                            "state_chars": len(case["state"]),
                        }
                    )
                    + "\n"
                )
    print(f"\n== {name} ==")
    for key, (c, n) in stats.items():
        print(f"{key:28s} {c:5d}/{n:<5d} {c / n:.4f}")


if __name__ == "__main__":
    evaluate("laya", load_laya())
    evaluate("julia", load_julia())
