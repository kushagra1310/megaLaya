"""Pinned JevBench public split (Benchmark Heaven, github.com/fstandhartinger/jevbench) as eval_typed cases.

The three public tiers (easy 48, original 72, hard 111 of 220; the rest is sealed), sha256-checked
against the repo's datasets/manifest.json. One question per case. qid = question type and
workflow = tier, so plots.py draws one confusion figure per tier with a panel per type. Choice
items carry their own label sets, so their labels become option positions A, B, ... in the order
the model sees them (criteria order): the choice matrix shows position bias, not label names.
noul "yes"/"no" become the runtimes' "true"/"false"; score levels stay "0", "1", ...
"""

import hashlib
import json
import string
import urllib.request
from functools import cache
from pathlib import Path

REPO = "fstandhartinger/jevbench"
REVISION = "609a664e81f46e03731600bd7bd9f1b7a61257c5"  # main, 2026-10-15 (release v1.6.1)
SPLITS = {  # datasets/manifest.json sha256 at REVISION
    "easy": "231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b",
    "original": "5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180",
    "hard": "89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb",
}
CACHE = Path.home() / ".cache" / "megalaya" / "jevbench" / REVISION


def split(name):
    path = CACHE / f"{name}.jsonl"
    if not path.exists():
        url = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/datasets/public/{name}.jsonl"
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SPLITS[name]:
        raise ValueError(f"{path} does not match the pinned JevBench {name} split")
    return [json.loads(line) for line in path.open()]


def case(item, tier):
    q, kind = item["question"], item["question"]["type"]
    gold = str(item["expected"])
    if kind == "noul":
        gold = {"yes": "true", "no": "false"}[gold]
        keys = ["false", "true"]
    elif kind == "choice":
        keys = list(q["criteria"])  # the order the model sees
    else:
        keys = [str(i) for i in range(len(q["criteria"]))]
    rename = {k: string.ascii_uppercase[i] for i, k in enumerate(keys)} if kind == "choice" else {}
    keys = [rename.get(k, k) for k in keys]
    gold = rename.get(gold, gold)
    return {
        "id": item["id"],
        "workflow": f"jevbench-{tier}",
        "family": item["family"],
        "state": json.dumps(item["state"]),
        "questions": json.dumps({kind: q}),
        "gold": json.dumps({kind: {"label": gold, "probabilities": {k: float(k == gold) for k in keys}}}),
        "rename": rename,
    }


@cache
def cases():
    return [case(item, tier) for tier in SPLITS for item in split(tier)]


if __name__ == "__main__":
    cs = cases()
    assert len(cs) == 231
    c = next(c for c in cs if c["id"] == "easy-intent-00")  # expected track_order, 5th criteria key
    assert json.loads(c["gold"])["choice"]["label"] == "E" and c["rename"]["track_order"] == "E"
    assert all(json.loads(c["gold"]).get("noul", {"label": "true"})["label"] in ("true", "false") for c in cs)
    print("ok", len(cs))
