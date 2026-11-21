"""Pinned typed-decisions test split, as Julia rows and as fixed-shape [B, N] batches.

The kernel steps are compared at fixed sequence lengths N in (128, 512, 1024): real
typed-decision questions encoded with Julia's serializer, state truncated to fit N.
Accuracy at Julia's published protocol (1024/512, strict) lives in megalaya/e2e/eval_typed.py.
"""

import hashlib
import json
from functools import cache
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

DATASET = "LocalLLaMA/typed-decisions"
REVISION = (
    "c76749ec58bd8c3d2ea706b31c333a9059c38f90"  # same pin as Julia's reproduce_typed.py
)
SHA256 = "4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c"
MAX_OPTIONS = 20  # Julia's native limit; fixed K keeps shapes static for CUDA graphs


@cache
def cases():
    path = hf_hub_download(
        DATASET,
        "all/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=REVISION,
    )
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} does not match the pinned typed-decisions test split")
    return pq.read_table(path).to_pylist()


def julia_rows():
    """One Julia request per question, encoded exactly like reproduce_typed.py."""
    rows = []
    for case in cases():
        state = json.loads(case["state"])
        for question in json.loads(case["questions"]).values():
            kind, criteria = question["type"], question.get("criteria")
            if kind == "noul":
                options = (
                    ["false", "true"]
                    if criteria is None
                    else [criteria["false"], criteria["true"]]
                )
            else:
                options = (
                    list(criteria.values())
                    if isinstance(criteria, dict)
                    else list(criteria)
                )
            rows.append(
                dict(
                    state=state,
                    question=question["instructions"],
                    type=kind,
                    options=options,
                )
            )
    return rows


def fixed_batches(tokenizer, n, batch, count, device="cuda"):
    """`count` batches of shape [batch, n], each row padded to exactly n.

    Rows whose state fills the whole window come first, so most rows have no padding
    and the timing reflects the full N.
    """
    from julia.data import (
        sequence,  # Julia's own serializer (needs megalaya.core.julia.checkpoint())
    )

    encoded = [
        sequence(tokenizer, r, max_length=n, head_length=min(512, n // 2))
        for r in julia_rows()
    ]
    encoded.sort(key=lambda e: -len(e["ids"]))
    need = batch * count
    if len(encoded) < need:
        raise ValueError(f"only {len(encoded)} rows, asked for {need}")
    out = []
    for start in range(0, need, batch):
        group = encoded[start : start + batch]
        ids = torch.full((batch, n), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(ids)
        markers = torch.zeros((batch, MAX_OPTIONS), dtype=torch.long)
        marker_mask = torch.zeros((batch, MAX_OPTIONS), dtype=torch.bool)
        for i, e in enumerate(group):
            ids[i, : len(e["ids"])] = torch.tensor(e["ids"])
            attention[i, : len(e["ids"])] = 1
            markers[i, : len(e["markers"])] = torch.tensor(e["markers"])
            marker_mask[i, : len(e["markers"])] = True
        qtype = torch.tensor([e["qtype"] for e in group])
        out.append(
            {
                k: v.to(device)
                for k, v in dict(
                    input_ids=ids,
                    attention_mask=attention,
                    marker_pos=markers,
                    marker_mask=marker_mask,
                    qtype=qtype,
                ).items()
            }
        )
    return out


GLIDE_OPTIONS = 255  # GLiDE's readout width: logits [B, 255], the first n_options real


@cache
def glide_prompts(engine):
    """[(token ids, n_options)] for every typed-decisions question, as GLiDE's runtime builds them
    (its prompt rendering and tokenizer: [CLS] ... "Answer: (" [SEP])."""
    out = []
    for case in cases():
        entries, _ = engine._prepare(
            {"state": json.loads(case["state"]), "questions": json.loads(case["questions"])}
        )
        ids = engine.tokenizer([e[3] for e in entries])["input_ids"]
        out += [(x, len(e[2])) for x, e in zip(ids, entries)]
    return out


def glide_fixed_batches(engine, n, batch, count, device="cuda"):
    """`count` GLiDE batches of shape [batch, n]: input_ids and padding (left-padded, as GLiDE's
    runtime pads: the readout row is always n - 2), and marker_mask [batch, 255], each question's
    options (so megalaya.checks.check compares only real options).

    A prompt longer than n keeps its first and last tokens ([CLS] + head + tail + [SEP], the tail
    holding the question, the options and the readout token), as GLiDE truncates at its own limit.
    Longest prompts first, so at small n every row is full.
    """
    rows = []
    for ids, k in sorted(glide_prompts(engine), key=lambda e: -len(e[0])):
        if len(ids) > n:
            core, keep = ids[1:-1], n - 2
            head = keep // 2
            ids = ids[:1] + core[:head] + core[len(core) - (keep - head):] + ids[-1:]
        rows.append((ids, k))
    need = batch * count
    if len(rows) < need:
        raise ValueError(f"only {len(rows)} questions, asked for {need}")
    out = []
    for start in range(0, need, batch):
        group = rows[start : start + batch]
        ids = torch.full((batch, n), engine.pad_id, dtype=torch.long)
        padding = torch.zeros_like(ids)
        markers = torch.zeros((batch, GLIDE_OPTIONS), dtype=torch.bool)
        for i, (x, k) in enumerate(group):
            ids[i, n - len(x) :] = torch.tensor(x)
            padding[i, n - len(x) :] = 1
            markers[i, :k] = True
        out.append({k: v.to(device) for k, v in dict(input_ids=ids, padding=padding, marker_mask=markers).items()})
    return out
