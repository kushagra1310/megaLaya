"""Pinned GLiDE-0.4B checkpoint: download, load through its own runtime, read architecture facts.

GLiDE-0.4B (Fastino) is a typed-decision model on the Ettin-400M encoder: the ModernBERT design
Julia-1 uses, scaled up (hidden 1024, 16 heads of 64, GeGLU of 2624, 28 layers, vocab 50368),
with a 255-way linear readout on one token instead of Julia's transformer head. Everything that
runs GLiDE goes through here, so all steps use the same weights.

Licence: Fastino Community License (LICENSE in the model repo).
"""

import json
import sys
from functools import cache
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "fastino/GLiDE-0.4B"
REVISION = "6bda7ab91aeb36dcad6d27828a8871e548c7fc71"  # 2026-11-17


@cache
def checkpoint() -> Path:
    path = Path(snapshot_download(REPO, revision=REVISION))
    if str(path) not in sys.path:
        sys.path.append(str(path))  # the model repo ships its runtime as the `glide` package
    return path


def load_engine(device="cuda", **kwargs):
    """GLiDE's own runtime (`glide.Glide`): prompt rendering, tokenizer, micro-batches, bf16."""
    root = checkpoint()  # puts the runtime on sys.path before the import
    from glide import Glide

    return Glide.from_pretrained(str(root), device=device, vision=False, **kwargs)


def encoder_config() -> dict:
    return json.loads((checkpoint() / "config.json").read_text())


def decision_config() -> dict:
    return json.loads((checkpoint() / "decision_config.json").read_text())


def state_dict(device="cpu") -> dict:
    """Raw tensors in the checkpoint's own dtype: `model.*` (encoder) and `readout.weight`."""
    from safetensors.torch import load_file

    root = checkpoint()
    files = sorted(
        set(json.loads((root / "model.safetensors.index.json").read_text())["weight_map"].values())
    )
    sd = {}
    for f in files:
        sd |= load_file(root / f, device=device)
    sd["readout.weight"] = load_file(root / "readout.safetensors", device=device)["weight"]
    return sd
