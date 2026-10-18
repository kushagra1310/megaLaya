"""Pinned Laya checkpoint: download, load through its own runtime, read architecture facts.

Laya is the proposal's original model, kept as a comparison point; everything that runs it
goes through here, so all runs use the same weights.
"""

import json
import sys
from functools import cache
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "convaiinnovations/laya"
REVISION = (
    "7b928d828b7b0e022f929d9bd2e44165aa270148"  # 2026-10-03, weights sha256 891102d3...
)
WEIGHTS_SHA256 = "891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c"


@cache
def checkpoint() -> Path:
    path = Path(snapshot_download(REPO, revision=REVISION))
    if str(path) not in sys.path:
        sys.path.append(
            str(path)
        )  # the model repo ships its runtime as top-level modules (rl_agent_api, rl_common)
    return path


def load_agent(device="cuda"):
    """Laya's own runtime (RLAgent): tokenizer, ModernBERT-large + decision head, autocast on CUDA."""
    root = checkpoint()  # puts the runtime on sys.path before the import
    from rl_agent_api import RLAgent

    return RLAgent(str(root), device=device)


def encoder_config() -> dict:
    return json.loads((checkpoint() / "encoder/config.json").read_text())


def head_config() -> dict:
    return json.loads((checkpoint() / "rl_agent_config.json").read_text())
