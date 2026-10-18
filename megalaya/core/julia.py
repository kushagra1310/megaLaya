"""Pinned Julia-1 checkpoint: download, load through its own runtime, read architecture facts.

Everything in the project goes through here, so all steps run the same weights.
"""

import json
import sys
from functools import cache
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "SupersonicLabs/Julia-1"
REVISION = (
    "a85b127321d580d65176c89ced8273f305745d85"  # 2026-09-26, weights sha256 df853bf7...
)
WEIGHTS_SHA256 = "df853bf7fe424420011f3d0c47a05d7341aa9eefa7fb9f203ea4aada4ad95b72"

# Julia's published typed-decisions protocol (scripts/reproduce_typed.py in the model repo)
PROTOCOL = dict(max_length=1024, head_length=512, strict_encoding=True)


@cache
def checkpoint() -> Path:
    path = Path(snapshot_download(REPO, revision=REVISION))
    if str(path) not in sys.path:
        sys.path.append(
            str(path)
        )  # the model repo ships its runtime as the `julia` package
    return path


def load_engine(device="cuda", **kwargs):
    """Julia's own resident engine (FastEngine): tokenizer, batching, BF16 autocast on CUDA."""
    root = checkpoint()  # puts the runtime on sys.path before the import
    from julia import load_model

    return load_model(root, device=device, **(PROTOCOL | kwargs))


def encoder_config() -> dict:
    return json.loads((checkpoint() / "encoder/config.json").read_text())


def head_config() -> dict:
    return json.loads((checkpoint() / "julia_config.json").read_text())
