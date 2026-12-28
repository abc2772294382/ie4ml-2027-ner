"""Pinned public base inventory. Local files only."""
import hashlib
import json

from pathlib import Path



REPO = "Qwen/Qwen3-4B-Base"
REV = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
HF = "https://huggingface.co/" + REPO + "/resolve/" + REV + "/"
LOCK = Path(__file__).with_name("assets.json")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()
