"""Invoke the shared portable recipe in a single, isolated CLI process."""
from contextlib import contextmanager
import json
from pathlib import Path

LOCK = Path(__file__).resolve().with_name("assets.json")
REV = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
REPO = "Qwen/Qwen3-8B-Base"


def inventory(shared):
    spec = json.loads(LOCK.read_bytes())
    prior = json.loads(shared.read_bytes())
    assert spec["repo"] == REPO and spec["revision"] == REV
    assert spec["license"] == "apache-2.0"
    assert len(spec["files"]) == 10
    assert sum(k.endswith(".safetensors") for k in spec["files"]) == 5
    assert spec["files"]["tokenizer.json"] == prior["files"]["tokenizer.json"]
    return spec


@contextmanager
def use_scale8(module, recognizer):
    """Configure the shared CLI locally, without changing any files."""
    inventory(module.LOCK)
    previous = module.Recognizer, module.LOCK, module.REPO, module.REV
    try:
        module.Recognizer, module.LOCK, module.REPO, module.REV = recognizer, LOCK, REPO, REV
        yield
    finally:
        module.Recognizer, module.LOCK, module.REPO, module.REV = previous


def main():
    from qwen_ner import portable
    from backbone import Recognizer
    with use_scale8(portable, Recognizer):
        portable.main()


if __name__ == "__main__":
    main()
