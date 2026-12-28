"""Single offline forward pass over each pack using a frozen model and threshold."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from safetensors.torch import load_file

from ..packing import LABELS, WIDTH, pack
from ..run import guard, log, read, sha, timer
from .export import decode
from .run import DebertaPointer, dump_logits
from .tokenization import Words


def main():
    p = argparse.ArgumentParser()
    for arg in ("base","checkpoint","manifest","input","out"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--input-sha256", required=True)
    p.add_argument("--manifest-sha256", required=True)
    args = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    assert sha(args.manifest) == args.manifest_sha256 and sha(args.input) == args.input_sha256
    cfg = json.loads(args.manifest.read_bytes())
    assert cfg["checkpoint"] == sha(args.checkpoint)
    assert tuple(cfg["labels"]) == LABELS and cfg["width"] == WIDTH
    assert cfg["threshold"] in (-2,-1,0,1,2) and cfg["batch"] == 12
    for name,value in cfg["files"].items():
        assert sha(Path(name)) == value
    for name,value in cfg["base"].items():
        assert sha(args.base/name) == value
    docs = read(args.input)
    seed, args.batch = cfg["seed"], cfg["batch"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    guard()
    start = timer()
    tok = Words(args.base)
    args.pad = tok.pad_token_id
    rows, stats = pack(docs, tok)
    assert stats["words"] == stats["owned_starts"]
    log("frozen", manifest=args.manifest_sha256, input_sha256=args.input_sha256,
        checkpoint=cfg["checkpoint"], threshold=cfg["threshold"], **stats)
    model = DebertaPointer(args.base).to("cuda")
    model.load_state_dict(load_file(str(args.checkpoint),device="cpu"),strict=True)
    guard()
    args.out.mkdir(exist_ok=False)
    (args.out/"config.json").write_text(json.dumps(vars(args),default=str,indent=2)+"\n")
    dump_logits(model, rows, args)
    guard()
    count = decode(docs, args.out/"logits.npz", args.out, cfg["threshold"])
    log("frozen_done", seconds=timer()-start, predictions=count, sha256=sha(args.out/"model.jsonl"),
        candidate_hash=sha(args.out/"candidates.jsonl.gz"))


if __name__ == "__main__":
    main()
