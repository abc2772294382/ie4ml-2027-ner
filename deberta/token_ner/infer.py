"""Frozen single-pass inference. One visible accelerator. No training files or targets."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from safetensors.torch import load_file
import torch

from span_ner.deberta.tokenization import Words
from span_ner.packing import LABELS,batches,pack
from span_ner.run import guard,log,read,sha,timer
from .decode import decode
from .model import TokenModel
from .run import forward
from .tags import restore


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","base","checkpoint","input","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--input-sha256",required=True)
    p.add_argument("--manifest-sha256",required=True)
    a=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    assert torch.cuda.device_count()==1 and not a.out.exists()
    assert sha(a.manifest)==a.manifest_sha256 and sha(a.input)==a.input_sha256
    cfg=json.loads(a.manifest.read_bytes())
    assert sha(a.checkpoint)==cfg["checkpoint"] and tuple(cfg["labels"])==LABELS
    assert cfg["penalty"]==.5 and cfg["batch"]==12 and cfg["seed"]==45
    assert cfg["lanes"]==2 and cfg["tags"]==["O","B","I","L","U"]
    for path in cfg["core"]:
        assert sha(Path(path))==cfg["files"][path],path
    for path,digest in cfg["base"].items():
        assert sha(a.base/path)==digest,path
    guard()
    start=timer()
    docs=read(a.input)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    tok=Words(a.base)
    rows,stats=pack(docs,tok)
    assert stats["words"]==stats["owned_starts"] and stats["roundtrip"]==0
    log("frozen",manifest=a.manifest_sha256,input_sha256=a.input_sha256,checkpoint=cfg["checkpoint"],
        penalty=cfg["penalty"],**stats)
    model=TokenModel(a.base).to("cuda")
    model.load_state_dict(load_file(str(a.checkpoint),device="cpu"),strict=True)
    model.eval()
    def stream():
        for group in batches(rows,cfg["batch"]):
            z,_=forward(model,group,tok.pad_token_id)
            yield from zip(group,z.cpu().numpy())
    logits=restore(rows,docs,stream())
    guard()
    a.out.mkdir(exist_ok=False,parents=True)
    archive=a.out/"predictions.npz"
    np.savez_compressed(archive,logits=np.concatenate(logits),labels=np.asarray(LABELS),
                        tags=np.asarray(cfg["tags"]),lengths=np.asarray(list(map(len,logits))))
    guard()
    output=a.out/"model.jsonl"
    decode(a.input,archive,output,cfg["penalty"])
    count=sum(len(g) for row in map(json.loads,output.read_bytes().splitlines()) for g in row["predicted_ner"])
    result=dict(input_sha256=a.input_sha256,manifest=a.manifest_sha256,checkpoint=cfg["checkpoint"],
                penalty=cfg["penalty"],entities=count,scores_sha256=sha(archive),model_sha256=sha(output))
    (a.out/"config.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    log("frozen_done",seconds=timer()-start,**result)


if __name__=="__main__":
    main()
