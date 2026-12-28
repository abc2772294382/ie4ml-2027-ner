"""Decode saved per-word scores without a model, accelerator or gold labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from .tags import C, LABELS, segments


def decode(source, scores, target, penalty):
    if not np.isfinite(penalty):
        raise ValueError("nonfinite penalty")
    docs = list(map(json.loads, source.read_bytes().splitlines()))
    assert docs and len({d["doc_id"] for d in docs}) == len(docs)
    assert all(set(d)=={"doc_id","sentences"} for d in docs)
    with np.load(scores,allow_pickle=False) as f:
        assert tuple(f["labels"])==LABELS and tuple(f["tags"])==("O","B","I","L","U")
        lengths = f["lengths"]
        assert lengths.tolist()==[sum(map(len,d["sentences"])) for d in docs]
        z = f["logits"]
        assert z.shape==(sum(lengths),C,5) and np.isfinite(z).all()
        rows = np.split(z,np.cumsum(lengths)[:-1])
    output = segments(docs,rows,penalty)
    with target.open("x",encoding="utf8",newline="\n") as f:
        for doc, labels in zip(docs,output):
            row = dict(doc_id=doc["doc_id"],sentences=doc["sentences"],
                       predicted_ner=[sorted(g) for g in labels],predicted_rel=[[] for _ in labels])
            f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("input","scores","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--penalty",type=float,required=True)
    a=p.parse_args()
    decode(a.input,a.scores,a.out,a.penalty)
