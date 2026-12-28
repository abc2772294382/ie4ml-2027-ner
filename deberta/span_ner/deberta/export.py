"""One-pass logit decoding and a stream-only projection of an authorized unlabeled input."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from ..packing import LABELS, WIDTH


def project(source, target, expected):
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected
    rows = []
    for line in raw.splitlines():
        d = json.loads(line)
        assert not any(d.get("ner", [])) and not any(d.get("relations", [])) and not d.get("clusters")
        rows.append({"doc_id": d["doc_id"], "sentences": d["sentences"]})
    assert len(rows) == len({d["doc_id"] for d in rows}) and len(rows) > 0
    raw = b"".join((json.dumps(d, ensure_ascii=False)+"\n").encode() for d in rows)
    with target.open("xb") as f:
        f.write(raw)
    print(json.dumps(dict(documents=len(rows), sentences=sum(len(d["sentences"]) for d in rows),
                          sha256=hashlib.sha256(raw).hexdigest())))


def decode(docs, archive, out, threshold):
    with np.load(archive, allow_pickle=False) as data:
        loc, scores = data["loc"], data["logits"]
        assert tuple(data["labels"]) == LABELS and threshold > -6
    assert loc.shape == (len(scores),4) and scores.shape[1] == len(LABELS)
    assert np.isfinite(scores).all()
    pred = [dict(doc_id=d["doc_id"], sentences=d["sentences"],
                 predicted_ner=[[] for _ in d["sentences"]],
                 predicted_rel=[[] for _ in d["sentences"]]) for d in docs]
    counts = 0
    offsets = [np.cumsum([0]+list(map(len, d["sentences"]))) for d in docs]
    with gzip.open(out/"candidates.jsonl.gz", "xt", encoding="utf8") as f:
        for i,k in zip(*np.where(scores > -6)):
            di, si, a, b = map(int, loc[i])
            assert 0 <= di < len(docs) and 0 <= si < len(docs[di]["sentences"])
            assert offsets[di][si] <= a <= b < offsets[di][si+1] and b-a < WIDTH
            label, z = LABELS[k], float(scores[i,k])
            f.write(json.dumps([docs[di]["doc_id"],si,a,b,label,z])+"\n")
            if z > threshold:
                pred[di]["predicted_ner"][si].append((a,b,label))
                counts += 1
    with (out/"model.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for doc in pred:
            for g in doc["predicted_ner"]:
                assert len(g) == len(set(g))
                g.sort()
            f.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":"))+"\n")
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--target", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    project(args.source, args.target, args.sha256)
