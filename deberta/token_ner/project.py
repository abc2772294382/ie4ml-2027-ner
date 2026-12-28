"""Produce a digest-checked, two-field unlabeled inference input."""
import argparse
import hashlib
import json
from pathlib import Path


def project(source,target,expected):
    raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("input checksum")
    rows=[]
    for line in raw.splitlines():
        d=json.loads(line)
        if any(d.get("ner",[])) or any(d.get("relations",[])) or d.get("clusters"):
            raise ValueError("expected unannotated input")
        rows.append({"doc_id":d["doc_id"],"sentences":d["sentences"]})
    if not rows or len(rows)!=len({d["doc_id"] for d in rows}):
        raise ValueError("empty or duplicate input")
    payload=b"".join((json.dumps(d,ensure_ascii=False)+"\n").encode() for d in rows)
    with target.open("xb") as f:
        f.write(payload)
    print(json.dumps(dict(documents=len(rows),sentences=sum(len(d["sentences"]) for d in rows),
                          sha256=hashlib.sha256(payload).hexdigest())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    a=p.parse_args()
    project(a.source,a.out,a.sha256)
