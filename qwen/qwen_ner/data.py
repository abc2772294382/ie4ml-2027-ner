"""Prepare immutable, privately held inputs and the shared four-fold assignment."""
import argparse
import json
import random
from pathlib import Path

from token_ner.evidence import read,sha
from token_ner.folds import blind,digest,split

TRAIN="4994234825c15576faccb376342aefb31b258d9dbb5805c64429a8517768d96a"
VAL="7b59a6565dc0cc5f90567d391740c9decbeccdde5c68cbeb09ae7d9627233a9e"
GROUP="ec1f33881bf2c281fc392c277d6d258a88f469c8b3719d5feae93097ef8762dd"


def save(path,rows):
    with path.open("xb") as f:
        for row in rows:
            f.write((json.dumps(row,ensure_ascii=False)+"\n").encode())


def disconnected(left,right):
    both=left+right
    assert len({r["doc_id"] for r in both})==len(both)
    assert len({digest(r["sentences"]) for r in both})==len(both)


def groups(train):
    ids=sorted(r["doc_id"] for r in train)
    random.Random(45).shuffle(ids)
    return [[r["doc_id"] for r in train if r["doc_id"] in set(ids[k::4])] for k in range(4)]


def check_unlabeled(rows):
    for r in rows:
        assert set(r)<={"doc_id","sentences","relations","ner","clusters","doc_token_spans"}
        assert not any(r.get("ner",[])) and not any(r.get("relations",[])) and not r.get("clusters")
    return list(map(blind,rows))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--validation",type=Path,required=True)
    p.add_argument("--evaluation",type=Path)
    p.add_argument("--expected-sha")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert __debug__ and sha(a.train)==TRAIN and sha(a.validation)==VAL
    tr=read(a.train)
    val=list(map(blind,read(a.validation)))
    assert len(tr)==80 and len(val)==10
    disconnected(tr,val)
    g=groups(tr)
    a.out.mkdir(exist_ok=False,parents=True)
    (a.out/"groups.json").write_bytes((json.dumps(g,indent=2)+"\n").encode())
    assert sha(a.out/"groups.json")==GROUP
    save(a.out/"validation.jsonl",val)
    for k in range(4):
        train,held=split(tr,g,k)
        save(a.out/f"train{k}.jsonl",train)
        save(a.out/f"held{k}.jsonl",held)
    manifest={"train":TRAIN,"validation":sha(a.out/"validation.jsonl"),"groups":GROUP}
    if a.evaluation:
        assert sha(a.evaluation)==a.expected_sha
        ev=check_unlabeled(read(a.evaluation))
        disconnected(tr+val,ev)
        assert len(ev)==20 and sum(len(x["sentences"]) for x in ev)==3966
        assert sum(len(s) for x in ev for s in x["sentences"])==107309
        save(a.out/"evaluation.jsonl",ev)
        manifest.update(source_sha256=a.expected_sha,evaluation=sha(a.out/"evaluation.jsonl"))
    for k in range(4):
        for stem in ["held","train"]:
            manifest[stem+str(k)]=sha(a.out/f"{stem}{k}.jsonl")
    (a.out/"inputs.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
