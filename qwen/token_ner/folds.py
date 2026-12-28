"""Verify the shared split and remove all held-out annotations before model input."""
import hashlib
import json
import random

def digest(obj):
    return hashlib.sha256(json.dumps(obj,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def blind(doc):
    return {k:doc[k] for k in ("doc_id","sentences")}


def split(raw,folds,n):
    ids=sorted(d["doc_id"] for d in raw)
    assert len(ids)==len(set(ids))==80 and 0<=n<4
    random.Random(45).shuffle(ids)
    assert len(folds)==4
    for k,group in enumerate(folds):
        assert len(group)==20 and set(ids[k::4])==set(group)
    held=set(folds[n])
    tr=[d for d in raw if d["doc_id"] not in held]
    va=[blind(d) for d in raw if d["doc_id"] in held]
    assert len(tr)==60 and [d["doc_id"] for d in va]==folds[n]
    assert not {d["doc_id"] for d in tr}&held
    assert not {digest(d["sentences"]) for d in tr}&{digest(d["sentences"]) for d in va}
    return tr,va


def provenance(train,docs):
    return dict(training_ids=[d["doc_id"] for d in train],scoring_ids=[d["doc_id"] for d in docs],
                training_tokens_sha256=digest(list(map(blind,train))),scoring_tokens_sha256=digest(docs),
                by_doc_tokens_sha256={d["doc_id"]:digest(d["sentences"]) for d in docs})
