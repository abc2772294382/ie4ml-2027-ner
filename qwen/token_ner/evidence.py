"""Read-only word-level evidence and lossless index of legal predictions for one blind split."""

import hashlib
import json
from pathlib import Path


import numpy as np

from .folds import provenance,blind
from .tags import C,LABELS,segments,B,I,L,O,U


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def index(docs):
    ds,ss=[],[]
    total=0
    for di,d in enumerate(docs):
        ds.append(total)
        a=0
        for si,words in enumerate(d["sentences"]):
            ss.append((di,si,a,a+len(words)-1))
            a+=len(words)
        total+=a
    di,si,a,b=np.asarray(ss,np.int64).T
    return dict(doc_ids=np.asarray([d["doc_id"] for d in docs]),doc_starts=np.asarray(ds,np.int64),
                sent_doc=di,sent_id=si,sent_start=a,sent_end=b)


class Evidence:
    """Coordinates are (document ordinal, sentence ordinal, first word, last word, type ordinal)."""
    def __init__(self,root):
        with np.load(root/"index.npz",allow_pickle=False) as idx:
            self.ids=idx["doc_ids"].tolist()
            self.docs=idx["doc_starts"]
            self.bounds={(int(d),int(s)):(int(a),int(b)) for d,s,a,b in
                         zip(*(idx[k] for k in ("sent_doc","sent_id","sent_start","sent_end")))}
        with np.load(root/"predictions.npz",allow_pickle=False) as z:
            assert tuple(z["labels"])==LABELS and tuple(z["tags"])==("O","B","I","L","U")
            self.z=z["logits"]
            sizes=z["lengths"]
            assert self.z.dtype==np.float32 and self.z.shape==(sum(sizes),C,5)
            assert np.isfinite(self.z).all()
            assert self.docs.tolist()==np.cumsum(np.r_[0,sizes[:-1]]).tolist()

    def score(self,di,si,a,b,label):
        left,right=self.bounds[di,si]
        if not left<=a<=b<=right or not 0<=label<len(LABELS):
            raise ValueError("invalid sentence, interval or class")
        z=self.z[self.docs[di]+a:self.docs[di]+b+1,2*label:2*label+2]
        tags=np.full(len(z),I,dtype=np.int64)
        tags[0],tags[-1]=(B,L) if a<b else (U,U)
        selected=z[np.arange(len(z)),:,tags]
        return float((selected-z[:,:,O]).mean(axis=0,dtype=np.float64).max())


def compact(out,meta):
    pred=read(out/"predictions.jsonl")
    assert all(set(d)=={"doc_id","sentences","predicted_ner","predicted_rel"} for d in pred)
    assert all(d["predicted_rel"]==[[] for s in d["sentences"]] for d in pred)
    docs=list(map(blind,pred))
    assert meta["scoring_ids"]==[d["doc_id"] for d in docs]
    assert set(meta["training_ids"]).isdisjoint(meta["scoring_ids"])
    assert provenance([],docs)["scoring_tokens_sha256"]==meta["scoring_tokens_sha256"]
    assert sha(out/"predictions.jsonl")==meta["prediction_sha256"]
    assert sha(out/"predictions.npz")==meta["full_sha256"]
    idx=index(docs)
    np.savez_compressed(out/"index.npz",**idx)
    ev=Evidence(out)
    scores=np.split(ev.z,ev.docs[1:])
    decoded=segments(docs,scores,0.,True)
    coords,margin,support=[],[],[]
    for di,(d,groups) in enumerate(zip(pred,decoded)):
        assert len(d["predicted_ner"])==len(groups)
        for si,(g,v) in enumerate(zip(d["predicted_ner"],groups)):
            assert list(map(tuple,g))==sorted(v)
            for a,b,t in sorted(v):
                row=(di,si,a,b,LABELS.index(t))
                coords.append(row)
                margin.append(v[a,b,t])
                support.append(ev.score(*row))
    np.savez_compressed(out/"short.npz",doc_ids=idx["doc_ids"],labels=np.array(LABELS),
        coords=np.asarray(coords,dtype=np.int32).reshape(-1,5),margin=np.array(margin,dtype=np.float32),
        support=np.array(support,dtype=np.float64),tokens_sha256=meta["scoring_tokens_sha256"])
    return len(coords)
