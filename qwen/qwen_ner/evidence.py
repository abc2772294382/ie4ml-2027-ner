"""Pure prediction-only functions. Thin extension of token_ner.evidence."""
from pathlib import Path

import json


import numpy as np
from token_ner.evidence import Evidence as TokenEvidence,compact,index,read,sha
from token_ner.folds import provenance,blind,digest
from token_ner.tags import LABELS,B,I,L,O,U,segments



def roles(z):
    """Return two-element vectors, ALWAYS in primary,secondary order."""
    if z.ndim!=3 or z.shape[1:]!=(2,5) or len(z)<1 or not np.isfinite(z).all():
        raise ValueError("expected nonempty [words,2,5] finite span")
    delta=z[:,:,1:]-z[:,:,O,None]
    tags=np.full(len(z),I,dtype=np.int64)
    tags[0],tags[-1]=(B,L) if len(z)>1 else (U,U)
    path=delta[np.arange(len(z)),:,tags-1]
    return dict(inside=delta.max(axis=-1).mean(axis=0,dtype=np.float64),
                start=path[0].astype(np.float64),end=path[-1].astype(np.float64),
                boundary=path[[0,-1]].mean(axis=0,dtype=np.float64),
                path=path.mean(axis=0,dtype=np.float64),
                minimum=path.min(axis=0).astype(np.float64))


class Evidence(TokenEvidence):
    def roles(self,di,si,a,b,label):
        if (di,si) not in self.bounds:
            raise ValueError("document or sentence")
        lo,hi=self.bounds[di,si]
        if not lo<=a<=b<=hi or not 0<=label<len(LABELS):
            raise ValueError("invalid sentence, interval or class")
        start=self.docs[di]
        return roles(self.z[start+a:start+b+1,2*label:2*label+2])


def extra(out):
    ev=Evidence(out)
    docs=list(map(blind,read(out/"predictions.jsonl")))
    gap=(ev.z[:,:,1:].max(axis=-1)-ev.z[:,:,O]).reshape(-1,len(LABELS),2)
    assert gap.dtype==np.float32
    np.savez_compressed(out/"gap.npz",gap=gap,labels=np.asarray(LABELS),doc_ids=np.asarray(ev.ids),
                        doc_starts=ev.docs,tokens_sha256=digest(docs))
    with np.load(out/"short.npz",allow_pickle=False) as short:
        coords=short["coords"]
        values=[ev.roles(*coord) for coord in coords]
        assert len(coords)>0
        np.testing.assert_array_equal(short["support"],[v["path"].max() for v in values])
        np.savez_compressed(out/"roles.npz",coords=coords,**{k:np.array([v[k] for v in values]) for k in values[0]})
    decoded=segments(docs,np.split(ev.z,ev.docs[1:]),.5,True)
    fixed=[(d,s,a,b,LABELS.index(t)) for d,groups in enumerate(decoded) for s,g in enumerate(groups)
           for a,b,t in sorted(g)]
    np.savez_compressed(out/"fixed05.npz",coords=np.asarray(fixed,dtype=np.int32).reshape(-1,5),
                        labels=np.asarray(LABELS),doc_ids=np.asarray(ev.ids),penalty=.5,tokens_sha256=digest(docs))
    return len(fixed)


def publish(out):
    assert not (out/"READY.sha256").exists()
    meta=json.loads((out/"config.json").read_bytes())
    assert meta["epochs"]==3 and meta["seed"]==45 and meta["threshold"]==0
    assert meta["selection"] in ("fixed_epoch_3","best_raw_epoch_3")
    assert tuple(meta["labels"])==LABELS
    n=compact(out,meta)
    m=extra(out)
    keys=["config.json","short.npz","index.npz","fixed05.npz","predictions.npz",
          "predictions.jsonl","roles.npz","gap.npz"]
    tmp=out/"READY.tmp"
    tmp.write_bytes("".join(sha(out/k)+"  "+k+"\n" for k in keys).encode())
    tmp.rename(out/"READY.sha256")
    print("published",out,n,m,sha(out/"READY.sha256"))
