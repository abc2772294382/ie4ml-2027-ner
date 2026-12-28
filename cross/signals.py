"""Deterministic, label-free feature extraction and compact candidate I/O."""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

LABELS=("DataSource","Dataset","DatasetGeneric","MLModel","MLModelGeneric","Method",
        "ModelArchitecture","ReferenceLink","Task","URL")
NAMES=("intercept","score","score_sq","log_width","other_type","conflict_score","stronger_conflict",
       "other_mention_max","other_mention_mean","log_other_mentions")+LABELS
SUPPORT=("same_position","same_type_overlap")
THRESHOLD=.38
GP_FLOOR=-4.
PENALTY=10.

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()

def load_json(path):
    return json.loads(Path(path).read_bytes())

def lines(path):
    return [json.loads(row) for row in Path(path).read_bytes().splitlines()]

def compact(path,docs,output,source):
    gp=source=='gp'
    assert gp or source=='span'
    with np.load(path,allow_pickle=False) as f:
        z=f['logits' if gp else 'scores']
        loc=f['loc' if gp else 'coords']
        assert tuple(f['labels'])==LABELS and z.shape==(len(loc),10) and np.isfinite(z).all()
        ids=[d['doc_id'] for d in docs]
        assert len(set(ids))==len(ids)
        if not gp:assert list(f['doc_ids'])==ids
        floor=-6. if gp else .25
        idx=np.flatnonzero(z.max(axis=1)>=floor)
        with output.open('xb') as dst:
            np.savez_compressed(dst,coords=loc[idx],scores=z[idx],idx=idx,
                                doc_ids=ids,labels=LABELS,full_size=len(z),floor=floor)

def read_scores(path,docs,gp):
    offsets=[np.cumsum([0]+list(map(len,d['sentences']))) for d in docs]
    width=64 if gp else 12
    n=sum(sum(min(i,width) for i in range(1,len(s)+1)) for d in docs for s in d['sentences'])
    with np.load(path,allow_pickle=False) as f:
        assert tuple(f['labels'])==LABELS and list(f['doc_ids'])==[d['doc_id'] for d in docs]
        z=f['scores'];loc=f['coords'];idx=f['idx']
        assert z.shape==(len(loc),10) and np.isfinite(z).all() and loc.shape==(len(z),4)
        assert int(f['full_size'])==n and float(f['floor'])==(-6. if gp else .25)
        assert len(idx)==len(z) and (not len(idx) or (idx[0]>=0 and idx[-1]<n and np.all(np.diff(idx)>0)))
        assert np.all(z.max(axis=1)>=float(f['floor']))
        assert len(set(map(tuple,loc)))==len(loc)
        if not gp:assert ((z>=0)&(z<=1)).all()
        rows=[defaultdict(list) for _ in docs]
        for (i,j,a,b),v in zip(loc.tolist(),z):
            assert 0<=i<len(docs) and 0<=j<len(offsets[i])-1
            assert offsets[i][j]<=a<=b<offsets[i][j+1] and b-a<width
            rows[i][j].append((a,b,v))
    return rows

def extract(docs,gp_path,span_path=None):
    """Use only doc_id and tokens, never gold or statistics across documents."""
    assert all(set(d)=={'doc_id','sentences'} for d in docs)
    gp=read_scores(gp_path,docs,True)
    span=read_scores(span_path,docs,False) if span_path else [defaultdict(list) for d in docs]
    result=[];coords=[];logits=[]
    for i,d in enumerate(docs):
        tokens=[w.casefold() for s in d['sentences'] for w in s]
        repeats=defaultdict(list)
        mapped=defaultdict(list)
        for j,group in gp[i].items():
            for a,b,v in group:
                phrase=tuple(tokens[a:b+1])
                p=1./(1.+np.exp(-np.clip(v.astype(np.float64)/3.,-60.,60.)))
                repeats[phrase].append((a,p))
                mapped[j].append((a,b,v,p,phrase))
        for j,group in sorted(mapped.items()):
            entries=[(a,b,int(c),float(v[c]),p,key) for a,b,v,p,key in group for c in np.flatnonzero(v>=GP_FLOOR)]
            for a,b,c,z,p,key in sorted(entries,key=lambda r:(-r[3],r[0],r[1],r[2])):
                score=(p[c]-.55)*5.
                other=max(t for k,t in enumerate(p) if k!=c)
                comp=max((q[c] for u,w,_,q,_ in group if (a,b)!=(u,w) and u<=b and a<=w),default=0.)
                same=[v[c] for pos,v in repeats[key] if pos!=a]
                feats=[1.,score,score**2,math.log(b-a+1),other,comp,float(comp>p[c]),
                       max(same,default=0.),sum(same)/max(1,len(same)),math.log1p(len(same))]
                feats.extend(float(c==k) for k in range(len(LABELS)))
                if span_path:
                    support=span[i][j]
                    feats+=[max((float(v[c]) for u,w,v in support if (a,b)==(u,w)),default=0.),
                            max((float(v[c]) for u,w,v in support if u<=b and a<=w),default=0.)]
                result.append(feats)
                coords.append((i,j,a,b,c))
                logits.append(z)
    x=np.asarray(result,dtype=np.float32).reshape(-1,len(NAMES)+(2 if span_path else 0))
    assert np.isfinite(x).all()
    return x,np.asarray(coords,dtype=np.int32).reshape(-1,5),np.asarray(logits,dtype=np.float32)

def save_scores(out,docs,coords,z,probs):
    assert np.isfinite(probs).all() and np.all((probs>=0)&(probs<=1)) and len(probs)==len(z)==len(coords)
    with Path(out).open('xb') as f:
        np.savez_compressed(f,doc_ids=[d['doc_id'] for d in docs],coords=coords,logits=z,
                            probabilities=probs,labels=LABELS)

def dump_predictions(path,docs,coords,accepted):
    groups=[[[] for _ in d['sentences']] for d in docs]
    for i,j,a,b,c in coords[accepted].tolist():
        groups[i][j].append((a,b,LABELS[c]))
    with path.open('xb') as f:
        for d,rows in zip(docs,groups):
            assert set(d)=={'doc_id','sentences'}
            row=dict(d,predicted_ner=[sorted(g) for g in rows],predicted_rel=[[] for _ in rows])
            f.write((json.dumps(row,ensure_ascii=False)+'\n').encode())

