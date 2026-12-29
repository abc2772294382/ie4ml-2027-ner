"""Combine two compatible word-level exports without labels or fitted parameters."""
import hashlib
import json
import numpy as np


def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def average(a,b):
    if a.dtype!=np.float32 or b.dtype!=np.float32 or a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=5:
        raise ValueError('Expected aligned float32 word/lane/OBILU tensors')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Missing or invalid logits')
    x=(a+b)*np.float32(.5)
    if not np.isfinite(x).all():
        raise ValueError('Invalid average')
    return x


def metadata(docs):
    if any(set(d)!={'doc_id','sentences'} for d in docs) or not docs:
        raise ValueError('Each input must have only a document key and sentences')
    ids=[q['doc_id'] for q in docs]
    if len(set(ids))!=len(ids):
        raise ValueError('Duplicate document')
    starts,lengths,rows=[],[],[]
    total=0
    for i,d in enumerate(docs):
        starts.append(total)
        pos=0
        for j,words in enumerate(d['sentences']):
            rows.append((i,j,pos,pos+len(words)-1))
            pos+=len(words)
        lengths.append(pos)
        total+=pos
    loc=np.asarray(rows,np.int64).reshape(-1,4)
    return np.asarray(lengths,np.int64),dict(doc_ids=np.array(ids),doc_starts=np.array(starts,np.int64),
        sent_doc=loc[:,0],sent_id=loc[:,1],sent_start=loc[:,2],sent_end=loc[:,3])


def read(root,ids,doc_hash,lengths,ix,labels):
    with np.load(root/'short.npz',allow_pickle=False) as f:
        if list(f['doc_ids'])!=ids or tuple(f['labels'])!=labels or str(f['tokens_sha256'])!=doc_hash:
            raise ValueError('Token fingerprint, labels or document order mismatch')
    with np.load(root/'index.npz',allow_pickle=False) as f:
        if any(not np.array_equal(f[key],a) for key,a in ix.items()):
            raise ValueError('Different original word axes')
    with np.load(root/'predictions.npz',allow_pickle=False) as f:
        if tuple(f['labels'])!=labels or list(f['tags'])!=list('OBILU') or not np.array_equal(f['lengths'],lengths):
            raise ValueError('Different tag or length contract')
        x=f['logits']
        if x.shape!=(int(sum(lengths)),2*len(labels),5):
            raise ValueError('Different word or lane count')
    return x


def generate(docs,left,right,out,labels,segments):
    """Requires identical supervision, training exclusions and lane assignment by both producers."""
    labels=tuple(labels)
    lengths,ix=metadata(docs)
    ids=ix['doc_ids'].tolist()
    doc_hash=digest(docs)
    merged=average(*(read(root,ids,doc_hash,lengths,ix,labels) for root in [left,right]))
    out.mkdir(parents=True,exist_ok=False)
    def save(name,**kw):
        with (out/(name+'.npz')).open('xb') as h:
            np.savez_compressed(h,**kw)
    save('index',**ix)
    save('predictions',labels=labels,tags=list('OBILU'),lengths=lengths,logits=merged)
    meta=dict(doc_ids=ix['doc_ids'],labels=labels,tokens_sha256=doc_hash)
    scores=np.split(merged,ix['doc_starts'][1:])
    result={}
    for penalty,name in [(0.,'short'),(.5,'fixed05')]:
        decoded=segments(docs,scores,penalty)
        coords=np.array([(i,j,a,b,labels.index(t)) for i,d in enumerate(decoded)
                         for j,s in enumerate(d) for a,b,t in sorted(s)],np.int32).reshape(-1,5)
        save(name,**meta,coords=coords,**({'penalty':penalty} if penalty else {}))
        result[name]=len(coords)
    return dict(words=len(merged),logits=hashlib.sha256(merged.tobytes()).hexdigest(),**result)
