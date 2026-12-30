"""Build double-pass inputs for independent pointer training and blind inference."""
import argparse,io,json,random,hashlib,sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'qwen')]
from intro.packing import Words,pack,batches
from loader import TAGS as CLASSES, PAD, sha
assert __debug__

def summary(groups):
    shapes=[];order=[]
    for g in groups:
        width=((max(len(v.pieces) for v in g)+63)//64)*64
        shapes.append([len(g),width])
        order.append([(z.doc,z.offset,len(z.first)) for z in g])
    return dict(steps=len(groups),padded=sum(a*b for a,b in shapes),longest=max(b for a,b in shapes),
                largest=max(a*b for a,b in shapes),order=sha(json.dumps(order).encode()))

def pack_side(name,rows,tok):
    fit=name=='train'
    src=b''.join((json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n').encode() for r in rows)
    source=sha(src)
    assert all(set(r)==({'doc_id','sentences','ner'} if fit else {'doc_id','sentences'}) for r in rows)
    raw=[{k:r[k] for k in ('doc_id','sentences')} for r in rows]
    packs,stats=pack(raw,tok)
    direct=[];gold=[];starts=[0];reps=0
    for i,r in enumerate(rows):
        n=0
        if fit:assert len(r['sentences'])==len(r['ner'])
        for j,s in enumerate(r['sentences']):
            direct.extend((i,j,n+k) for k in range(len(s)))
            if fit:
                reps+=len(r['ner'][j])
                for l,v,t in sorted(set(map(tuple,r['ner'][j]))):
                    assert n<=l<=v<n+len(s)
                    gold.append((starts[i]+l,CLASSES.index(t),starts[i]+v))
            n+=len(s)
        starts.append(starts[-1]+n)
    del src
    words=np.empty((len(direct),5),'<i4')
    words[:,:3]=np.asarray(direct)
    ptr=[(0,0)];values=[];owner=np.full(len(words),-1,int)
    for i,p in enumerate(packs):
        offset=len(values);a=ptr[-1][1];b=a+len(p.first)
        assert tuple(words[a,[0,2]])==(p.doc,p.offset) and np.array_equal(words[a:b,1],p.sentence)
        assert b==starts[p.doc]+p.offset+len(p.first)
        assert p.last[-1]+1==len(p.pieces)
        words[a:b,3]=p.first;words[a:b,4]=p.last;owner[a:b]=i
        values.extend(p.pieces);ptr.append((len(values),b))
    assert (owner>=0).all() and len(words)==stats['words']
    indices={id(p):i for i,p in enumerate(packs)}
    order=[];random.seed(45);epochs=[]
    for _ in range(3 if fit else 1):
        bb=batches(packs,shuffle=fit,budget=4096)
        s=summary(bb)
        assert sorted(indices[id(p)] for b in bb for p in b)==list(range(len(packs)))
        for b in bb:
            assert len(b)<=16
            idx=[indices[id(p)] for p in b];order.append(idx+[-1]*(16-len(b)))
        epochs.append(s)
    data=dict(tokens=np.array(values,'<i4'),words=words,ptr=np.array(ptr,'<i4'),order=np.array(order,'<i4'))
    if fit:
        missed={l for l,t,r in gold if owner[l]!=owner[r]}
        keep=sorted(v for v in gold if v[0] not in missed)
        assert len(set(keep))==len(keep)
        for l,t,r in keep:assert np.array_equal(words[l,:2],words[r,:2])
        data.update(target=np.array(keep,'<i4'),ignore=np.array(sorted(missed),'<i4'))
        flags=dict(raw=reps,unique=len(gold),same_start=dict(Counter(Counter(l for l,t,r in gold).values())),
                      crossing=int(sum(owner[l]!=owner[r] for l,t,r in gold)),omitted=len(gold)-len(keep),kept=len(keep))
    else:flags={}
    stream=io.BytesIO();np.savez_compressed(stream,**data)
    archive=stream.getvalue()
    with np.load(io.BytesIO(archive),allow_pickle=False) as z:
        assert sorted(z.files)==sorted(data)
        for n,v in data.items():assert v.dtype==z[n].dtype and np.array_equal(v,z[n])
    meta={k:dict(shape=list(v.shape),dtype=v.dtype.str,sha256=sha(v.tobytes())) for k,v in data.items()}
    return archive,dict(sha256=sha(archive),bytes=len(archive),source=source,docs=len(rows),arrays=meta,summary=stats,orders=epochs,**flags)

def prepare(base,train,blind,out):
    train_rows=[{k:d[k] for k in ('doc_id','sentences','ner')} for d in map(json.loads,train.read_bytes().splitlines())]
    test_rows=list(map(json.loads,blind.read_bytes().splitlines()))
    assert train_rows and test_rows and len({d['doc_id'] for d in train_rows+test_rows})==len(train_rows)+len(test_rows)
    assert all(set(d)=={'doc_id','sentences'} for d in test_rows)
    tok=Words(base)
    assert tok.pad==PAD and tok.sep==(271,)
    meta=dict(labels=CLASSES,pad=PAD,train_file=sha(train.read_bytes()),blind_file=sha(blind.read_bytes()))
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('train',train_rows),('held',test_rows)]:
        blob,meta[name]=pack_side(name,rows,tok)
        with (out/(name+'.npz')).open('xb') as f:f.write(blob)
    with (out/'input.json').open('x',encoding='utf-8') as f:json.dump(meta,f,ensure_ascii=False,allow_nan=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('base','train','blind','out'):
        parser.add_argument('--'+key,required=True,type=Path)
    args=parser.parse_args()
    prepare(args.base,args.train,args.blind,args.out)
