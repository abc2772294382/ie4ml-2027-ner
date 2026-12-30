"""Sealed ragged token/word arrays. Only the fit portion has action targets."""
from pathlib import Path
import json,io,hashlib,sys,os
from collections import Counter
import numpy as np
assert __debug__ and sys.byteorder=='little'


TAGS='DataSource Dataset DatasetGeneric MLModel MLModelGeneric Method ModelArchitecture ReferenceLink Task URL'.split()
PAD=151643
def sha(b):return hashlib.sha256(b).hexdigest()
def sealed(f,d):
    assert f.resolve()==f and f.is_file()
    b=f.read_bytes();assert sha(b)==d,(f.name,d)
    return b
def info(root):
    rec=json.loads((root/'input.json').read_bytes())
    assert rec['labels']==TAGS and rec['pad']==PAD
    return rec
def ends(sentence):
    assert sentence.ndim==1 and len(sentence)>0
    seg=np.r_[0,1+np.flatnonzero(sentence[:-1]!=sentence[1:]),len(sentence)]
    return np.repeat(seg[1:]-1,np.diff(seg))
def canon(a):return np.ascontiguousarray(a,dtype=np.int64)
class Side:
    def __init__(self,root,train):
        self.train=train;self.name=n='train' if train else 'held'
        record=info(root)[n]
        blob=sealed(root/(n+'.npz'),record['sha256'])
        assert len(blob)==record['bytes']
        with np.load(io.BytesIO(blob),allow_pickle=False) as f:
            expected={'words','tokens','ptr','order'}|({'target','ignore'} if train else set())
            assert set(f.files)==set(record['arrays'])==expected and len(f.files)==len(expected)
            for k in expected:
                v=f[k];m=record['arrays'][k]
                assert list(v.shape)==m['shape'] and v.dtype.str==m['dtype']=='<i4'
                assert v.flags.c_contiguous and sha(v.tobytes())==m['sha256']
                setattr(self,k,canon(v))
        w=self.words;ptr=self.ptr
        assert len(w)>0 and len(ptr)>1
        assert (ptr[0]==0).all() and np.all(np.diff(ptr,axis=0)>0)
        assert tuple(ptr[-1])==(len(self.tokens),len(w))
        assert self.tokens.min()>=0 and self.tokens.max()<151936
        assert len(w)==record['summary']['words'] and len(self.tokens)==record['summary']['model_pieces']
        assert w.shape==(len(w),5) and np.all(w>=0) and np.all(w[:,3]<=w[:,4])
        assert sorted(set(w[:,0]))==list(range(record['docs']))
        assert np.array_equal(w[:,2],np.concatenate([np.arange(i) for i in np.bincount(w[:,0])]))
        assert np.all(np.diff(w[:,0])>=0)
        self.cap=np.zeros(len(w),np.int64)
        for (first,a),(after,b) in zip(ptr[:-1],ptr[1:]):
            piece=w[a:b];width=after-first
            assert len(piece)>0 and width<=608 and piece[0,0]==piece[-1,0] and piece[-1,4]==width-1
            assert (piece[1:,3]>piece[:-1,4]).all() and (np.diff(piece[:,1])>=0).all()
            n=after-first-piece[0,3];seq=self.tokens[first:after]
            assert 0<n<=255 and seq[-n-1]==271 and np.array_equal(seq[-n:],seq[-2*n-1:-n-1])
            self.cap[a:b]=a+ends(piece[:,1])
        assert len(record['orders'])==(3 if train else 1)
        assert self.order.shape==(sum(v['steps'] for v in record['orders']),16)
        for a,r in enumerate(record['orders']):
            mat=self.order[r['steps']*a:r['steps']*(a+1)]
            assert sorted(mat[mat>=0])==list(range(len(ptr)-1)) and mat.min()>=-1
            seen=[];shapes=[]
            for row in mat:
                q=row[row>=0]
                assert len(q) and np.all(row[len(q):]==-1)
                ww=ptr[q,1]
                seen.append([[int(l),int(o),int(m)] for l,o,m in zip(w[ww,0],w[ww,2],ptr[q+1,1]-ww)])
                width=int((max(ptr[q+1,0]-ptr[q,0])+63)//64*64)
                shapes.append((len(q),width))
            assert r['order']==sha(json.dumps(seen).encode())
            assert sum(h*l for h,l in shapes)==r['padded'] and max(h*l for h,l in shapes)==r['largest']
        if train:
            self.build_actions(record)
    def build_actions(self,record):
        n=len(self.words);a,k,b=self.target.T
        assert len(a)==record['kept'] and len(self.ignore)==record['omitted'] and np.all((a>=0)&(b>=a)&(b<=self.cap[a]))
        assert np.all((k>=0)&(k<10)) and self.target.tolist()==[list(t) for t in sorted(set(map(tuple,self.target.tolist())))]
        assert not np.isin(a,self.ignore).any() and np.all((self.ignore>=0)&(self.ignore<n)) and len(np.unique(self.ignore))==len(self.ignore)
        cnt=np.bincount(a,minlength=n)
        assert cnt.max()<8
        # Each supervised start gets an empty prefix, one row per target and one terminal decision.
        lens=cnt+1;lens[self.ignore]=0
        ap=self.ap=np.r_[0,np.cumsum(lens)]
        m=ap[-1]
        out=self.act=np.empty((m,5),np.int64)
        out[:,0]=np.repeat(np.arange(n),lens)
        out[:,1]=out[:,3]=10
        out[:,2]=out[:,4]=out[:,0]
        idx=ap[a]+np.arange(len(a))-np.searchsorted(a,a,side='left')
        out[idx,3]=k;out[idx,4]=b
        out[idx+1,1]=k;out[idx+1,2]=b
        assert np.array_equal(out[out[:,3]<10][:,[0,3,4]],self.target)
        assert (out[:,1]==10).sum()==(out[:,3]==10).sum()==n-len(self.ignore)
        assert np.all(out[idx,0]==out[idx+1,0])
        assert np.array_equal(out[idx,3:],out[idx+1,1:3])
        assert np.all((out[idx,1]==10)|(out[idx,1]<k)|((out[idx,1]==k)&(out[idx,2]<b)))
    def batch(self,i):
        ps=self.order[i];ps=ps[ps>=0];ptr=self.ptr
        width=(int(max(ptr[ps+1,0]-ptr[ps,0]))+63)//64*64
        ids=np.full((len(ps),width),PAD,dtype=np.int64)
        first=[];last=[];cap=[];ix=[];y=[];length=[];m=0
        for j,p in enumerate(ps):
            start,a=ptr[p];end,b=ptr[p+1];w=self.words[a:b]
            ids[j,:end-start]=self.tokens[start:end];length.append(end-start)
            first.append(w[:,3]+j*width);last.append(w[:,4]+j*width)
            cap.append(self.cap[a:b]+m-a);ix.append(np.arange(a,b,dtype=np.int64))
            if self.train:
                target=self.act[self.ap[a]:self.ap[b]].copy()
                target[:,[0,2,4]]+=m-a
                y.append(target)
            m+=b-a
        result=dict(ids=ids,first=np.concatenate(first),last=np.concatenate(last),cap=np.concatenate(cap),
                 ix=np.concatenate(ix),length=np.array(length,dtype=np.int64))
        if self.train:result['actions']=np.concatenate(y)
        return result
    def test(self):
        counted=0;actions=0;peak=0;seen=np.zeros(len(self.words),np.int64)
        for j in range(len(self.order)):
            b=self.batch(j);ix=b['ix'];seen[ix]+=1
            assert len(np.unique(ix))==len(ix)
            assert np.array_equal(ix[b['cap']],self.cap[ix])
            assert np.all(b['cap']>=np.arange(len(ix)))
            assert np.all(b['first']<=b['last']) and b['last'].max()<b['ids'].size
            if self.train:
                a=b['actions'];q=a.copy();q[:,[0,2,4]]=ix[a[:,[0,2,4]]]
                pos=np.arange(len(q))
                first=np.maximum.accumulate(np.where(np.r_[True,q[1:,0]!=q[:-1,0]],pos,0))
                ii=self.ap[q[:,0]]+pos-first
                assert np.array_equal(q,self.act[ii])
                actions+=len(q)
            peak=max(peak,int(b['ids'].size));counted+=len(ix)
        assert np.all(seen==(3 if self.train else 1)) and actions==(3*len(self.act) if self.train else 0)
        return dict(rows=len(self.words),batches=len(self.order),tokens=len(self.tokens),word_visits=counted,peak_padded=peak,decisions=actions)
if __name__=='__main__':
    for train in (True,False):print(Side(Path(sys.argv[1]).resolve(),train).test())
