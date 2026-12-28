"""Apply the 22-variable GP + SciBERT calibrator. No gold labels or model loading."""
import argparse
import io
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from scipy.special import expit
import signals as sig
from signals import LABELS, NAMES, SUPPORT, THRESHOLD, GP_FLOOR, PENALTY, sha, np, Path

class Buffer(io.BytesIO):
    """Use the exact original score compressor and serializer in memory."""
    def open(self,mode):
        assert mode=='xb' and not self.tell()
        return self
    def __exit__(self,*args):
        self.seek(0)
    def __str__(self):
        return '<memory>'

def complete(docs,path,gp):
    width=64 if gp else 12
    with np.load(path,allow_pickle=False) as f:
        if not gp:assert list(f['doc_ids'])==[d['doc_id'] for d in docs]
        assert tuple(f['labels'])==LABELS
        loc=f['loc' if gp else 'coords']
        z=f['logits' if gp else 'scores']
    assert z.dtype.kind=='f' and loc.dtype.kind in 'iu'
    assert loc.shape==(len(z),4) and z.shape==(len(loc),len(LABELS)) and np.isfinite(z).all()
    if not gp:assert ((z>=0)&(z<=1)).all()
    bounds=[];first=[];n=0;max_word=0
    for d in docs:
        first.append(len(bounds))
        offset=0
        for s in d['sentences']:
            bounds.append((offset,offset+len(s)))
            n+=sum(min(t,width) for t in range(1,len(s)+1))
            offset+=len(s)
        max_word=max(max_word,offset)
    assert n==len(loc)
    if n:
        i,j,a,b=loc.astype(np.int64).T
        assert ((i>=0)&(i<len(docs))).all()
        base=np.array(first+[len(bounds)])
        k=base[i]+j
        assert ((j>=0)&(k<base[i+1])).all()
        lo,hi=np.array(bounds)[k].T
        assert ((a>=lo)&(a<=b)&(b<hi)&(b-a<width)).all()
        assert len(np.unique((i*max_word+a)*width+b-a))==n
    return loc,z

def compute(docs,gp,span,params,decision):
    assert __debug__ and decision['selected']=='cross'
    assert all(set(d)=={'doc_id','sentences'} for d in docs)
    assert len({d['doc_id'] for d in docs})==len(docs)
    assert tuple(params['features'])==NAMES and tuple(params['additional'])==SUPPORT
    assert params['threshold']==THRESHOLD and params['floor']==GP_FLOOR and params['penalty']==PENALTY
    assert params['signals']==sha(sig.__file__)
    assert len(params['folds'])==4 and all(len(f['holdout'])==20 for f in params['folds'])
    held={k for f in params['folds'] for k in f['holdout']}
    assert len(held)==80 and held.isdisjoint(d['doc_id'] for d in docs)
    archives=[]
    for path,source in [(gp,'gp'),(span,'span')]:
        complete(docs,path,source=='gp')
        buf=Buffer()
        sig.compact(path,docs,buf,source)
        archives.append(buf)
    x,coords,z=sig.extract(docs,*archives)
    assert x.shape==(len(coords),22)
    w=np.asarray(params['weights']['full']['cross'],dtype=np.float64)
    assert w.shape==(22,) and np.isfinite(w).all()
    p=expit(x.astype(np.float64)@w)
    assert np.isfinite(p).all() and np.all(z>=GP_FLOOR)
    payload=Buffer()
    sig.dump_predictions(payload,docs,coords,p>=THRESHOLD)
    return payload.getvalue(),coords,z,p

def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    for key in ('blind','gp','span','parameters','decision','out'):
        cmd.add_argument('--'+key,type=Path,required=True)
    args=cmd.parse_args()
    decision=sig.load_json(args.decision)
    assert decision['parameters']==sha(args.parameters)
    result=compute(sig.lines(args.blind),args.gp,args.span,sig.load_json(args.parameters),decision)
    with args.out.open('xb') as f:f.write(result[0])
    print('output SHA-256',sha(args.out))

if __name__=='__main__':main()
