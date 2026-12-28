"""Fit the fixed GP-only and GP-plus-SciBERT logistic calibrators on training OOF scores."""
import argparse,sys,time
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from logistic import fit_cpu,expit
import scipy
from signals import *
from systems import use
use("deberta")
from evaluation.matching import pair

def labels(train,coords):
    # For each sentence, recompute the actual one-to-one matching after every added row.
    last=None
    ys=[]; decreases=0
    for di,j,a,b,c in coords.tolist():
        if (di,j)!=last:
            gold=sorted(set(map(tuple,train[di]['ner'][j])))
            guess=[];prev=0;last=(di,j)
        guess.append((a,b,LABELS[c]))
        curr=len(pair(gold,sorted(guess))[1])
        ys.append(float(curr>prev))
        decreases+=int(curr<prev)
        prev=curr
    print('targets',len(ys),'positives',int(sum(ys)),'decreases',decreases)
    return np.asarray(ys,np.float32)

def fit(batches,columns):
    x=np.concatenate([b[0][:,:columns] for b in batches]).astype(np.float64)
    y=np.concatenate([b[1] for b in batches]).astype(np.float64)
    w,stats=fit_cpu(x,y)
    print('fit',len(y),columns,stats)
    return w

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',required=True,type=Path)
    parser.add_argument('--groups',required=True,type=Path)
    parser.add_argument('--gp-root',required=True,type=Path)
    parser.add_argument('--span-root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    assert __debug__
    args.out.mkdir(parents=True,exist_ok=False)
    np.random.seed(45)
    start=time.perf_counter()
    assert sha(args.train)=='4994234825c15576faccb376342aefb31b258d9dbb5805c64429a8517768d96a'
    raw=lines(args.train)
    groups=load_json(args.groups)
    assert len(groups)==4 and all(len(g)==20 for g in groups)
    assert len(set.union(*map(set,groups)))==80
    cfg=dict(features=NAMES,additional=SUPPORT,threshold=THRESHOLD,floor=GP_FLOOR,penalty=PENALTY,
             seed=45,scipy=scipy.__version__,numpy=np.__version__,groups_sha256=sha(args.groups),script=sha(__file__),
             signals=sha(Path(__file__).with_name('signals.py')),folds=[],weights={})
    batches=[];arrays=[]
    for i,ids in enumerate(groups):
        gp=args.gp_root/f'gp{i}'
        span=args.span_root/f'fold{i}'
        gu=load_json(gp/'config.json')
        su=load_json(span/'config.json')
        group=[d for d in raw if d['doc_id'] in ids]
        train_ids=[d['doc_id'] for d in raw if d['doc_id'] not in ids]
        assert len(train_ids)==60 and len(group)==20
        for info in (gu,su):
            assert info['fold']==i and info['training_ids']==train_ids and info['scoring_ids']==ids
            assert info['seed']==45 and not set(train_ids)&set(ids)
        assert gu['epochs']==6 and su['epochs']==3 and su['extra']==0
        assert gu['short_sha256']==sha(gp/'short.npz')
        if 'short_sha256' in su:assert su['short_sha256']==sha(span/'short.npz')
        assert gu['groups_sha256']==sha(args.groups)
        assert gu['train_sha256']==su['train_sha256']==sha(args.train)
        assert gu['base_sha256']=='dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5'
        assert su['base_sha256']=='e492944d88ac97dee6baa547671d3c526a3d067676883efb058311f4e5882e1a'
        cfg['folds'].append(dict(holdout=ids,training=train_ids,gp=sha(gp/'short.npz'),span=sha(span/'short.npz')))
        docs=[dict(doc_id=d['doc_id'],sentences=d['sentences']) for d in group]
        x,coords,z=extract(docs,gp/'short.npz',span/'short.npz')
        y=labels(group,coords)
        arrays.append((docs,coords,z))
        batches.append((x,y))
    for i in range(5):
        tag=f'fold{i}' if i<4 else 'full'
        keep=[b for j,b in enumerate(batches) if j!=i]
        single=fit(keep,len(NAMES))
        cross=fit(keep,len(NAMES)+len(SUPPORT))
        cfg['weights'][tag]=dict(single=single.tolist(),cross=cross.tolist())
        if i<4:
            x=batches[i][0]
            probs=np.column_stack([expit(x[:,:len(NAMES)]@single),expit(x@cross)])
            save_scores(args.out/(tag+'.npz'),*arrays[i],probs)
    (args.out/'parameters.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print('seconds',time.perf_counter()-start)

if __name__=='__main__':main()
