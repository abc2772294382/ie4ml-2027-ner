"""Learn a five-state model using random four-fold training records only."""
import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[k]='1'
import sys, json, hashlib, argparse, random
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import joint as J
from groups import check as ck
from table import packet, vectors
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'local'),str(ROOT/'pointer')]
from loader import TAGS
from learn import cells
from evaluation import matching as M


def group(rows):
    result=defaultdict(list)
    for j,l,r,k in sorted(rows):
        result[j].append((l,r,k))
    return result


def counts(gold,guess):
    correct=set()
    exact=set()
    ref=group(gold)
    hyp=group(guess)
    for j,g in ref.items():
        e,h,_=M.pair(g,hyp[j])
        correct.update((j,*v) for v in h)
        exact.update((j,*v) for v in e)
    return correct,exact


def metrics(gold,guess):
    h,e=counts(gold,guess)
    return dict(hit=len(h),gold=len(gold),pred=len(guess),exact=len(e))


def total(rows):
    return {k:sum(row[k] for row in rows) for k in ('hit','pred','gold','exact')}


def cmp(b,n):
    return n['hit']*(b['pred']+b['gold'])-b['hit']*(n['pred']+n['gold'])


def attach(r,z):
    r['gold']=z
    r['h']=len(counts(z,r['g'])[0])
    gs=group(z);ps=group(r['g']);results=[]
    for a,b in r['pairs']:
        s=a[0];u=a[1:];v=b[1:]
        other=set(ps[s])-{u}
        hs=[]
        for q in (other,other|{u},other|{v},other|{u,v}):
            _,hit,_=M.pair(gs[s],sorted(q))
            hs.append(len(hit))
        state=tuple(t-hs[0] for t in hs[1:])
        ck(state in J.STATES,'unknown outcome '+str(state))
        results.append(J.STATES.index(state))
    r['y']=np.array(results,dtype='i')
def pred(records,models):
    return {d:J.decisions(r,models) for d,r in records.items()}
def probability_hash(z):
    return hashlib.sha256(np.round(z,12).astype('<f8').tobytes()).hexdigest()
def loop(fit,exclude,groups0):
    models=[];inner={}
    for group0 in groups0:
        val=sorted(group0)
        train=sorted(set(fit)-set(val))
        ck(set(val)<=set(fit) and not (set(train+val)&exclude) and not set(val)&set(inner),'split')
        m=J.fit([fit[d] for d in train])
        m.update(fit=train,calibration=val)
        models.append(m)
        inner.update(pred({d:fit[d] for d in val},[m]))
    ck(set(inner)==set(fit),'inner folds')
    grid=[];best=None
    for threshold in J.MARGINS:
        scores=[];ops=Counter()
        for d,r in fit.items():
            out,chosen=J.decode(r,inner[d][0],threshold)
            scores.append(metrics(r['gold'],out))
            ops.update(c['act'] for c in chosen)
        z=dict(total(scores),line=threshold,counts=dict(ops))
        if best is None or cmp(best,z)>0:best=z
        grid.append(z)
    return dict(models=models,grid=grid,margin=best['line'],inner_hash={d:probability_hash(p) for d,(v,p) in inner.items()})


def train(source,parts,encoding):
    docs=list(map(json.loads,source.read_bytes().splitlines()))
    ids=[d['doc_id'] for d in docs]
    ck(len(parts)==4 and len(set(ids))==len(docs)==80,'four random groups')
    order=sorted(ids)
    random.Random(45).shuffle(order)
    items={}
    groups=[]
    for j,f in enumerate(parts):
        expected=sorted(i for i,key in enumerate(ids) if key in order[j::4])
        groups.append(expected)
        observed=[]
        for row in map(json.loads,f.read_bytes().splitlines()):
            i=row['index']
            ck(type(i) is int and i in expected and i not in items,'training coverage')
            observed.append(i)
            words=docs[i]['sentences']
            gold=sorted({(s,l,r,TAGS.index(k)) for s,spans in enumerate(docs[i]['ner']) for l,r,k in spans})
            ck(cells(row['gold'])==set(gold),'reference labels')
            evidence=row['evidence']
            table=packet(row['points'],row['score'],row['keep'],evidence['first'],evidence['end'])
            feature=J.features(table,words,vectors(encoding,i,words))
            attach(feature,gold)
            items[i]=feature
        ck(sorted(observed)==expected,'paper index')
    return loop({i:items[i] for i in range(80)},set(),groups)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('train','vectors','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--folds',type=Path,nargs=4,required=True)
    a=p.parse_args()
    fitted=train(a.train,a.folds,a.vectors)
    with a.out.open('x',encoding='utf-8') as f:
        json.dump(dict(margin=fitted['margin'],models=[dict(q=m['q'],b=m['b']) for m in fitted['models']]),f,sort_keys=True,allow_nan=False)
