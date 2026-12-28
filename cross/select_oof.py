"""Recreate the preregistered training-only model choice. Keep split results private."""
from systems import use
use('deberta')
import argparse
from collections import Counter, defaultdict
from evaluation.matching import pair
from signals import *

def nms(rows):
    kept=[]
    for a,b,k,z in sorted(rows,key=lambda r:(-r[3],*r[:3])):
        if any(k==t and 2*(min(b,v)-max(a,u)+1)>=max(b,v)-min(a,u)+1 for u,v,t in kept):
            continue
        kept.append((a,b,k))
    return sorted(kept)

def score(docs,path):
    raw=defaultdict(list)
    pred={name:defaultdict(list) for name in ('gp','nms','single','cross')}
    with np.load(path,allow_pickle=False) as f:
        assert tuple(f['labels'])==LABELS and list(f['doc_ids'])==[d['doc_id'] for d in docs]
        c,z,p=f['coords'],f['logits'],f['probabilities']
    assert p.shape==(len(c),2) and len(z)==len(c) and np.isfinite(p).all()
    assert np.all(z>=GP_FLOOR) and len(set(map(tuple,c)))==len(c)
    starts=[np.cumsum([0]+list(map(len,d['sentences']))) for d in docs]
    for (i,j,a,b,k),value,probs in zip(c.tolist(),z,p):
        assert 0<=i<len(docs) and 0<=j<len(starts[i])-1 and 0<=k<len(LABELS)
        assert starts[i][j]<=a<=b<starts[i][j+1]
        e=(a,b,LABELS[k])
        if value>0:
            raw[i,j].append((*e,float(value)))
            pred['gp'][i,j].append(e)
        for prob,tag in zip(probs,('single','cross')):
            if prob>=THRESHOLD:
                pred[tag][i,j].append(e)
    totals={tag:Counter() for tag in pred}
    for i,d in enumerate(docs):
        for j,truth in enumerate(d['ner']):
            g=sorted(set(map(tuple,truth)))
            pred['nms'][i,j]=nms(raw[i,j])
            for tag,m in pred.items():
                guess=sorted(m[i,j])
                exact,partial,_=pair(g,guess)
                totals[tag].update(gold=len(g),pred=len(guess),exact=len(exact),partial=len(partial))
    return totals

def f1(c,m):
    return 2*c[m]/max(1,c['gold']+c['pred'])

def choose(folds):
    total={tag:sum((r[tag] for r in folds),Counter()) for tag in folds[0]}
    def wins(a,b):
        return (f1(total[a],'partial')-f1(total[b],'partial')>=.002
                and f1(total[a],'exact')-f1(total[b],'exact')>=-.005
                and sum(f1(r[a],'partial')>f1(r[b],'partial') for r in folds)>=3)
    base='single' if wins('single','nms') else 'nms'
    return ('cross' if wins('cross',base) else base),total

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('train','rank','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    assert sha(a.train)=='4994234825c15576faccb376342aefb31b258d9dbb5805c64429a8517768d96a'
    params=a.rank/'parameters.json'
    model=load_json(params)
    raw=lines(a.train)
    assert len(model['folds'])==4 and len(raw)==80
    folds=[]
    for i,meta in enumerate(model['folds']):
        ids=meta['holdout']
        docs=[d for d in raw if d['doc_id'] in ids]
        assert [d['doc_id'] for d in docs]==ids and len(docs)==20
        assert [d['doc_id'] for d in raw if d['doc_id'] not in ids]==meta['training']
        folds.append(score(docs,a.rank/f'fold{i}.npz'))
    assert len({k for x in model['folds'] for k in x['holdout']})==80
    selected,total=choose(folds)
    decision=dict(selected=selected,threshold=THRESHOLD,floor=GP_FLOOR,parameters=sha(params),folds=folds,total=total)
    with a.out.open('xb') as dst:dst.write((json.dumps(decision,indent=2)+'\n').encode())
    for tag,counts in total.items():
        print(tag,'partial',f1(counts,'partial'),'exact',f1(counts,'exact'))
    if selected!='cross':
        raise SystemExit('Training-only selection differed. Stop reproduction and inspect the upstream runs.')
    print('Selected',selected)

if __name__=='__main__':main()
