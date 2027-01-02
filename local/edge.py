"""Calibrate counterfactual utility near an existing per-document cutoff."""
from collections import defaultdict,Counter
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
KEYS=('gp_high','span','span_floor','q4','q8','mean','first','end')
def require(b,msg):
    if not b:raise ValueError(msg)
def build(points,scores,chosen,arms):
    points=list(map(tuple,points));chosen=np.asarray(chosen,bool);scores=np.asarray(scores,float)
    require(len(points)==len(scores)==len(chosen) and np.isfinite(scores).all(),'axis')
    g=set(arms['final']);pre={q for q,i in zip(points,chosen) if i}
    require(pre<=g and pre==arms['init'] and set(points)==arms['pool'],'baseline mismatch')
    pos=defaultdict(list);evidence=defaultdict(set)
    for s,l,r,k in sorted(g):pos[s].append((s,l,r,k))
    for key in (*KEYS,'shared'):
        for s,l,r,k in arms[key]:evidence[key,s,k].update(range(l,r+1))
    def support(key,q):
        s,l,r,k=q
        return not evidence[key,s,k].isdisjoint(range(l,r+1))
    rows=[];X=[];offset=[]
    if chosen.any() and (~chosen).any():
        a,b=np.min(scores[chosen]),np.max(scores[~chosen])
        require(a>=b,'bad order')
        cut=(a+b)/2
        for q,x,old in zip(points,scores,chosen):
            s,l,r,k=q;z=x-cut
            if abs(z)>1.5 or (q in g and not old):continue
            if any(t!=q and t[1]<=r and l<=t[2] for t in pos[s]):continue
            if old and support('shared',q):continue
            z=x-logit(.4)  # same score scale across document quotas
            f=[1.,z]+[i==k for i in range(10)]
            for key in KEYS:f.extend([q in arms[key],support(key,q)])
            X.append(f);offset.append(z+logit(.4));rows.append((q,-1 if old else 1))
    n=Counter(q[0] for q,t in rows)
    return dict(g=g,rows=rows,sentences=pos,x=np.array(X,float).reshape(-1,12+2*len(KEYS)),offset=np.array(offset),
                weights=np.array([1./n[q[0]] for q,t in rows]))
def fit(rec):
    x=np.vstack([v['x'] for v in rec]);y=np.concatenate([v['y'] for v in rec])
    offset=np.concatenate([v['offset'] for v in rec]);w=np.concatenate([v['weights'] for v in rec])
    require(set(y)=={0,1} and np.isfinite(x).all(),'target')
    shrink=np.full(x.shape[1],16.);shrink[0]=4.
    def loss(b):
        a=x@b+offset
        return float(w@(np.logaddexp(0,a)-y*a)+.5*(shrink*b)@b),x.T@(w*(expit(a)-y))+shrink*b
    opt=minimize(loss,np.zeros_like(shrink),method='L-BFGS-B',jac=True,options=dict(ftol=1.e-13,gtol=1.e-7,maxiter=500))
    require(opt.success and np.isfinite(opt.x).all(),'fit failed')
    a=sum(v['hit'] for v in rec);b=sum(len(v['g'])+v['gold'] for v in rec)
    return dict(coef=opt.x.tolist(),break_even=a/b,fit_rows=len(y),effective_weight=float(sum(w)),iterations=opt.nit)
def predict(rec,models):
    p=np.stack([expit(rec['offset']+rec['x']@np.array(m['coef'])) for m in models])
    delta=p-np.array([m['break_even'] for m in models])[:,None]
    worst=(delta*np.array([d for q,d in rec['rows']])).min(axis=0)
    used=set();ix=[];ans=rec['g'].copy()
    for i in sorted(range(len(worst)),key=lambda i:(-worst[i],rec['rows'][i])):
        if worst[i]<=0:break
        q,d=rec['rows'][i]
        if q[0] in used:continue
        if d==1:ans.add(q)
        else:ans.remove(q)
        ix.append(i);used.add(q[0])
    require(len(ans^rec['g'])==len(ix),'edit count')
    return dict(terms=p.tolist(),safety=worst.tolist(),choice=ix,final=sorted(ans))
