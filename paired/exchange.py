"""Document- and type-preserving trades between isolated candidates."""
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def check(flag,reason):
    if not flag: raise ValueError(reason)

def pairs(record):
    pool=defaultdict(list)
    for j,(q,op) in enumerate(record['rows']):pool[q[-1],op].append(j)
    keys=np.empty(0,int)
    for k in range(10):
        add,drop=(np.asarray(pool[k,d],int) for d in (1,-1))
        if not (len(add) and len(drop)): continue
        s=np.array([q[0] for q,d in record['rows']])
        a,b=np.where(s[add,None]!=s[None,drop])
        if len(a): yield k,add[a],drop[b]

def features(record):
    return np.column_stack((record['x'][:,1],record['x'][:,12:]))

def train(papers):
    pack=defaultdict(list)
    for r in papers:
        z=features(r)
        for k,i,j in pairs(r):
            degree=np.bincount(np.r_[i,j],minlength=len(z))
            diff=r['y'][i]!=r['y'][j]
            if not diff.any():continue
            i,j=i[diff],j[diff]
            w=.5*(1/degree[i]+1/degree[j])
            pack[k].append(np.column_stack((z[i]-z[j],r['offset'][i]-r['offset'][j],r['y'][i],w)))
    rows={k:np.vstack(v) for k,v in sorted(pack.items())}
    penalty=np.full((11,17),64.)
    penalty[0,:]=16.
    check(rows and set(np.concatenate([r[:,18] for r in rows.values()]))=={0.,1.},'targets')
    def loss(b):
        h=b.reshape(11,17)
        gr=penalty*h
        value=float(.5*np.sum(h*gr))
        for k,tab in rows.items():
            x=tab[:,:17];o,y,w=tab[:,17:].T
            pred=o+x@(h[0]+h[k+1])
            value+=float(w@(np.logaddexp(0,pred)-y*pred))
            common=x.T@(w*(expit(pred)-y))
            gr[0]+=common;gr[k+1]+=common
        return value,gr.ravel()
    fit=minimize(loss,np.zeros(187),method='L-BFGS-B',jac=True,options=dict(ftol=1.e-13,gtol=1.e-7,maxiter=500))
    check(fit.success and np.isfinite(fit.x).all(),'fit')
    return dict(coef=fit.x.reshape(11,17).tolist(),pairs=sum(map(len,rows.values())),
                mass=float(sum(sum(v[:,19]) for v in rows.values())),iterations=fit.nit)

def predict(record,models):
    h=np.array([m['coef'] for m in models])
    check(len(models)>0 and h.shape[1:]==(11,17) and np.isfinite(h).all(),'models')
    z=features(record)
    actions=[];n=0
    for k,i,j in pairs(record):
        n+=len(i)
        betas=h[:,0,:]+h[:,k+1,:]
        d=(record['offset'][i]-record['offset'][j])[:,None]+(z[i]-z[j])@betas.T
        worst=np.min(d,axis=1)
        for t in np.flatnonzero(worst>0.):
            a,b=record['rows'][i[t]][0],record['rows'][j[t]][0]
            actions.append((-float(worst[t]),a,b,int(i[t]),int(j[t]),d[t].tolist()))
    seen=set();answer=record['g'].copy();log=[]
    for _,a,b,i,j,v in sorted(actions):
        if a[0] in seen or b[0] in seen:continue
        check(a not in answer and b in answer and a[-1]==b[-1] and a[0]!=b[0],'trade')
        seen.update((a[0],b[0]));answer.remove(b);answer.add(a)
        log.append(dict(add=a,drop=b,i=i,j=j,margin=v))
    check(len(answer)==len(record['g']) and len(answer^record['g'])==2*len(log),'count')
    return dict(final=sorted(answer),edits=log,possible=n,positive=len(actions))
