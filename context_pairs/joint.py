"""JD. Joint distributions of local hit counts, no label-driven candidate generation."""
from collections import Counter,defaultdict
import math
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from groups import check,fields,intersects,segment,apply
STATES=((0,0,0),(1,0,1),(0,1,1),(1,1,1),(1,1,2))
ACTION=('keep','replace','both','drop')
MARGINS=(999.,.15,.1,.05,.025,0.)
def unit(row):
    return row/max(1.e-10,np.linalg.norm(row))
def features(t,words,embedding,semantic=True):
    rec=fields(t,words);G=rec['g'];pairs=rec['pairs']
    meta={tuple(q):(float(x),int(state)) for q,x,state in zip(t['loc'].tolist(),t['base'],t['state'])}
    known={k:set(map(tuple,t[k].tolist())) for k in ('first','end','shared')}
    lev=Counter(a for a,b in pairs)
    n=len(pairs)
    mass=np.array([1/lev[a] for a,b in pairs],dtype=float)
    neighbors=rec['neighbors']
    vectors={};cache={}
    if semantic:
        boundaries=np.cumsum([0]+[len(y) for y in words])
        check(embedding.shape==(boundaries[-1],64) and np.isfinite(embedding).all(),'embedding')
        z=embedding.astype('d')
        cum=np.concatenate((np.zeros((1,64)),np.cumsum(z,axis=0)),0)
    def vec(p):
        cut=p[:3]
        if cut not in vectors:
            s,l,r=cut
            check(boundaries[s]<=l<=r<boundaries[s+1],'word alignment')
            inside=cum[r+1]-cum[l]
            side=cum[min(boundaries[s+1],r+5)]-cum[max(boundaries[s],l-4)]-inside
            vectors[cut]=np.stack((unit(inside),unit(side)))
        return vectors[cut]
    def u(p):return min(6.,max(-6.,meta.get(p,(-2.,0))[0]))
    def feat(p):
        if p in cache:return cache[p]
        s,l,r,k=p
        raw=[i==k for i in range(10)]+[p in meta,u(p)/3,math.log1p(r-l+1)/2]+[p in known[h] for h in ('first','end','shared')]
        raw.extend(meta.get(p,(0,0))[1]==i for i in range(5))
        others=neighbors[p]
        sem=[]
        for eq in (True,False):
            matches=[q for q in others if (q[3]==k)==eq]
            sel=[q for q in matches if q in G]
            scores=[u(q) for q in matches]
            raw.extend([math.log1p(len(matches))/3,math.log1p(len(sel))/3,
                        len(sel)/max(len(matches),1),max(scores,default=0.)/3,
                        sum(scores)/max(len(scores),1)/3])
            if semantic:
                # Same sentence has been excluded. Separate selected and unselected mentions.
                for subset in (sel,[q for q in matches if q not in G]):
                    if not subset:sem.extend([0.]*4);continue
                    sim=(np.stack([vec(q) for q in subset])*vec(p)).sum(axis=2)
                    sem.extend(sim.mean(axis=0).tolist()+sim.max(axis=0).tolist())
        cache[p]=(raw,sem)
        return raw,sem
    X=[];S=[];prior=[]
    for a,b in pairs:
        f1,y1=feat(a);f2,y2=feat(b)
        typ=segment((a,b))
        iou=(min(a[2],b[2])-max(a[1],b[1])+1)/(max(a[2],b[2])-min(a[1],b[1])+1)
        structural=[typ==c for c in ('same_label','same_span','contain','cross')]
        structural+=[a[1]==b[1],a[2]==b[2],b[1]>=a[1] and b[2]<=a[2],iou,math.log1p(lev[a])/2]
        X.append([1.]+structural+f1+f2)
        if semantic:
            sim=(vec(a)*vec(b)).sum(axis=1)
            S.append(y1+y2+sim.tolist())
        ua,ub=u(a),u(b)
        prior.append([0.,ua-4.,ub-4.,ua,ua+ub] if a[3]==b[3] else [0.,ua,ub,-1.e5,ua+ub])
    x=np.array(X,float).reshape(n,72)
    if semantic:x=np.hstack((x,np.array(S,float).reshape(n,34)))
    prior=np.array(prior,float).reshape(n,5)
    check(np.isfinite(x).all() and np.isfinite(prior).all(),'features')
    return dict(g=G,pairs=pairs,x=x,prior=prior,w=mass)
def fit(records):
    x=np.concatenate([r['x'] for r in records]);y=np.concatenate([r['y'] for r in records])
    o=np.concatenate([r['prior'] for r in records]);w=np.concatenate([r['w'] for r in records])
    check(len(x)>0 and len(np.unique(y))>1 and (o[np.arange(len(y)),y]>-1.e4).all(),'training states')
    reg=np.full((x.shape[1],1),16.);reg[0]=4.;reg[72:]=32.
    def func(coef):
        c=coef.reshape(-1,5)
        val=x@c+o
        zn=logsumexp(val,axis=1)
        f=w@(zn-val[np.arange(len(y)),y])+.5*np.sum(reg*c*c)
        d=np.exp(val-zn[:,None]);d[np.arange(len(y)),y]-=1.
        return f,(x.T@(d*w[:,None])+reg*c).ravel()
    start=np.zeros(x.shape[1]*5)
    init=func(start)[0]
    res=minimize(func,start,jac=True,method='L-BFGS-B',options=dict(maxiter=500,ftol=1.e-11,gtol=1.e-7,maxcor=20))
    check(res.success and np.isfinite(res.x).all() and res.fun<init and np.linalg.norm(res.x)>0,'fit')
    return dict(b=res.x.reshape(-1,5).tolist(),q=sum(r['h'] for r in records)/sum(len(r['g'])+len(r['gold']) for r in records),
                counts=np.bincount(y,minlength=5).tolist(),rows=len(y),initial=float(init),loss=float(res.fun),steps=int(res.nit))
def predict(r,m):
    a=r['x']@np.array(m['b'])+r['prior']
    p=np.exp(a-logsumexp(a,axis=1,keepdims=True))
    check(np.isfinite(p).all() and np.allclose(p.sum(axis=1),1.),'probabilities')
    q=m['q']
    # Replacement has a gain of one in state 011 and a loss of one in state 101.
    u=np.stack((p[:,2]-p[:,1],p[:,2]+p[:,4]-q,q-p[:,1]-p[:,3]-p[:,4]),axis=1)
    return p,u
def decisions(r,models):
    v=[predict(r,m) for m in models]
    worst=np.min([u for p,u in v],axis=0)
    rivals=defaultdict(list)
    for i,(a,b) in enumerate(r['pairs']):
        for j in range(3):rivals[a[0]].append((-float(worst[i,j]),a,b,j+1,i))
    return [min(rivals[s]) for s in sorted(rivals)],np.stack([p for p,u in v])
def decode(record,ranked,min_value):
    g=record['g'].copy()
    changes=[]
    for neg,a,b,action,i in ranked:
        if -neg<=min_value:continue
        check(a in g and b not in g and a[0]==b[0],'apply')
        if action in (1,3):g.remove(a)
        if action in (1,2):g.add(b)
        changes.append(dict(left=a,right=b,act=ACTION[action],index=i,utility=-neg))
    check(len({c['left'][0] for c in changes})==len(changes),'same sentence')
    return sorted(g),changes
