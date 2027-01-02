"""Create one local pair for each admissible alternative. Gold is unavailable here."""
from collections import defaultdict
from math import log1p
import numpy as np
def check(b,msg):
    if not b:raise ValueError(msg)
def intersects(a,b):
    return a[0]==b[0] and a[1]<=b[2] and b[1]<=a[2]
def segment(pair):
    a,b=pair
    if a[3]==b[3]:return 'same_label'
    if a[:3]==b[:3]:return 'same_span'
    if (a[1]-b[1])*(a[2]-b[2])<=0:return 'contain'
    return 'cross'
def fields(t,words):
    seq=[v.casefold() for sent in words for v in sent]
    spans=list(map(tuple,t['union'].tolist()))
    g=set(map(tuple,t['final'].tolist()))
    prev=defaultdict(list); occ=defaultdict(list); code={}
    init=set(map(tuple,t['loc'][t['keep']].tolist()))
    check(init<=g and g<=set(spans),'packet')
    for a in sorted(g):prev[a[0]].append(a)
    for p in spans:
        s,l,r,k=p
        key=tuple(seq[l:r+1]);check(key and len(key)==r-l+1,'range')
        code[p]=key;occ[key].append(p)
    similar={p:[z for z in occ[code[p]] if z[0]!=p[0]] for p in spans}
    free={a for a in init if not any(other!=a and intersects(other,a) for other in prev[a[0]])}
    pairs=[]
    for b in spans:
        if b in g:continue
        ov=[a for a in prev[b[0]] if intersects(a,b)]
        if len(ov)!=1 or ov[0] not in free:continue
        a=ov[0]
        if not (similar[a] or similar[b]):continue
        pairs.append((a,b))
    check(len(set(pairs))==len(pairs),'pairs')
    return dict(g=g,pairs=pairs,neighbors=similar,letters=code)
def apply(g,a,b,action):
    check(a in g and b not in g and a[0]==b[0] and action in [0,1,2,3],'bad edit')
    # hold, replace, coexist, drop
    return (g-{a} if action in (1,3) else g.copy())|({b} if action in (1,2) else set())
