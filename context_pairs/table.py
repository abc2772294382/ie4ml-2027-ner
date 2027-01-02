"""Reconstruct a candidate table for one paper from the original score and two pointer sets."""
from pathlib import Path
import json,hashlib
from collections import defaultdict
import numpy as np
from groups import check


def matrix(rows):
    return np.asarray(list(rows),dtype=np.int64).reshape(-1,4)


def packet(points, score, keep, first, last):
    pool=list(map(tuple,points))
    check(len(pool)==len(set(pool))==len(score)==len(keep),'pool axis')
    check(np.isfinite(score).all(),'finite inputs')
    initial={p for p,k in zip(pool,keep) if k}
    first=set(map(tuple,first))
    last=set(map(tuple,last))
    common=first & last
    support=defaultdict(set)
    for name,items in enumerate([first,last,common,initial]):
        for s,l,r,k in items:
            support[name,s,k].update(range(l,r+1))
    def has(name,p):
        s,l,r,k=p
        return not support[name,s,k].isdisjoint(range(l,r+1))
    code=[4 if has(2,p) else int(has(0,p))+2*int(has(1,p)) for p in pool]
    supplement={p for p in common if not has(3,p)}
    all_rows=sorted(set(pool)|first|last)
    return dict(loc=matrix(pool),base=np.asarray(score,float),keep=np.asarray(keep,bool),
                first=matrix(sorted(first)),end=matrix(sorted(last)),shared=matrix(sorted(common)),
                state=np.asarray(code,dtype=np.int8),union=matrix(all_rows),final=matrix(sorted(initial|supplement)))


def vectors(folder,d,words):
    p=folder/f'{d:02d}.npy'
    record=json.loads((folder/'result.json').read_bytes())['outputs'][f'{d:02d}']
    check(hashlib.sha256(p.read_bytes()).hexdigest()==record['h'],'projection changed')
    a=np.load(p,allow_pickle=False)
    check(a.shape==(sum(map(len,words)),64) and a.dtype==np.float16 and np.isfinite(a).all(),'projection axis')
    return a
