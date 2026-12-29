"""Append no targets. The leading context is the only change to the encoder input."""
from dataclasses import dataclass
from types import SimpleNamespace
import hashlib
import numpy as np
from qwen_ner.packing import (Words, Row, LIMIT, audit,
                              pack as original, batches as group_original)

PREFIX = 96

def beginning(d, tok, budget=PREFIX):
    """Each entry is one whole original word with the preceding separator, if any."""
    groups = []
    n = 0
    for sent in d["sentences"]:
        for j, w in enumerate(sent):
            ids = (tok.line if not j and groups else ()) + tok.word(w,j==0)
            if n+len(ids)>budget:
                return groups
            groups.append(ids)
            n += len(ids)
    return groups

@dataclass
class ContextRow(Row):
    base_length: int
    prefix_words: int

def extend(rows,docs,tok,budget=PREFIX):
    heads = [beginning(d,tok,budget) for d in docs]
    digest = hashlib.sha256()
    out = []
    for r in rows:
        head = heads[r.doc][:r.offset]
        ids = tuple(v for group in head for v in group) + (tok.sep if head else ())
        shift = len(ids)
        b = len(r.pieces)
        ncore = (b-len(tok.sep))//2
        row = ContextRow(r.doc,r.offset,ids+r.pieces,r.first+shift,r.last+shift,
                         r.sentence,r.complete,b,len(head))
        assert shift <= budget + len(tok.sep) and row.prefix_words<=row.offset
        assert row.first[0]==shift+ncore+len(tok.sep) and row.last[-1]+1==len(row.pieces)
        assert row.pieces[shift:]==r.pieces and len(row.first)==len(r.first)
        for x in ([r.doc,r.offset,ncore,len(r.first)],row.pieces,row.first,row.last,row.sentence):
            digest.update(np.asarray(x,dtype="<i8").tobytes())
        out.append(row)
    return out,digest.hexdigest()

def pack(docs,tok,limit=LIMIT,budget=PREFIX):
    base,stats = original(docs,tok,limit)
    out,h = extend(base,docs,tok,budget)
    if not budget:
        assert h == stats["pack_sha256"]
    stats.update(base_sha256=stats["pack_sha256"],pack_sha256=h,base_model_pieces=stats.get("model_pieces",0),
                 model_pieces=sum(len(r.pieces) for r in out),
                 prefix_groups=sum(r.prefix_words>0 for r in out),prefix_budget=budget,
                 max_pieces=max((len(r.pieces) for r in out),default=0))
    return out,stats

def batches(rows,shuffle=False,budget=4096):
    # Keep the exact old buckets, member order and random.shuffle calls.
    proxy = [SimpleNamespace(pieces=range(r.base_length),index=i) for i,r in enumerate(rows)]
    for_group = group_original(proxy,shuffle,budget)
    return [[rows[r.index] for r in g] for g in for_group]
