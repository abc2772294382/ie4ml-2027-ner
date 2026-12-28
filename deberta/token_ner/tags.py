"""Independent typed BILOU channels. One document-level word row per original token."""
import numpy as np

from span_ner.packing import LABELS

O, B, I, L, U = range(5)
LANES = 2
C = len(LABELS)*LANES


def encode(doc, lanes=LANES):
    chunks = []
    offset = 0
    if len(doc["sentences"]) != len(doc["ner"]):
        raise ValueError("sentence count")
    for words, entities in zip(doc["sentences"],doc["ner"]):
        out = np.full((len(words),len(LABELS)*lanes), O, dtype=np.int64)
        end = [-1]*(len(LABELS)*lanes)
        for a,b,label in sorted(set(map(tuple,entities)),key=lambda x:(x[0],-x[1],x[2])):
            x, y = a-offset, b-offset
            if not 0<=x<=y<len(words):
                raise ValueError("not an inclusive in-sentence entity")
            start = LABELS.index(label)*lanes
            k = next((j for j in range(start,start+lanes) if end[j]<x),None)
            if k is None:
                raise ValueError("more same-type overlaps than lanes")
            end[k] = y
            if x==y:
                out[x,k] = U
            else:
                out[x,k], out[y,k] = B,L
                out[x+1:y,k] = I
        chunks.append(out)
        offset += len(words)
    return np.concatenate(chunks,axis=0)


def untag(tags, offset=0, lanes=LANES):
    """Emit all legal segments, rejecting dangling or malformed chains."""
    opened = {}
    for i,k in zip(*np.nonzero(tags)):
        i,k = int(i),int(k)
        t = tags[i,k]
        label = LABELS[k//lanes]
        if t in (B,U) and k in opened:
            raise ValueError("second start")
        if t == U:
            yield (offset+i,offset+i,label), k
        elif t == B:
            opened[k] = (i,i)
        elif t in (I,L):
            if k not in opened or opened[k][1]+1 != i:
                raise ValueError("unconnected continuation")
            start,_ = opened[k]
            if t == L:
                del opened[k]
                yield (offset+start,offset+i,label), k
            else:
                opened[k] = start,i
        else:
            raise ValueError("unknown tag")
    if opened:
        raise ValueError("unterminated span")


def viterbi(x, lengths, threshold=0.):
    """Exact DP for a legal path in each channel. Columns are closed/open after this word."""
    m,t,c,n = x.shape
    assert n==5 and len(lengths)==m and np.isfinite(x).all()
    closed = np.zeros((m,c),np.float32)
    opened = np.full_like(closed,-1.e25)
    back = np.zeros((m,t,c,2),dtype=np.uint8)
    lengths = np.asarray(lengths)
    for i in range(t):
        o,b,h,l,u = (x[:,i,:,j] for j in range(5))
        # O, U and L can close. B and I leave an open segment.
        skip = closed+o
        one = closed+u-threshold
        finish = opened+l-threshold
        start = closed+b-threshold
        extend = opened+h-threshold
        close_new = np.maximum(skip,one)
        back[:,i,:,0] = np.where(finish>close_new,L,np.where(one>skip,U,O))
        back[:,i,:,1] = np.where(extend>start,I,B)
        closed = np.maximum(close_new,finish)
        opened = np.maximum(start,extend)
    # At the end of each sentence force a closed state. Padded suffixes are ignored.
    active = np.zeros((m,c),dtype=bool)
    out = np.zeros((m,t,c),dtype=np.uint8)
    for i in range(t-1,-1,-1):
        tags = np.where(active,back[:,i,:,1],back[:,i,:,0])
        tags = np.where((lengths>i)[:,None],tags,O)
        out[:,i] = tags
        active = (tags==I)|(tags==L)
    assert not active.any()
    return out


def segments(docs, scores, threshold=0., with_margin=False):
    """Decode at sentence boundaries after reconstructing each full document."""
    if len(docs)!=len(scores):
        raise ValueError("incomplete score documents")
    memo, chunks = [], []
    answer = [[{} for _ in d["sentences"]] for d in docs]
    for di,(doc,z) in enumerate(zip(docs,scores)):
        off = 0
        for si,s in enumerate(doc["sentences"]):
            n = len(s)
            if n:
                memo.append((di,si,off,n))
            off += n
        assert z.shape == (off,C,5)
    memo.sort(key=lambda x:x[3])
    for idx in range(0,len(memo),128):
        chunk = memo[idx:idx+128]
        x = np.zeros((len(chunk),chunk[-1][3],C,5),dtype=np.float32)
        for j,(di,si,off,n) in enumerate(chunk):
            x[j,:n] = scores[di][off:off+n]
        paths = viterbi(x,[r[3] for r in chunk],threshold)
        for j,(di,si,off,n) in enumerate(chunk):
            for ent,k in untag(paths[j,:n],off):
                margin = 0.
                if with_margin:
                    a,b,_ = ent
                    r = np.arange(a-off,b-off+1)
                    logits = x[j,r,k].copy()
                    logits[:,1:] -= threshold
                    pos = np.arange(len(r)), paths[j,r,k]
                    chosen = logits[pos].copy()
                    logits[pos] = -np.inf
                    margin = float(np.min(chosen-logits.max(axis=1)))
                target = answer[di][si]
                target[ent] = max(margin,target.get(ent,-np.inf))
    return answer


def owned(row):
    """The packing module assigns a contiguous prefix of uniquely owned word starts."""
    mask = np.diag(row.valid)
    n = int(mask.sum())
    assert n > 0 and mask[:n].all() and not mask[n:].any()
    return n


def restore(rows, docs, predictions):
    out = [np.full((sum(map(len,d["sentences"])),C,5),np.nan,dtype=np.float32) for d in docs]
    seen = 0
    for row,z in predictions:
        n = owned(row)
        dest = out[row.doc][row.offset:row.offset+n]
        assert np.isnan(dest).all() and len(z)>=n and len(dest)==n
        dest[:] = z[:n]
        seen += 1
    if seen!=len(rows) or not all(np.isfinite(doc).all() for doc in out):
        raise ValueError("missing or nonfinite predictions")
    return out


def collate(rows, pad, targets=None):
    l = (max(len(x.pieces) for x in rows)+63)//64*64
    w = (max(owned(x) for x in rows)+63)//64*64
    b = len(rows)
    ids = np.full((b,l),pad,dtype=np.int64)
    mask = np.zeros_like(ids)
    first = np.zeros((b,w),dtype=np.int64)
    last = np.zeros_like(first)
    y = np.full((b,w,C),-100,dtype=np.int64)
    for i,row in enumerate(rows):
        n = owned(row)
        ids[i,:len(row.pieces)] = row.pieces
        mask[i,:len(row.pieces)] = 1
        first[i,:n] = row.first[:n]+l*i
        last[i,:n] = row.last[:n]+l*i
        if targets is not None:
            y[i,:n] = targets[row.doc][row.offset:row.offset+n]
    return ids, mask, first.flatten(), last.flatten(), y
