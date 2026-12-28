"""One label-free feature path for train OOF, validation, and future blind data."""
import hashlib
import json
import math
from collections import defaultdict
import numpy as np

import bridge
from signals import LABELS, NAMES, SUPPORT, GP_FLOOR, extract, read_scores

FIELDS = NAMES + SUPPORT + ('gp_in_pool', 'typed_iou', 'inside', 'boundary', 'minimum')
DIM = {'agree': 24, 'soft': 27}
SCALE = 6.


def digest(value):
    data = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest()


def check_coords(coords, bounds):
    assert coords.dtype == np.int32 and coords.shape == (len(coords), 5)
    keys = list(map(tuple, coords.tolist()))
    assert len(set(keys)) == len(keys)
    for i, j, a, b, label in keys:
        lo, hi = bounds[i, j]
        assert lo <= a <= b <= hi and 0 <= label < len(LABELS)
    return set(keys)


def evidence(docs, root):
    assert all(set(d) == {'doc_id', 'sentences'} for d in docs)
    ids = [d['doc_id'] for d in docs]
    assert len(set(ids)) == len(ids)
    lengths = np.array([sum(map(len, d['sentences'])) for d in docs], np.int64)
    starts = np.cumsum(np.r_[0, lengths[:-1]])
    bounds = {}
    for i, d in enumerate(docs):
        pos = 0
        for j, words in enumerate(d['sentences']):
            bounds[i, j] = (pos, pos + len(words) - 1)
            pos += len(words)
    with np.load(root / 'index.npz', allow_pickle=False) as ix:
        assert list(ix['doc_ids']) == ids and np.array_equal(starts, ix['doc_starts'])
        loc = np.stack([ix[k] for k in ('sent_doc', 'sent_id', 'sent_start', 'sent_end')], 1)
        assert loc.tolist() == [[i, j, a, b] for (i, j), (a, b) in bounds.items()]
    token_digest = digest(docs)
    sets = []
    for name in ('short', 'fixed05'):
        with np.load(root / (name + '.npz'), allow_pickle=False) as f:
            assert list(f['doc_ids']) == ids and tuple(f['labels']) == LABELS
            assert str(f['tokens_sha256']) == token_digest
            if name == 'fixed05':
                assert float(f['penalty']) == .5
            sets.append(check_coords(f['coords'], bounds))
    with np.load(root / 'predictions.npz', allow_pickle=False) as f:
        assert tuple(f['labels']) == LABELS and list(f['tags']) == list('OBILU')
        assert np.array_equal(f['lengths'], lengths)
        z = f['logits']
        assert z.dtype == np.float32 and z.shape == (sum(lengths), 2 * len(LABELS), 5)
        assert np.isfinite(z).all()
    return sets[0], sets[1], starts, z


def roles(z, starts, coords):
    """All six two-lane features, grouped by width. Subtract O before reduction."""
    n = len(coords)
    fields = {k: np.empty((n, 2)) for k in ('inside', 'start', 'end', 'boundary', 'path', 'minimum')}
    widths = coords[:, 3] - coords[:, 2] + 1
    for width in np.unique(widths):
        rows = np.flatnonzero(widths == width)
        i, _, a, _, c = coords[rows].T
        words = (starts[i] + a)[:, None] + np.arange(width)
        lanes = 2 * c[:, None] + np.arange(2)
        block = z[words[:, :, None], lanes[:, None, :]]
        delta = block[:, :, :, 1:] - block[:, :, :, :1]
        path = delta[:, :, :, 1].copy()
        path[:, 0] = delta[:, 0, :, 3 if width == 1 else 0]
        if width > 1:
            path[:, -1] = delta[:, -1, :, 2]
        fields['inside'][rows] = delta.max(axis=-1).mean(axis=1, dtype=np.float64)
        fields['start'][rows] = path[:, 0]
        fields['end'][rows] = path[:, -1]
        fields['boundary'][rows] = (fields['start'][rows] + fields['end'][rows]) / 2
        fields['path'][rows] = path.mean(axis=1, dtype=np.float64)
        fields['minimum'][rows] = path.min(axis=1)
    return fields


def combine(r):
    lane = r['path'].argmax(axis=1)
    indices = (np.arange(len(lane)), lane)
    return r['path'][indices], np.tanh(np.column_stack(
        [r[k][indices] for k in ('inside', 'boundary', 'minimum')]) / SCALE)


def extra_rows(docs, gp_path, span_path, extras):
    """Compute the old cross signals for additional positions using only old tables."""
    if not extras:
        return np.empty((0, 22), np.float32)
    gp = read_scores(gp_path, docs, True)
    span = read_scores(span_path, docs, False)
    features = []
    prev = None
    for i, j, a, b, c in extras:
        if i != prev:
            words = [w.casefold() for s in docs[i]['sentences'] for w in s]
            repeat = defaultdict(list)
            mapped = defaultdict(dict)
            for si, group in gp[i].items():
                for u, v, z in group:
                    p = 1 / (1 + np.exp(-np.clip(z.astype(np.float64) / 3, -60, 60)))
                    mapped[si][u, v] = p
                    repeat[tuple(words[u:v+1])].append((u, p))
            prev = i
        group = mapped[j]
        p = group.get((a, b))
        prob = p[c] if p is not None else 1 / (1 + math.exp(2))
        score = (prob - .55) * 5
        other = max(t for k, t in enumerate(p) if k != c) if p is not None else 0.
        comp = max((q[c] for (u, v), q in group.items()
                    if (u, v) != (a, b) and u <= b and a <= v), default=0.)
        same = [q[c] for pos, q in repeat[tuple(words[a:b+1])] if pos != a]
        features.append([1., score, score**2, math.log(b-a+1), other, comp, float(comp > prob),
                         max(same, default=0.), sum(same)/max(1, len(same)), math.log1p(len(same)),
                         *(float(c == k) for k in range(len(LABELS))),
                         max((float(q[c]) for u, v, q in span[i][j] if (u, v) == (a, b)), default=0.),
                         max((float(q[c]) for u, v, q in span[i][j] if u <= b and a <= v), default=0.)])
    return np.asarray(features, np.float32)


def build(docs, gp, span, root):
    raw, fixed, starts, logits = evidence(docs, root)
    base, coords, _ = extract(docs, gp, span)
    keys = list(map(tuple, coords.tolist()))
    extra = sorted((raw & fixed) - set(keys))
    keys.extend(extra)
    n = len(base)
    coords = np.asarray(keys, np.int32).reshape(-1, 5)
    path, soft = combine(roles(logits, starts, coords))
    group = defaultdict(list)
    for i, j, a, b, c in raw:
        group[i, j, c].append((a, b))
    iou = [max(((min(v, b)-max(u, a)+1)/(max(v, b)-min(u, a)+1)
                for u, v in group[i, j, c] if u <= b and a <= v), default=0.)
           for i, j, a, b, c in keys]
    old = np.vstack([base, extra_rows(docs, gp, span, extra)])
    assert len(old) == len(set(keys))
    x = np.column_stack([old, np.arange(len(keys)) < n, iou, soft]).astype(np.float32)
    # Stable sorting keeps the exact GP prefix for each sentence.
    order = sorted(range(len(keys)), key=lambda k: (
        keys[k][0], keys[k][1], k >= n, k if k < n else -path[k], *keys[k][2:]))
    x, coords = x[order], coords[order]
    assert np.isfinite(x).all() and x.shape == (len(keys), len(FIELDS))
    assert np.array_equal(x[x[:, 22] == 1, :22], base)
    return x, coords, dict(gp_rows=n, pool=len(keys), raw=len(raw), fixed=len(fixed),
                           intersection=len(raw & fixed), additions=len(extra))

