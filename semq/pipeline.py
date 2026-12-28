"""Fixed grouped OOF training and shared blind scorer. No validation labels are accepted."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import scipy

from bridge import CROSS, MATCHING, ready
from logistic import expit, fit_cpu
from semantic import build, digest, DIM, FIELDS, SCALE
from signals import LABELS, GP_FLOOR, PENALTY, THRESHOLD, lines, load_json, dump_predictions, sha

HERE = Path(__file__).resolve().parent
QFILES = ('index.npz', 'short.npz', 'fixed05.npz', 'predictions.npz')
TAGS = tuple(DIM)


def write_json(path, value):
    with path.open('xb') as f:
        f.write((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def code():
    return {p: sha((CROSS if p in ('signals.py','logistic.py') else HERE) / p) for p in ('pipeline.py', 'semantic.py', 'signals.py', 'logistic.py')}


def groups_for(raw):
    ids = sorted(d['doc_id'] for d in raw)
    assert len(ids) == len(set(ids)) == len({digest(d['sentences']) for d in raw}) == 80
    random.Random(45).shuffle(ids)
    return [[d['doc_id'] for d in raw if d['doc_id'] in ids[i::4]] for i in range(4)]


def targets(group, coords):
    # The matching module is needed for training only.
    from evaluation.matching import pair
    last, decreases, y = None, 0, []
    for di, j, a, b, c in coords.tolist():
        if last != (di, j):
            assert last is None or last < (di, j)
            gold = sorted(set(map(tuple, group[di]['ner'][j])))
            last, guess, prev = (di, j), [], 0
        guess.append((a, b, LABELS[c]))
        curr = len(pair(gold, sorted(guess))[1])
        y.append(float(curr > prev))
        decreases += int(curr < prev)
        prev = curr
    return np.asarray(y, np.float64), decreases


def aligned(train, group, i, gp, span, qroot):
    tr, held = ([d['doc_id'] for d in ds] for ds in (train, group))
    assert len(tr) == 60 and len(held) == 20 and not set(tr).intersection(held)
    for home, epoch in ((gp.parent, 6), (span.parent, 3), (qroot, 3)):
        cfg = load_json(home / 'config.json')
        assert cfg['training_ids'] == tr and cfg['scoring_ids'] == held
        assert cfg['fold'] == i and cfg['epochs'] == epoch and cfg['seed'] == 45
        assert tuple(cfg['labels']) == LABELS
    assert cfg['selection'] == 'fixed_epoch_3' and cfg['threshold'] == 0
    assert cfg['full_sha256'] == sha(qroot / 'predictions.npz')
    assert cfg['train_docs_sha256'] == digest(train)
    assert load_json(gp.with_name('config.json'))['short_sha256'] == sha(gp)
    assert load_json(span.with_name('config.json'))['extra'] == 0
    return dict(held=held, trained=tr, gp=sha(gp), span=sha(span),
                qwen={name: sha(qroot / name) for name in QFILES})


def probabilities(x, weights):
    assert set(weights) == set(DIM)
    result = []
    for k, n in DIM.items():
        w = np.asarray(weights[k], np.float64)
        assert w.shape == (n,)
        p = expit(x[:, :n].astype(np.float64) @ w)
        assert np.isfinite(p).all()
        result.append(p)
    return np.column_stack(result)


def save(out, tag, docs, x, coords, weights):
    p = probabilities(x, weights)
    with (out / (tag + '.npz')).open('xb') as f:
        np.savez_compressed(f, doc_ids=[d['doc_id'] for d in docs], labels=LABELS, coords=coords,
                            gp_in_pool=x[:, 22].astype(bool), iou=x[:, 23],
                            variants=TAGS, probabilities=p)
    return p


def train(train_file, gp_root, span_root, q_root, out):
    out.mkdir(parents=True, exist_ok=False)
    np.random.seed(45)
    raw = lines(train_file)
    groups = groups_for(raw)
    cfg = dict(fields=FIELDS, dimensions=DIM, seed=45, threshold=THRESHOLD, floor=GP_FLOOR,
               scale=SCALE, penalty=PENALTY, implementation=code(), train_sha256=sha(train_file), matching=sha(MATCHING),
               numpy=np.__version__, scipy=scipy.__version__, weights={}, fits={}, sources=[])
    batches, times = [], []
    t0 = time.perf_counter()
    for i, held in enumerate(groups):
        start = time.perf_counter()
        tr = [d for d in raw if d['doc_id'] not in held]
        group = [d for d in raw if d['doc_id'] in held]
        docs = [{k: d[k] for k in ('doc_id', 'sentences')} for d in group]
        paths = (gp_root / f'gp{i}/short.npz', span_root / f'fold{i}/short.npz', q_root / f'fold{i}')
        source = aligned(tr, group, i, *paths)
        x, coords, pool = build(docs, *paths)
        before = time.perf_counter()
        y, decreases = targets(group, coords)
        source.update(pool=pool, x_digest=hash_array(x), y_digest=hash_array(y), positives=int(y.sum()),
                      decreases=decreases, extra_positives=int(y[x[:, 22] == 0].sum()))
        cfg['sources'].append(source)
        batches.append((docs, x, coords, y))
        times.append(dict(prepare=before-start, targets=time.perf_counter()-before))
        print('fold', i, pool, 'positive', source['positives'], 'decreases', decreases, flush=True)
    start_fit = time.perf_counter()
    for i in range(5):
        tag = f'fold{i}' if i < 4 else 'full'
        keep = [j for j in range(4) if j != i]
        xfit = np.concatenate([batches[j][1] for j in keep]).astype(np.float64)
        yfit = np.concatenate([batches[j][3] for j in keep])
        cfg['fits'][tag] = dict(fit_folds=keep, examples=len(yfit))
        cfg['weights'][tag] = {}
        for k, n in DIM.items():
            w, log = fit_cpu(np.ascontiguousarray(xfit[:, :n]), yfit)
            cfg['fits'][tag][k] = log
            cfg['weights'][tag][k] = w.tolist()
        if i < 4:
            save(out, tag, *batches[i][:3], cfg['weights'][tag])
    write_json(out / 'parameters.json', cfg)
    write_json(out / 'time.json', dict(folds=times, fit_and_score=time.perf_counter()-start_fit,
                                      total=time.perf_counter()-t0))


def hash_array(a):
    import hashlib
    return hashlib.sha256(a.tobytes()).hexdigest()


def predict(blind, gp, span, qwen, params, out):
    start = time.perf_counter()
    cfg = load_json(params)
    assert cfg['implementation'] == code() and cfg['threshold'] == THRESHOLD and cfg['scale'] == SCALE
    assert tuple(cfg['fields']) == FIELDS and cfg['dimensions'] == DIM and cfg['floor'] == GP_FLOOR
    docs = lines(blind)
    assert all(set(d) == {'doc_id', 'sentences'} for d in docs)
    excluded = {key for fold in cfg['sources'] for key in fold['held']}
    assert len(excluded) == 80 and excluded.isdisjoint(d['doc_id'] for d in docs)
    x, coords, pool = build(docs, gp, span, qwen)
    out.mkdir(parents=True, exist_ok=False)
    before = time.perf_counter()
    p = save(out, 'blind', docs, x, coords, cfg['weights']['full'])
    results = {}
    for j, tag in enumerate(TAGS):
        path = out / (tag + '.jsonl')
        dump_predictions(path, docs, coords, p[:, j] >= THRESHOLD)
        results[tag] = sha(path)
    end = time.perf_counter()
    write_json(out / 'result.json', dict(parameters=sha(params), input=sha(blind), gp=sha(gp), span=sha(span),
               qwen={name: sha(qwen / name) for name in QFILES}, pool=pool, features=hash_array(x),
               predictions=results, prepare=before-start, score_and_write=end-before, total=end-start))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='cmd', required=True)
    for fn, args in ((train, ('train_file', 'gp_root', 'span_root', 'q_root', 'out')),
                     (predict, ('blind', 'gp', 'span', 'qwen', 'params', 'out'))):
        cmd = sub.add_parser(fn.__name__)
        for name in args:
            cmd.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
        cmd.set_defaults(func=fn)
    opts = vars(cli.parse_args())
    mode = opts.pop('cmd')
    if mode == 'train':
        for i in range(4):
            cfg = ready(opts['q_root']/f'fold{i}')
            assert cfg['fold'] == i
    else:
        ready(opts['qwen'])
    opts.pop('func')(**opts)

