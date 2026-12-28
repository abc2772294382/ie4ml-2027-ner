"""Reproduce the train-only gate against the frozen cross model. No validation arguments."""
import argparse
from pathlib import Path
from collections import Counter

from pipeline import groups_for, write_json, code
import numpy as np
from signals import lines, load_json, sha, LABELS, THRESHOLD
from evaluation.data import load, Paper, training_surfaces, surface
from evaluation.matching import pair
from evaluation.report import evaluate, totals, resample


def read_fold(folder, index, group, tag):
    path = folder / f'fold{index}.npz'
    with np.load(path, allow_pickle=False) as z:
        assert list(z['doc_ids']) == list(group) and tuple(z['labels']) == LABELS
        if tag != 'cross':
            assert tuple(z['variants']) == ('agree', 'soft')
        col = 0 if tag == 'agree' else 1
        c, p = z['coords'], z['probabilities'][:, col]
    assert len(c) == len(set(map(tuple, c))) and c.shape == (len(p), 5)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    names = list(group)
    prediction = {k: Paper(v.sentences, [[] for _ in v.sentences], 0) for k, v in group.items()}
    bounds = [np.cumsum([0] + list(map(len, v.sentences))) for v in group.values()]
    for i, j, a, b, k in c[p >= THRESHOLD].tolist():
        assert 0 <= i < len(names) and 0 <= j < len(bounds[i])-1 and 0 <= k < len(LABELS)
        assert bounds[i][j] <= a <= b < bounds[i][j+1]
        prediction[names[i]].entities[j].append((a, b, LABELS[k]))
    for doc in prediction.values():
        for seq in doc.entities:
            seq.sort()
    return prediction


def measure(tr, groups, folder, tag):
    pred, unseen = {}, Counter()
    for i, ids in enumerate(groups):
        part = {k: tr[k] for k in ids}
        pred.update(read_fold(folder, i, part, tag))
        seen = training_surfaces({k:v for k,v in tr.items() if k not in part})
        for key, paper in part.items():
            offset = 0
            for words, target, guess in zip(paper.sentences, paper.entities, pred[key].entities):
                pairs = pair(target, guess)[1]
                for side, rows, hits in [('p', guess, set(pairs.values())), ('r', target, pairs)]:
                    for e in rows:
                        if surface(words, offset, e) not in seen:
                            unseen[side] += 1
                            unseen[side+'hit'] += int(e in hits)
                offset += len(words)
    result = evaluate(tr, pred, strict=True)
    p = result['partial']['by_document']
    return dict(result=result, short=totals(v for v in p.values() if v['tokens'] < 6000)['f1'],
                groups=[totals(p[k] for k in ids)['f1'] for ids in groups],
                unseen_P=unseen['phit']/max(1,unseen['p']), unseen_R=unseen['rhit']/max(1,unseen['r']))


def compare(new, old):
    a, b = new['result'], old['result']
    d = resample(a, b, 2000, 42)
    p = d['partial']
    docs = a['partial']['by_document']
    remove = sorted(docs, key=lambda k: -docs[k]['tokens'])[:2]
    ex = [totals(v for k, v in obj['partial']['by_document'].items() if k not in remove)['f1'] for obj in (a,b)]
    return dict(delta=p['delta_f1'], exact=d['exact']['delta_f1'], ci=p['delta_f1_ci95'],
                wins=sum(v>0 for v in p['delta_by_document'].values()), loo=p['leave_one_out_range'],
                without_two=ex[0]-ex[1], groups=[x-y for x,y in zip(new['groups'],old['groups'])],
                **{k:new[k]-old[k] for k in ('short','unseen_P','unseen_R')})


def gate(d):
    return dict(effect=d['delta'] >= .004, majority=d['wins'] >= 41, leave_one_out=d['loo'][0] > 0,
                two_longest=d['without_two'] > 0, strict=d['exact'] >= -.005, short=d['short'] >= -.005,
                unseen_P=d['unseen_P'] >= -.01, unseen_R=d['unseen_R'] >= -.01,
                groups=sum(x > 0 for x in d['groups']) >= 3, bootstrap=d['ci'][0] > 0)


def main():
    if not __debug__:
        raise SystemExit('Enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('train', 'cross', 'cross-decision', 'fit', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    args = cli.parse_args()
    old = load_json(args.cross_decision)
    assert old['selected'] == 'cross' and old['parameters'] == sha(args.cross/'parameters.json')
    base = load_json(args.cross/'parameters.json')
    params = args.fit / 'parameters.json'
    cfg = load_json(params)
    assert cfg['implementation'] == code() and cfg['train_sha256'] == sha(args.train)
    groups = groups_for(lines(args.train))
    tr, _ = load(args.train, 'ner')
    for i, group in enumerate(groups):
        a, b = cfg['sources'][i], base['folds'][i]
        assert group == a['held'] == b['holdout']
        assert [k for k in tr if k not in group] == a['trained'] == b['training']
        assert a['gp'] == b['gp'] and a['span'] == b['span']
    metrics = {t: measure(tr, groups, args.cross if t == 'cross' else args.fit, t)
               for t in ('cross','agree','soft')}
    differences = {t: compare(metrics[t], metrics['cross']) for t in ('agree','soft')}
    tests = gate(differences['soft'])
    passed = all(tests.values())
    micro = {t: {m: v['result'][m]['micro'] for m in ('partial','exact')} for t,v in metrics.items()}
    write_json(args.out, dict(selected='soft' if passed else 'cross', passed=passed, tests=tests,
               parameters=sha(params), threshold=THRESHOLD, differences=differences, micro=micro))
    if not passed:
        raise SystemExit('Reference training decision did not reproduce. Stop before blind scoring.')
    print('Selected soft on training groups only.')


if __name__ == '__main__':
    main()

