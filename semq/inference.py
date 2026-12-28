"""Single frozen semantic reranker for unlabeled splits, taking the original two dense exports."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import tempfile
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('CROSS_SYSTEMS', HERE.parent))
sys.path.insert(0, str(ROOT / 'cross'))
from bridge import ready
from apply import Buffer, complete
import numpy as np
from scipy.special import expit
from signals import LABELS, THRESHOLD, GP_FLOOR, PENALTY, lines, load_json, sha, compact, dump_predictions
from semantic import build, FIELDS, SCALE, DIM
from pipeline import code, hash_array


def compute(blind, gp, span, qwen, params, decision, scratch):
    spec = ready(qwen)
    assert spec['fold'] in ('validation', 'evaluation')
    assert len(spec['training_ids']) == 80
    control = load_json(decision)
    assert control['selected'] == 'soft' and control['passed']
    assert control['parameters'] == sha(params) and control['threshold'] == THRESHOLD
    cfg = load_json(params)
    assert cfg['implementation'] == code()
    assert tuple(cfg['fields']) == FIELDS and cfg['dimensions'] == DIM
    assert cfg['threshold'] == THRESHOLD and cfg['penalty'] == PENALTY
    assert cfg['scale'] == SCALE and cfg['floor'] == GP_FLOOR
    docs = lines(blind)
    assert all(set(d) == {'doc_id', 'sentences'} for d in docs)
    assert len({d['doc_id'] for d in docs}) == len(docs)
    excluded = {k for fold in cfg['sources'] for k in fold['held']}
    assert excluded == set(spec['training_ids'])
    assert spec['scoring_ids'] == [d['doc_id'] for d in docs]
    from semantic import digest
    assert spec['scoring_tokens_sha256'] == digest(docs)
    assert len(excluded) == 80 and excluded.isdisjoint(d['doc_id'] for d in docs)
    # The extra candidate features need a second independent read of each compact table.
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        inputs = []
        for source, path in [('gp', gp), ('span', span)]:
            complete(docs, path, source == 'gp')
            table = Path(tmp) / (source + '.npz')
            compact(path, docs, table, source)
            inputs.append(table)
        x, c, _ = build(docs, *inputs, qwen)
    w = np.asarray(cfg['weights']['full']['soft'], dtype=np.float64)
    assert w.shape == (DIM['soft'],) and np.isfinite(w).all()
    p = expit(x.astype(np.float64) @ w)
    assert np.isfinite(p).all()
    output = Buffer()
    dump_predictions(output, docs, c, p >= THRESHOLD)
    return output.getvalue(), c, p, hash_array(x)


def main():
    if not __debug__:
        raise SystemExit('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('blind', 'gp', 'span', 'qwen', 'params', 'decision', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop('out')
    blob, _, _, _ = compute(scratch=out.parent, **args)
    with out.open('xb') as f:
        f.write(blob)
    print('Prediction SHA-256', sha(out))


if __name__ == '__main__':
    main()

