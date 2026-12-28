"""End-to-end synthetic 4 x 20 folds, disjoint blind set and rejection tests."""
from pathlib import Path
import tempfile
import json
import unittest

from pipeline import groups_for, train, predict, write_json, digest, LABELS, sha, np, lines, load_json


def create_scores(docs, gp, span, q):
    ids = [d['doc_id'] for d in docs]
    m = len(ids)
    for path in (gp, span, q):
        path.mkdir(parents=True)
    common = dict(doc_ids=ids, labels=LABELS)
    coords = np.array([[i, 0, 0, 0] for i in range(m)], np.int32)
    values = np.full((m, 10), -10., np.float32)
    values[:, 0] = np.where(np.arange(m) % 2 == 0, 2., -1.)
    np.savez(gp/'short.npz', coords=coords, scores=values, idx=np.arange(m),
             floor=-6., full_size=m, **common)
    values = np.zeros_like(values)
    values[:, 0] = .6
    np.savez(span/'short.npz', coords=coords, scores=values, idx=np.arange(m),
             floor=.25, full_size=m, **common)
    np.savez(q/'index.npz', doc_ids=ids, doc_starts=np.arange(m), sent_doc=np.arange(m),
             sent_id=np.zeros(m), sent_start=np.zeros(m), sent_end=np.zeros(m))
    logits = np.zeros((m, 20, 5), np.float32)
    logits[::2, 0, 4] = 3
    np.savez(q/'predictions.npz', logits=logits, lengths=np.ones(m, np.int64),
             labels=LABELS, tags=list('OBILU'))
    dec = np.column_stack([coords[::2], np.zeros(len(coords[::2]), np.int32)])
    np.savez(q/'short.npz', coords=dec, tokens_sha256=digest(docs), **common)
    np.savez(q/'fixed05.npz', coords=dec, tokens_sha256=digest(docs), penalty=.5, **common)


def jsonl(path, docs):
    with path.open('xb') as f:
        for d in docs:
            f.write((json.dumps(d)+'\n').encode())


class PipelineTests(unittest.TestCase):
    def test_fit_replay_rejections(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            tmp = Path(folder)
            raw = [dict(doc_id=f'p{i}', sentences=[[str(i)]],
                        ner=[[[0, 0, LABELS[0]]] if i % 2 else []]) for i in range(80)]
            tr = tmp / 'train.jsonl'
            jsonl(tr, raw)
            for i, held in enumerate(groups_for(raw)):
                rest = [d for d in raw if d['doc_id'] not in held]
                blind = [dict(doc_id=d['doc_id'], sentences=d['sentences']) for d in raw if d['doc_id'] in held]
                gp, sp, q = tmp/f'g/gp{i}', tmp/f's/fold{i}', tmp/f'q/fold{i}'
                create_scores(blind, gp, sp, q)
                meta = dict(fold=i, seed=45, labels=LABELS, training_ids=[d['doc_id'] for d in rest], scoring_ids=held)
                write_json(gp/'config.json', dict(**meta, epochs=6, short_sha256=sha(gp/'short.npz')))
                write_json(sp/'config.json', dict(**meta, epochs=3, extra=0))
                write_json(q/'config.json', dict(**meta, epochs=3, threshold=0, selection='fixed_epoch_3',
                           train_docs_sha256=digest(rest), full_sha256=sha(q/'predictions.npz')))
            fit = tmp/'fit'
            train(tr, tmp/'g', tmp/'s', tmp/'q', fit)
            cfg = load_json(fit/'parameters.json')
            for i in range(4):
                keep = cfg['fits'][f'fold{i}']['fit_folds']
                self.assertEqual(keep, [j for j in range(4) if j != i])
                self.assertEqual(cfg['fits'][f'fold{i}']['examples'], 60)
            self.assertEqual(cfg['fits']['full']['examples'], 80)
            docs = [dict(doc_id='new', sentences=[['new']])]
            jsonl(tmp/'blind.jsonl', docs)
            create_scores(docs, tmp/'bg', tmp/'bs', tmp/'bq')
            def apply(path, tag):
                predict(path, tmp/'bg/short.npz', tmp/'bs/short.npz', tmp/'bq', fit/'parameters.json', tmp/tag)
            for tag in ('a','b'):
                apply(tmp/'blind.jsonl', tag)
            for variant in ('soft', 'agree'):
                name = variant + '.jsonl'
                self.assertEqual((tmp/'a'/name).read_bytes(), (tmp/'b'/name).read_bytes())
                row = lines(tmp/'a'/name)[0]
                self.assertEqual(set(row), {'doc_id', 'sentences', 'predicted_ner', 'predicted_rel'})
                self.assertEqual(row['predicted_rel'], [[]])
            with self.assertRaises(AssertionError):
                apply(tr, 'leak')
            jsonl(tmp/'already_seen.jsonl', blind)
            with self.assertRaises(AssertionError):
                apply(tmp/'already_seen.jsonl', 'overlap')
            # Deliberately replace a training ID with a held-out ID in synthetic receipts.
            corrupt = load_json(gp/'config.json')
            corrupt['training_ids'][0] = held[0]
            (gp/'config.json').write_text(json.dumps(corrupt))
            with self.assertRaises(AssertionError):
                train(tr, tmp/'g', tmp/'s', tmp/'q', tmp/'bad')


if __name__ == '__main__':
    unittest.main()

