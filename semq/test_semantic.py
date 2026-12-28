"""Synthetic cases, no real IDs, tokens, scores, fitted coefficients, or model files."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from semantic import roles, combine, build, check_coords, digest
from pipeline import groups_for, targets, probabilities
from signals import LABELS, THRESHOLD


class SemanticTests(unittest.TestCase):
    def test_force_one_lane(self):
        z = np.zeros((3, 20, 5), np.float32)
        z[:, :2, 0] = 1
        z[0, :2, 1] = [9, 1]
        z[1, :2, 2] = [1, 7]
        z[2, :2, 3] = [1, 7]
        z[2, :2, 4] = [11, 2]
        c = np.array([[0, 0, 0, 2, 0], [0, 0, 2, 2, 0]], np.int32)
        r = roles(z, np.array([0]), c)
        paths, soft = combine(r)
        np.testing.assert_array_equal(paths, [4, 10])
        np.testing.assert_allclose(soft, np.tanh(np.array([[4, 3, 0], [10, 10, 10]])/6))
        z[0, :2, 1] = [13, 1]
        _, tie = combine(roles(z, np.array([0]), c))
        self.assertEqual(tie[0, 1], np.tanh(1.))

    def test_alignment(self):
        for row in ([0, 0, 0, 2, 1], [0, 0, -1, 0, 1], [0, 0, 0, 1, 10]):
            with self.assertRaises(AssertionError):
                check_coords(np.array([row], np.int32), {(0, 0): (0, 1)})
        with self.assertRaises(AssertionError):
            check_coords(np.zeros((2, 5), np.int32), {(0, 0): (0, 1)})

    def test_one_to_one(self):
        rows = np.array([[0, 0, 0, 1, 0], [0, 0, 0, 2, 0], [0, 0, 0, 2, 1]], np.int32)
        y, _ = targets([dict(ner=[[[0, 2, LABELS[0]], [0, 2, LABELS[1]]]])], rows)
        np.testing.assert_array_equal(y, [1, 0, 1])

    def test_group_integrity(self):
        raw = [dict(doc_id=str(i), sentences=[[str(i)]]) for i in range(80)]
        groups = groups_for(raw)
        self.assertEqual(list(map(len, groups)), [20]*4)
        self.assertEqual(len(set(sum(groups, []))), 80)
        raw[3]['sentences'] = raw[1]['sentences']
        with self.assertRaises(AssertionError):
            groups_for(raw)

    def test_union(self):
        docs = [dict(doc_id='anon', sentences=[['X','Y'], ['x']])]
        ids = ['anon']
        # Two types at the same position, a retained in-table low score, an absent position.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            q = dict(doc_ids=ids, tokens_sha256=digest(docs), labels=LABELS)
            np.savez(root/'index.npz', doc_ids=ids, doc_starts=[0], sent_doc=[0, 0], sent_id=[0, 1],
                     sent_start=[0, 2], sent_end=[1, 2])
            raw = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 2], [0, 0, 0, 1, 0],
                            [0, 0, 1, 1, 3], [0, 1, 2, 2, 0]], np.int32)
            np.savez(root/'short.npz', coords=raw, **q)
            np.savez(root/'fixed05.npz', coords=raw[[0,1,3,4]], penalty=.5, **q)
            np.savez(root/'predictions.npz', logits=np.zeros((3,20,5), np.float32),
                     lengths=[3], labels=LABELS, tags=list('OBILU'))
            z = np.full((2, 10), -9, np.float32)
            z[0, :3] = [-4, 2, -5]
            z[1, 0] = 1
            np.savez(root/'gp.npz', scores=z, coords=[[0,0,0,0],[0,0,0,1]], idx=[0,1],
                     doc_ids=ids, labels=LABELS, floor=-6., full_size=4)
            span = np.zeros((1, 10), np.float32)
            span[0, 3] = .7
            np.savez(root/'sp.npz', scores=span, coords=[[0,0,1,1]], idx=[2],
                     doc_ids=ids, labels=LABELS, floor=.25, full_size=4)
            def apply(data):
                return build(data, root/'gp.npz', root/'sp.npz', root)
            x, c, stats = apply(docs)
            self.assertEqual(stats['additions'], 3)
            np.testing.assert_array_equal(c[:,4], [1,0,0,2,3,0])
            np.testing.assert_array_equal(x[:,22], [1,1,1,0,0,0])
            np.testing.assert_array_equal(x[:,23], [0,1,1,1,1,1])
            self.assertAlmostEqual(x[4,20], .7)
            self.assertEqual(x[4,4], 0.)
            self.assertGreater(x[5,7], 0.)
            self.assertAlmostEqual(x[3,1], (1/(1+np.exp(5/3))-.55)*5, places=6)
            self.assertAlmostEqual(x[4,1], (1/(1+np.exp(2))-.55)*5, places=6)
            self.assertTrue((probabilities(x, {'agree':np.zeros(24),'soft':np.zeros(27)}) >= THRESHOLD).all())
            with self.assertRaises(AssertionError):
                apply([dict(docs[0], ner=[])])
            with self.assertRaises(AssertionError):
                apply([dict(docs[0], sentences=[['Y','X'],['x']])])


if __name__ == '__main__':
    unittest.main()

