"""Synthetic tests. Run in the CPU environment from the repository root."""
import unittest
import numpy as np
import vote
from vote import net, rank


class VoteTests(unittest.TestCase):
    def test_edges(self):
        c = np.array(
            [[0, 0, 1, 2, 1], [0, 0, 2, 4, 1], [0, 0, 2, 2, 2], [0, 1, 1, 2, 1], [1, 0, 1, 2, 1]]
        )
        g = net.Graph(c, c[:, 0])
        np.testing.assert_array_equal(
            g.deg, [[0, 1, 1], [1, 0, 1], [0, 0, 2], [0, 0, 0], [0, 0, 0]]
        )
        np.testing.assert_allclose(g.weight[g.dest == 2], [0.6, 0.4], rtol=1e-6)
        by_sentence = g.batch(np.array([2, 0], dtype=np.int64))
        self.assertEqual(by_sentence[0].tolist(), [4, 0, 1, 2])
        self.assertEqual(by_sentence[3].tolist(), [2, 3, 1, 3, 1, 2])

    def test_non_transitive(self):
        c = np.array([[0, 0, 1, 2, 0], [0, 0, 2, 3, 0], [0, 0, 3, 4, 0]])
        g = net.Graph(c, c[:, 0])
        self.assertEqual(list(zip(g.dest, g.src)), [(0, 1), (1, 0), (1, 2), (2, 1)])

    def test_per_document_counts(self):
        c = np.array([[0, 0, 0, 0, 1], [0, 0, 1, 1, 2], [1, 0, 0, 0, 1], [1, 0, 1, 1, 1]])
        old = np.array([0.0, 0.38, 0.75, 0.99])
        score = np.array([0.5, 0.5, 0.1, 0.2])
        self.assertEqual(rank.select(c, old, score).tolist(), [True, False, True, True])

    def test_fit_and_split(self):
        c = np.array([[d, s, t, t + 1, t] for d in range(3) for s in range(4) for t in range(2)])
        x = np.ones((len(c), 43), dtype=np.float32)
        x[:, 10:20] = 0
        x[:, 1:10] = np.random.default_rng(0).normal(size=(len(c), 9))
        y = c[:, 4].astype(np.float64)
        a = vote.learn(x, y, c)
        b = vote.learn(x, y, c)
        self.assertEqual(a.keys(), b.keys())
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        self.assertEqual(float(a["scale"][0]), 0.0)
        together = vote.extra(x, c, a)
        cut = c[:, 0] == 0
        np.testing.assert_allclose(vote.extra(x[cut], c[cut], a), together[cut], atol=1e-6, rtol=0)
        z = x.copy()
        z[~cut, 1:10] += 20.0
        np.testing.assert_array_equal(vote.extra(z, c, a)[cut], together[cut])
        self.assertTrue(np.isfinite(together).all())


if __name__ == "__main__":
    unittest.main()
