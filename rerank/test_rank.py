"""Synthetic tests. Run from the repository root with the CPU environment."""
import unittest
import rank as r
import numpy as np


class TestReranking(unittest.TestCase):
    def test_order_and_isolation(self):
        # B intersects both A and C. A and C do not intersect.
        c = np.asarray([[0, 0, 5, 6, 0], [0, 0, 3, 5, 0], [0, 0, 2, 3, 0],
                        [0, 1, 3, 5, 0], [1, 0, 3, 5, 0], [0, 0, 3, 5, 1]])
        x = np.zeros((6, 27), np.float32)
        x[:, 0] = x[:, 10] = 1
        x[0, -4] = .75
        z = r.expand(c, x)
        np.testing.assert_array_equal(z[:, 10:20], 0)
        self.assertEqual(x[0, 10], 1)
        self.assertTrue(np.all(z[3:, 27:] == 0))
        self.assertTrue(np.all(z[0, 27:35] == 0))
        self.assertTrue(np.all(z[2, 35:] == 0))
        np.testing.assert_allclose(z[1, 27:35], [np.log(2), .25, .55, .75, .5, .5, .5, 1/3])
        self.assertAlmostEqual(z[0, 42], .5)
        self.assertAlmostEqual(z[1, 36], .25)
        with self.assertRaises(ValueError):
            r.expand(c[[0, 0]], x[:2])

    def test_document_counts(self):
        c = np.zeros((6, 5), np.int32)
        c[:, 0] = [0, 1, 0, 1, 0, 2]
        p = np.array([.1, .37, .38, .05, .7, .9])
        q = np.array([.8, .99, .8, .01, .8, 0.])
        np.testing.assert_array_equal(r.select(c, p, q), [1, 0, 1, 0, 0, 1])
        np.testing.assert_array_equal(r.select(c, p, p), p >= .38)
        q[0] = np.nan
        with self.assertRaises(ValueError):
            r.select(c, p, q)

    def test_numeric_replay(self):
        rng = np.random.RandomState(45)
        x = rng.normal(size=(705, 43))
        x[:, 0] = 1
        x[:, 10:20] = 0
        y = (x[:, 31] + .2*x[:, 21] > 0).astype(float)
        m = r.fit(x, y)
        first = r.predict_score(x, m)
        np.testing.assert_array_equal(first, r.predict_score(x, m))
        self.assertGreater(first[y > 0].mean(), first[y == 0].mean())
        x[0, 10] = 1
        with self.assertRaises(ValueError):
            r.predict_score(x, m)


if __name__ == "__main__":
    unittest.main()
