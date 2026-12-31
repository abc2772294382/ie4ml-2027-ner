"""Small data-free checks for the variable-count rule."""
import math
import unittest

import numpy as np
from decide import CUTOFF, limits, select
from estimate import data, margins, solve


def rows(n):
    return np.array([[0, 0, i, i, 0] for i in range(n)], dtype=np.int64).reshape(-1, 5)


class Selection(unittest.TestCase):
    def test_saturation(self):
        for n in (0, 1, 20, 21, 119):
            for k in range(n + 1):
                base = np.zeros(n)
                base[:k] = .38
                lo, hi = limits(k, n)
                self.assertEqual((lo, hi), (max(0, k - math.ceil(k / 20)), min(n, k + math.ceil(k / 20))))
                for value, expected in [(np.nextafter(CUTOFF, 0.), lo), (CUTOFF, hi)]:
                    result = select(rows(n), base, np.full(n, value))
                    np.testing.assert_array_equal(result, np.arange(n) < expected)

    def test_papers(self):
        c = rows(8)
        c[::2, 0] = 1
        base = np.array([.8, .5, 0., .2, 0., .6, 0., .1])
        scores = np.array([.7, .1, .8, .2, .9, .3, .8, .2])
        np.testing.assert_array_equal(np.flatnonzero(select(c, base, scores)), [2, 4, 5])
        for doc in (0, 1):
            ix = c[:, 0] == doc
            np.testing.assert_array_equal(select(c, base, scores)[ix], select(c[ix], base[ix], scores[ix]))

    def test_malformed(self):
        c = rows(2)
        p = np.full(2, .5)
        for v in (-1., np.nan, np.inf, 1.1):
            with self.assertRaises(ValueError):
                select(c, p, np.array([0., v]))
        with self.assertRaises(ValueError):
            select(c[[0, 0]], p, p)
        with self.assertRaises(ValueError):
            select(c, p[:1], p)

    def test_competition(self):
        paper = data.Paper([["x", "y", "z"]], [[(0, 1, data.LABELS[0])]], 0)
        c = rows(3)
        c[1, 2] = 0
        x, y, counts = margins(paper, c, np.array([.7, .1, .1]), np.array([.9, .8, .2]))
        self.assertEqual(y, [1, 0])
        self.assertEqual(counts, (1, 1, 1))
        self.assertEqual(len(x), 2)

    def test_offset(self):
        bias, cutoff = solve([.4, .4], [1, 0], .4)
        self.assertAlmostEqual(bias, -.4)
        self.assertAlmostEqual(cutoff, .4 / (.4 + .6 * math.exp(-.4)))
        for y in ([1, 1], [1, -1], [0, 0]):
            with self.assertRaises(ValueError):
                solve([1., 1.], y, .4)


if __name__ == "__main__":
    unittest.main()
