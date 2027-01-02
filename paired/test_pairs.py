"""Check matching, agreement, stable ties and the per-paper count invariant."""
from collections import Counter
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import exchange
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local"))
from learn import example
import edge


def record():
    points = [(0, 0, 0, 0), (1, 3, 4, 0), (2, 7, 7, 0), (0, 1, 1, 0),
              (3, 10, 10, 2), (3, 12, 13, 0), (4, 14, 14, 0)]
    ev = {k: [] for k in edge.KEYS}
    ev["gp_high"] = points[1:6]
    ev["first"] = ev["end"] = [points[-1]]
    return example(points, [.2, -.1, -.1, 0., -.1, -.2, -.3],
                   [True] + [False] * 6, ev)


def model(shared, by_type=0.):
    h = np.zeros((11, 17))
    h[0, 1] = shared
    h[1, 1] = by_type
    return dict(coef=h.tolist())


class TestPairs(unittest.TestCase):
    def test_pair_set(self):
        r = record()
        choices = [(k, i.tolist(), j.tolist()) for k, i, j in exchange.pairs(r)]
        self.assertEqual(choices, [(0, [1, 2, 5], [0, 0, 0])])

    def test_one_move_and_tie(self):
        r = record()
        v = exchange.predict(r, [model(1.)] * 4)
        self.assertEqual(v["final"], [(1, 3, 4, 0), (4, 14, 14, 0)])
        self.assertEqual(v["positive"], 3)
        self.assertEqual(len(v["edits"]), 1)
        self.assertEqual(Counter(q[-1] for q in r["g"]), Counter(q[-1] for q in v["final"]))

    def test_veto(self):
        r = record()
        for last in [model(0.), model(1., -1.)]:
            self.assertEqual(exchange.predict(r, [model(1.)] * 3 + [last])["final"], sorted(r["g"]))

    def test_no_exchange(self):
        r = record()
        r["rows"] = []
        self.assertEqual(exchange.predict(r, [model(0.)])["edits"], [])

    def test_strict_positive(self):
        r = record()
        r["offset"][:] = 0.
        self.assertEqual(exchange.predict(r, [model(0.)])["edits"], [])

    def test_training_and_model_round_trip(self):
        a, b = record(), record()
        a["y"] = np.array([1, 0, 1, 1, 1, 1])
        b["y"] = np.array([0, 1, 1, 0, 0, 0])
        m = exchange.train([a, b])
        self.assertEqual(m["pairs"], 3)
        self.assertAlmostEqual(m["mass"], 2.)
        self.assertEqual(exchange.predict(a, [m]), exchange.predict(a, [json.loads(json.dumps(m))]))

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            exchange.predict(record(), [dict(coef=[[1.]])])


if __name__ == "__main__":
    unittest.main()
