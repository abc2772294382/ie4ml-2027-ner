"""Check document boundaries and conservative proposal changes on synthetic data."""
import unittest
import numpy as np
from pressure import observation, pressure, fit, decide


class Counts(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c = (0, 0, 0, 2), (1, 1, 1, 4), (1, 2, 2, 5)
        self.rec = dict(offset=np.array([.1, -.2, -.1]), g={self.a},
                        rows=[(self.a, -1), (self.b, 1), (self.c, 1)])
        self.m = dict(center=0., slope=.3)

    def test_reference(self):
        self.assertEqual(pressure(0, 0), 0.)
        self.assertEqual(pressure(100, 100), 0.)
        self.assertAlmostEqual(pressure(103, 100), .6)
        self.assertEqual(pressure(45, 40), 1.)
        self.assertEqual(pressure(3, 5), -1.)

    def test_curvature(self):
        self.assertEqual(observation(dict(offset=np.array([])), .5), None)
        rec = dict(offset=np.zeros(2), y=np.array([0, 1]))
        self.assertEqual(observation(rec, .5), (.5, 0.))
        self.assertEqual(observation(dict(rec, y=np.ones(2)), 0.), (0., 2.))

    def test_center(self):
        x = fit([(1., 1.), (-1., -1.), None])
        self.assertAlmostEqual(x["slope"], 1. / 6)
        self.assertAlmostEqual(x["center"], 0.)
        self.assertAlmostEqual(fit([(1., 1.), (1., 2.)])["slope"], 0.)

    def test_strict_tie(self):
        self.assertFalse(decide(self.rec, 1., 0., [dict(center=0., slope=.1)])["edits"])

    def test_weakest_decides(self):
        veto = dict(center=0., slope=-.8)
        self.assertFalse(decide(self.rec, 1., 0., [self.m] * 3 + [veto])["edits"])

    def test_sentence_exclusion(self):
        v = decide(self.rec, 1., 0., [self.m] * 4)
        self.assertEqual(v["final"], [self.a, self.c])
        self.assertEqual(len(v["edits"]), 1)

    def test_remove(self):
        self.assertEqual(decide(self.rec, -1., 0., [self.m])["final"], [])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            decide(self.rec, .5, 0., [])
        with self.assertRaises(ValueError):
            decide(self.rec, .5, 0., [dict(center=0., slope=float("nan"))])


if __name__ == "__main__":
    unittest.main()
