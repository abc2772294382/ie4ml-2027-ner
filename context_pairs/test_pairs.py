"""Synthetic regression tests for the joint selector."""
import unittest
import numpy as np
from groups import apply, fields, segment
import joint
from table import packet
from train_pairs import attach

A = (0, 0, 1, 3)
B = (0, 1, 1, 4)
C = (1, 2, 3, 3)
WORDS = [["x", "y"], ["X", "Y"]]


class JointTests(unittest.TestCase):
    def test_outcome_table(self):
        same = (0, 1, 2, 3)
        labels = [[], [(0, 0, 0, 3)], [(0, 2, 2, 3)], [(0, 1, 1, 3)], [A, same]]
        for outcome, gold in zip(joint.STATES, labels):
            rec = dict(pairs=[(A, same)], g={A})
            attach(rec, sorted(gold))
            self.assertEqual(joint.STATES[rec["y"][0]], outcome)

    def test_existing_hit_counts_once(self):
        other = (0, 2, 2, 3)
        rec = dict(pairs=[(A, B)], g={A, other})
        attach(rec, [(0, 0, 2, 3)])
        self.assertEqual(joint.STATES[rec["y"][0]], (0, 0, 0))

    def test_economics(self):
        rec = dict(x=np.eye(5), prior=np.zeros((5, 5)))
        _, u = joint.predict(rec, dict(q=.4, b=np.eye(5) * 100))
        expected = [[b-a, both-a-.4, .4-a] for a, b, both in joint.STATES]
        np.testing.assert_allclose(u, expected, atol=1e-10)

    def test_one_change_per_sentence(self):
        rec = dict(g={A}, pairs=[(A, B), (A, (0, 0, 1, 4))],
                   x=np.ones((2, 1)), prior=np.zeros((2, 5)))
        model = dict(b=[[0, 0, 50, 0, 0]], q=.4)
        ranked, _ = joint.decisions(rec, [model] * 4)
        result, edits = joint.decode(rec, ranked, .15)
        self.assertEqual(len(edits), 1)
        self.assertEqual(result, [(0, 0, 1, 4)])
        self.assertEqual(joint.decode(rec, ranked, -ranked[0][0]), ([A], []))
        against = dict(b=[[0, 50, 0, 0, 0]], q=.4)
        ranked, _ = joint.decisions(rec, [model] * 3 + [against])
        self.assertEqual(joint.decode(rec, ranked, 0), ([A], []))

    def test_operations(self):
        for op, answer in enumerate([{A}, {B}, {A, B}, set()]):
            self.assertEqual(apply({A}, A, B, op), answer)
        self.assertEqual(segment((A, B)), "contain")
        self.assertEqual(segment((A, (0, 0, 1, 4))), "same_span")
        self.assertEqual(segment((A, (0, 1, 2, 4))), "cross")
        self.assertEqual(segment((A, (0, 1, 2, 3))), "same_label")

    def test_context_and_missing_source(self):
        t = packet([A, C], [.1, .4], [True, False], [B], [])
        record = joint.features(t, WORDS, np.ones((4, 64)))
        self.assertEqual(record["pairs"], [(A, B)])
        self.assertEqual(record["x"].shape, (1, 106))
        self.assertEqual(record["prior"][0, 2], -2.)
        self.assertEqual(fields(t, [["x", "y"], ["x", "z"]])["pairs"], [])

    def test_existing_multilabel_protected(self):
        other = (0, 0, 1, 7)
        t = packet([A, C], [.1, .4], [True, False], [B, other], [other])
        rec = fields(t, WORDS)
        self.assertEqual(rec["g"], {A, other})
        self.assertEqual(rec["pairs"], [])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            packet([A, A], [0., 0.], [True, False], [], [])
        with self.assertRaises(ValueError):
            packet([A], [float("nan")], [True], [], [])


if __name__ == "__main__":
    unittest.main()
