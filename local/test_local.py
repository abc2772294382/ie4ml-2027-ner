"""Synthetic checks for the local calibration rule."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import edge
from learn import example, fit, target


def record(evidence=None):
    # Three retained mentions, two overlapping and one isolated.
    rows = [(0, 0, 1, 5), (0, 1, 2, 3), (1, 4, 4, 0), (1, 6, 7, 4),
            (1, 4, 5, 1), (2, 9, 9, 1), (2, 11, 11, 0)]
    ev = {k: [] for k in edge.KEYS}
    ev.update(evidence or {})
    return dict(points=rows, score=[.7, .6, .1, -.2, -.4, -.8, -1.9],
                keep=[True] * 3 + [False] * 4, evidence=ev)


def model(offset=0.0):
    return dict(coef=[offset] + [0.] * 27, break_even=.4)


class LocalTests(unittest.TestCase):
    def test_exact_log_odds_boundary(self):
        from apply_local import prior_scores
        from scipy.special import expit, logit
        c = np.array([[0, 0, 2, 3, 1], [0, 1, 6, 6, 1]], dtype=np.int32)
        first = np.array([[0, 0, 3, 4, 1], [1, 1, 6, 6, 1],
                          [0, 2, 6, 6, 1], [0, 1, 6, 6, 2]], dtype=np.int32)
        raw = expit(np.array([-1.75, -4.25], dtype=np.float64))
        score = prior_scores(c, raw, first)
        np.testing.assert_array_equal(score, logit(raw) + np.asarray([.5, 0.]))
        evidence = {k: [] for k in edge.KEYS}
        evidence["first"] = [(0, 3, 4, 1)]
        rec = example(c[:, 1:].tolist(), score, [True, False], evidence)
        self.assertEqual(len(rec["rows"]), 2)

    def test_eligibility(self):
        r = example(**record())
        self.assertEqual(r["rows"], [((1, 4, 4, 0), -1), ((1, 6, 7, 4), 1), ((2, 9, 9, 1), 1)])
        np.testing.assert_allclose(r["offset"], [.1, -.2, -.8], rtol=0, atol=1e-13)
        np.testing.assert_array_equal(r["weights"], [.5, .5, 1.])

    def test_shared_and_nested(self):
        q = [(1, 4, 5, 0), (2, 8, 10, 1)]
        r = example(**record(dict(first=q, end=q)))
        self.assertEqual(r["rows"], [((1, 6, 7, 4), 1)])
        self.assertIn(q[1], r["g"])
        self.assertNotIn(q[0], r["g"])
        self.assertEqual(len(r["g"]), 4)

    def test_one_edit_and_veto(self):
        r = example(**record())
        self.assertEqual(set(edge.predict(r, [model(5), model(-5)])["final"]), r["g"])
        self.assertEqual(edge.predict(r, [model(-5)] * 4)["choice"], [0])
        changed = edge.predict(r, [model(.3)] * 4)
        self.assertEqual(changed["choice"], [1])
        self.assertEqual(len(changed["final"]), len(r["g"]) + 1)
        # An unfavorable shift can support removing an existing item.
        self.assertEqual(set(edge.predict(r, [model(-5)] * 4)["final"]), r["g"] - {(1, 4, 4, 0)})

    def test_no_trigger_at_zero(self):
        r = example(**record())
        self.assertEqual(edge.predict(r, [dict(model(), break_even=float(edge.expit(r["offset"][1])))])["choice"], [])

    def test_target_replays_whole_sentence(self):
        r = example(**record())
        x = target(r, [(1, 4, 4, 0), (1, 6, 6, 4)])
        self.assertEqual(x["hit"], 1)
        self.assertEqual(x["y"].tolist(), [1, 1, 0])

    def test_isolated_actions_compete(self):
        r = example(**record())
        m = model(0.)
        m["coef"][2] = -4.
        m["coef"][6] = 1.
        choice = edge.predict(r, [m] * 4)["choice"]
        self.assertEqual(len(choice), 1)
        self.assertIn(choice[0], [0, 1])

    def test_invalid_coordinates(self):
        row = record()
        row["points"][1] = row["points"][0]
        with self.assertRaises(ValueError):
            example(**row)
        row = record()
        row["score"][1] = math.nan
        with self.assertRaises(ValueError):
            example(**row)

    def test_fit_uses_other_three_partitions(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / str(i) for i in range(4)]
            for j, path in enumerate(paths):
                examples = [dict(record(), index=20*j+i, gold=[(1, 4, 4, 0)]) for i in range(20)]
                path.write_text("\n".join(map(json.dumps, examples)), encoding="utf-8")
            models = fit(paths)
            self.assertEqual(len(models), 4)
            self.assertTrue(all(m["fit_rows"] == 180 and m["break_even"] == .25 for m in models))
            self.assertEqual(models[0], models[3])
            with self.assertRaises(ValueError):
                fit([paths[0]] * 4)


if __name__ == "__main__":
    unittest.main()
