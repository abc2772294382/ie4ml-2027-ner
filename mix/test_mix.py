"""Run from the combined checkout. Synthetic examples only."""
import unittest
import tempfile
from pathlib import Path

import workflow as w
import numpy as np


class Mix(unittest.TestCase):
    def test_linear_tree_replay(self):
        rng = np.random.RandomState(45)
        x = rng.normal(size=(1024, 27)).astype(np.float32)
        x[:, 0] = 1
        y = (x[:, 1] + x[:, 2] > 0).astype(np.float64)
        fit = w.train_pair(x, y)
        q = w.probabilities(x, fit)
        np.testing.assert_array_equal(q[:, 2], (q[:, 0]+q[:, 1])*.5)
        self.assertTrue(np.all((0 <= q) & (q <= 1)))
        with self.assertRaises(ValueError):
            w.probabilities(x[:, :26], fit)
        x[0, 3] = np.nan
        with self.assertRaises(ValueError):
            w.probabilities(x, fit)

    def test_average(self):
        left = np.zeros((3, 20, 5), dtype=np.float32)
        right = left.copy()
        left[0, 0, 4] = 4
        left[0, 2, 4] = 2
        right[0, 2, 4] = 2
        merged = w.average.average(left, right)
        self.assertEqual(merged.dtype, np.float32)
        self.assertEqual(merged[0, 0, 4], 2)
        with self.assertRaises(ValueError):
            w.average.average(left, right[:1])
        with self.assertRaises(ValueError):
            w.average.average(left.astype(float), right)
        right[0, 2, 2] = np.nan
        with self.assertRaises(ValueError):
            w.average.average(left, right)
        docs = [{"doc_id": "synthetic", "sentences": [["a"], ["b", "c"]]}]
        out = w.segments(docs, [merged], .5)
        self.assertEqual(set(out[0][0]), {(0, 0, w.LABELS[i]) for i in (0, 1)})
        self.assertFalse(out[0][1])

    def test_reject_labels_and_overlapping_papers(self):
        with self.assertRaises(ValueError):
            w.alignment([{"doc_id": "demo", "sentences": [], "ner": []}], None, None, [], "")
        with self.assertRaises(AssertionError):
            w.alignment([{"doc_id": "demo", "sentences": []}], None, None, ["demo"], "")
        with self.assertRaises(ValueError):
            w.tree.assign([list(range(20)) for _ in range(4)], 0)

    def test_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"READY.sha256").write_text("invalid claims\n")
            with self.assertRaises(AssertionError):
                w.receipt(p)


if __name__ == "__main__":
    unittest.main()

